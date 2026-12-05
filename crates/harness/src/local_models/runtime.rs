// SPDX-License-Identifier: MIT
//! Local model runtime resolver and HTTP client for Ollama and
//! OpenAI-compatible local inference servers (llama.cpp, MLX `mlx_lm.server`,
//! vLLM).
//!
//! Resolves a validated [`LocalModelManifest`] into a [`ResolvedLocalModel`]
//! (verifying local artifact SHA-256 when an artifact path is provided) and
//! builds a [`LocalModelClient`] implementing both [`ContextPacketProvider`]
//! and [`crate::retrieval::Reranker`], or a [`crate::types::Model`] when the
//! manifest's role is [`LocalModelRole::Chat`].

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::models::{ChatModelConfig, DEFAULT_OLLAMA_BASE_URL};
use crate::retrieval::Reranker;
use crate::types::{Error, Memory, Model, Result};

use super::context_packet::{
    estimate_tokens, format_memory_candidate, verify_verbatim_span, ContextPacket,
    ContextPacketDecision, ContextPacketProvider, ContextPacketRequest, ExtractedSpan,
    DEFAULT_CONTEXT_PACKET_BUDGET_TOKENS,
};
use super::manifest::{ArtifactVerification, LocalModelFormat, LocalModelManifest, LocalModelRole};

/// Default base URL for local OpenAI-compatible servers (llama.cpp / MLX / vLLM).
pub const DEFAULT_OPENAI_COMPAT_LOCAL_URL: &str = "http://127.0.0.1:8080/v1";

/// Default per-request HTTP timeout for local context-packet / rerank calls.
pub const DEFAULT_LOCAL_MODEL_TIMEOUT: Duration = Duration::from_secs(30);

/// Resolved local server transport.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LocalRuntimeBackend {
    Ollama {
        base_url: String,
        model: String,
    },
    OpenAiCompatible {
        base_url: String,
        model: String,
        #[serde(default, skip_serializing)]
        api_key: Option<String>,
    },
}

impl std::fmt::Debug for LocalRuntimeBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Ollama { base_url, model } => f
                .debug_struct("LocalRuntimeBackend::Ollama")
                .field("base_url", base_url)
                .field("model", model)
                .finish(),
            Self::OpenAiCompatible {
                base_url,
                model,
                api_key,
            } => f
                .debug_struct("LocalRuntimeBackend::OpenAiCompatible")
                .field("base_url", base_url)
                .field("model", model)
                .field("api_key", &api_key.as_ref().map(|_| "[redacted]"))
                .finish(),
        }
    }
}

/// Caller overrides when resolving a [`LocalModelManifest`] into a local runtime.
#[derive(Clone)]
pub struct LocalRuntimeOptions {
    /// Override for the local server base URL (takes precedence over `manifest.runtime.base_url`).
    pub base_url: Option<String>,
    /// Override for the served model identifier (takes precedence over `manifest.runtime.served_model`).
    pub served_model: Option<String>,
    /// Optional explicit API key / bearer token for local proxy servers.
    pub api_key: Option<String>,
    /// Optional local weights file path to verify against `manifest.sha256`.
    pub artifact_path: Option<PathBuf>,
    /// When true (the default), verify `artifact_path` (or `manifest.runtime.artifact_path`)
    /// SHA-256 before resolving.
    pub verify_artifact: bool,
    /// Optional HTTP request timeout override.
    pub timeout: Option<Duration>,
    /// Optional token budget override (`0` / `None` -> manifest `budget_tokens` or 2,048).
    pub budget_tokens: Option<usize>,
}

impl std::fmt::Debug for LocalRuntimeOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LocalRuntimeOptions")
            .field("base_url", &self.base_url)
            .field("served_model", &self.served_model)
            .field("api_key", &self.api_key.as_ref().map(|_| "[redacted]"))
            .field("artifact_path", &self.artifact_path)
            .field("verify_artifact", &self.verify_artifact)
            .field("timeout", &self.timeout)
            .field("budget_tokens", &self.budget_tokens)
            .finish()
    }
}

impl Default for LocalRuntimeOptions {
    fn default() -> Self {
        Self {
            base_url: None,
            served_model: None,
            api_key: None,
            artifact_path: None,
            verify_artifact: true,
            timeout: None,
            budget_tokens: None,
        }
    }
}

/// A validated manifest paired with its resolved local backend transport and
/// optional SHA-256 artifact verification receipt.
#[derive(Debug, Clone)]
pub struct ResolvedLocalModel {
    pub manifest: LocalModelManifest,
    pub backend: LocalRuntimeBackend,
    pub timeout: Duration,
    pub budget_tokens: usize,
    pub verified_artifact: Option<ArtifactVerification>,
}

impl ResolvedLocalModel {
    /// Builds a [`LocalModelClient`] wired to this resolved backend.
    ///
    /// Requires `manifest.role` to be a retrieval / context-packet role
    /// (`context_packet`, `reranker`, or `extractor`).
    pub fn build_context_packet_client(&self) -> Result<LocalModelClient> {
        if !self.manifest.role.is_retrieval_role() {
            return Err(Error::InvalidArgument(format!(
                "manifest {} has role {:?}, which cannot serve as a ContextPacketProvider/Reranker",
                self.manifest.model_id, self.manifest.role
            )));
        }
        LocalModelClient::new(
            self.manifest.clone(),
            self.backend.clone(),
            self.timeout,
            self.budget_tokens,
        )
    }

    /// Convenience helper returning `Arc<dyn Reranker>` ready for `StoreOptions::reranker`.
    pub fn build_reranker(&self) -> Result<Arc<dyn Reranker>> {
        Ok(Arc::new(self.build_context_packet_client()?))
    }

    /// Convenience helper returning `Arc<dyn ContextPacketProvider>`.
    pub fn build_context_packet_provider(&self) -> Result<Arc<dyn ContextPacketProvider>> {
        Ok(Arc::new(self.build_context_packet_client()?))
    }

    /// Builds a [`Model`] for the chat / agent-loop slot.
    ///
    /// Requires `manifest.role == LocalModelRole::Chat`.
    pub fn build_chat_model(&self) -> Result<Arc<dyn Model>> {
        if self.manifest.role != LocalModelRole::Chat {
            return Err(Error::InvalidArgument(format!(
                "manifest {} has role {:?}, expected \"chat\" for build_chat_model",
                self.manifest.model_id, self.manifest.role
            )));
        }
        let cfg = match &self.backend {
            LocalRuntimeBackend::Ollama { base_url, model } => {
                ChatModelConfig::ollama(base_url.clone(), model.clone())
            }
            LocalRuntimeBackend::OpenAiCompatible {
                base_url,
                model,
                api_key,
            } => ChatModelConfig::OpenAiCompat {
                base_url: base_url.clone(),
                api_key: api_key.clone().unwrap_or_default(),
                model: model.clone(),
            },
        };
        cfg.build()
    }
}

/// Validates manifests, verifies local artifact checksums, and resolves them
/// to concrete local inference endpoints.
pub struct LocalModelResolver;

impl LocalModelResolver {
    /// Validates `manifest`, verifies any configured local artifact file
    /// SHA-256, and resolves the runtime backend.
    pub fn resolve(
        manifest: LocalModelManifest,
        opts: LocalRuntimeOptions,
    ) -> Result<ResolvedLocalModel> {
        Self::resolve_with_base_dir(manifest, opts, None)
    }

    /// Loads a manifest JSON file from disk, validates it, resolves relative
    /// `runtime.artifact_path` entries against the manifest directory, verifies
    /// SHA-256 when present, and returns a [`ResolvedLocalModel`].
    pub fn resolve_from_file(
        manifest_path: impl AsRef<Path>,
        opts: LocalRuntimeOptions,
    ) -> Result<ResolvedLocalModel> {
        let path = manifest_path.as_ref();
        let manifest = LocalModelManifest::load(path)?;
        let base_dir = path.parent();
        Self::resolve_with_base_dir(manifest, opts, base_dir)
    }

    fn resolve_with_base_dir(
        manifest: LocalModelManifest,
        opts: LocalRuntimeOptions,
        manifest_dir: Option<&Path>,
    ) -> Result<ResolvedLocalModel> {
        manifest.validate()?;

        let rt = manifest.runtime.as_ref();

        // Resolve artifact path (explicit option wins, else manifest runtime.artifact_path).
        let artifact_path = opts.artifact_path.or_else(|| {
            rt.and_then(|r| r.artifact_path.as_ref()).map(|raw| {
                let p = PathBuf::from(raw);
                if p.is_relative() {
                    if let Some(dir) = manifest_dir {
                        return dir.join(p);
                    }
                }
                p
            })
        });

        let verified_artifact = if opts.verify_artifact {
            if let Some(path) = artifact_path {
                Some(manifest.verify_artifact_file(path)?)
            } else {
                None
            }
        } else {
            None
        };

        let served_model = opts
            .served_model
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                rt.and_then(|r| r.served_model.clone())
                    .filter(|s| !s.trim().is_empty())
            })
            .unwrap_or_else(|| manifest.model_id.clone());

        let configured_base_url = opts
            .base_url
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().to_string())
            .or_else(|| {
                rt.and_then(|r| r.base_url.clone())
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| s.trim().to_string())
            });

        let api_key = opts.api_key.filter(|k| !k.is_empty()).or_else(|| {
            rt.and_then(|r| r.api_key_env.as_deref())
                .and_then(|env_name| std::env::var(env_name).ok())
                .filter(|k| !k.is_empty())
        });

        let backend = match manifest.format {
            LocalModelFormat::Ollama => {
                let base_url =
                    configured_base_url.unwrap_or_else(|| DEFAULT_OLLAMA_BASE_URL.to_string());
                validate_http_url(&base_url)?;
                LocalRuntimeBackend::Ollama {
                    base_url,
                    model: served_model,
                }
            }
            LocalModelFormat::OpenAiCompatible | LocalModelFormat::Gguf => {
                let base_url = configured_base_url
                    .unwrap_or_else(|| DEFAULT_OPENAI_COMPAT_LOCAL_URL.to_string());
                validate_http_url(&base_url)?;
                LocalRuntimeBackend::OpenAiCompatible {
                    base_url,
                    model: served_model,
                    api_key,
                }
            }
            LocalModelFormat::Onnx => {
                let Some(base_url) = configured_base_url else {
                    return Err(Error::InvalidArgument(format!(
                        "manifest {} uses format \"onnx\" without a runtime base_url; \
                         supply an OpenAI-compatible local sidecar URL or load the ONNX \
                         artifact via a host runtime adapter",
                        manifest.model_id
                    )));
                };
                validate_http_url(&base_url)?;
                LocalRuntimeBackend::OpenAiCompatible {
                    base_url,
                    model: served_model,
                    api_key,
                }
            }
        };

        let timeout = opts
            .timeout
            .or_else(|| rt.and_then(|r| r.timeout_ms).map(Duration::from_millis))
            .unwrap_or(DEFAULT_LOCAL_MODEL_TIMEOUT);

        let budget_tokens = opts
            .budget_tokens
            .filter(|&b| b > 0)
            .or(manifest.budget_tokens)
            .unwrap_or(DEFAULT_CONTEXT_PACKET_BUDGET_TOKENS);

        Ok(ResolvedLocalModel {
            manifest,
            backend,
            timeout,
            budget_tokens,
            verified_artifact,
        })
    }
}

fn validate_http_url(url: &str) -> Result<()> {
    let trimmed = url.trim();
    if !super::manifest::is_loopback_http_url(trimmed) {
        return Err(Error::InvalidArgument(format!(
            "invalid local runtime base_url {url:?}: must be an http:// or https:// loopback URL (localhost, 127.0.0.1, or [::1])"
        )));
    }
    Ok(())
}

/// HTTP client that executes a manifest-pinned local SN118 model against a
/// local Ollama or OpenAI-compatible server (llama.cpp, MLX `mlx_lm.server`,
/// vLLM).
///
/// Implements both [`ContextPacketProvider`] and [`Reranker`] so a manifest JSON
/// drops straight into `memory::Store` with zero code changes.
#[derive(Debug, Clone)]
pub struct LocalModelClient {
    manifest: LocalModelManifest,
    backend: LocalRuntimeBackend,
    budget_tokens: usize,
    http: reqwest::Client,
}

impl LocalModelClient {
    /// Builds a client from a validated manifest and resolved local backend.
    pub fn new(
        manifest: LocalModelManifest,
        backend: LocalRuntimeBackend,
        timeout: Duration,
        budget_tokens: usize,
    ) -> Result<Self> {
        manifest.validate()?;
        let http = reqwest::Client::builder()
            .timeout(timeout)
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|err| Error::Model(format!("build local model http client: {err}")))?;
        Ok(Self {
            manifest,
            backend,
            budget_tokens: if budget_tokens == 0 {
                DEFAULT_CONTEXT_PACKET_BUDGET_TOKENS
            } else {
                budget_tokens
            },
            http,
        })
    }

    /// Returns the validated manifest backing this client.
    pub fn manifest(&self) -> &LocalModelManifest {
        &self.manifest
    }

    /// Returns the resolved backend transport.
    pub fn backend(&self) -> &LocalRuntimeBackend {
        &self.backend
    }

    async fn invoke_json_completion(&self, system: &str, user: &str) -> Result<String> {
        match &self.backend {
            LocalRuntimeBackend::Ollama { base_url, model } => {
                let url = format!("{}/api/chat", base_url.trim_end_matches('/'));
                let body = json!({
                    "model": model,
                    "stream": false,
                    "format": "json",
                    "options": {
                        "temperature": 0.0
                    },
                    "messages": [
                        { "role": "system", "content": system },
                        { "role": "user", "content": user }
                    ]
                });
                let resp = self
                    .http
                    .post(&url)
                    .json(&body)
                    .send()
                    .await
                    .map_err(|err| {
                        Error::Model(format!(
                            "local ollama context-packet request to {url} failed: {err}"
                        ))
                    })?;
                let status = resp.status();
                if !status.is_success() {
                    let detail = resp.text().await.unwrap_or_default();
                    return Err(Error::Model(format!(
                        "local ollama request to {url} returned {status}: {detail}"
                    )));
                }
                let parsed: OllamaChatResponse = resp.json().await.map_err(|err| {
                    Error::Model(format!("decode local ollama response from {url}: {err}"))
                })?;
                let content = parsed.message.content;
                if content.trim().is_empty() {
                    return Err(Error::Model(format!(
                        "local ollama model {model:?} returned empty content"
                    )));
                }
                Ok(content)
            }
            LocalRuntimeBackend::OpenAiCompatible {
                base_url,
                model,
                api_key,
            } => {
                let url = openai_chat_completions_url(base_url);
                let body = json!({
                    "model": model,
                    "temperature": 0.0,
                    "response_format": { "type": "json_object" },
                    "messages": [
                        { "role": "system", "content": system },
                        { "role": "user", "content": user }
                    ]
                });
                let mut req = self.http.post(&url).json(&body);
                if let Some(key) = api_key.as_deref().filter(|k| !k.is_empty()) {
                    req = req.bearer_auth(key);
                }
                let resp = req.send().await.map_err(|err| {
                    Error::Model(format!(
                        "local openai-compatible request to {url} failed: {err}"
                    ))
                })?;
                let status = resp.status();
                if !status.is_success() {
                    let detail = resp.text().await.unwrap_or_default();
                    return Err(Error::Model(format!(
                        "local openai-compatible request to {url} returned {status}: {detail}"
                    )));
                }
                let parsed: OpenAiChatResponse = resp.json().await.map_err(|err| {
                    Error::Model(format!(
                        "decode local openai-compatible response from {url}: {err}"
                    ))
                })?;
                let content = parsed
                    .choices
                    .into_iter()
                    .next()
                    .and_then(|c| c.message.content)
                    .unwrap_or_default();
                if content.trim().is_empty() {
                    return Err(Error::Model(format!(
                        "local openai-compatible model {model:?} returned empty content"
                    )));
                }
                Ok(content)
            }
        }
    }
}

/// Normalizes a local OpenAI-compatible base URL into the `/chat/completions` endpoint.
pub(crate) fn openai_chat_completions_url(base_url: &str) -> String {
    let trimmed = base_url.trim_end_matches('/');
    if trimmed.ends_with("/chat/completions") {
        trimmed.to_string()
    } else if trimmed.ends_with("/v1") {
        format!("{trimmed}/chat/completions")
    } else {
        format!("{trimmed}/v1/chat/completions")
    }
}

#[derive(Deserialize)]
struct OllamaChatResponse {
    message: OllamaChatMessage,
}

#[derive(Deserialize)]
struct OllamaChatMessage {
    #[serde(default)]
    content: String,
}

#[derive(Deserialize)]
struct OpenAiChatResponse {
    #[serde(default)]
    choices: Vec<OpenAiChatChoice>,
}

#[derive(Deserialize)]
struct OpenAiChatChoice {
    message: OpenAiChatMessage,
}

#[derive(Deserialize)]
struct OpenAiChatMessage {
    #[serde(default)]
    content: Option<String>,
}

#[derive(Deserialize)]
struct RawPacketOutput {
    #[serde(default)]
    decisions: Vec<RawDecision>,
    #[serde(default)]
    need_more_retrieval: bool,
    #[serde(default)]
    absent: bool,
}

#[derive(Deserialize)]
struct RawDecision {
    #[serde(alias = "pairId", alias = "id")]
    pair_id: String,
    #[serde(default)]
    score: f64,
    #[serde(default = "default_keep_true")]
    keep: bool,
    #[serde(default)]
    spans: Vec<RawSpan>,
}

fn default_keep_true() -> bool {
    true
}

#[derive(Deserialize)]
struct RawSpan {
    text: String,
    #[serde(default, alias = "startChar")]
    start_char: Option<usize>,
    #[serde(default, alias = "endChar")]
    end_char: Option<usize>,
    #[serde(default)]
    field: String,
    #[serde(default)]
    confidence: f64,
}

fn system_prompt_for_role(role: LocalModelRole) -> &'static str {
    match role {
        LocalModelRole::ContextPacket => {
            "You are a Ditto Context-Packet Model (CPM). Given a user query, a token budget, \
             and candidate memories, score every candidate's relevance in [0, 1], decide \
             keep=true/false, extract exact verbatim substring spans when present, and set \
             need_more_retrieval / absent booleans. Respond ONLY with valid JSON: \
             {\"decisions\":[{\"pair_id\":\"...\",\"score\":0.95,\"keep\":true,\
             \"spans\":[{\"text\":\"exact substring\",\"field\":\"answer_value\",\"confidence\":0.9}]}],\
             \"need_more_retrieval\":false,\"absent\":false}."
        }
        LocalModelRole::Reranker => {
            "You are a Ditto memory reranker. Given a user query and candidate memories, \
             return calibrated relevance scores in [0, 1] and keep=true/false decisions. \
             Respond ONLY with valid JSON: \
             {\"decisions\":[{\"pair_id\":\"...\",\"score\":0.95,\"keep\":true,\"spans\":[]}],\
             \"need_more_retrieval\":false,\"absent\":false}."
        }
        LocalModelRole::Extractor => {
            "You are a Ditto verbatim span extractor. Given a user query and candidate memories, \
             identify relevant memories and extract exact verbatim substrings with field tags. \
             Respond ONLY with valid JSON: \
             {\"decisions\":[{\"pair_id\":\"...\",\"score\":0.95,\"keep\":true,\
             \"spans\":[{\"text\":\"exact substring\",\"field\":\"answer_value\",\"confidence\":0.9}]}],\
             \"need_more_retrieval\":false,\"absent\":false}."
        }
        LocalModelRole::Chat => {
            "Respond ONLY with valid JSON matching the context-packet schema."
        }
    }
}

fn strip_markdown_json_fence(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("```") {
        let rest = rest
            .strip_prefix("json")
            .or_else(|| rest.strip_prefix("JSON"))
            .unwrap_or(rest);
        if let Some(inner) = rest.strip_suffix("```") {
            return inner.trim();
        }
    }
    trimmed
}

#[async_trait]
impl ContextPacketProvider for LocalModelClient {
    async fn build_packet(&self, req: ContextPacketRequest) -> Result<ContextPacket> {
        if req.candidates.is_empty() {
            return Ok(ContextPacket {
                model_id: self.manifest.model_id.clone(),
                ..ContextPacket::default()
            });
        }

        let effective_budget = if req.budget_tokens > 0 {
            req.budget_tokens
        } else {
            self.budget_tokens
        };

        let formatted_docs: Vec<String> =
            req.candidates.iter().map(format_memory_candidate).collect();

        let context_input_budget = (self.manifest.context_window as usize)
            .saturating_sub(estimate_tokens(&req.query))
            .saturating_sub(1024);
        let (candidates_json, _) = req.candidates.iter().zip(formatted_docs.iter()).fold(
            (Vec::new(), 0usize),
            |(mut out, used_tokens), (mem, doc)| {
                let tokens = estimate_tokens(doc);
                if tokens <= context_input_budget.saturating_sub(used_tokens) {
                    out.push(json!({
                        "pair_id": mem.id,
                        "estimated_tokens": tokens,
                        "text": doc,
                    }));
                    (out, used_tokens.saturating_add(tokens))
                } else {
                    (out, used_tokens)
                }
            },
        );

        let user_payload = serde_json::to_string(&json!({
            "query": req.query,
            "budget_tokens": effective_budget,
            "max_items": req.max_items,
            "candidates": candidates_json,
        }))?;

        let raw_text = self
            .invoke_json_completion(system_prompt_for_role(self.manifest.role), &user_payload)
            .await?;
        let cleaned = strip_markdown_json_fence(&raw_text);
        let parsed: RawPacketOutput = serde_json::from_str(cleaned).map_err(|err| {
            Error::Model(format!(
                "local model {} returned invalid context-packet JSON: {err}",
                self.manifest.model_id
            ))
        })?;

        // Map known candidate ids -> (original_index, formatted_text).
        let index_by_id: HashMap<&str, usize> = req
            .candidates
            .iter()
            .enumerate()
            .map(|(idx, mem)| (mem.id.as_str(), idx))
            .collect();

        let mut seen = HashMap::<String, usize>::new();
        let mut decisions: Vec<(usize, ContextPacketDecision)> = Vec::new();
        for raw in parsed.decisions {
            let Some(&orig_idx) = index_by_id.get(raw.pair_id.as_str()) else {
                // Drop hallucinated pair_ids that were never in the candidate pool.
                continue;
            };
            if seen.contains_key(&raw.pair_id) {
                continue;
            }
            let doc = &formatted_docs[orig_idx];
            let spans: Vec<ExtractedSpan> = raw
                .spans
                .into_iter()
                .filter_map(|s| {
                    verify_verbatim_span(
                        &raw.pair_id,
                        &ExtractedSpan {
                            pair_id: raw.pair_id.clone(),
                            text: s.text,
                            start_char: s.start_char,
                            end_char: s.end_char,
                            field: s.field,
                            confidence: s.confidence,
                        },
                        doc,
                    )
                })
                .collect();
            let score = if raw.score.is_finite() {
                raw.score.clamp(0.0, 1.0)
            } else {
                0.0
            };
            seen.insert(raw.pair_id.clone(), orig_idx);
            decisions.push((
                orig_idx,
                ContextPacketDecision {
                    pair_id: raw.pair_id,
                    score,
                    keep: raw.keep,
                    spans,
                },
            ));
        }

        // Order best-first by model score DESC, tie-breaking by incoming rank ASC.
        decisions.sort_by(|(idx_a, a), (idx_b, b)| {
            b.score.total_cmp(&a.score).then_with(|| idx_a.cmp(idx_b))
        });

        let mut memories = Vec::new();
        let mut used_tokens = 0usize;
        if !parsed.absent {
            for (orig_idx, decision) in &decisions {
                if !decision.keep {
                    continue;
                }
                if req.max_items > 0 && memories.len() >= req.max_items {
                    break;
                }
                let tokens = estimate_tokens(&formatted_docs[*orig_idx]);
                if effective_budget > 0 && used_tokens.saturating_add(tokens) > effective_budget {
                    continue;
                }
                used_tokens = used_tokens.saturating_add(tokens);
                memories.push(req.candidates[*orig_idx].clone());
            }
        }

        Ok(ContextPacket {
            memories,
            decisions: decisions.into_iter().map(|(_, d)| d).collect(),
            need_more_retrieval: parsed.need_more_retrieval,
            absent: parsed.absent,
            estimated_tokens: used_tokens,
            model_id: self.manifest.model_id.clone(),
        })
    }
}

#[async_trait]
impl Reranker for LocalModelClient {
    async fn rerank(&self, query: &str, pool: Vec<Memory>, top_n: usize) -> Result<Vec<Memory>> {
        if pool.is_empty() || top_n == 0 {
            return Ok(Vec::new());
        }
        let mut packet = self
            .build_packet(ContextPacketRequest {
                query: query.to_string(),
                candidates: pool,
                max_items: top_n,
                budget_tokens: self.budget_tokens,
            })
            .await?;
        packet.memories.truncate(top_n);
        Ok(packet.memories)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::local_models::manifest::{
        sha256_bytes, LocalRuntimeEndpoint, LOCAL_MODEL_MANIFEST_SCHEMA_V1,
    };
    use crate::memory::test_support::new_test_store;
    use crate::memory::{CompositeSearchRequest, SaveMemoryRequest};
    use chrono::TimeZone;
    use chrono::Utc;
    use std::io::Write;
    use tempfile::NamedTempFile;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    fn test_manifest(format: LocalModelFormat, role: LocalModelRole) -> LocalModelManifest {
        LocalModelManifest {
            schema_version: LOCAL_MODEL_MANIFEST_SCHEMA_V1.to_string(),
            model_id: "ditto-sn118/cpm-qwen3.5-0.8b-e14-q8".to_string(),
            sn118_epoch: 14,
            hf_repo: "heyditto/sn118-cpm-qwen3.5-0.8b-e14".to_string(),
            revision: "2fc06364715b9c0f3f7b0a5e8c2d9a1e4b6f8c0d".to_string(),
            role,
            format,
            sha256: "a".repeat(64),
            quantization: "Q8_0".to_string(),
            context_window: 16384,
            memory_mb_estimate: 1400,
            license: "Apache-2.0".to_string(),
            base_model: Some("Qwen/Qwen3.5-0.8B".to_string()),
            weights_sha256: None,
            commitment_block: Some(4_812_900),
            budget_tokens: Some(2048),
            description: None,
            runtime: None,
        }
    }

    async fn spawn_one_shot_http_server(
        response_body: String,
    ) -> (String, tokio::sync::oneshot::Receiver<(String, String)>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        let (tx, rx) = tokio::sync::oneshot::channel();
        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            let header_end = loop {
                let n = sock.read(&mut chunk).await.unwrap();
                if n == 0 {
                    break buf.len();
                }
                buf.extend_from_slice(&chunk[..n]);
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    break pos + 4;
                }
            };
            let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
            let req_line = head.lines().next().unwrap_or_default().to_string();
            let content_length = head
                .lines()
                .find_map(|l| {
                    let (name, value) = l.split_once(':')?;
                    name.eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().ok())?
                })
                .unwrap_or(0);
            while buf.len() < header_end + content_length {
                let n = sock.read(&mut chunk).await.unwrap();
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
            }
            let body_str = String::from_utf8_lossy(&buf[header_end..]).to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                response_body.len(),
                response_body
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
            let _ = sock.shutdown().await;
            let _ = tx.send((req_line, body_str));
        });
        (base_url, rx)
    }

    #[test]
    fn openai_url_normalization_handles_all_forms() {
        assert_eq!(
            openai_chat_completions_url("http://127.0.0.1:8080"),
            "http://127.0.0.1:8080/v1/chat/completions"
        );
        assert_eq!(
            openai_chat_completions_url("http://127.0.0.1:8080/v1/"),
            "http://127.0.0.1:8080/v1/chat/completions"
        );
        assert_eq!(
            openai_chat_completions_url("http://127.0.0.1:8080/v1/chat/completions"),
            "http://127.0.0.1:8080/v1/chat/completions"
        );
    }

    #[test]
    fn resolver_verifies_artifact_and_enforces_role_safety() {
        let mut artifact = NamedTempFile::new().unwrap();
        let data = b"mock-gguf-payload";
        artifact.write_all(data).unwrap();
        artifact.flush().unwrap();

        let mut m = test_manifest(LocalModelFormat::Gguf, LocalModelRole::ContextPacket);
        m.sha256 = sha256_bytes(data);

        let resolved = LocalModelResolver::resolve(
            m.clone(),
            LocalRuntimeOptions {
                artifact_path: Some(artifact.path().to_path_buf()),
                ..LocalRuntimeOptions::default()
            },
        )
        .expect("resolve");
        assert!(resolved.verified_artifact.as_ref().unwrap().verified);
        assert!(resolved.build_context_packet_client().is_ok());
        assert!(resolved.build_chat_model().is_err());

        // Corrupted checksum fails closed.
        let mut bad = m;
        bad.sha256 = "f".repeat(64);
        let err = LocalModelResolver::resolve(
            bad,
            LocalRuntimeOptions {
                artifact_path: Some(artifact.path().to_path_buf()),
                ..LocalRuntimeOptions::default()
            },
        )
        .expect_err("corrupt sha256 must fail");
        assert!(err.to_string().contains("SHA-256 mismatch"), "{err}");
    }

    #[tokio::test]
    async fn mock_openai_compatible_context_packet_ranks_prunes_and_verifies_spans() {
        let model_json = json!({
            "decisions": [
                {
                    "pair_id": "pair-2",
                    "score": 0.96,
                    "keep": true,
                    "spans": [
                        {"text": "gate B14", "field": "answer_value", "confidence": 0.98},
                        {"text": "hallucinated span not in doc", "field": "answer_value", "confidence": 0.5}
                    ]
                },
                {
                    "pair_id": "pair-1",
                    "score": 0.12,
                    "keep": false,
                    "spans": []
                },
                {
                    "pair_id": "hallucinated-id",
                    "score": 0.99,
                    "keep": true,
                    "spans": []
                }
            ],
            "need_more_retrieval": false,
            "absent": false
        })
        .to_string();

        let server_resp = json!({
            "id": "chatcmpl-local-1",
            "object": "chat.completion",
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": model_json },
                "finish_reason": "stop"
            }]
        })
        .to_string();

        let (base_url, rx) = spawn_one_shot_http_server(server_resp).await;

        let mut manifest = test_manifest(
            LocalModelFormat::OpenAiCompatible,
            LocalModelRole::ContextPacket,
        );
        manifest.runtime = Some(LocalRuntimeEndpoint {
            base_url: Some(base_url),
            served_model: Some("sn118-cpm-local".into()),
            ..LocalRuntimeEndpoint::default()
        });

        let resolved =
            LocalModelResolver::resolve(manifest, LocalRuntimeOptions::default()).expect("resolve");
        let client = resolved.build_context_packet_client().expect("client");

        let ts = Utc.with_ymd_and_hms(2026, 6, 1, 12, 0, 0).single().unwrap();
        let candidates = vec![
            Memory {
                id: "pair-1".into(),
                prompt: "Weather in Seattle".into(),
                response: "Light rain expected.".into(),
                timestamp: ts,
                ..Memory::default()
            },
            Memory {
                id: "pair-2".into(),
                prompt: "Which departure gate is my flight?".into(),
                response: "Your flight departs from gate B14 at 14:30.".into(),
                timestamp: ts,
                ..Memory::default()
            },
        ];

        let packet = client
            .build_packet(ContextPacketRequest {
                query: "What gate does my flight depart from?".into(),
                candidates,
                max_items: 4,
                budget_tokens: 2048,
            })
            .await
            .expect("build_packet");

        let (req_line, req_body) = rx.await.unwrap();
        assert!(
            req_line.starts_with("POST /v1/chat/completions "),
            "req_line={req_line}"
        );
        let sent: serde_json::Value = serde_json::from_str(&req_body).unwrap();
        assert_eq!(sent["model"], "sn118-cpm-local");

        assert_eq!(packet.memories.len(), 1);
        assert_eq!(packet.memories[0].id, "pair-2");
        assert_eq!(packet.decisions.len(), 2); // hallucinated-id dropped
        assert_eq!(packet.decisions[0].pair_id, "pair-2");
        assert_eq!(packet.decisions[0].spans.len(), 1); // hallucinated span dropped
        assert_eq!(packet.decisions[0].spans[0].text, "gate B14");
        assert!(packet.decisions[0].spans[0].start_char.is_some());
        assert!(!packet.absent);
        assert!(!packet.need_more_retrieval);
    }

    #[tokio::test]
    async fn mock_ollama_manifest_plugs_into_store_composite_search_as_reranker() {
        let model_json = json!({
            "decisions": [
                {"pair_id": "mem-target", "score": 0.99, "keep": true, "spans": []},
                {"pair_id": "mem-distractor", "score": 0.05, "keep": false, "spans": []}
            ],
            "need_more_retrieval": false,
            "absent": false
        })
        .to_string();

        let ollama_resp = json!({
            "model": "ditto-cpm-e14:q8",
            "message": {
                "role": "assistant",
                "content": format!("```json\n{model_json}\n```")
            },
            "done": true
        })
        .to_string();

        let (base_url, rx) = spawn_one_shot_http_server(ollama_resp).await;

        let mut manifest = test_manifest(LocalModelFormat::Ollama, LocalModelRole::Reranker);
        manifest.runtime = Some(LocalRuntimeEndpoint {
            base_url: Some(base_url),
            served_model: Some("ditto-cpm-e14:q8".into()),
            ..LocalRuntimeEndpoint::default()
        });

        let store = new_test_store()
            .await
            .with_local_model_manifest(manifest, LocalRuntimeOptions::default())
            .expect("wire manifest into store");

        store
            .save_memory(SaveMemoryRequest {
                id: "mem-distractor".into(),
                user_id: "u1".into(),
                prompt: "flight booking travel itinerary".into(),
                response: "Generic travel tip.".into(),
                summary: "flight booking travel itinerary".into(),
                ..SaveMemoryRequest::default()
            })
            .await
            .unwrap();
        store
            .save_memory(SaveMemoryRequest {
                id: "mem-target".into(),
                user_id: "u1".into(),
                prompt: "flight booking confirmation code ZX91".into(),
                response: "Confirmed under ZX91.".into(),
                summary: "flight booking confirmation ZX91".into(),
                ..SaveMemoryRequest::default()
            })
            .await
            .unwrap();

        let (results, _meta) = store
            .search_composite_memories(CompositeSearchRequest {
                user_id: "u1".into(),
                query: "flight booking confirmation".into(),
                limit: 2,
                ..CompositeSearchRequest::default()
            })
            .await
            .expect("composite search with local manifest reranker");

        let (req_line, req_body) = rx.await.unwrap();
        assert!(
            req_line.starts_with("POST /api/chat "),
            "req_line={req_line}"
        );
        let sent: serde_json::Value = serde_json::from_str(&req_body).unwrap();
        assert_eq!(sent["model"], "ditto-cpm-e14:q8");
        assert_eq!(sent["stream"], false);

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, "mem-target");
    }

    #[tokio::test]
    async fn mock_openai_compatible_absent_and_need_more_retrieval_via_store_build_context_packet()
    {
        let model_json = json!({
            "decisions": [
                {"pair_id": "mem-1", "score": 0.15, "keep": false, "spans": []}
            ],
            "need_more_retrieval": true,
            "absent": true
        })
        .to_string();

        let server_resp = json!({
            "id": "chatcmpl-absent",
            "object": "chat.completion",
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": model_json },
                "finish_reason": "stop"
            }]
        })
        .to_string();

        let (base_url, _rx) = spawn_one_shot_http_server(server_resp).await;

        let mut manifest = test_manifest(
            LocalModelFormat::OpenAiCompatible,
            LocalModelRole::ContextPacket,
        );
        manifest.runtime = Some(LocalRuntimeEndpoint {
            base_url: Some(base_url),
            ..LocalRuntimeEndpoint::default()
        });

        let store = new_test_store()
            .await
            .with_local_model_manifest(manifest, LocalRuntimeOptions::default())
            .expect("wire manifest");

        store
            .save_memory(SaveMemoryRequest {
                id: "mem-1".into(),
                user_id: "u2".into(),
                prompt: "Passport renewal note".into(),
                response: "Stored in desk drawer.".into(),
                summary: "Passport renewal note".into(),
                ..SaveMemoryRequest::default()
            })
            .await
            .unwrap();

        let packet = store
            .build_context_packet(
                CompositeSearchRequest {
                    user_id: "u2".into(),
                    query: "Passport renewal number".into(),
                    limit: 4,
                    ..CompositeSearchRequest::default()
                },
                2048,
            )
            .await
            .expect("build_context_packet");

        assert!(packet.absent);
        assert!(packet.need_more_retrieval);
        assert!(packet.memories.is_empty());
        assert_eq!(packet.decisions.len(), 1);
    }

    #[test]
    fn resolve_from_file_resolves_relative_artifact_and_chat_role() {
        let dir = tempfile::tempdir().unwrap();
        let weights_path = dir.path().join("model-q8.gguf");
        let bytes = b"local-chat-model-q8-bytes";
        std::fs::write(&weights_path, bytes).unwrap();

        let mut manifest = test_manifest(LocalModelFormat::Gguf, LocalModelRole::Chat);
        manifest.sha256 = sha256_bytes(bytes);
        manifest.runtime = Some(LocalRuntimeEndpoint {
            base_url: Some("http://127.0.0.1:8080/v1".into()),
            served_model: Some("sn118-chat-2b".into()),
            artifact_path: Some("model-q8.gguf".into()),
            ..LocalRuntimeEndpoint::default()
        });
        let manifest_path = dir.path().join("manifest.json");
        std::fs::write(
            &manifest_path,
            serde_json::to_string_pretty(&manifest).unwrap(),
        )
        .unwrap();

        let resolved =
            LocalModelResolver::resolve_from_file(&manifest_path, LocalRuntimeOptions::default())
                .expect("resolve from file");
        assert!(resolved.verified_artifact.as_ref().unwrap().verified);
        assert!(resolved.build_chat_model().is_ok());
        assert!(resolved.build_context_packet_client().is_err());

        // ONNX without a local server URL fails cleanly.
        let onnx_manifest = test_manifest(LocalModelFormat::Onnx, LocalModelRole::Reranker);
        let err = LocalModelResolver::resolve(onnx_manifest, LocalRuntimeOptions::default())
            .expect_err("onnx without base_url must error");
        assert!(err.to_string().contains("onnx"), "{err}");
    }

    #[test]
    fn resolver_trims_base_url_rejects_remote_override_and_skips_serializing_api_key() {
        let manifest = test_manifest(
            LocalModelFormat::OpenAiCompatible,
            LocalModelRole::ContextPacket,
        );

        // Remote caller override is rejected before sending private context.
        let err = LocalModelResolver::resolve(
            manifest.clone(),
            LocalRuntimeOptions {
                base_url: Some("https://remote.example.com/v1".into()),
                ..LocalRuntimeOptions::default()
            },
        )
        .expect_err("remote base_url override must be rejected");
        assert!(err.to_string().contains("loopback"), "{err}");

        // Surrounding whitespace is trimmed and api_key is never serialized.
        let resolved = LocalModelResolver::resolve(
            manifest,
            LocalRuntimeOptions {
                base_url: Some("  http://127.0.0.1:8080/v1  ".into()),
                api_key: Some("super-secret-local-token".into()),
                ..LocalRuntimeOptions::default()
            },
        )
        .expect("loopback URL with whitespace must resolve");

        match &resolved.backend {
            LocalRuntimeBackend::OpenAiCompatible {
                base_url, api_key, ..
            } => {
                assert_eq!(base_url, "http://127.0.0.1:8080/v1");
                assert_eq!(api_key.as_deref(), Some("super-secret-local-token"));
            }
            other => panic!("expected OpenAiCompatible, got {other:?}"),
        }

        let serialized = serde_json::to_string(&resolved.backend).expect("serialize backend");
        assert!(
            !serialized.contains("super-secret-local-token") && !serialized.contains("api_key"),
            "api_key must not serialize: {serialized}"
        );
        let debug_resolved = format!("{resolved:?}");
        assert!(
            !debug_resolved.contains("super-secret-local-token")
                && debug_resolved.contains("[redacted]"),
            "api_key must be redacted in Debug: {debug_resolved}"
        );
        let debug_opts = format!(
            "{:?}",
            LocalRuntimeOptions {
                api_key: Some("super-secret-local-token".into()),
                ..LocalRuntimeOptions::default()
            }
        );
        assert!(
            !debug_opts.contains("super-secret-local-token") && debug_opts.contains("[redacted]"),
            "opts.api_key must be redacted in Debug: {debug_opts}"
        );
    }
}
