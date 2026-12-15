// SPDX-License-Identifier: MIT
//! Node.js bindings for ditto-harness (napi-rs v3).
//!
//! Deliberately JSON-heavy: memories, subjects, prepare payloads, and dream
//! reports cross the boundary as plain JSON objects (`serde_json::Value`),
//! keeping the surface small and honest while the Rust core stays the source
//! of truth.

pub mod sovereign_sync;

use std::path::Path;
use std::sync::{Arc, Mutex};

use chrono::{DateTime, Duration, Utc};
use napi::bindgen_prelude::Result;
use napi::Error as NapiError;
use napi_derive::napi;
use serde::Deserialize;
use serde_json::{json, Value};

use ditto_harness::agent::EventHandler;
use ditto_harness::chat::{
    Harness as ChatHarness, Options as ChatOptions, PrepareRequest, RunRequest,
};
use ditto_harness::db::{Db, EMBEDDING_DIMS};
use ditto_harness::dream::{DreamOptions, Dreamer};
use ditto_harness::local_models::{
    LocalModelManifest, LocalModelResolver, LocalRuntimeOptions, ALLOWED_OPEN_WEIGHT_LICENSES,
};
use ditto_harness::memory::{
    CompositeSearchRequest, SaveMemoryRequest, SearchMemoriesRequest, SearchSubjectsRequest, Store,
    StoreOptions, SubjectInput,
};
use ditto_harness::models::{
    ChatModelConfig, ModelParams, OllamaEmbedder, OpenAiCompatEmbedder, DEFAULT_EMBED_MODEL,
    DEFAULT_OLLAMA_BASE_URL, DEFAULT_OLLAMA_CHAT_MODEL,
};
use ditto_harness::retrieval::{MlpPredictor, Variant, WeightPredictor};
use ditto_harness::types::{
    ChatChunk, ChatMessage, EmbedRequest, EmbedResponse, Embedder, Model, ToolDefinition,
};

/// Returns the ditto-harness crate version.
#[napi]
pub fn harness_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// Returns the strict permissive open-weight SPDX license allowlist accepted by
/// `LocalModelManifest`.
#[napi]
pub fn allowed_open_weight_licenses() -> Vec<String> {
    ALLOWED_OPEN_WEIGHT_LICENSES
        .iter()
        .map(|s| (*s).to_string())
        .collect()
}

/// Result of [`validate_local_model_manifest`].
#[napi(object)]
pub struct LocalModelManifestValidation {
    /// True when the manifest JSON parsed and passed every contract invariant.
    pub valid: bool,
    /// Human-readable validation failures (empty when `valid` is true).
    pub errors: Vec<String>,
    /// Parsed manifest JSON when valid (or when JSON deserialized before semantic checks).
    pub manifest: Option<Value>,
}

/// Result of [`verify_local_model_artifact`].
#[napi(object)]
pub struct ArtifactVerificationResult {
    pub path: String,
    pub expected_sha256: String,
    pub actual_sha256: String,
    pub bytes: f64,
    pub verified: bool,
}

/// Parses and validates a `LocalModelManifest` JSON string without throwing on
/// schema or policy violations; inspect `valid` and `errors`.
#[napi]
pub fn validate_local_model_manifest(manifest_json: String) -> LocalModelManifestValidation {
    let report = LocalModelManifest::validate_json_str(&manifest_json);
    let manifest = report
        .manifest
        .as_ref()
        .and_then(|m| serde_json::to_value(m).ok());
    LocalModelManifestValidation {
        valid: report.valid,
        errors: report.errors,
        manifest,
    }
}

/// Loads and validates a `LocalModelManifest` JSON file from disk. When
/// `artifactPath` is provided, also verifies the local artifact file's SHA-256
/// digest against `manifest.sha256` on a background thread before returning the
/// manifest JSON.
#[napi]
pub async fn load_local_model_manifest(
    manifest_path: String,
    artifact_path: Option<String>,
) -> Result<Value> {
    let manifest = tokio::task::spawn_blocking(move || {
        let manifest = LocalModelManifest::load(&manifest_path)?;
        if let Some(artifact) = artifact_path.filter(|s| !s.is_empty()) {
            manifest.verify_artifact_file(&artifact)?;
        }
        Ok::<LocalModelManifest, ditto_harness::types::Error>(manifest)
    })
    .await
    .map_err(|err| js_err(format!("load_local_model_manifest task failed: {err}")))?
    .map_err(js_err)?;
    to_json(&manifest)
}

/// Asynchronously validates a `LocalModelManifest` file and verifies that
/// `artifactPath` matches `manifest.sha256` on a background thread so large
/// GGUF/MLX weights do not block the Node.js event loop.
#[napi]
pub async fn verify_local_model_artifact(
    manifest_path: String,
    artifact_path: String,
) -> Result<ArtifactVerificationResult> {
    let verification = tokio::task::spawn_blocking(move || {
        let manifest = LocalModelManifest::load(&manifest_path)?;
        manifest.verify_artifact_file(&artifact_path)
    })
    .await
    .map_err(|err| js_err(format!("verify_local_model_artifact task failed: {err}")))?
    .map_err(js_err)?;

    Ok(ArtifactVerificationResult {
        path: verification.path,
        expected_sha256: verification.expected_sha256,
        actual_sha256: verification.actual_sha256,
        bytes: verification.bytes as f64,
        verified: verification.verified,
    })
}

fn js_err(err: impl std::fmt::Display) -> NapiError {
    NapiError::from_reason(err.to_string())
}

fn to_json<T: serde::Serialize>(value: &T) -> Result<Value> {
    serde_json::to_value(value).map_err(js_err)
}

fn parse_variant(raw: Option<&str>, default: Variant) -> Result<Variant> {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        None => Ok(default),
        Some("v1") | Some("legacy") => Ok(Variant::Legacy),
        Some("v2") => Ok(Variant::V2),
        Some(other) => Err(js_err(format!(
            "unknown retrieval variant {other:?}: expected \"v1\" or \"v2\""
        ))),
    }
}

fn saturate_u32(val: i64) -> u32 {
    if val <= 0 {
        0
    } else if val > u32::MAX as i64 {
        u32::MAX
    } else {
        val as u32
    }
}

// ---------------------------------------------------------------------------
// Stub embedder (offline path) & unconfigured model stub (for prepare())
// ---------------------------------------------------------------------------

/// Deterministic bag-of-words embedder used when no Ollama or OpenAI-compatible
/// embedding server is available (mirrors the harness test `HashEmbedder`):
/// each lowercase whitespace token bumps one hashed dimension, then the vector
/// is L2-normalized. Useful for tests and offline fallback runs.
struct HashEmbedder;

#[async_trait::async_trait]
impl Embedder for HashEmbedder {
    async fn embed(&self, req: EmbedRequest) -> ditto_harness::Result<EmbedResponse> {
        Ok(EmbedResponse {
            embeddings: req.texts.iter().map(|t| hash_embedding(t)).collect(),
            ..EmbedResponse::default()
        })
    }
}

fn hash_embedding(text: &str) -> Vec<f32> {
    use std::hash::{Hash, Hasher};
    let mut vec = vec![0f32; EMBEDDING_DIMS];
    for token in text.to_lowercase().split_whitespace() {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        token.hash(&mut hasher);
        let idx = (hasher.finish() % EMBEDDING_DIMS as u64) as usize;
        vec[idx] += 1.0;
    }
    let norm: f64 = vec.iter().map(|v| (*v as f64) * (*v as f64)).sum();
    if norm == 0.0 {
        vec[0] = 1.0;
        return vec;
    }
    let scale = (1.0 / norm.sqrt()) as f32;
    for v in &mut vec {
        *v *= scale;
    }
    vec
}

/// Placeholder model passed to `ChatHarness::prepare` (which never invokes
/// `Model::next`).
struct PrepareOnlyModel;

#[async_trait::async_trait]
impl Model for PrepareOnlyModel {
    async fn next(
        &self,
        _messages: &[ChatMessage],
        _tools: &[ToolDefinition],
    ) -> ditto_harness::Result<ChatChunk> {
        Err(ditto_harness::Error::Model(
            "prepare-only model cannot execute completions".into(),
        ))
    }
}

// ---------------------------------------------------------------------------
// Option objects (typed for .d.ts)
// ---------------------------------------------------------------------------

/// Options for [`Harness::open`].
#[napi(object)]
#[derive(Default)]
pub struct OpenOptions {
    /// Base URL for the local Ollama server used for embeddings (and default
    /// chat model). Default: `http://localhost:11434`.
    pub ollama_base_url: Option<String>,
    /// Embedder backend: `"ollama"` (default, embeddinggemma 768 dims),
    /// `"openai-compatible"` (or `"openai-compat"`), or `"hash"`
    /// (deterministic offline fallback).
    pub embedder: Option<String>,
    /// Base URL for the embedding server when using `"openai-compatible"`
    /// (or overrides `ollamaBaseUrl` when using `"ollama"`).
    pub embed_base_url: Option<String>,
    /// Embedding model name (default `"embeddinggemma"` for ollama; required
    /// for `"openai-compatible"`). Must emit 768-dim vectors.
    pub embed_model: Option<String>,
    /// Optional Bearer API key for `"openai-compatible"` embeddings.
    pub embed_api_key: Option<String>,
    /// When true, sends `"dimensions": 768` in `"openai-compatible"` embedding
    /// requests (for servers supporting Matryoshka truncation).
    pub embed_send_dimensions: Option<bool>,
    /// Optional path to a binary `MlpPredictor` weight artifact used for
    /// learned V2 composite ranking.
    pub mlp_weights_path: Option<String>,
    /// Optional path to a validated SN118 `LocalModelManifest` JSON file
    /// (`context_packet`, `reranker`, or `extractor`) wired into composite
    /// retrieval / context-packet building.
    pub context_model_manifest_path: Option<String>,
    /// Optional local server base URL override for `contextModelManifestPath`.
    pub context_model_base_url: Option<String>,
    /// Optional local weights file path to SHA-256 verify for `contextModelManifestPath`.
    pub context_model_artifact_path: Option<String>,
}

/// Options for [`Harness::search_memories`], [`Harness::search_composite_memories`],
/// and [`Harness::search_subjects`].
#[napi(object)]
#[derive(Default)]
pub struct SearchOptions {
    /// Optional knowledge graph id; empty derives `user_memories_<uid>`.
    pub kg_id: Option<String>,
    /// Restrict to one session; omit to search all sessions.
    pub session_id: Option<String>,
    /// Max results. Default 8.
    pub limit: Option<u32>,
    /// Minimum cosine similarity for plain memory and subject searches
    /// (`searchMemories` with `useComposite: false` and `searchSubjects`).
    /// Default 0.15 (0.10 for subjects). Unsupported on composite searches.
    pub min_similarity: Option<f64>,
    /// When true on `searchMemories`, routes through composite retrieval
    /// instead of plain cosine search.
    pub use_composite: Option<bool>,
    /// Composite scoring variant: `"v1"` or `"v2"` (default `"v2"`).
    pub variant: Option<String>,
    /// Candidate pool size for composite retrieval.
    pub candidate_pool_size: Option<u32>,
    /// Public pair ids to exclude from results.
    pub exclude_pair_ids: Option<Vec<String>>,
}

/// Options for [`Harness::prepare`].
#[napi(object)]
#[derive(Default)]
pub struct PrepareOptions {
    /// Optional knowledge graph id; empty derives `user_memories_<uid>`.
    pub kg_id: Option<String>,
    /// Chat session id. Default `"main"`.
    pub session_id: Option<String>,
    /// Optional system prompt prepended ahead of memory context.
    pub system_prompt: Option<String>,
    /// Max long-term memories injected into context.
    pub long_term_limit: Option<u32>,
    /// Max short-term recent session memories injected into context.
    pub short_term_limit: Option<u32>,
    /// Candidate pool size for composite retrieval.
    pub candidate_pool_size: Option<u32>,
    /// Public pair ids to exclude from retrieval.
    pub exclude_pair_ids: Option<Vec<String>>,
    /// Use composite retrieval (default true).
    pub use_composite: Option<bool>,
    /// Composite scoring variant: `"v1"` or `"v2"` (default `"v2"`).
    pub variant: Option<String>,
    /// Include the five standard memory tools in returned tool definitions
    /// (default true).
    pub include_memory_tools: Option<bool>,
}

/// Chat-model selection shared by [`Harness::dream`], [`Harness::chat`], and
/// [`Harness::run`].
#[napi(object)]
#[derive(Default)]
pub struct ModelOptions {
    /// `"ollama"` (default), `"openai-compatible"` (alias `"openai-compat"`),
    /// `"vllm"`, or `"openrouter"`.
    pub provider: Option<String>,
    /// Model name. Default for ollama: `gemma3:4b`. Required for
    /// openai-compatible/openrouter/vllm.
    pub model: Option<String>,
    /// Provider base URL (ollama/openai-compatible/vllm). Required for
    /// openai-compatible and vllm.
    pub base_url: Option<String>,
    /// Optional API key for openai-compatible/openrouter; openrouter falls
    /// back to `OPENROUTER_API_KEY`.
    pub api_key: Option<String>,
    /// Optional knowledge graph id; empty derives `user_memories_<uid>`.
    pub kg_id: Option<String>,
    /// Chat session id. Default `"main"`. (chat/run only)
    pub session_id: Option<String>,
    /// Optional system prompt prepended to the turn. (chat/run only)
    pub system_prompt: Option<String>,
    /// Max agent-loop turns. Default 8. (chat/run only)
    pub max_turns: Option<u32>,
    /// Optional max output tokens passed to the model.
    pub max_tokens: Option<u32>,
    /// Optional sampling temperature passed to the model.
    pub temperature: Option<f64>,
    /// Persist the exchange as a memory pair. Default true. (chat/run only)
    pub save_memory: Option<bool>,
    /// Expose the five memory tools to the model. Default true. (chat/run only)
    pub include_memory_tools: Option<bool>,
    /// Use composite retrieval when preparing memory context. Default true.
    pub use_composite: Option<bool>,
    /// Composite scoring variant: `"v1"` or `"v2"` (default `"v2"`).
    pub variant: Option<String>,
    /// Max long-term memories injected into context. (chat/run only)
    pub long_term_limit: Option<u32>,
    /// Max short-term recent session memories injected into context. (chat/run only)
    pub short_term_limit: Option<u32>,
    /// Source label stored when `saveMemory` is true. Default `"node"`.
    pub source: Option<String>,
    /// Optional source context stored when `saveMemory` is true.
    pub source_context: Option<String>,
    /// Cap on memories considered, newest first. Default 128. (dream only)
    pub max_memories: Option<u32>,
    /// Run the dream refine stage. Default true. (dream only)
    pub refine: Option<bool>,
}

/// Result of one [`Harness::chat`] or [`Harness::run`] turn.
#[napi(object)]
pub struct ChatTurnResult {
    /// Final assistant text.
    pub response: String,
    /// Total monetary cost across model calls (0 for local providers).
    pub cost: f64,
    /// Names of the tools the agent called, in order.
    pub tool_calls: Vec<String>,
    /// Public pair id of the saved memory when `saveMemory` persisted one.
    pub saved_memory_id: Option<String>,
    /// Total input tokens reported across model calls in this turn.
    pub input_tokens: Option<u32>,
    /// Total output tokens reported across model calls in this turn.
    pub output_tokens: Option<u32>,
    /// Total tokens reported across model calls in this turn.
    pub total_tokens: Option<u32>,
}

// ---------------------------------------------------------------------------
// saveMemory JSON payload
// ---------------------------------------------------------------------------

/// Accepted JSON shape for [`Harness::save_memory`] (camelCase keys; all but
/// `userId`, `prompt`, `response` optional).
#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct SaveMemoryJson {
    user_id: String,
    kg_id: String,
    session_id: String,
    /// Stable public pair id; empty -> generated uuid v4.
    id: String,
    title: String,
    summary: String,
    prompt: String,
    response: String,
    source: String,
    source_context: String,
    /// RFC3339 timestamp; omitted -> now (or `daysAgo` backdating).
    timestamp: Option<String>,
    /// Backdates the memory N days (ignored when `timestamp` is set).
    days_ago: Option<i64>,
    timezone_offset: i32,
    subjects: Vec<SubjectInput>,
}

// ---------------------------------------------------------------------------
// EventHandler recording tool calls during chat
// ---------------------------------------------------------------------------

#[derive(Default)]
struct RecordingEvents {
    tool_calls: Mutex<Vec<String>>,
}

impl EventHandler for RecordingEvents {
    fn send_tool_call_progress(&self, _tool_call_id: &str, data: &Value) {
        let name = data
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string();
        if let Ok(mut calls) = self.tool_calls.lock() {
            calls.push(name);
        }
    }
}

// ---------------------------------------------------------------------------
// Harness class
// ---------------------------------------------------------------------------

/// Agent memory harness over a local Turso/SQLite database: save and search
/// memories with vector and composite V2/MLP retrieval, search the subject
/// graph, prepare prompt context, run the dream (subject extraction) pipeline,
/// and run memory-augmented chat or completion/extraction turns against local
/// Ollama or OpenAI-compatible endpoints.
#[napi]
pub struct Harness {
    store: Arc<Store>,
    embedder: Arc<dyn Embedder>,
    ollama_base_url: String,
    db_path: String,
    embedder_kind: String,
    mlp_loaded: bool,
}

#[napi]
impl Harness {
    /// Opens (creating parent directories and database file if needed) the
    /// database at `dbPath`, applies migrations, and wires the memory store
    /// with the configured embedder and optional MLP weight predictor.
    /// Static factory: `const h = await Harness.open("./mem.db")`.
    #[napi]
    pub async fn open(db_path: String, opts: Option<OpenOptions>) -> Result<Harness> {
        let opts = opts.unwrap_or_default();
        if db_path.trim().is_empty() {
            return Err(js_err("open: dbPath must not be empty"));
        }
        if db_path != ":memory:" {
            if let Some(parent) = Path::new(&db_path).parent() {
                if !parent.as_os_str().is_empty() {
                    tokio::fs::create_dir_all(parent).await.map_err(|err| {
                        js_err(format!("create db directory {}: {err}", parent.display()))
                    })?;
                }
            }
        }
        let ollama_base_url = opts
            .ollama_base_url
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_OLLAMA_BASE_URL.to_string());
        let embed_model = opts.embed_model.filter(|s| !s.trim().is_empty());
        let (embedder_kind, embedder): (String, Arc<dyn Embedder>) = match opts.embedder.as_deref()
        {
            None | Some("ollama") => {
                let base_url = opts
                    .embed_base_url
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| ollama_base_url.clone());
                let model = embed_model.unwrap_or_else(|| DEFAULT_EMBED_MODEL.to_string());
                (
                    "ollama".to_string(),
                    Arc::new(OllamaEmbedder::with_model(base_url, model)),
                )
            }
            Some("openai-compatible") | Some("openai-compat") => {
                let base_url = opts
                    .embed_base_url
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| {
                        js_err("openai-compatible embedder requires embedBaseUrl")
                    })?;
                let model = embed_model.ok_or_else(|| {
                    js_err("openai-compatible embedder requires embedModel")
                })?;
                let mut client = OpenAiCompatEmbedder::new(base_url, model);
                if let Some(api_key) = opts.embed_api_key.filter(|s| !s.is_empty()) {
                    client = client.with_api_key(api_key);
                }
                if opts.embed_send_dimensions.unwrap_or(false) {
                    client = client.with_dimensions_param(true);
                }
                ("openai-compatible".to_string(), Arc::new(client))
            }
            Some("hash") => ("hash".to_string(), Arc::new(HashEmbedder)),
            Some(other) => {
                return Err(js_err(format!(
                    "unknown embedder {other:?}: expected \"ollama\", \"openai-compatible\", or \"hash\""
                )))
            }
        };
        let predictor: Option<Arc<dyn WeightPredictor>> = match opts
            .mlp_weights_path
            .filter(|s| !s.trim().is_empty())
        {
            Some(path) => {
                let error_path = path.clone();
                let loaded =
                    tokio::task::spawn_blocking(move || MlpPredictor::load(Path::new(&path)))
                        .await
                        .map_err(|err| {
                            js_err(format!("join mlp weights loader {error_path:?}: {err}"))
                        })?
                        .map_err(|err| js_err(format!("load mlp weights {error_path:?}: {err}")))?;
                Some(Arc::new(loaded) as Arc<dyn WeightPredictor>)
            }
            None => None,
        };
        let mlp_loaded = predictor.is_some();
        let db = Db::open(&db_path).await.map_err(js_err)?;
        let mut store = Store::new(StoreOptions {
            db: Arc::new(db),
            embedder: Arc::clone(&embedder),
            predictor,
            reranker: None,
        });
        if let Some(manifest_path) = opts.context_model_manifest_path.filter(|s| !s.is_empty()) {
            let base_url = opts.context_model_base_url.filter(|s| !s.is_empty());
            let artifact_path = opts
                .context_model_artifact_path
                .filter(|s| !s.is_empty())
                .map(std::path::PathBuf::from);
            let resolved = tokio::task::spawn_blocking(move || {
                LocalModelResolver::resolve_from_file(
                    &manifest_path,
                    LocalRuntimeOptions {
                        base_url,
                        artifact_path,
                        ..LocalRuntimeOptions::default()
                    },
                )
            })
            .await
            .map_err(|err| js_err(format!("resolve local model manifest task failed: {err}")))?
            .map_err(js_err)?;
            let budget = resolved.budget_tokens;
            let provider = resolved.build_context_packet_provider().map_err(js_err)?;
            store = store.with_context_packet_provider(provider, budget);
        }
        let store = Arc::new(store);
        Ok(Harness {
            store,
            embedder,
            ollama_base_url,
            db_path,
            embedder_kind,
            mlp_loaded,
        })
    }

    /// Returns status metadata and live Turso table counts (optionally scoped
    /// to one `uid`).
    #[napi]
    pub async fn status(&self, uid: Option<String>) -> Result<Value> {
        let store = Arc::clone(&self.store);
        let filter_uid = uid.filter(|s| !s.trim().is_empty());
        let stats = store
            .db()
            .stats(filter_uid.as_deref())
            .await
            .map_err(js_err)?;
        Ok(json!({
            "version": env!("CARGO_PKG_VERSION"),
            "dbPath": self.db_path,
            "embedder": self.embedder_kind,
            "mlpLoaded": self.mlp_loaded,
            "memoryPairs": stats.memory_pairs,
            "subjects": stats.subjects,
            "subjectLinks": stats.subject_links,
        }))
    }

    /// Creates the user row if it does not exist (idempotent).
    #[napi]
    pub async fn seed_user(&self, uid: String) -> Result<()> {
        let store = Arc::clone(&self.store);
        store.db().upsert_user(&uid).await.map_err(js_err)
    }

    /// Applies Sovereign Memory sync ops (JSON, as returned by
    /// `openSyncBatch` or built locally) to this database in one
    /// transaction, using the deterministic CRDT rules and the sibling
    /// `_sync_state` table. Returns `{ applied, stale, linksMaterialized,
    /// linksRemoved, linksPending }`.
    #[napi]
    pub async fn apply_sync_ops(&self, ops: Vec<Value>) -> Result<Value> {
        let ops: Vec<ditto_harness::sync::SyncOp> = ops
            .into_iter()
            .enumerate()
            .map(|(i, v)| serde_json::from_value(v).map_err(|e| js_err(format!("ops[{i}]: {e}"))))
            .collect::<Result<_>>()?;
        let store = Arc::clone(&self.store);
        let report = store.db().apply_sync_ops(&ops).await.map_err(js_err)?;
        to_json(&report)
    }

    /// Lists this user's `_sync_state` rows (HLC metadata per synced row).
    #[napi]
    pub async fn sync_state_rows(&self, uid: String) -> Result<Value> {
        let store = Arc::clone(&self.store);
        let rows = store.db().sync_state_rows(&uid).await.map_err(js_err)?;
        to_json(&rows)
    }

    /// Saves or upserts one memory pair or channel message from a JSON object
    /// (camelCase keys: `userId`, `prompt`, `response`, plus optional `id`,
    /// `kgId`, `title`, `summary`, `sessionId`, `source`, `sourceContext`,
    /// `timestamp` (RFC3339), `daysAgo`, `subjects: [{text, description, key}]`).
    /// Reusing `(userId, id)` updates the existing row in place.
    #[napi]
    pub async fn save_memory(&self, json: Value) -> Result<Value> {
        let req: SaveMemoryJson = serde_json::from_value(json).map_err(js_err)?;
        let timestamp: Option<DateTime<Utc>> = match (&req.timestamp, req.days_ago) {
            (Some(ts), _) => Some(
                DateTime::parse_from_rfc3339(ts)
                    .map_err(|e| js_err(format!("invalid timestamp {ts:?}: {e}")))?
                    .with_timezone(&Utc),
            ),
            (None, Some(days)) => Some(Utc::now() - Duration::days(days)),
            (None, None) => None,
        };
        let store = Arc::clone(&self.store);
        let memory = store
            .save_memory(SaveMemoryRequest {
                user_id: req.user_id,
                kg_id: req.kg_id,
                session_id: req.session_id,
                id: req.id,
                title: req.title,
                summary: req.summary,
                prompt: req.prompt,
                response: req.response,
                source: if req.source.is_empty() {
                    "node".to_string()
                } else {
                    req.source
                },
                source_context: req.source_context,
                timestamp,
                timezone_offset: req.timezone_offset,
                subjects: req.subjects,
                ..SaveMemoryRequest::default()
            })
            .await
            .map_err(js_err)?;
        to_json(&memory)
    }

    /// Vector-searches (or composite-searches when `opts.useComposite` is true)
    /// the user's memories for `query`; returns memory JSON objects ordered by
    /// descending score.
    #[napi]
    pub async fn search_memories(
        &self,
        uid: String,
        query: String,
        opts: Option<SearchOptions>,
    ) -> Result<Vec<Value>> {
        let opts = opts.unwrap_or_default();
        let store = Arc::clone(&self.store);
        if opts.use_composite.unwrap_or(false) {
            if opts.min_similarity.is_some() {
                return Err(js_err(
                    "minSimilarity is not supported for composite memory search",
                ));
            }
            let variant = parse_variant(opts.variant.as_deref(), Variant::V2)?;
            let (memories, _meta) = store
                .search_composite_memories(CompositeSearchRequest {
                    user_id: uid,
                    kg_id: opts.kg_id.unwrap_or_default(),
                    session_id: opts.session_id.unwrap_or_default(),
                    query,
                    limit: opts.limit.unwrap_or(0) as usize,
                    candidate_pool_size: opts.candidate_pool_size.unwrap_or(0) as usize,
                    exclude_pair_ids: opts.exclude_pair_ids.unwrap_or_default(),
                    variant,
                    ..CompositeSearchRequest::default()
                })
                .await
                .map_err(js_err)?;
            return memories.iter().map(to_json).collect();
        }
        let memories = store
            .search_memories(SearchMemoriesRequest {
                user_id: uid,
                kg_id: opts.kg_id.unwrap_or_default(),
                session_id: opts.session_id.unwrap_or_default(),
                queries: vec![query],
                limit: opts.limit.unwrap_or(0) as usize,
                min_similarity: opts.min_similarity.unwrap_or(0.0),
                exclude_pair_ids: opts.exclude_pair_ids.unwrap_or_default(),
            })
            .await
            .map_err(js_err)?;
        memories.iter().map(to_json).collect()
    }

    /// Composite (cosine + recency + subject frequency + V2/MLP features)
    /// search over the user's memories; returns `{ memories, metadata }` as
    /// JSON. Defaults to the V2 scoring variant.
    #[napi]
    pub async fn search_composite_memories(
        &self,
        uid: String,
        query: String,
        opts: Option<SearchOptions>,
    ) -> Result<Value> {
        let opts = opts.unwrap_or_default();
        if opts.min_similarity.is_some() {
            return Err(js_err(
                "minSimilarity is not supported for composite memory search",
            ));
        }
        let variant = parse_variant(opts.variant.as_deref(), Variant::V2)?;
        let store = Arc::clone(&self.store);
        let (memories, metadata) = store
            .search_composite_memories(CompositeSearchRequest {
                user_id: uid,
                kg_id: opts.kg_id.unwrap_or_default(),
                session_id: opts.session_id.unwrap_or_default(),
                query,
                limit: opts.limit.unwrap_or(0) as usize,
                candidate_pool_size: opts.candidate_pool_size.unwrap_or(0) as usize,
                exclude_pair_ids: opts.exclude_pair_ids.unwrap_or_default(),
                variant,
                ..CompositeSearchRequest::default()
            })
            .await
            .map_err(js_err)?;
        Ok(json!({
            "memories": memories.iter().map(to_json).collect::<Result<Vec<_>>>()?,
            "metadata": metadata.as_ref().map(to_json).transpose()?,
        }))
    }

    /// Vector-searches the user's subject graph for `query`; returns subject
    /// JSON objects ordered by descending similarity.
    #[napi]
    pub async fn search_subjects(
        &self,
        uid: String,
        query: String,
        opts: Option<SearchOptions>,
    ) -> Result<Vec<Value>> {
        let opts = opts.unwrap_or_default();
        let store = Arc::clone(&self.store);
        let subjects = store
            .search_subjects(SearchSubjectsRequest {
                user_id: uid,
                kg_id: opts.kg_id.unwrap_or_default(),
                queries: vec![query],
                limit: opts.limit.unwrap_or(0) as usize,
                min_similarity: opts.min_similarity.unwrap_or(0.0),
            })
            .await
            .map_err(js_err)?;
        subjects.iter().map(to_json).collect()
    }

    /// Prepares memory-augmented prompt context (messages, tool definitions,
    /// and retrieved memories) without invoking a chat model.
    #[napi]
    pub async fn prepare(
        &self,
        uid: String,
        message: String,
        opts: Option<PrepareOptions>,
    ) -> Result<Value> {
        let opts = opts.unwrap_or_default();
        let variant = parse_variant(opts.variant.as_deref(), Variant::V2)?;
        let store = Arc::clone(&self.store);
        let harness = ChatHarness::new(ChatOptions {
            model: Arc::new(PrepareOnlyModel),
            memory: Some(store),
            tools: Vec::new(),
            include_memory_tools: opts.include_memory_tools.unwrap_or(true),
        });
        let prepared = harness
            .prepare(PrepareRequest {
                user_id: uid,
                kg_id: opts.kg_id.unwrap_or_default(),
                session_id: opts.session_id.unwrap_or_default(),
                user_input: message,
                system_prompt: opts.system_prompt.unwrap_or_default(),
                long_term_limit: opts.long_term_limit.unwrap_or(0) as usize,
                short_term_limit: opts.short_term_limit.unwrap_or(0) as usize,
                candidate_pool_size: opts.candidate_pool_size.unwrap_or(0) as usize,
                exclude_pair_ids: opts.exclude_pair_ids.unwrap_or_default(),
                variant,
                use_composite: opts.use_composite.unwrap_or(true),
                ..PrepareRequest::default()
            })
            .await
            .map_err(js_err)?;
        to_json(&prepared)
    }

    /// Runs the dream pipeline over the user's recent memories: extracts
    /// durable subjects with the configured chat model, dedups/merges them
    /// into the subject graph, links them to source pairs, and optionally
    /// refines merged descriptions. Returns the DreamReport as JSON.
    #[napi]
    pub async fn dream(&self, uid: String, opts: Option<ModelOptions>) -> Result<Value> {
        let opts = opts.unwrap_or_default();
        let model = self.build_model(&opts)?;
        let store = Arc::clone(&self.store);
        let embedder = Arc::clone(&self.embedder);
        let dreamer = Dreamer::new(store, model, embedder);
        let report = dreamer
            .dream(
                &uid,
                DreamOptions {
                    max_memories: opts.max_memories.unwrap_or(0) as usize,
                    refine: opts.refine,
                    ..DreamOptions::default()
                },
            )
            .await
            .map_err(js_err)?;
        to_json(&report)
    }

    /// Runs one local chat, completion, or extraction turn against the
    /// configured Ollama or OpenAI-compatible model, optionally injecting
    /// local Turso memory context and memory tools.
    #[napi]
    pub async fn run(
        &self,
        uid: String,
        message: String,
        opts: Option<ModelOptions>,
    ) -> Result<ChatTurnResult> {
        self.execute_turn(uid, message, opts.unwrap_or_default())
            .await
    }

    /// Runs one memory-augmented chat turn: retrieves prompt memories,
    /// exposes the five memory tools to the agent loop, and (by default)
    /// saves the exchange as a new memory pair.
    #[napi]
    pub async fn chat(
        &self,
        uid: String,
        message: String,
        opts: Option<ModelOptions>,
    ) -> Result<ChatTurnResult> {
        self.execute_turn(uid, message, opts.unwrap_or_default())
            .await
    }
}

impl Harness {
    async fn execute_turn(
        &self,
        uid: String,
        message: String,
        opts: ModelOptions,
    ) -> Result<ChatTurnResult> {
        if message.trim().is_empty() {
            return Err(js_err("chat: message must not be empty"));
        }
        let variant = parse_variant(opts.variant.as_deref(), Variant::V2)?;
        let model = self.build_model(&opts)?;
        let store = Arc::clone(&self.store);
        let include_memory_tools = opts.include_memory_tools.unwrap_or(true);
        let use_composite = opts.use_composite.unwrap_or(true);
        let save_memory = opts.save_memory.unwrap_or(true);
        let harness = ChatHarness::new(ChatOptions {
            model,
            memory: Some(Arc::clone(&store)),
            tools: Vec::new(),
            include_memory_tools,
        });
        let events = RecordingEvents::default();
        let result = harness
            .run(
                RunRequest {
                    prepare: PrepareRequest {
                        user_id: uid,
                        kg_id: opts.kg_id.clone().unwrap_or_default(),
                        session_id: opts.session_id.clone().unwrap_or_default(),
                        user_input: message,
                        system_prompt: opts.system_prompt.clone().unwrap_or_default(),
                        long_term_limit: opts.long_term_limit.unwrap_or(0) as usize,
                        short_term_limit: opts.short_term_limit.unwrap_or(0) as usize,
                        variant,
                        use_composite,
                        ..PrepareRequest::default()
                    },
                    max_turns: opts.max_turns.unwrap_or(0) as usize,
                    save_memory,
                    source: opts
                        .source
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or_else(|| "node".to_string()),
                    source_context: opts.source_context.unwrap_or_default(),
                    ..RunRequest::default()
                },
                &events,
            )
            .await
            .map_err(js_err)?;
        let cost = result
            .result
            .costs
            .iter()
            .map(|c| c.cost.amount)
            .sum::<f64>();
        let input_sum: i64 = result
            .result
            .costs
            .iter()
            .map(|c| c.usage.input_tokens)
            .sum();
        let output_sum: i64 = result
            .result
            .costs
            .iter()
            .map(|c| c.usage.output_tokens)
            .sum();
        let total_sum: i64 = result
            .result
            .costs
            .iter()
            .map(|c| c.usage.total_tokens)
            .sum();
        let has_usage = !result.result.costs.is_empty();
        let tool_calls = events
            .tool_calls
            .into_inner()
            .map_err(|_| js_err("chat: tool-call recorder poisoned"))?;
        Ok(ChatTurnResult {
            response: result.result.text,
            cost,
            tool_calls,
            saved_memory_id: result.saved_memory.map(|m| m.id),
            input_tokens: has_usage.then(|| saturate_u32(input_sum)),
            output_tokens: has_usage.then(|| saturate_u32(output_sum)),
            total_tokens: has_usage.then(|| saturate_u32(total_sum)),
        })
    }

    /// Builds the chat model from `ModelOptions` (default: local Ollama with
    /// `gemma3:4b`).
    fn build_model(&self, opts: &ModelOptions) -> Result<Arc<dyn Model>> {
        let provider = opts.provider.as_deref().unwrap_or("ollama");
        let config = match provider {
            "ollama" => ChatModelConfig::ollama(
                opts.base_url
                    .clone()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| self.ollama_base_url.clone()),
                opts.model
                    .clone()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| DEFAULT_OLLAMA_CHAT_MODEL.to_string()),
            ),
            "openai-compatible" | "openai-compat" => {
                let base_url = opts
                    .base_url
                    .clone()
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| js_err("openai-compatible requires baseUrl"))?;
                let model = opts
                    .model
                    .clone()
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| js_err("openai-compatible requires a model name"))?;
                let api_key = opts.api_key.clone().unwrap_or_default();
                ChatModelConfig::openai_compat(base_url, api_key, model)
            }
            "openrouter" => {
                let api_key = opts
                    .api_key
                    .clone()
                    .filter(|k| !k.is_empty())
                    .or_else(|| std::env::var("OPENROUTER_API_KEY").ok())
                    .ok_or_else(|| {
                        js_err("openrouter requires apiKey (or OPENROUTER_API_KEY env)")
                    })?;
                let model = opts
                    .model
                    .clone()
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| js_err("openrouter requires a model name"))?;
                ChatModelConfig::openrouter(api_key, model)
            }
            "vllm" => {
                let base_url = opts
                    .base_url
                    .clone()
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| js_err("vllm requires baseUrl"))?;
                let model = opts
                    .model
                    .clone()
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| js_err("vllm requires a model name"))?;
                ChatModelConfig::vllm(base_url, model)
            }
            other => {
                return Err(js_err(format!(
                    "unknown provider {other:?}: expected \"ollama\", \"openai-compatible\", \"openrouter\", or \"vllm\""
                )))
            }
        };
        let params = ModelParams {
            temperature: opts.temperature,
            max_tokens: opts.max_tokens.map(u64::from),
            seed: None,
        };
        config.build_with_params(params).map_err(js_err)
    }
}
