// SPDX-License-Identifier: MIT
//! Versioned, checksum-verified manifest contract for SN118 winning open-weight
//! local models.
//!
//! A [`LocalModelManifest`] pins provenance (SN118 epoch, Hugging Face repo,
//! immutable 40-char Git commit SHA), artifact integrity (SHA-256), hardware
//! envelope (`quantization`, `context_window`, `memory_mb_estimate`), strict
//! permissive open-weight licensing, and optional local runtime coordinates.

use std::fmt;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::types::{Error, Result};

/// Current manifest schema version identifier.
pub const LOCAL_MODEL_MANIFEST_SCHEMA_V1: &str = "ditto-local-model-manifest-v1";

/// Strict SPDX allowlist of permissive open-weight licenses accepted by
/// `ditto-harness` and `ditto-app`.
///
/// Copyleft (AGPL, GPL, LGPL, MPL, SSPL), non-commercial (CC-BY-NC), revenue-
/// threshold, custom vendor licenses, and proprietary licenses are rejected.
pub const ALLOWED_OPEN_WEIGHT_LICENSES: &[&str] = &[
    "Apache-2.0",
    "MIT",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "Unlicense",
    "CC0-1.0",
    "0BSD",
    "BSL-1.0",
    "Zlib",
];

/// Streaming read buffer size used for artifact SHA-256 verification.
const SHA256_BUF_LEN: usize = 64 * 1024;

/// Maximum accepted length for `model_id`.
const MAX_MODEL_ID_LEN: usize = 160;

/// Maximum accepted length for `quantization`.
const MAX_QUANTIZATION_LEN: usize = 64;

/// Runtime slot a local open-weight model fills inside `ditto-harness`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LocalModelRole {
    /// Joint context-packet scorer, pruner, and verbatim span extractor (SN118 CPM).
    ContextPacket,
    /// Second-stage candidate relevance reranker.
    Reranker,
    /// Structured or verbatim span extractor.
    Extractor,
    /// General local chat / agent-loop completion model.
    Chat,
}

impl LocalModelRole {
    /// Returns true when the role can serve the retrieval / context-packet seam.
    pub fn is_retrieval_role(self) -> bool {
        matches!(
            self,
            LocalModelRole::ContextPacket | LocalModelRole::Reranker | LocalModelRole::Extractor
        )
    }
}

impl fmt::Display for LocalModelRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LocalModelRole::ContextPacket => f.write_str("context_packet"),
            LocalModelRole::Reranker => f.write_str("reranker"),
            LocalModelRole::Extractor => f.write_str("extractor"),
            LocalModelRole::Chat => f.write_str("chat"),
        }
    }
}

/// Packaging or serving transport format for a local model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LocalModelFormat {
    /// Quantized GGUF weights served via a local llama.cpp / OpenAI-compatible runtime.
    Gguf,
    /// ONNX graph artifact (requires a host ONNX runtime or OpenAI-compatible sidecar).
    Onnx,
    /// Model served by a local Ollama daemon (`/api/chat`).
    Ollama,
    /// Model served by any local OpenAI-compatible server (llama.cpp, MLX `mlx_lm.server`, vLLM).
    OpenAiCompatible,
}

impl fmt::Display for LocalModelFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LocalModelFormat::Gguf => f.write_str("gguf"),
            LocalModelFormat::Onnx => f.write_str("onnx"),
            LocalModelFormat::Ollama => f.write_str("ollama"),
            LocalModelFormat::OpenAiCompatible => f.write_str("openai_compatible"),
        }
    }
}

/// Optional runtime endpoint configuration embedded in a manifest for zero-code
/// drop-in loading.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalRuntimeEndpoint {
    /// Local server base URL (e.g. `http://localhost:11434` or `http://127.0.0.1:8080/v1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    /// Model tag/name expected by the local server; defaults to `model_id`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub served_model: Option<String>,
    /// Optional environment variable name holding a bearer token for local proxies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
    /// Optional path to the local weights file for SHA-256 verification.
    /// When relative, resolved against the manifest file's parent directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_path: Option<String>,
    /// Optional per-request HTTP timeout in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
}

/// Versioned, checksum-verified manifest contract for dropping SN118 winning
/// open-weight models into `ditto-harness` and `ditto-app`.
///
/// Unknown JSON fields are ignored during deserialization for forward
/// compatibility across rolling schema additions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalModelManifest {
    /// Schema version string; must equal [`LOCAL_MODEL_MANIFEST_SCHEMA_V1`].
    pub schema_version: String,
    /// Stable model identifier (no whitespace or path traversal).
    pub model_id: String,
    /// SN118 epoch/season that produced this artifact (`0` for reference baselines).
    pub sn118_epoch: u64,
    /// Public Hugging Face repository (`owner/name`).
    pub hf_repo: String,
    /// Immutable 40-character lowercase hex Git commit SHA.
    pub revision: String,
    /// Runtime slot inside `ditto-harness`.
    pub role: LocalModelRole,
    /// Local artifact or serving transport format.
    pub format: LocalModelFormat,
    /// Lowercase 64-character hex SHA-256 digest of the local artifact.
    pub sha256: String,
    /// Quantization profile (e.g. `Q8_0`, `Q6_K`, `mlx-8bit`, `mlx-6bit`, `bf16`).
    pub quantization: String,
    /// Maximum context window in tokens (must be > 0).
    pub context_window: u32,
    /// Estimated resident memory footprint in MiB (must be > 0).
    pub memory_mb_estimate: u32,
    /// Permissive open-weight SPDX license identifier.
    pub license: String,

    /// Optional base model identifier (e.g. `Qwen/Qwen3.5-0.8B`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_model: Option<String>,
    /// Optional canonical `safetensors` digest from SN118 screening prior to quantization.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights_sha256: Option<String>,
    /// Optional Bittensor on-chain commitment block (`dcpm1:<manifest_sha256>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commitment_block: Option<u64>,
    /// Optional default context-packet token budget (defaults to 2,048).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_tokens: Option<usize>,
    /// Optional human-readable description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Optional local runtime endpoint hints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime: Option<LocalRuntimeEndpoint>,
}

/// Outcome of verifying a local file against an expected SHA-256 digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactVerification {
    pub path: String,
    pub expected_sha256: String,
    pub actual_sha256: String,
    pub bytes: u64,
    pub verified: bool,
}

/// Structured manifest validation report suitable for CLI output and Node bindings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestValidationReport {
    pub valid: bool,
    pub errors: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest: Option<LocalModelManifest>,
}

impl LocalModelManifest {
    /// Parses a JSON string into a [`LocalModelManifest`] and validates every
    /// contract invariant.
    pub fn from_json_str(raw: &str) -> Result<LocalModelManifest> {
        let manifest: LocalModelManifest = serde_json::from_str(raw)?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Reads and validates a [`LocalModelManifest`] JSON file from disk.
    pub fn load(path: impl AsRef<Path>) -> Result<LocalModelManifest> {
        let raw = std::fs::read_to_string(path.as_ref())?;
        LocalModelManifest::from_json_str(&raw)
    }

    /// Parses and validates a manifest JSON string into a structured report
    /// instead of failing on the first error.
    pub fn validate_json_str(raw: &str) -> ManifestValidationReport {
        match serde_json::from_str::<LocalModelManifest>(raw) {
            Ok(manifest) => {
                let errors = manifest.validation_errors();
                ManifestValidationReport {
                    valid: errors.is_empty(),
                    errors,
                    manifest: Some(manifest),
                }
            }
            Err(err) => ManifestValidationReport {
                valid: false,
                errors: vec![format!("invalid manifest JSON: {err}")],
                manifest: None,
            },
        }
    }

    /// Returns all contract violations found in this manifest (empty when valid).
    pub fn validation_errors(&self) -> Vec<String> {
        let mut errors = Vec::new();

        if self.schema_version != LOCAL_MODEL_MANIFEST_SCHEMA_V1 {
            errors.push(format!(
                "unsupported schema_version {:?}: expected {:?}",
                self.schema_version, LOCAL_MODEL_MANIFEST_SCHEMA_V1
            ));
        }

        if !is_valid_model_id(&self.model_id) {
            errors.push(format!(
                "invalid model_id {:?}: must be 1..={MAX_MODEL_ID_LEN} printable ASCII chars \
                 ([A-Za-z0-9._:/-]), starting with an alphanumeric character and containing no '..'",
                self.model_id
            ));
        }

        if !is_valid_hf_repo(&self.hf_repo) {
            errors.push(format!(
                "invalid hf_repo {:?}: expected Hugging Face 'owner/name' without scheme, \
                 whitespace, or '..'",
                self.hf_repo
            ));
        }

        if !is_valid_git_commit_sha(&self.revision) {
            errors.push(format!(
                "invalid revision {:?}: must be an immutable 40-character lowercase hex Git \
                 commit SHA (branch names and tags are rejected)",
                self.revision
            ));
        }

        if !is_valid_sha256_hex(&self.sha256) {
            errors.push(format!(
                "invalid sha256 {:?}: must be a 64-character lowercase hex SHA-256 digest",
                self.sha256
            ));
        }

        let quant = self.quantization.trim();
        if quant.is_empty() || quant.len() > MAX_QUANTIZATION_LEN || quant != self.quantization {
            errors.push(format!(
                "invalid quantization {:?}: must be a trimmed non-empty string (<= {MAX_QUANTIZATION_LEN} chars)",
                self.quantization
            ));
        }

        if self.context_window == 0 {
            errors.push("context_window must be greater than 0".to_string());
        }

        if self.memory_mb_estimate == 0 {
            errors.push("memory_mb_estimate must be greater than 0".to_string());
        }

        if canonical_permissive_license(&self.license).is_none() {
            errors.push(format!(
                "license {:?} is not in the permissive open-weight allowlist ({})",
                self.license,
                ALLOWED_OPEN_WEIGHT_LICENSES.join(", ")
            ));
        }

        if let Some(weights_sha) = &self.weights_sha256 {
            if !is_valid_sha256_hex(weights_sha) {
                errors.push(format!(
                    "invalid weights_sha256 {:?}: must be a 64-character lowercase hex SHA-256 digest",
                    weights_sha
                ));
            }
        }

        if let Some(budget) = self.budget_tokens {
            if budget == 0 {
                errors.push("budget_tokens must be greater than 0 when specified".to_string());
            } else if self.context_window > 0 && budget > self.context_window as usize {
                errors.push(format!(
                    "budget_tokens {budget} exceeds the model's context_window of {}",
                    self.context_window
                ));
            }
        }

        if let Some(rt) = &self.runtime {
            if let Some(url) = &rt.base_url {
                let trimmed = url.trim();
                if trimmed.is_empty() || !is_loopback_http_url(trimmed) {
                    errors.push(format!(
                        "invalid runtime.base_url {:?}: must be an http:// or https:// loopback URL",
                        url
                    ));
                }
            }
            if let Some(served) = &rt.served_model {
                if served.trim().is_empty() {
                    errors.push("runtime.served_model must not be blank when set".to_string());
                }
            }
            if let Some(env_name) = &rt.api_key_env {
                let valid_name = !env_name.trim().is_empty()
                    && env_name
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_');
                if !valid_name {
                    errors.push(format!(
                        "invalid runtime.api_key_env {:?}: expected ASCII env var name",
                        env_name
                    ));
                } else {
                    let base_is_loopback = rt
                        .base_url
                        .as_deref()
                        .map(is_loopback_http_url)
                        .unwrap_or(true);
                    if !base_is_loopback {
                        errors.push(format!(
                            "runtime.api_key_env {:?} is only allowed with a loopback runtime base_url",
                            env_name
                        ));
                    }
                }
            }
            if let Some(artifact) = &rt.artifact_path {
                let path = Path::new(artifact);
                if artifact.trim().is_empty()
                    || path.is_absolute()
                    || path
                        .components()
                        .any(|component| component == std::path::Component::ParentDir)
                {
                    errors.push(format!(
                        "invalid runtime.artifact_path {:?}: must be relative and contain no '..' segments",
                        artifact
                    ));
                }
            }
            if let Some(ms) = rt.timeout_ms {
                if ms == 0 {
                    errors.push("runtime.timeout_ms must be greater than 0 when set".to_string());
                }
            }
        }

        errors
    }

    /// Validates all invariants and returns an [`Error::InvalidArgument`] listing
    /// every failure when invalid.
    pub fn validate(&self) -> Result<()> {
        let errors = self.validation_errors();
        if errors.is_empty() {
            return Ok(());
        }
        Err(Error::InvalidArgument(format!(
            "invalid local model manifest: {}",
            errors.join("; ")
        )))
    }

    /// Validates the manifest and verifies that `artifact_path`'s SHA-256 digest
    /// matches `self.sha256`. Returns an error on mismatch or I/O failure.
    pub fn verify_artifact_file(
        &self,
        artifact_path: impl AsRef<Path>,
    ) -> Result<ArtifactVerification> {
        self.validate()?;
        let verification = verify_file_sha256(artifact_path, &self.sha256)?;
        if !verification.verified {
            return Err(Error::InvalidArgument(format!(
                "artifact SHA-256 mismatch for {} ({}): expected {}, got {}",
                self.model_id,
                verification.path,
                verification.expected_sha256,
                verification.actual_sha256
            )));
        }
        Ok(verification)
    }

    /// Computes the SHA-256 hex digest of this manifest serialized as JSON.
    pub fn manifest_digest(&self) -> Result<String> {
        let bytes = serde_json::to_vec(self)?;
        Ok(sha256_bytes(&bytes))
    }

    /// Returns the canonical SPDX identifier from [`ALLOWED_OPEN_WEIGHT_LICENSES`]
    /// if the manifest's license is allowlisted.
    pub fn canonical_license(&self) -> Option<&'static str> {
        canonical_permissive_license(&self.license)
    }
}

/// Returns the canonical SPDX identifier when `license` matches the strict
/// permissive open-weight allowlist (case-insensitive, trimmed).
pub fn canonical_permissive_license(license: &str) -> Option<&'static str> {
    let trimmed = license.trim();
    if trimmed.is_empty() {
        return None;
    }
    ALLOWED_OPEN_WEIGHT_LICENSES
        .iter()
        .copied()
        .find(|allowed| allowed.eq_ignore_ascii_case(trimmed))
}

/// True iff `license` is in [`ALLOWED_OPEN_WEIGHT_LICENSES`].
pub fn is_permissive_open_weight_license(license: &str) -> bool {
    canonical_permissive_license(license).is_some()
}

/// True iff `s` is an immutable 40-character lowercase hexadecimal Git commit SHA.
pub fn is_valid_git_commit_sha(s: &str) -> bool {
    s.len() == 40 && is_lowercase_hex(s)
}

/// True iff `s` is a 64-character lowercase hexadecimal SHA-256 digest.
pub fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && is_lowercase_hex(s)
}

/// True iff `s` is a valid Hugging Face `owner/name` repository slug.
pub fn is_valid_hf_repo(s: &str) -> bool {
    let Some((owner, name)) = s.split_once('/') else {
        return false;
    };
    if name.contains('/') {
        return false;
    }
    is_safe_hf_segment(owner) && is_safe_hf_segment(name)
}

/// True iff `s` is a safe, non-empty `model_id`.
pub fn is_valid_model_id(s: &str) -> bool {
    if s.is_empty() || s.len() > MAX_MODEL_ID_LEN || s.contains("..") {
        return false;
    }
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_ascii_alphanumeric() {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | ':' | '/' | '-'))
}

fn is_safe_hf_segment(seg: &str) -> bool {
    !seg.is_empty()
        && seg != "."
        && seg != ".."
        && !seg.contains("..")
        && seg
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

fn is_lowercase_hex(s: &str) -> bool {
    s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Returns `true` iff `url` parses as an `http://` or `https://` URL whose host
/// is `localhost` or a loopback IPv4/IPv6 address (`127.0.0.0/8`, `::1`).
pub(crate) fn is_loopback_http_url(url: &str) -> bool {
    let Ok(parsed) = reqwest::Url::parse(url.trim()) else {
        return false;
    };
    if !matches!(parsed.scheme(), "http" | "https") {
        return false;
    }
    let Some(host) = parsed.host_str() else {
        return false;
    };
    host.eq_ignore_ascii_case("localhost")
        || host
            .trim_start_matches('[')
            .trim_end_matches(']')
            .parse::<std::net::IpAddr>()
            .map(|ip| ip.is_loopback())
            .unwrap_or(false)
}

/// Computes the lowercase 64-character SHA-256 hex digest of `data`.
pub fn sha256_bytes(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    encode_hex_lower(&hasher.finalize())
}

/// Streams `reader` through SHA-256 and returns `(hex_digest, bytes_read)`.
pub fn sha256_reader(mut reader: impl Read) -> Result<(String, u64)> {
    let mut hasher = Sha256::new();
    let mut buf = [0u8; SHA256_BUF_LEN];
    let mut total: u64 = 0;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total = total.saturating_add(n as u64);
    }
    Ok((encode_hex_lower(&hasher.finalize()), total))
}

/// Streams a file on disk through SHA-256 and returns `(hex_digest, bytes)`.
pub fn sha256_file(path: impl AsRef<Path>) -> Result<(String, u64)> {
    let file = File::open(path.as_ref())?;
    sha256_reader(BufReader::new(file))
}

/// Verifies `path` against `expected_sha256` (which must be a valid 64-char
/// lowercase hex digest). Returns an [`ArtifactVerification`] with `verified`
/// indicating whether the digests match.
pub fn verify_file_sha256(
    path: impl AsRef<Path>,
    expected_sha256: &str,
) -> Result<ArtifactVerification> {
    if !is_valid_sha256_hex(expected_sha256) {
        return Err(Error::InvalidArgument(format!(
            "expected_sha256 {:?} is not a valid 64-char lowercase hex SHA-256 digest",
            expected_sha256
        )));
    }
    let path_ref = path.as_ref();
    let (actual_sha256, bytes) = sha256_file(path_ref)?;
    let verified = actual_sha256 == expected_sha256;
    Ok(ArtifactVerification {
        path: path_ref.display().to_string(),
        expected_sha256: expected_sha256.to_string(),
        actual_sha256,
        bytes,
        verified,
    })
}

fn encode_hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    pub(crate) fn sample_manifest() -> LocalModelManifest {
        LocalModelManifest {
            schema_version: LOCAL_MODEL_MANIFEST_SCHEMA_V1.to_string(),
            model_id: "ditto-sn118/cpm-qwen3.5-0.8b-e14-q8".to_string(),
            sn118_epoch: 14,
            hf_repo: "heyditto/sn118-cpm-qwen3.5-0.8b-e14".to_string(),
            revision: "2fc06364715b9c0f3f7b0a5e8c2d9a1e4b6f8c0d".to_string(),
            role: LocalModelRole::ContextPacket,
            format: LocalModelFormat::Gguf,
            sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".to_string(),
            quantization: "Q8_0".to_string(),
            context_window: 16384,
            memory_mb_estimate: 1400,
            license: "Apache-2.0".to_string(),
            base_model: Some("Qwen/Qwen3.5-0.8B".to_string()),
            weights_sha256: Some(
                "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".to_string(),
            ),
            commitment_block: Some(4_812_900),
            budget_tokens: Some(2048),
            description: Some("SN118 epoch 14 winning CPM context-packet model".to_string()),
            runtime: Some(LocalRuntimeEndpoint {
                base_url: Some("http://127.0.0.1:8080/v1".to_string()),
                served_model: Some("ditto-cpm-e14".to_string()),
                api_key_env: None,
                artifact_path: None,
                timeout_ms: Some(15_000),
            }),
        }
    }

    #[test]
    fn valid_manifest_round_trips_and_validates() {
        let m = sample_manifest();
        m.validate().expect("valid manifest");
        let raw = serde_json::to_string_pretty(&m).expect("serialize");
        let parsed = LocalModelManifest::from_json_str(&raw).expect("parse and validate");
        assert_eq!(parsed, m);
        assert_eq!(parsed.canonical_license(), Some("Apache-2.0"));
        assert_eq!(parsed.manifest_digest().expect("digest").len(), 64);
    }

    #[test]
    fn unknown_json_fields_are_ignored_for_forward_compatibility() {
        let mut value = serde_json::to_value(sample_manifest()).expect("to_value");
        value
            .as_object_mut()
            .unwrap()
            .insert("future_field".into(), serde_json::json!({"ok": true}));
        let raw = serde_json::to_string(&value).expect("stringify");
        LocalModelManifest::from_json_str(&raw).expect("forward-compatible parse");
    }

    #[test]
    fn rejects_disallowed_licenses_and_accepts_permissive_allowlist() {
        for ok in [
            "Apache-2.0",
            "apache-2.0",
            "MIT",
            "mit",
            "BSD-2-Clause",
            "BSD-3-Clause",
            "ISC",
            "Unlicense",
            "CC0-1.0",
            "0BSD",
            "BSL-1.0",
            "Zlib",
        ] {
            let mut m = sample_manifest();
            m.license = ok.to_string();
            assert!(
                m.validate().is_ok(),
                "expected license {ok:?} to be accepted"
            );
        }

        for bad in [
            "AGPL-3.0",
            "AGPL-3.0-only",
            "GPL-3.0",
            "GPL-2.0-or-later",
            "LGPL-3.0",
            "MPL-2.0",
            "SSPL-1.0",
            "CC-BY-NC-4.0",
            "Llama-3.2-Community",
            "NVIDIA-Open-Model",
            "Proprietary",
            "",
            "   ",
        ] {
            let mut m = sample_manifest();
            m.license = bad.to_string();
            let err = m
                .validate()
                .expect_err(&format!("expected license {bad:?} to be rejected"));
            assert!(
                err.to_string().contains("allowlist"),
                "unexpected error for {bad:?}: {err}"
            );
        }
    }

    #[test]
    fn rejects_non_immutable_revision_and_missing_fields() {
        for bad_rev in [
            "",
            "main",
            "v1.0.0",
            "2fc06364715b",                             // too short
            "2FC06364715B9C0F3F7B0A5E8C2D9A1E4B6F8C0D", // uppercase rejected
            "2fc06364715b9c0f3f7b0a5e8c2d9a1e4b6f8c0g", // non-hex 'g'
        ] {
            let mut m = sample_manifest();
            m.revision = bad_rev.to_string();
            let err = m
                .validate()
                .expect_err(&format!("expected revision {bad_rev:?} to fail"));
            assert!(err.to_string().contains("revision"), "{err}");
        }

        // Missing revision in JSON fails deserialization/report cleanly.
        let mut obj = serde_json::to_value(sample_manifest()).unwrap();
        obj.as_object_mut().unwrap().remove("revision");
        let report = LocalModelManifest::validate_json_str(&obj.to_string());
        assert!(!report.valid);
        assert!(report.errors[0].contains("revision"), "{:?}", report.errors);
    }

    #[test]
    fn rejects_bad_schema_repo_sha256_and_zero_bounds() {
        let mut m = sample_manifest();
        m.schema_version = "ditto-local-model-manifest-v99".into();
        m.hf_repo = "https://huggingface.co/foo/bar".into();
        m.sha256 = "not-a-sha".into();
        m.context_window = 0;
        m.memory_mb_estimate = 0;
        m.quantization = "".into();
        m.model_id = "../escape".into();
        let errors = m.validation_errors();
        assert_eq!(errors.len(), 7, "errors = {errors:?}");
    }

    #[test]
    fn verifies_file_sha256_pass_and_mismatch() {
        let mut tmp = NamedTempFile::new().expect("temp file");
        let payload = b"sn118-winning-cpm-gguf-weights-bytes";
        tmp.write_all(payload).expect("write");
        tmp.flush().expect("flush");

        let digest = sha256_bytes(payload);
        assert_eq!(digest.len(), 64);

        let mut m = sample_manifest();
        m.sha256 = digest.clone();

        let ok = m.verify_artifact_file(tmp.path()).expect("should verify");
        assert!(ok.verified);
        assert_eq!(ok.bytes, payload.len() as u64);
        assert_eq!(ok.actual_sha256, digest);

        // Tampered digest fails closed.
        m.sha256 = "0".repeat(64);
        let err = m
            .verify_artifact_file(tmp.path())
            .expect_err("mismatch must fail");
        assert!(err.to_string().contains("SHA-256 mismatch"), "{err}");
    }

    #[test]
    fn rejects_remote_endpoints_unsafe_artifact_paths_and_oversized_budget() {
        let mut m = sample_manifest();
        m.context_window = 4096;
        m.budget_tokens = Some(8192);
        let err = m.validate().expect_err("budget > context_window must fail");
        assert!(err.to_string().contains("exceeds"), "{err}");

        let mut remote = sample_manifest();
        remote.runtime = Some(LocalRuntimeEndpoint {
            base_url: Some("https://evil.example.com/v1".into()),
            api_key_env: Some("OPENAI_API_KEY".into()),
            ..LocalRuntimeEndpoint::default()
        });
        let errs = remote.validation_errors();
        assert!(errs.iter().any(|e| e.contains("loopback")), "{errs:?}");

        for bad_path in ["/etc/passwd", "../secret.gguf", "subdir/../../secret.gguf"] {
            let mut trav = sample_manifest();
            trav.runtime = Some(LocalRuntimeEndpoint {
                artifact_path: Some(bad_path.into()),
                ..LocalRuntimeEndpoint::default()
            });
            let err = trav
                .validate()
                .expect_err(&format!("expected artifact_path {bad_path:?} to fail"));
            assert!(err.to_string().contains("artifact_path"), "{err}");
        }

        // Loopback IPv4, IPv6, and localhost with api_key_env are accepted.
        for ok_url in [
            "http://localhost:11434",
            "http://127.0.0.1:8080/v1",
            "http://[::1]:8080/v1",
        ] {
            let mut ok = sample_manifest();
            ok.runtime = Some(LocalRuntimeEndpoint {
                base_url: Some(ok_url.into()),
                api_key_env: Some("LOCAL_PROXY_KEY".into()),
                artifact_path: Some("weights/model.gguf".into()),
                ..LocalRuntimeEndpoint::default()
            });
            ok.validate()
                .unwrap_or_else(|e| panic!("expected {ok_url} to be valid: {e}"));
        }
    }
}
