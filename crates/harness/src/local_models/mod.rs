// SPDX-License-Identifier: MIT
//! SN118 winning open-weight local-model runtime contract.
//!
//! Provides:
//! - [`LocalModelManifest`]: versioned, checksum-verified JSON manifest pinning
//!   SN118 epoch, Hugging Face repo, immutable 40-char Git revision, role,
//!   format, SHA-256, quantization, memory envelope, and strict permissive
//!   open-weight license allowlist.
//! - [`ContextPacketProvider`] & [`ContextPacketReranker`]: retrieval /
//!   context-packet seam for CPM, reranker, and extractor models.
//! - [`LocalModelResolver`] & [`LocalModelClient`]: local runtime resolver and
//!   HTTP client for Ollama and OpenAI-compatible local servers (llama.cpp,
//!   MLX `mlx_lm.server`, vLLM).

pub mod context_packet;
pub mod manifest;
pub mod runtime;

pub use context_packet::{
    estimate_tokens, format_memory_candidate, pack_memories_under_budget, verify_verbatim_span,
    ContextPacket, ContextPacketDecision, ContextPacketProvider, ContextPacketRequest,
    ContextPacketReranker, ExtractedSpan, DEFAULT_CONTEXT_PACKET_BUDGET_TOKENS,
};
pub use manifest::{
    canonical_permissive_license, is_permissive_open_weight_license, is_valid_git_commit_sha,
    is_valid_hf_repo, is_valid_model_id, is_valid_sha256_hex, sha256_bytes, sha256_file,
    sha256_reader, verify_file_sha256, ArtifactVerification, LocalModelFormat, LocalModelManifest,
    LocalModelRole, LocalRuntimeEndpoint, ManifestValidationReport, ALLOWED_OPEN_WEIGHT_LICENSES,
    LOCAL_MODEL_MANIFEST_SCHEMA_V1,
};
pub use runtime::{
    LocalModelClient, LocalModelResolver, LocalRuntimeBackend, LocalRuntimeOptions,
    ResolvedLocalModel, DEFAULT_LOCAL_MODEL_TIMEOUT, DEFAULT_OPENAI_COMPAT_LOCAL_URL,
};
