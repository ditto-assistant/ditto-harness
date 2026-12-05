// SPDX-License-Identifier: MIT
//! Context-packet provider seam (`ContextPacketProvider`) and adapter into
//! `retrieval::Reranker`.
//!
//! Aligns with the SN118 Context-Packet Model (CPM) contract: given a user
//! query, candidate memories, and a token budget, a provider returns scored
//! keep/drop decisions, optional verbatim spans, retrieval-sufficiency signals
//! (`need_more_retrieval`, `absent`), and the packed best-first memory slice.

use std::sync::Arc;

use async_trait::async_trait;
use chrono::SecondsFormat;
use serde::{Deserialize, Serialize};

use crate::retrieval::Reranker;
use crate::types::{is_zero_f64, Memory, Result};

/// Default context-packet token budget (matches SN118 CPM v1 `budget_tokens`).
pub const DEFAULT_CONTEXT_PACKET_BUDGET_TOKENS: usize = 2_048;

/// Input to [`ContextPacketProvider::build_packet`].
#[derive(Debug, Clone, Default)]
pub struct ContextPacketRequest {
    /// Current user query or turn text.
    pub query: String,
    /// Candidate memories arriving best-first from composite retrieval.
    pub candidates: Vec<Memory>,
    /// Maximum number of memories to keep; `0` means no item count cap beyond `budget_tokens`.
    pub max_items: usize,
    /// Target token budget for the packed context packet; `0` means unbounded.
    pub budget_tokens: usize,
}

/// One verbatim substring span extracted from a candidate memory.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExtractedSpan {
    #[serde(default)]
    pub pair_id: String,
    #[serde(default)]
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_char: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_char: Option<usize>,
    /// Semantic field tag (e.g. `answer_value`, `support`, `temporal_anchor`, `supersedes`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub field: String,
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub confidence: f64,
}

/// Per-candidate relevance score, keep/drop verdict, and extracted spans.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ContextPacketDecision {
    pub pair_id: String,
    pub score: f64,
    pub keep: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spans: Vec<ExtractedSpan>,
}

/// Output of [`ContextPacketProvider::build_packet`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ContextPacket {
    /// Selected memories ordered best-first and pruned to `max_items` / `budget_tokens`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub memories: Vec<Memory>,
    /// Per-candidate model decisions in descending score order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub decisions: Vec<ContextPacketDecision>,
    /// True when the model judges additional retrieval is needed.
    #[serde(default)]
    pub need_more_retrieval: bool,
    /// True when the model judges the answer is absent from the candidate pool.
    #[serde(default)]
    pub absent: bool,
    /// Estimated tokens in the packed `memories`.
    #[serde(default)]
    pub estimated_tokens: usize,
    /// Identifier of the model that built this packet.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub model_id: String,
}

/// Seam for local or remote Context-Packet Models (SN118 CPMs), rerankers, and
/// extractors.
///
/// Implementations score, prune, and optionally extract verbatim spans from a
/// candidate memory pool under a token budget. Plug any implementation into
/// `memory::Store` via [`ContextPacketReranker`] or
/// `Store::with_context_packet_provider`.
// async-trait 0.1.89 emits an unmessaged must_use attribute on boxed futures.
#[allow(clippy::double_must_use)]
#[async_trait]
pub trait ContextPacketProvider: Send + Sync {
    async fn build_packet(&self, req: ContextPacketRequest) -> Result<ContextPacket>;
}

/// Adapts any [`ContextPacketProvider`] to the [`Reranker`] trait used by
/// `memory::Store::search_composite_memories`.
pub struct ContextPacketReranker {
    provider: Arc<dyn ContextPacketProvider>,
    budget_tokens: usize,
}

impl ContextPacketReranker {
    /// Creates an adapter using `budget_tokens` (`0` -> [`DEFAULT_CONTEXT_PACKET_BUDGET_TOKENS`]).
    pub fn new(provider: Arc<dyn ContextPacketProvider>, budget_tokens: usize) -> Self {
        Self {
            provider,
            budget_tokens: if budget_tokens == 0 {
                DEFAULT_CONTEXT_PACKET_BUDGET_TOKENS
            } else {
                budget_tokens
            },
        }
    }

    /// Returns the underlying [`ContextPacketProvider`].
    pub fn provider(&self) -> &Arc<dyn ContextPacketProvider> {
        &self.provider
    }
}

#[async_trait]
impl Reranker for ContextPacketReranker {
    async fn rerank(&self, query: &str, pool: Vec<Memory>, top_n: usize) -> Result<Vec<Memory>> {
        if pool.is_empty() || top_n == 0 {
            return Ok(Vec::new());
        }
        let mut packet = self
            .provider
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

/// Deterministic ~4-chars-per-token heuristic used for local token-budget packing
/// when a model tokenizer is not loaded in-process.
pub fn estimate_tokens(text: &str) -> usize {
    let chars = text.chars().count();
    if chars == 0 {
        0
    } else {
        chars.div_ceil(4)
    }
}

/// Canonical textual representation of a candidate [`Memory`] presented to a
/// local CPM / reranker / extractor and used for verbatim span verification.
pub fn format_memory_candidate(mem: &Memory) -> String {
    let ts = mem.timestamp.to_rfc3339_opts(SecondsFormat::Secs, true);
    let mut parts = Vec::new();
    parts.push(format!("[{ts}]"));
    if !mem.title.trim().is_empty() {
        parts.push(format!("Title: {}", mem.title.trim()));
    }
    if !mem.summary.trim().is_empty() {
        parts.push(format!("Summary: {}", mem.summary.trim()));
    }
    if !mem.prompt.trim().is_empty() {
        parts.push(format!("User: {}", mem.prompt.trim()));
    }
    if !mem.response.trim().is_empty() {
        parts.push(format!("Assistant: {}", mem.response.trim()));
    }
    parts.join("\n")
}

/// Verifies that `span.text` is a verbatim substring of `candidate_text` and
/// fills exact character offsets (`start_char`, `end_char`). Returns `None` for
/// empty or hallucinated (non-verbatim) spans.
pub fn verify_verbatim_span(
    pair_id: &str,
    span: &ExtractedSpan,
    candidate_text: &str,
) -> Option<ExtractedSpan> {
    if span.text.is_empty() {
        return None;
    }
    // Check supplied character offsets first if present and valid.
    if let (Some(start), Some(end)) = (span.start_char, span.end_char) {
        if start < end {
            let slice: String = candidate_text
                .chars()
                .skip(start)
                .take(end - start)
                .collect();
            if slice == span.text {
                return Some(ExtractedSpan {
                    pair_id: pair_id.to_string(),
                    text: span.text.clone(),
                    start_char: Some(start),
                    end_char: Some(end),
                    field: span.field.clone(),
                    confidence: span.confidence,
                });
            }
        }
    }
    // Fall back to exact substring search.
    let byte_pos = candidate_text.find(&span.text)?;
    let start_char = candidate_text[..byte_pos].chars().count();
    let end_char = start_char + span.text.chars().count();
    Some(ExtractedSpan {
        pair_id: pair_id.to_string(),
        text: span.text.clone(),
        start_char: Some(start_char),
        end_char: Some(end_char),
        field: span.field.clone(),
        confidence: span.confidence,
    })
}

/// Packs `candidates` in their current order under `max_items` and
/// `budget_tokens` (0 = unbounded), skipping items that exceed remaining budget.
pub fn pack_memories_under_budget(
    candidates: Vec<Memory>,
    max_items: usize,
    budget_tokens: usize,
) -> (Vec<Memory>, usize) {
    let mut packed = Vec::new();
    let mut used_tokens = 0usize;
    for mem in candidates {
        if max_items > 0 && packed.len() >= max_items {
            break;
        }
        let tokens = estimate_tokens(&format_memory_candidate(&mem));
        if budget_tokens > 0 && used_tokens.saturating_add(tokens) > budget_tokens {
            continue;
        }
        used_tokens = used_tokens.saturating_add(tokens);
        packed.push(mem);
    }
    (packed, used_tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_verbatim_span_accepts_exact_and_rejects_hallucinated() {
        let doc = "[2026-01-01T00:00:00Z]\nUser: My flight code is DL-4821.\nAssistant: Noted.";
        let good = ExtractedSpan {
            text: "DL-4821".to_string(),
            field: "answer_value".to_string(),
            confidence: 0.97,
            ..ExtractedSpan::default()
        };
        let verified = verify_verbatim_span("p1", &good, doc).expect("exact span");
        assert_eq!(verified.pair_id, "p1");
        assert_eq!(verified.text, "DL-4821");
        let start = verified.start_char.unwrap();
        let end = verified.end_char.unwrap();
        let extracted: String = doc.chars().skip(start).take(end - start).collect();
        assert_eq!(extracted, "DL-4821");

        let hallucinated = ExtractedSpan {
            text: "UA-9999".to_string(),
            field: "answer_value".to_string(),
            ..ExtractedSpan::default()
        };
        assert!(verify_verbatim_span("p1", &hallucinated, doc).is_none());
    }

    #[test]
    fn pack_memories_respects_budget_and_skips_oversized() {
        let huge = Memory {
            id: "huge".into(),
            prompt: "x".repeat(400), // ~100+ tokens
            ..Memory::default()
        };
        let small = Memory {
            id: "small".into(),
            prompt: "short note".into(), // ~10 tokens
            ..Memory::default()
        };
        let (packed, tokens) = pack_memories_under_budget(vec![huge, small], 5, 40);
        assert_eq!(packed.len(), 1);
        assert_eq!(packed[0].id, "small");
        assert!(tokens <= 40);
    }
}
