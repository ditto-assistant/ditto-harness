// SPDX-License-Identifier: MIT
//! Logical sync ops and deterministic CRDT merge rules.
//!
//! | Table | Rule |
//! | --- | --- |
//! | `memory_pairs` | LWW-Element-Set: the highest add HLC carries the value; the row is visible iff `add_hlc > deleted_at_hlc` (a tombstone wins ties). |
//! | `subjects` | Same LWW-Element-Set, keyed by `(user_id, kg_id, canonical(subject_text))`. |
//! | `subject_memory_pair_links` | LWW-2P-Set (OR-Set with HLC stamps): the edge exists iff `added_hlc > removed_hlc` and both endpoints are visible. |
//! | `retrieval_events` | Never synced (device-local). |
//!
//! Merges are commutative, associative and idempotent, so replicas that see
//! the same set of ops in any order converge. Two ops with the *same* HLC but
//! different values (only possible from a faulty device) are tie-broken by
//! the SHA-256 of the value's canonical JSON, so even that converges.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::hlc::Hlc;
use super::ids::{link_row_id, memory_pair_row_id, subject_row_id, validate_key_part};
use super::{SyncResult, SyncTable};

/// Synced fields of a `memory_pairs` row (everything except the local
/// `id`, `created_at` and `updated_at`). The row id is derived from
/// `(user_id, firestore_pair_id)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MemoryPairRecord {
    pub user_id: String,
    pub firestore_pair_id: String,
    pub kg_id: String,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub response: Option<String>,
    #[serde(default)]
    pub input: String,
    #[serde(default)]
    pub output: String,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub source_context: Option<String>,
    /// RFC3339 UTC timestamp.
    pub timestamp: String,
    #[serde(default)]
    pub timezone_offset: i32,
    #[serde(default = "empty_json_array")]
    pub seed_memories: String,
    #[serde(default = "empty_json_object")]
    pub retrieval_metadata: String,
    #[serde(default)]
    pub conversation_embedding: Option<Vec<f32>>,
}

fn empty_json_array() -> String {
    "[]".to_string()
}

fn empty_json_object() -> String {
    "{}".to_string()
}

/// Synced fields of a `subjects` row.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SubjectRecord {
    pub user_id: String,
    pub kg_id: String,
    pub subject_text: String,
    #[serde(default)]
    pub description_text: Option<String>,
    #[serde(default)]
    pub is_key_subject: bool,
    #[serde(default)]
    pub embedding: Option<Vec<f32>>,
}

/// Natural key of a subject/pair link. Carrying natural keys (not local row
/// ids) lets a replica resolve endpoints that predate deterministic ids.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LinkKey {
    pub user_id: String,
    pub kg_id: String,
    pub subject_text: String,
    pub firestore_pair_id: String,
}

impl LinkKey {
    pub fn subject_id(&self) -> String {
        subject_row_id(&self.user_id, &self.kg_id, &self.subject_text)
    }

    pub fn pair_id(&self) -> String {
        memory_pair_row_id(&self.user_id, &self.firestore_pair_id)
    }

    pub fn row_id(&self) -> String {
        link_row_id(&self.subject_id(), &self.pair_id())
    }
}

/// One logical mutation. JSON/CBOR shape: `{"op": "memoryPairUpsert",
/// "hlc": {...}, "record": {...}}`.
// Ops are decoded in batches and applied immediately; boxing the record
// would add an allocation per op for no measurable win.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "camelCase", rename_all_fields = "camelCase")]
pub enum SyncOp {
    MemoryPairUpsert {
        hlc: Hlc,
        record: MemoryPairRecord,
    },
    MemoryPairDelete {
        hlc: Hlc,
        user_id: String,
        firestore_pair_id: String,
    },
    SubjectUpsert {
        hlc: Hlc,
        record: SubjectRecord,
    },
    SubjectDelete {
        hlc: Hlc,
        user_id: String,
        kg_id: String,
        subject_text: String,
    },
    LinkAdd {
        hlc: Hlc,
        link: LinkKey,
    },
    LinkRemove {
        hlc: Hlc,
        link: LinkKey,
    },
}

impl SyncOp {
    pub fn hlc(&self) -> Hlc {
        match self {
            SyncOp::MemoryPairUpsert { hlc, .. }
            | SyncOp::MemoryPairDelete { hlc, .. }
            | SyncOp::SubjectUpsert { hlc, .. }
            | SyncOp::SubjectDelete { hlc, .. }
            | SyncOp::LinkAdd { hlc, .. }
            | SyncOp::LinkRemove { hlc, .. } => *hlc,
        }
    }

    pub fn user_id(&self) -> &str {
        match self {
            SyncOp::MemoryPairUpsert { record, .. } => &record.user_id,
            SyncOp::SubjectUpsert { record, .. } => &record.user_id,
            SyncOp::MemoryPairDelete { user_id, .. } | SyncOp::SubjectDelete { user_id, .. } => {
                user_id
            }
            SyncOp::LinkAdd { link, .. } | SyncOp::LinkRemove { link, .. } => &link.user_id,
        }
    }

    /// The synced table this op mutates.
    pub fn table(&self) -> SyncTable {
        match self {
            SyncOp::MemoryPairUpsert { .. } | SyncOp::MemoryPairDelete { .. } => {
                SyncTable::MemoryPairs
            }
            SyncOp::SubjectUpsert { .. } | SyncOp::SubjectDelete { .. } => SyncTable::Subjects,
            SyncOp::LinkAdd { .. } | SyncOp::LinkRemove { .. } => SyncTable::SubjectMemoryPairLinks,
        }
    }

    /// True for deletes/removes (the ops a `tombstone` envelope may carry).
    pub fn is_removal(&self) -> bool {
        matches!(
            self,
            SyncOp::MemoryPairDelete { .. }
                | SyncOp::SubjectDelete { .. }
                | SyncOp::LinkRemove { .. }
        )
    }

    /// Deterministic `_sync_state.row_id` for the row this op targets.
    pub fn row_id(&self) -> String {
        match self {
            SyncOp::MemoryPairUpsert { record, .. } => {
                memory_pair_row_id(&record.user_id, &record.firestore_pair_id)
            }
            SyncOp::MemoryPairDelete {
                user_id,
                firestore_pair_id,
                ..
            } => memory_pair_row_id(user_id, firestore_pair_id),
            SyncOp::SubjectUpsert { record, .. } => {
                subject_row_id(&record.user_id, &record.kg_id, &record.subject_text)
            }
            SyncOp::SubjectDelete {
                user_id,
                kg_id,
                subject_text,
                ..
            } => subject_row_id(user_id, kg_id, subject_text),
            SyncOp::LinkAdd { link, .. } | SyncOp::LinkRemove { link, .. } => link.row_id(),
        }
    }

    /// Validates key fields (non-empty, NUL-free) and embedding sizes.
    pub fn validate(&self) -> SyncResult<()> {
        validate_key_part("user_id", self.user_id())?;
        match self {
            SyncOp::MemoryPairUpsert { record, .. } => {
                validate_key_part("firestore_pair_id", &record.firestore_pair_id)?;
                validate_key_part("kg_id", &record.kg_id)?;
                validate_embedding(record.conversation_embedding.as_deref())?;
                crate::db::parse_timestamp(&record.timestamp)
                    .map_err(|e| super::SyncError::InvalidArgument(e.to_string()))?;
            }
            SyncOp::MemoryPairDelete {
                firestore_pair_id, ..
            } => validate_key_part("firestore_pair_id", firestore_pair_id)?,
            SyncOp::SubjectUpsert { record, .. } => {
                validate_key_part("kg_id", &record.kg_id)?;
                validate_subject_text(&record.subject_text)?;
                validate_embedding(record.embedding.as_deref())?;
            }
            SyncOp::SubjectDelete {
                kg_id,
                subject_text,
                ..
            } => {
                validate_key_part("kg_id", kg_id)?;
                validate_subject_text(subject_text)?;
            }
            SyncOp::LinkAdd { link, .. } | SyncOp::LinkRemove { link, .. } => {
                validate_key_part("kg_id", &link.kg_id)?;
                validate_key_part("firestore_pair_id", &link.firestore_pair_id)?;
                validate_subject_text(&link.subject_text)?;
            }
        }
        Ok(())
    }
}

fn validate_subject_text(text: &str) -> SyncResult<()> {
    validate_key_part("subject_text", text)?;
    if super::ids::canonical_subject_text(text).is_empty() {
        return Err(super::SyncError::InvalidArgument(
            "subject_text is blank".to_string(),
        ));
    }
    Ok(())
}

fn validate_embedding(v: Option<&[f32]>) -> SyncResult<()> {
    match v {
        None | Some([]) => Ok(()),
        Some(e) if e.len() == crate::db::EMBEDDING_DIMS => Ok(()),
        Some(e) => Err(super::SyncError::InvalidArgument(format!(
            "embedding dimension = {}, want {}",
            e.len(),
            crate::db::EMBEDDING_DIMS
        ))),
    }
}

/// SHA-256 of a value's canonical JSON; the same-HLC tie-breaker.
pub fn value_digest<T: Serialize>(value: &T) -> [u8; 32] {
    let bytes = serde_json::to_vec(value).unwrap_or_default();
    Sha256::digest(&bytes).into()
}

/// One LWW-Element-Set / LWW-2P-Set element.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LwwElement<T> {
    /// Value written by the winning (highest) add.
    pub value: Option<T>,
    pub add_hlc: Option<Hlc>,
    pub deleted_at_hlc: Option<Hlc>,
}

impl<T> Default for LwwElement<T> {
    fn default() -> Self {
        LwwElement {
            value: None,
            add_hlc: None,
            deleted_at_hlc: None,
        }
    }
}

impl<T: Clone + Serialize> LwwElement<T> {
    /// Applies an add/upsert. Returns true if it became the winning add.
    pub fn add(&mut self, hlc: Hlc, value: &T) -> bool {
        let wins = match self.add_hlc {
            None => true,
            Some(cur) if hlc > cur => true,
            Some(cur) if hlc == cur => match &self.value {
                Some(existing) => value_digest(value) > value_digest(existing),
                None => true,
            },
            Some(_) => false,
        };
        if wins {
            self.add_hlc = Some(hlc);
            self.value = Some(value.clone());
        }
        wins
    }

    /// Applies a delete/remove (keeps the highest tombstone).
    pub fn remove(&mut self, hlc: Hlc) -> bool {
        if self.deleted_at_hlc.is_none_or(|d| hlc > d) {
            self.deleted_at_hlc = Some(hlc);
            true
        } else {
            false
        }
    }

    /// Visible iff an add exists and it is strictly newer than the tombstone.
    pub fn is_visible(&self) -> bool {
        match (self.add_hlc, self.deleted_at_hlc) {
            (Some(_), None) => self.value.is_some(),
            (Some(a), Some(d)) => a > d && self.value.is_some(),
            (None, _) => false,
        }
    }

    /// Joins another replica's element into this one.
    pub fn merge(&mut self, other: &LwwElement<T>) {
        if let (Some(h), Some(v)) = (other.add_hlc, other.value.as_ref()) {
            self.add(h, v);
        }
        if let Some(d) = other.deleted_at_hlc {
            self.remove(d);
        }
    }
}

/// Pure in-memory CRDT replica of the synced tables.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CrdtState {
    pub memory_pairs: BTreeMap<String, LwwElement<MemoryPairRecord>>,
    pub subjects: BTreeMap<String, LwwElement<SubjectRecord>>,
    pub links: BTreeMap<String, LwwElement<LinkKey>>,
}

/// Visible rows of a [`CrdtState`], in deterministic id order.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MergedView {
    pub memory_pairs: Vec<MemoryPairRecord>,
    pub subjects: Vec<SubjectRecord>,
    pub links: Vec<LinkKey>,
}

impl CrdtState {
    /// Applies one op after validating it.
    pub fn apply(&mut self, op: &SyncOp) -> SyncResult<()> {
        op.validate()?;
        let id = op.row_id();
        match op {
            SyncOp::MemoryPairUpsert { hlc, record } => {
                self.memory_pairs.entry(id).or_default().add(*hlc, record);
            }
            SyncOp::MemoryPairDelete { hlc, .. } => {
                self.memory_pairs.entry(id).or_default().remove(*hlc);
            }
            SyncOp::SubjectUpsert { hlc, record } => {
                self.subjects.entry(id).or_default().add(*hlc, record);
            }
            SyncOp::SubjectDelete { hlc, .. } => {
                self.subjects.entry(id).or_default().remove(*hlc);
            }
            SyncOp::LinkAdd { hlc, link } => {
                self.links.entry(id).or_default().add(*hlc, link);
            }
            SyncOp::LinkRemove { hlc, link } => {
                let elem = self.links.entry(id).or_default();
                elem.remove(*hlc);
                // Remember the key even if no add has arrived yet.
                if elem.value.is_none() {
                    elem.value = Some(link.clone());
                }
            }
        }
        Ok(())
    }

    /// Applies ops in order.
    pub fn apply_all<'a>(&mut self, ops: impl IntoIterator<Item = &'a SyncOp>) -> SyncResult<()> {
        for op in ops {
            self.apply(op)?;
        }
        Ok(())
    }

    /// Joins another replica (state-based merge).
    pub fn merge(&mut self, other: &CrdtState) {
        for (id, e) in &other.memory_pairs {
            self.memory_pairs.entry(id.clone()).or_default().merge(e);
        }
        for (id, e) in &other.subjects {
            self.subjects.entry(id.clone()).or_default().merge(e);
        }
        for (id, e) in &other.links {
            let mine = self.links.entry(id.clone()).or_default();
            mine.merge(e);
            if mine.value.is_none() {
                mine.value = e.value.clone();
            }
        }
    }

    /// Visible rows. A link is visible only when both endpoints are.
    pub fn view(&self) -> MergedView {
        let memory_pairs: Vec<MemoryPairRecord> = self
            .memory_pairs
            .values()
            .filter(|e| e.is_visible())
            .filter_map(|e| e.value.clone())
            .collect();
        let subjects: Vec<SubjectRecord> = self
            .subjects
            .values()
            .filter(|e| e.is_visible())
            .filter_map(|e| e.value.clone())
            .collect();
        let links = self
            .links
            .values()
            .filter(|e| e.is_visible())
            .filter_map(|e| e.value.clone())
            .filter(|k| {
                self.memory_pairs
                    .get(&k.pair_id())
                    .is_some_and(|e| e.is_visible())
                    && self
                        .subjects
                        .get(&k.subject_id())
                        .is_some_and(|e| e.is_visible())
            })
            .collect();
        MergedView {
            memory_pairs,
            subjects,
            links,
        }
    }
}

/// Merges `ops` into `state` (or an empty replica) and returns the result.
pub fn merge_sync_ops(state: Option<CrdtState>, ops: &[SyncOp]) -> SyncResult<CrdtState> {
    let mut state = state.unwrap_or_default();
    state.apply_all(ops)?;
    Ok(state)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::sync::hlc::{DeviceId, HybridClock};

    pub(crate) fn pair(user: &str, fid: &str, title: &str) -> MemoryPairRecord {
        MemoryPairRecord {
            user_id: user.into(),
            firestore_pair_id: fid.into(),
            kg_id: format!("user_memories_{user}"),
            session_id: Some("s1".into()),
            title: Some(title.into()),
            description: None,
            prompt: Some(format!("prompt {title}")),
            response: Some(format!("response {title}")),
            input: String::new(),
            output: String::new(),
            source: None,
            source_context: None,
            timestamp: "2026-12-01T00:00:00.000000Z".into(),
            timezone_offset: 0,
            seed_memories: "[]".into(),
            retrieval_metadata: "{}".into(),
            conversation_embedding: None,
        }
    }

    pub(crate) fn subject(user: &str, text: &str, desc: &str) -> SubjectRecord {
        SubjectRecord {
            user_id: user.into(),
            kg_id: format!("user_memories_{user}"),
            subject_text: text.into(),
            description_text: Some(desc.into()),
            is_key_subject: false,
            embedding: None,
        }
    }

    pub(crate) fn link(user: &str, text: &str, fid: &str) -> LinkKey {
        LinkKey {
            user_id: user.into(),
            kg_id: format!("user_memories_{user}"),
            subject_text: text.into(),
            firestore_pair_id: fid.into(),
        }
    }

    /// Two devices editing offline; returns (device A ops, device B ops).
    pub(crate) fn offline_scenario() -> (Vec<SyncOp>, Vec<SyncOp>) {
        let mut a = HybridClock::new(DeviceId([0xaa; 16]));
        let mut b = HybridClock::new(DeviceId([0xbb; 16]));
        let u = "user-1";
        let ops_a = vec![
            SyncOp::MemoryPairUpsert {
                hlc: a.tick(1_000),
                record: pair(u, "p1", "a-first"),
            },
            SyncOp::SubjectUpsert {
                hlc: a.tick(1_001),
                record: subject(u, "Rust", "from a"),
            },
            SyncOp::LinkAdd {
                hlc: a.tick(1_002),
                link: link(u, "Rust", "p1"),
            },
            SyncOp::MemoryPairUpsert {
                hlc: a.tick(1_003),
                record: pair(u, "p2", "a-only"),
            },
            // A edits p1 later than B's edit: A wins.
            SyncOp::MemoryPairUpsert {
                hlc: a.tick(3_000),
                record: pair(u, "p1", "a-final"),
            },
            // A removes the link after B re-added it earlier: remove wins.
            SyncOp::LinkRemove {
                hlc: a.tick(3_001),
                link: link(u, " rust ", "p1"),
            },
        ];
        let ops_b = vec![
            SyncOp::MemoryPairUpsert {
                hlc: b.tick(2_000),
                record: pair(u, "p1", "b-edit"),
            },
            // Same subject, different spelling: same deterministic id.
            SyncOp::SubjectUpsert {
                hlc: b.tick(2_001),
                record: subject(u, "rust", "from b"),
            },
            SyncOp::LinkAdd {
                hlc: b.tick(2_002),
                link: link(u, "rust", "p1"),
            },
            SyncOp::MemoryPairUpsert {
                hlc: b.tick(2_003),
                record: pair(u, "p3", "b-only"),
            },
            SyncOp::SubjectUpsert {
                hlc: b.tick(2_004),
                record: subject(u, "Turso", "db"),
            },
            SyncOp::LinkAdd {
                hlc: b.tick(2_005),
                link: link(u, "Turso", "p3"),
            },
            // B deletes p2 (created by A at 1_003): tombstone is newer, wins.
            SyncOp::MemoryPairDelete {
                hlc: b.tick(2_006),
                user_id: u.into(),
                firestore_pair_id: "p2".into(),
            },
        ];
        (ops_a, ops_b)
    }

    fn permutations(ops: &[SyncOp], seed: u64) -> Vec<SyncOp> {
        // Deterministic Fisher-Yates with an LCG.
        let mut v = ops.to_vec();
        let mut s = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        for i in (1..v.len()).rev() {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let j = (s >> 33) as usize % (i + 1);
            v.swap(i, j);
        }
        v
    }

    #[test]
    fn offline_multi_device_merge_converges_in_any_order() {
        let (a, b) = offline_scenario();
        let all: Vec<SyncOp> = a.iter().chain(b.iter()).cloned().collect();
        let reference = merge_sync_ops(None, &all).unwrap();
        for seed in 0..64 {
            let shuffled = permutations(&all, seed);
            let s = merge_sync_ops(None, &shuffled).unwrap();
            assert_eq!(s.view(), reference.view(), "seed {seed}");
        }
        // Replica-level merge (A's state joined with B's) also converges.
        let mut ra = merge_sync_ops(None, &a).unwrap();
        let rb = merge_sync_ops(None, &b).unwrap();
        ra.merge(&rb);
        assert_eq!(ra.view(), reference.view());
        // Idempotent: re-applying everything changes nothing.
        let again = merge_sync_ops(Some(reference.clone()), &all).unwrap();
        assert_eq!(again, reference);

        let view = reference.view();
        let titles: Vec<_> = view
            .memory_pairs
            .iter()
            .map(|p| (p.firestore_pair_id.as_str(), p.title.as_deref().unwrap()))
            .collect();
        assert!(titles.contains(&("p1", "a-final")));
        assert!(titles.contains(&("p3", "b-only")));
        assert!(!titles.iter().any(|(fid, _)| *fid == "p2"), "p2 tombstoned");
        assert_eq!(view.subjects.len(), 2, "Rust/rust converge to one subject");
        let rust = view
            .subjects
            .iter()
            .find(|s| s.subject_text.eq_ignore_ascii_case("rust"))
            .unwrap();
        assert_eq!(rust.description_text.as_deref(), Some("from b"));
        assert_eq!(view.links.len(), 1, "only Turso->p3 survives");
        assert_eq!(view.links[0].subject_text, "Turso");
    }

    #[test]
    fn tombstone_wins_ties_and_newer_add_resurrects() {
        let d = DeviceId([1; 16]);
        let h = |p| Hlc {
            physical_ms: p,
            logical: 0,
            device_id: d,
        };
        let mut e = LwwElement::<String>::default();
        e.add(h(5), &"v".to_string());
        e.remove(h(5));
        assert!(!e.is_visible(), "equal stamps: tombstone wins");
        e.add(h(6), &"v2".to_string());
        assert!(e.is_visible());
        assert_eq!(e.value.as_deref(), Some("v2"));
        // A stale add does not overwrite the value.
        e.add(h(4), &"old".to_string());
        assert_eq!(e.value.as_deref(), Some("v2"));
    }

    #[test]
    fn same_hlc_conflict_breaks_ties_deterministically() {
        let d = DeviceId([1; 16]);
        let h = Hlc {
            physical_ms: 1,
            logical: 0,
            device_id: d,
        };
        let mut x = LwwElement::<String>::default();
        x.add(h, &"left".to_string());
        x.add(h, &"right".to_string());
        let mut y = LwwElement::<String>::default();
        y.add(h, &"right".to_string());
        y.add(h, &"left".to_string());
        assert_eq!(x, y);
    }

    #[test]
    fn link_needs_both_endpoints_visible() {
        let d = DeviceId([1; 16]);
        let mut c = HybridClock::new(d);
        let mut s = CrdtState::default();
        s.apply(&SyncOp::LinkAdd {
            hlc: c.tick(1),
            link: link("u", "x", "p"),
        })
        .unwrap();
        assert!(s.view().links.is_empty(), "endpoints missing");
        s.apply(&SyncOp::SubjectUpsert {
            hlc: c.tick(2),
            record: subject("u", "x", "d"),
        })
        .unwrap();
        s.apply(&SyncOp::MemoryPairUpsert {
            hlc: c.tick(3),
            record: pair("u", "p", "t"),
        })
        .unwrap();
        assert_eq!(s.view().links.len(), 1);
        s.apply(&SyncOp::MemoryPairDelete {
            hlc: c.tick(4),
            user_id: "u".into(),
            firestore_pair_id: "p".into(),
        })
        .unwrap();
        assert!(s.view().links.is_empty(), "pair tombstoned hides the link");
    }

    #[test]
    fn ops_round_trip_json_and_validate() {
        let (a, _) = offline_scenario();
        let json = serde_json::to_value(&a).unwrap();
        assert_eq!(json[0]["op"], "memoryPairUpsert");
        assert!(json[0]["hlc"]["deviceId"].is_string());
        assert_eq!(json[0]["record"]["firestorePairId"], "p1");
        let back: Vec<SyncOp> = serde_json::from_value(json).unwrap();
        assert_eq!(back, a);

        let bad = SyncOp::MemoryPairDelete {
            hlc: a[0].hlc(),
            user_id: "u\0x".into(),
            firestore_pair_id: "p".into(),
        };
        assert!(CrdtState::default().apply(&bad).is_err());
        let mut rec = pair("u", "p", "t");
        rec.conversation_embedding = Some(vec![0.0; 3]);
        let bad_dims = SyncOp::MemoryPairUpsert {
            hlc: a[0].hlc(),
            record: rec,
        };
        assert!(CrdtState::default().apply(&bad_dims).is_err());
    }
}
