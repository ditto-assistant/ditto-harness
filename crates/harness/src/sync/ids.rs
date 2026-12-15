// SPDX-License-Identifier: MIT
//! Deterministic row ids for synced tables.
//!
//! A random v4 `memory_pairs.id` minted independently on two devices for the
//! same `(user_id, firestore_pair_id)` would make `subject_memory_pair_links`
//! rows from one device dangle on the other. UUIDv5 over the natural key makes
//! every device mint the same id:
//!
//! - `memory_pairs.id = UUIDv5(NS_PAIR, user_id || "\0" || firestore_pair_id)`
//! - `subjects.id = UUIDv5(NS_SUBJECT, user_id || "\0" || kg_id || "\0" ||
//!   canonical(subject_text))`
//!
//! Rows created before this change keep their v4 ids; the sync apply path
//! resolves rows by natural key as well as by id, so they still converge.

use uuid::Uuid;

use super::{SyncError, SyncResult};

/// `UUIDv5(NAMESPACE_URL, "https://heyditto.ai/ns/dse1/memory_pairs")`.
pub const NS_PAIR: Uuid = Uuid::from_bytes([
    0x76, 0xda, 0xfd, 0xa6, 0xe7, 0xed, 0x5a, 0x25, 0xb3, 0x3b, 0xe7, 0xac, 0x27, 0x90, 0xe3, 0x0e,
]);

/// `UUIDv5(NAMESPACE_URL, "https://heyditto.ai/ns/dse1/subjects")`.
pub const NS_SUBJECT: Uuid = Uuid::from_bytes([
    0xeb, 0x8d, 0x22, 0xbb, 0x99, 0x4f, 0x53, 0xe3, 0xad, 0xb0, 0x7d, 0x83, 0x10, 0xb7, 0x50, 0xec,
]);

/// Canonical subject text used for identity: Unicode-whitespace runs
/// collapsed to one ASCII space, trimmed, and Unicode-lowercased. Two
/// devices that extract `"Rust "` and `"rust"` mint the same subject id.
pub fn canonical_subject_text(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// Deterministic `memory_pairs.id` for `(user_id, firestore_pair_id)`.
pub fn memory_pair_row_id(user_id: &str, firestore_pair_id: &str) -> String {
    let mut name = Vec::with_capacity(user_id.len() + firestore_pair_id.len() + 1);
    name.extend_from_slice(user_id.as_bytes());
    name.push(0);
    name.extend_from_slice(firestore_pair_id.as_bytes());
    Uuid::new_v5(&NS_PAIR, &name).to_string()
}

/// Deterministic `subjects.id` for `(user_id, kg_id, canonical(subject_text))`.
pub fn subject_row_id(user_id: &str, kg_id: &str, subject_text: &str) -> String {
    let canonical = canonical_subject_text(subject_text);
    let mut name = Vec::with_capacity(user_id.len() + kg_id.len() + canonical.len() + 2);
    name.extend_from_slice(user_id.as_bytes());
    name.push(0);
    name.extend_from_slice(kg_id.as_bytes());
    name.push(0);
    name.extend_from_slice(canonical.as_bytes());
    Uuid::new_v5(&NS_SUBJECT, &name).to_string()
}

/// `_sync_state.row_id` for a link: `"<subject_id>|<pair_id>"`.
pub fn link_row_id(subject_id: &str, pair_id: &str) -> String {
    format!("{subject_id}|{pair_id}")
}

/// Rejects empty or NUL-containing key components, which would make the
/// NUL-delimited UUIDv5 names ambiguous.
pub fn validate_key_part(field: &str, value: &str) -> SyncResult<()> {
    if value.is_empty() {
        return Err(SyncError::InvalidArgument(format!("{field} is empty")));
    }
    if value.contains('\0') {
        return Err(SyncError::InvalidArgument(format!("{field} contains NUL")));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn namespaces_match_their_documented_derivation() {
        assert_eq!(
            NS_PAIR,
            Uuid::new_v5(
                &Uuid::NAMESPACE_URL,
                b"https://heyditto.ai/ns/dse1/memory_pairs"
            )
        );
        assert_eq!(
            NS_SUBJECT,
            Uuid::new_v5(
                &Uuid::NAMESPACE_URL,
                b"https://heyditto.ai/ns/dse1/subjects"
            )
        );
    }

    #[test]
    fn pair_ids_are_deterministic_and_user_scoped() {
        let a = memory_pair_row_id("user-a", "pair-1");
        assert_eq!(a, memory_pair_row_id("user-a", "pair-1"));
        assert_ne!(a, memory_pair_row_id("user-b", "pair-1"));
        assert_ne!(a, memory_pair_row_id("user-a", "pair-2"));
        // NUL delimiting keeps ("ab","c") and ("a","bc") apart.
        assert_ne!(memory_pair_row_id("ab", "c"), memory_pair_row_id("a", "bc"));
        assert_eq!(Uuid::parse_str(&a).unwrap().get_version_num(), 5);
    }

    #[test]
    fn subject_ids_use_canonical_text() {
        let a = subject_row_id("u", "kg", "  Rust\tLang ");
        assert_eq!(a, subject_row_id("u", "kg", "rust lang"));
        assert_ne!(a, subject_row_id("u", "kg2", "rust lang"));
        assert_ne!(a, subject_row_id("u2", "kg", "rust lang"));
        assert_eq!(canonical_subject_text(" Ünïcode  Ä "), "ünïcode ä");
    }

    #[test]
    fn key_parts_reject_nul_and_empty() {
        assert!(validate_key_part("user_id", "").is_err());
        assert!(validate_key_part("user_id", "a\0b").is_err());
        assert!(validate_key_part("user_id", "ok").is_ok());
    }
}
