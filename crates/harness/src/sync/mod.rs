// SPDX-License-Identifier: MIT
//! Sovereign Memory client-side sync primitives.
//!
//! Implements the client half of the local-first E2EE sync design (DITTO-3570
//! RFC, "True Client-Side E2EE Turso Sync Envelopes"):
//!
//! - [`ids`]: deterministic UUIDv5 row ids so independent devices mint the
//!   same `memory_pairs.id` / `subjects.id` for the same natural key.
//! - [`hlc`]: hybrid logical clocks `(physical_ms, logical, device_id)`.
//! - [`crdt`]: logical sync ops and the deterministic merge rules
//!   (LWW-Element-Set for `memory_pairs` and `subjects`, LWW-2P-Set for
//!   `subject_memory_pair_links`). `retrieval_events` is never a sync table.
//! - `store` (an `impl Db` block): applies ops to the local Turso database,
//!   tracking per-row HLC metadata in the sibling `_sync_state` table so the
//!   harness's existing query SQL is untouched.
//! - [`envelope`]: the `dse1` envelope (CBOR wire, canonical AAD, zstd +
//!   ISO/IEC 7816-4 bucket padding, per-device HKDF sender ratchet,
//!   AES-256-GCM, Ed25519 `device_sig`, `prev_env_hash` chain).
//! - [`roster`]: the signed append-only device roster and its verifier.
//! - [`mpc`]: GF(256) Shamir `t-of-n` splitting and HPKE share sealing to
//!   independent brokers (Path B), plus an SEV-SNP report binding check.
//!
//! Nothing here talks to a network or holds keys beyond a call: callers own
//! key storage (Keychain/Keystore) and the relay transport.

pub mod crdt;
pub mod envelope;
pub mod hlc;
pub mod ids;
pub mod mpc;
pub mod roster;
mod store;

pub use crdt::{CrdtState, LinkKey, MemoryPairRecord, MergedView, SubjectRecord, SyncOp};
pub use envelope::{ChainState, Envelope, EnvelopeHeader, OpKind, OpenedBatch};
pub use hlc::{DeviceId, Hlc, HybridClock};
pub use roster::{RosterAction, RosterEntry, RosterPin, RosterSigner, VerifiedRoster};
pub use store::{ApplyReport, SyncStateRow};

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// Errors from the sync layer. [`SyncError::code`] gives a stable string
/// code for bindings (`"SyncChainGap"`, `"UnknownDevice"`, ...).
#[derive(Debug, thiserror::Error)]
pub enum SyncError {
    /// The per-device envelope chain is broken: a sequence number was
    /// skipped, reordered, or the inner `prev_env_hash` does not match the
    /// previous envelope (a relay dropped, reordered, or substituted one).
    #[error("SyncChainGap: expected seq {expected_seq}, got seq {got_seq}: {detail}")]
    SyncChainGap {
        expected_seq: u64,
        got_seq: u64,
        detail: String,
    },
    /// An envelope with a sequence number below the chain head (a replay).
    #[error("SyncReplay: envelope seq {got_seq} is below the chain head {expected_seq}")]
    SyncReplay { expected_seq: u64, got_seq: u64 },
    /// `device_sig` (or a roster signature) failed strict Ed25519 verification.
    #[error("BadSignature: {0}")]
    BadSignature(String),
    /// AES-256-GCM / HPKE authentication failed (wrong key, AAD, or tamper).
    #[error("AeadFailure: {0}")]
    AeadFailure(String),
    /// The envelope's device is not in the verified roster (ghost device).
    #[error("UnknownDevice: device {0} is not in the verified roster")]
    UnknownDevice(String),
    /// The envelope's device was revoked at or before the envelope's epoch.
    #[error("RevokedDevice: device {device} was revoked at epoch {revoked_at_epoch}")]
    RevokedDevice {
        device: String,
        revoked_at_epoch: u32,
    },
    /// The roster chain failed verification.
    #[error("RosterInvalid: entry {entry_seq}: {detail}")]
    RosterInvalid { entry_seq: u64, detail: String },
    /// Envelope header does not match the caller's expected context
    /// (user, namespace, epoch, device), or ops reference another user/table.
    #[error("ContextMismatch: {0}")]
    ContextMismatch(String),
    /// Bytes did not decode as a well-formed, canonical structure.
    #[error("Malformed: {0}")]
    Malformed(String),
    /// Payload exceeds the 1 MiB envelope bucket ceiling (or a decode limit).
    #[error("PayloadTooLarge: {0}")]
    PayloadTooLarge(String),
    /// A remote HLC is too far ahead of local wall time.
    #[error("ClockDrift: remote physical_ms {remote_ms} exceeds local {local_ms} by more than {max_drift_ms} ms")]
    ClockDrift {
        remote_ms: u64,
        local_ms: u64,
        max_drift_ms: u64,
    },
    /// Invalid caller input.
    #[error("InvalidArgument: {0}")]
    InvalidArgument(String),
    /// Attestation report did not satisfy the policy.
    #[error("AttestationRejected: {0}")]
    AttestationRejected(String),
    /// Unexpected cryptographic library failure.
    #[error("Crypto: {0}")]
    Crypto(String),
}

impl SyncError {
    /// Stable machine-readable error code.
    pub fn code(&self) -> &'static str {
        match self {
            SyncError::SyncChainGap { .. } => "SyncChainGap",
            SyncError::SyncReplay { .. } => "SyncReplay",
            SyncError::BadSignature(_) => "BadSignature",
            SyncError::AeadFailure(_) => "AeadFailure",
            SyncError::UnknownDevice(_) => "UnknownDevice",
            SyncError::RevokedDevice { .. } => "RevokedDevice",
            SyncError::RosterInvalid { .. } => "RosterInvalid",
            SyncError::ContextMismatch(_) => "ContextMismatch",
            SyncError::Malformed(_) => "Malformed",
            SyncError::PayloadTooLarge(_) => "PayloadTooLarge",
            SyncError::ClockDrift { .. } => "ClockDrift",
            SyncError::InvalidArgument(_) => "InvalidArgument",
            SyncError::AttestationRejected(_) => "AttestationRejected",
            SyncError::Crypto(_) => "Crypto",
        }
    }
}

impl From<SyncError> for crate::types::Error {
    fn from(err: SyncError) -> Self {
        crate::types::Error::InvalidArgument(err.to_string())
    }
}

/// Sync-layer result alias.
pub type SyncResult<T> = std::result::Result<T, SyncError>;

/// Tables that may appear in a `dse1` envelope header. `retrieval_events`
/// is deliberately absent: retrieval logs stay device-local.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SyncTable {
    MemoryPairs,
    Subjects,
    SubjectMemoryPairLinks,
    LocalChannelMessages,
    Tombstones,
    SnapshotChunk,
    DeviceRoster,
}

impl SyncTable {
    /// Wire string (`"memory_pairs"`, ...).
    pub fn as_str(&self) -> &'static str {
        match self {
            SyncTable::MemoryPairs => "memory_pairs",
            SyncTable::Subjects => "subjects",
            SyncTable::SubjectMemoryPairLinks => "subject_memory_pair_links",
            SyncTable::LocalChannelMessages => "local_channel_messages",
            SyncTable::Tombstones => "tombstones",
            SyncTable::SnapshotChunk => "snapshot_chunk",
            SyncTable::DeviceRoster => "device_roster",
        }
    }
}

impl fmt::Display for SyncTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SyncTable {
    type Err = SyncError;

    fn from_str(s: &str) -> SyncResult<Self> {
        Ok(match s {
            "memory_pairs" => SyncTable::MemoryPairs,
            "subjects" => SyncTable::Subjects,
            "subject_memory_pair_links" => SyncTable::SubjectMemoryPairLinks,
            "local_channel_messages" => SyncTable::LocalChannelMessages,
            "tombstones" => SyncTable::Tombstones,
            "snapshot_chunk" => SyncTable::SnapshotChunk,
            "device_roster" => SyncTable::DeviceRoster,
            "retrieval_events" => {
                return Err(SyncError::InvalidArgument(
                    "retrieval_events is device-local and never synced".to_string(),
                ))
            }
            other => {
                return Err(SyncError::InvalidArgument(format!(
                    "unknown sync table {other:?}"
                )))
            }
        })
    }
}

/// Lowercase hex encoding.
pub fn to_hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push(DIGITS[(b >> 4) as usize] as char);
        out.push(DIGITS[(b & 0x0f) as usize] as char);
    }
    out
}

/// Decodes hex (either case) into bytes.
pub fn from_hex(s: &str) -> SyncResult<Vec<u8>> {
    let bytes = s.as_bytes();
    if !bytes.len().is_multiple_of(2) {
        return Err(SyncError::InvalidArgument(format!(
            "hex string has odd length {}",
            bytes.len()
        )));
    }
    fn nibble(c: u8) -> Option<u8> {
        match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        }
    }
    bytes
        .chunks(2)
        .map(|pair| match (nibble(pair[0]), nibble(pair[1])) {
            (Some(hi), Some(lo)) => Ok((hi << 4) | lo),
            _ => Err(SyncError::InvalidArgument(format!("invalid hex {s:?}"))),
        })
        .collect()
}

/// Decodes hex into a fixed-size array.
pub fn from_hex_array<const N: usize>(s: &str) -> SyncResult<[u8; N]> {
    let v = from_hex(s)?;
    to_array(&v)
}

/// Copies a slice into a fixed-size array, erroring on a length mismatch.
pub fn to_array<const N: usize>(v: &[u8]) -> SyncResult<[u8; N]> {
    v.try_into()
        .map_err(|_| SyncError::InvalidArgument(format!("expected {N} bytes, got {}", v.len())))
}

/// Serde adapter: fixed-size byte arrays as lowercase hex strings.
pub mod hex_array {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer, const N: usize>(v: &[u8; N], s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&super::to_hex(v))
    }

    pub fn deserialize<'de, D: Deserializer<'de>, const N: usize>(
        d: D,
    ) -> Result<[u8; N], D::Error> {
        let s = String::deserialize(d)?;
        super::from_hex_array::<N>(&s).map_err(serde::de::Error::custom)
    }
}

/// Appends `uint16_be(len) || bytes` (the RFC's length-prefix framing).
pub(crate) fn put_lp16(out: &mut Vec<u8>, bytes: &[u8]) -> SyncResult<()> {
    let len = u16::try_from(bytes.len()).map_err(|_| {
        SyncError::InvalidArgument(format!(
            "field of {} bytes exceeds u16 framing",
            bytes.len()
        ))
    })?;
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(bytes);
    Ok(())
}

/// Fills `buf` from the OS CSPRNG.
pub fn fill_random_bytes(buf: &mut [u8]) {
    use rand_core::RngCore;
    rand_core::OsRng.fill_bytes(buf);
}

pub(crate) use fill_random_bytes as fill_random;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retrieval_events_is_never_a_sync_table() {
        let err = "retrieval_events".parse::<SyncTable>().unwrap_err();
        assert_eq!(err.code(), "InvalidArgument");
        for t in [
            SyncTable::MemoryPairs,
            SyncTable::Subjects,
            SyncTable::SubjectMemoryPairLinks,
            SyncTable::LocalChannelMessages,
            SyncTable::Tombstones,
            SyncTable::SnapshotChunk,
            SyncTable::DeviceRoster,
        ] {
            assert_eq!(t.as_str().parse::<SyncTable>().unwrap(), t);
            assert_ne!(t.as_str(), "retrieval_events");
        }
    }

    #[test]
    fn hex_round_trip() {
        let bytes = [0u8, 1, 0xab, 0xff];
        assert_eq!(to_hex(&bytes), "0001abff");
        assert_eq!(from_hex("0001ABff").unwrap(), bytes);
        assert!(from_hex("abc").is_err());
        assert!(from_hex("zz").is_err());
        assert!(from_hex_array::<3>("0001abff").is_err());
    }
}
