// SPDX-License-Identifier: MIT
//! Signed append-only device roster.
//!
//! Each [`RosterEntry`] adds or revokes one device and is signed either by
//! the user's root identity key (`IK`, derived client-side from the local
//! root key) or by a device that is active at that point in the chain.
//! Entries are hash-chained (`prev_entry_hash`), so a relay can neither
//! inject a ghost device, rewrite history, nor reorder entries without
//! [`verify_roster_chain`] failing. Truncation (hiding a later `REVOKE`) is
//! caught by pinning the last verified head with a [`RosterPin`].

use std::collections::BTreeMap;

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

use super::hlc::DeviceId;
use super::{hex_array, put_lp16, SyncError, SyncResult};

/// Roster action.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum RosterAction {
    Add,
    Revoke,
}

/// Who signed an entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "deviceId", rename_all = "camelCase")]
pub enum RosterSigner {
    /// The user's root identity key.
    Root,
    /// A device already active in the roster.
    Device(DeviceId),
}

/// One roster entry. JSON uses camelCase with hex-encoded byte fields.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RosterEntry {
    pub user_id: String,
    pub entry_seq: u64,
    #[serde(with = "hex_array")]
    pub prev_entry_hash: [u8; 32],
    pub action: RosterAction,
    pub device_id: DeviceId,
    /// Device Ed25519 public key (verifies `device_sig`).
    #[serde(with = "hex_array")]
    pub sign_pub: [u8; 32],
    /// Device X25519 public key (receives HPKE-wrapped epoch keys).
    #[serde(with = "hex_array")]
    pub kem_pub: [u8; 32],
    /// Epoch at which the action takes effect (a `REVOKE` rejects the
    /// device's envelopes at this epoch and later).
    pub epoch: u32,
    pub signer: RosterSigner,
    #[serde(with = "hex_array")]
    pub signature: [u8; 64],
}

impl RosterEntry {
    /// Canonical bytes covered by the signature (everything but it).
    pub fn signing_bytes(&self) -> SyncResult<Vec<u8>> {
        let mut out = Vec::with_capacity(256);
        out.extend_from_slice(b"dse1-roster");
        out.push(0);
        put_lp16(&mut out, self.user_id.as_bytes())?;
        out.push(0);
        out.extend_from_slice(&self.entry_seq.to_be_bytes());
        out.push(0);
        out.extend_from_slice(&self.prev_entry_hash);
        out.push(0);
        out.push(match self.action {
            RosterAction::Add => 1,
            RosterAction::Revoke => 2,
        });
        out.push(0);
        out.extend_from_slice(self.device_id.as_bytes());
        out.push(0);
        out.extend_from_slice(&self.sign_pub);
        out.push(0);
        out.extend_from_slice(&self.kem_pub);
        out.push(0);
        out.extend_from_slice(&self.epoch.to_be_bytes());
        out.push(0);
        match self.signer {
            RosterSigner::Root => out.push(0),
            RosterSigner::Device(d) => {
                out.push(1);
                out.extend_from_slice(d.as_bytes());
            }
        }
        Ok(out)
    }

    /// Chain hash of this entry (covers the signature too).
    pub fn hash(&self) -> SyncResult<[u8; 32]> {
        let mut h = Sha256::new();
        h.update(b"dse1-roster-hash");
        h.update([0u8]);
        h.update(self.signing_bytes()?);
        h.update(self.signature);
        Ok(h.finalize().into())
    }

    /// Builds and signs the next entry after `prev` (or the genesis entry).
    #[allow(clippy::too_many_arguments)]
    pub fn sign_next(
        user_id: &str,
        prev: Option<&RosterEntry>,
        action: RosterAction,
        device_id: DeviceId,
        sign_pub: [u8; 32],
        kem_pub: [u8; 32],
        epoch: u32,
        signer: RosterSigner,
        signer_key: &SigningKey,
    ) -> SyncResult<RosterEntry> {
        let (entry_seq, prev_entry_hash) = match prev {
            None => (0, [0u8; 32]),
            Some(p) => (p.entry_seq + 1, p.hash()?),
        };
        let mut entry = RosterEntry {
            user_id: user_id.to_string(),
            entry_seq,
            prev_entry_hash,
            action,
            device_id,
            sign_pub,
            kem_pub,
            epoch,
            signer,
            signature: [0u8; 64],
        };
        entry.signature = signer_key.sign(&entry.signing_bytes()?).to_bytes();
        Ok(entry)
    }
}

/// A device as known after verifying the roster.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeviceRecord {
    pub device_id: DeviceId,
    #[serde(with = "hex_array")]
    pub sign_pub: [u8; 32],
    #[serde(with = "hex_array")]
    pub kem_pub: [u8; 32],
    pub added_entry_seq: u64,
    pub added_at_epoch: u32,
    pub revoked_at_epoch: Option<u32>,
}

/// A previously verified roster head; a later roster must extend it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RosterPin {
    pub entry_seq: u64,
    #[serde(with = "hex_array")]
    pub entry_hash: [u8; 32],
}

/// Result of a successful [`verify_roster_chain`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VerifiedRoster {
    pub user_id: String,
    pub devices: BTreeMap<DeviceId, DeviceRecord>,
    pub head: RosterPin,
}

impl VerifiedRoster {
    /// The device's record if it may author envelopes at `epoch`: it was
    /// enrolled at or before `epoch` and not revoked at or before it. A
    /// device enrolled at a later epoch is [`SyncError::UnknownDevice`] for
    /// earlier epochs.
    pub fn authorized_device(&self, device_id: &DeviceId, epoch: u32) -> SyncResult<&DeviceRecord> {
        let rec = self
            .devices
            .get(device_id)
            .filter(|rec| epoch >= rec.added_at_epoch)
            .ok_or_else(|| SyncError::UnknownDevice(device_id.to_hex()))?;
        if let Some(revoked_at_epoch) = rec.revoked_at_epoch {
            if epoch >= revoked_at_epoch {
                return Err(SyncError::RevokedDevice {
                    device: device_id.to_hex(),
                    revoked_at_epoch,
                });
            }
        }
        Ok(rec)
    }

    /// Devices that should receive the epoch key for `epoch`: enrolled at or
    /// before `epoch` and not revoked at or before it.
    pub fn active_devices(&self, epoch: u32) -> Vec<&DeviceRecord> {
        self.devices
            .values()
            .filter(|d| epoch >= d.added_at_epoch && d.revoked_at_epoch.is_none_or(|r| epoch < r))
            .collect()
    }
}

fn invalid(entry_seq: u64, detail: impl Into<String>) -> SyncError {
    SyncError::RosterInvalid {
        entry_seq,
        detail: detail.into(),
    }
}

/// Verifies the whole roster chain from genesis against the root identity
/// key, optionally requiring it to extend a previously pinned head.
pub fn verify_roster_chain(
    user_id: &str,
    root_pub: &[u8; 32],
    entries: &[RosterEntry],
    pin: Option<&RosterPin>,
) -> SyncResult<VerifiedRoster> {
    let root = VerifyingKey::from_bytes(root_pub)
        .map_err(|e| SyncError::InvalidArgument(format!("root public key: {e}")))?;
    if entries.is_empty() {
        return Err(invalid(0, "roster is empty"));
    }
    let mut devices: BTreeMap<DeviceId, DeviceRecord> = BTreeMap::new();
    let mut prev_hash = [0u8; 32];
    let mut pin_matched = pin.is_none();
    for (i, entry) in entries.iter().enumerate() {
        let seq = i as u64;
        if entry.entry_seq != seq {
            return Err(invalid(
                seq,
                format!("entry_seq {} out of order", entry.entry_seq),
            ));
        }
        if entry.user_id != user_id {
            return Err(invalid(seq, "entry belongs to another user"));
        }
        if !bool::from(entry.prev_entry_hash.ct_eq(&prev_hash)) {
            return Err(invalid(seq, "prev_entry_hash does not match the chain"));
        }
        let signer_key = match entry.signer {
            RosterSigner::Root => root,
            RosterSigner::Device(d) => {
                if seq == 0 {
                    return Err(invalid(seq, "genesis entry must be signed by the root key"));
                }
                let rec = devices
                    .get(&d)
                    .ok_or_else(|| invalid(seq, format!("signer device {d} is not enrolled")))?;
                if rec.revoked_at_epoch.is_some() {
                    return Err(invalid(seq, format!("signer device {d} is revoked")));
                }
                VerifyingKey::from_bytes(&rec.sign_pub)
                    .map_err(|e| invalid(seq, format!("signer key: {e}")))?
            }
        };
        let sig = Signature::from_bytes(&entry.signature);
        signer_key
            .verify_strict(&entry.signing_bytes()?, &sig)
            .map_err(|_| invalid(seq, "signature does not verify"))?;
        match entry.action {
            RosterAction::Add => {
                if devices.contains_key(&entry.device_id) {
                    return Err(invalid(seq, "device id already enrolled"));
                }
                VerifyingKey::from_bytes(&entry.sign_pub)
                    .map_err(|e| invalid(seq, format!("device signing key: {e}")))?;
                devices.insert(
                    entry.device_id,
                    DeviceRecord {
                        device_id: entry.device_id,
                        sign_pub: entry.sign_pub,
                        kem_pub: entry.kem_pub,
                        added_entry_seq: seq,
                        added_at_epoch: entry.epoch,
                        revoked_at_epoch: None,
                    },
                );
            }
            RosterAction::Revoke => {
                if seq == 0 {
                    return Err(invalid(seq, "genesis entry must be ADD"));
                }
                let rec = devices
                    .get_mut(&entry.device_id)
                    .ok_or_else(|| invalid(seq, "revoking an unknown device"))?;
                if rec.revoked_at_epoch.is_some() {
                    return Err(invalid(seq, "device already revoked"));
                }
                if rec.sign_pub != entry.sign_pub || rec.kem_pub != entry.kem_pub {
                    return Err(invalid(seq, "revoke keys do not match the enrolled device"));
                }
                rec.revoked_at_epoch = Some(entry.epoch);
            }
        }
        prev_hash = entry.hash()?;
        if let Some(p) = pin {
            if p.entry_seq == seq {
                if !bool::from(p.entry_hash.ct_eq(&prev_hash)) {
                    return Err(invalid(seq, "roster diverges from the pinned head"));
                }
                pin_matched = true;
            }
        }
    }
    if !pin_matched {
        return Err(invalid(
            entries.len() as u64,
            "roster is shorter than the pinned head (truncated)",
        ));
    }
    Ok(VerifiedRoster {
        user_id: user_id.to_string(),
        devices,
        head: RosterPin {
            entry_seq: (entries.len() - 1) as u64,
            entry_hash: prev_hash,
        },
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) struct TestDevice {
        pub id: DeviceId,
        pub sign: SigningKey,
        pub kem_pub: [u8; 32],
    }

    pub(crate) fn device(b: u8) -> TestDevice {
        TestDevice {
            id: DeviceId([b; 16]),
            sign: SigningKey::from_bytes(&[b; 32]),
            kem_pub: [b ^ 0x55; 32],
        }
    }

    pub(crate) fn root() -> SigningKey {
        SigningKey::from_bytes(&[0x42; 32])
    }

    /// Root enrolls A, A enrolls B.
    pub(crate) fn two_device_roster(user: &str) -> (Vec<RosterEntry>, TestDevice, TestDevice) {
        let root = root();
        let a = device(1);
        let b = device(2);
        let e0 = RosterEntry::sign_next(
            user,
            None,
            RosterAction::Add,
            a.id,
            a.sign.verifying_key().to_bytes(),
            a.kem_pub,
            1,
            RosterSigner::Root,
            &root,
        )
        .unwrap();
        let e1 = RosterEntry::sign_next(
            user,
            Some(&e0),
            RosterAction::Add,
            b.id,
            b.sign.verifying_key().to_bytes(),
            b.kem_pub,
            1,
            RosterSigner::Device(a.id),
            &a.sign,
        )
        .unwrap();
        (vec![e0, e1], a, b)
    }

    #[test]
    fn valid_roster_verifies() {
        let (entries, a, b) = two_device_roster("u");
        let r =
            verify_roster_chain("u", &root().verifying_key().to_bytes(), &entries, None).unwrap();
        assert_eq!(r.devices.len(), 2);
        assert!(r.authorized_device(&a.id, 1).is_ok());
        assert!(r.authorized_device(&b.id, 1).is_ok());
        assert_eq!(r.head.entry_seq, 1);
        // JSON round-trip (the binding's wire shape).
        let json = serde_json::to_value(&entries).unwrap();
        let back: Vec<RosterEntry> = serde_json::from_value(json).unwrap();
        assert_eq!(back, entries);
    }

    #[test]
    fn ghost_device_signed_by_unenrolled_key_is_rejected() {
        let (mut entries, _, _) = two_device_roster("u");
        let ghost = device(9);
        // A compromised relay appends a device signed by a key it controls,
        // claiming to be the root.
        let forged = RosterEntry::sign_next(
            "u",
            entries.last(),
            RosterAction::Add,
            ghost.id,
            ghost.sign.verifying_key().to_bytes(),
            ghost.kem_pub,
            1,
            RosterSigner::Root,
            &ghost.sign,
        )
        .unwrap();
        entries.push(forged);
        let root_pub = root().verifying_key().to_bytes();
        let err = verify_roster_chain("u", &root_pub, &entries, None).unwrap_err();
        assert_eq!(err.code(), "RosterInvalid");
        assert!(err.to_string().contains("signature"), "{err}");

        // ... or signed "by" an unenrolled device.
        let (mut entries, _, _) = two_device_roster("u");
        let forged = RosterEntry::sign_next(
            "u",
            entries.last(),
            RosterAction::Add,
            ghost.id,
            ghost.sign.verifying_key().to_bytes(),
            ghost.kem_pub,
            1,
            RosterSigner::Device(ghost.id),
            &ghost.sign,
        )
        .unwrap();
        entries.push(forged);
        let err = verify_roster_chain("u", &root_pub, &entries, None).unwrap_err();
        assert!(err.to_string().contains("not enrolled"), "{err}");
    }

    #[test]
    fn tampering_reordering_and_cross_user_are_rejected() {
        let root_pub = root().verifying_key().to_bytes();
        let (entries, _, _) = two_device_roster("u");

        let mut swapped_key = entries.clone();
        swapped_key[1].kem_pub = [0xee; 32]; // swap in the relay's KEM key
        assert!(verify_roster_chain("u", &root_pub, &swapped_key, None).is_err());

        let reordered = vec![entries[1].clone(), entries[0].clone()];
        assert!(verify_roster_chain("u", &root_pub, &reordered, None).is_err());

        assert!(verify_roster_chain("other-user", &root_pub, &entries, None).is_err());

        let mut dropped = entries.clone();
        dropped.remove(0);
        assert!(verify_roster_chain("u", &root_pub, &dropped, None).is_err());
    }

    #[test]
    fn revocation_and_truncation_pin() {
        let root_pub = root().verifying_key().to_bytes();
        let (mut entries, a, b) = two_device_roster("u");
        let revoke = RosterEntry::sign_next(
            "u",
            entries.last(),
            RosterAction::Revoke,
            b.id,
            b.sign.verifying_key().to_bytes(),
            b.kem_pub,
            2,
            RosterSigner::Device(a.id),
            &a.sign,
        )
        .unwrap();
        entries.push(revoke);
        let r = verify_roster_chain("u", &root_pub, &entries, None).unwrap();
        assert!(
            r.authorized_device(&b.id, 1).is_ok(),
            "pre-revocation epoch"
        );
        assert_eq!(
            r.authorized_device(&b.id, 2).unwrap_err().code(),
            "RevokedDevice"
        );
        assert_eq!(r.active_devices(2).len(), 1);

        // A revoked device cannot sign new entries.
        let c = device(3);
        let mut more = entries.clone();
        more.push(
            RosterEntry::sign_next(
                "u",
                entries.last(),
                RosterAction::Add,
                c.id,
                c.sign.verifying_key().to_bytes(),
                c.kem_pub,
                2,
                RosterSigner::Device(b.id),
                &b.sign,
            )
            .unwrap(),
        );
        assert!(verify_roster_chain("u", &root_pub, &more, None).is_err());

        // A relay that truncates the REVOKE is caught by the pinned head.
        let pin = r.head;
        let truncated = &entries[..2];
        let err = verify_roster_chain("u", &root_pub, truncated, Some(&pin)).unwrap_err();
        assert!(err.to_string().contains("truncated"), "{err}");
        assert!(verify_roster_chain("u", &root_pub, &entries, Some(&pin)).is_ok());
    }

    #[test]
    fn device_is_not_authorized_before_its_enrollment_epoch() {
        let root_pub = root().verifying_key().to_bytes();
        let (mut entries, a, _) = two_device_roster("u");
        // A enrolls C at epoch 5.
        let c = device(3);
        entries.push(
            RosterEntry::sign_next(
                "u",
                entries.last(),
                RosterAction::Add,
                c.id,
                c.sign.verifying_key().to_bytes(),
                c.kem_pub,
                5,
                RosterSigner::Device(a.id),
                &a.sign,
            )
            .unwrap(),
        );
        let r = verify_roster_chain("u", &root_pub, &entries, None).unwrap();

        // C cannot author envelopes for an epoch before it was enrolled ...
        for epoch in [0, 1, 4] {
            assert_eq!(
                r.authorized_device(&c.id, epoch).unwrap_err().code(),
                "UnknownDevice",
                "epoch {epoch}"
            );
        }
        assert!(r.authorized_device(&c.id, 5).is_ok());
        assert!(r.authorized_device(&c.id, 6).is_ok());

        // ... and does not receive earlier epoch keys.
        let ids = |epoch| {
            r.active_devices(epoch)
                .iter()
                .map(|d| d.device_id)
                .collect::<Vec<_>>()
        };
        assert!(!ids(4).contains(&c.id));
        assert_eq!(ids(4).len(), 2);
        assert!(ids(5).contains(&c.id));
        assert_eq!(ids(5).len(), 3);
        // A and B (enrolled at epoch 1) are not authorized for epoch 0.
        assert!(ids(0).is_empty());
    }
}
