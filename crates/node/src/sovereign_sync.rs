// SPDX-License-Identifier: MIT
//! Node bindings for Sovereign Memory sync (`ditto_harness::sync`):
//! `dse1` envelopes, device roster, CRDT merge, and Path B Shamir/HPKE.
//!
//! Byte strings (keys, namespace ids, envelopes, chain state) cross as
//! `Buffer`s; ops, HLCs and roster entries cross as JSON objects in the
//! harness's camelCase serde shape. Errors carry the stable sync error code
//! as their message prefix (`"SyncChainGap: ..."`, `"UnknownDevice: ..."`).
//!
//! Secret material (signing keys, epoch keys, chain state, shares) passes
//! through these calls only; storing it in the OS keystore is the caller's
//! job.

use ed25519_dalek::SigningKey;
use napi::bindgen_prelude::{Buffer, Result};
use napi_derive::napi;
use serde_json::Value;
use zeroize::Zeroizing;

use ditto_harness::sync::crdt::{merge_sync_ops, CrdtState, SyncOp};
use ditto_harness::sync::envelope::{
    namespace_id, open_batch, seal_batch, ChainContext, ChainState, OpKind,
};
use ditto_harness::sync::hlc::{DeviceId, Hlc};
use ditto_harness::sync::ids::{memory_pair_row_id, subject_row_id};
use ditto_harness::sync::mpc::{
    check_snp_report_binding, combine_shares, derive_broker_keypair, open_sealed_share, seal_share,
    split_secret, SealedShare, Share, ShareContext,
};
use ditto_harness::sync::roster::{
    verify_roster_chain, RosterAction, RosterEntry, RosterPin, RosterSigner,
};
use ditto_harness::sync::{fill_random_bytes, to_array, SyncError, SyncTable};

use crate::{js_err, to_json};

fn sync_err(err: SyncError) -> napi::Error {
    js_err(err)
}

fn arr<const N: usize>(field: &str, b: &[u8]) -> Result<[u8; N]> {
    to_array::<N>(b).map_err(|_| js_err(format!("{field} must be {N} bytes, got {}", b.len())))
}

fn parse_device(field: &str, s: &str) -> Result<DeviceId> {
    s.parse()
        .map_err(|e: SyncError| js_err(format!("{field}: {e}")))
}

fn from_json<T: serde::de::DeserializeOwned>(field: &str, v: Value) -> Result<T> {
    serde_json::from_value(v).map_err(|e| js_err(format!("{field}: {e}")))
}

fn parse_ops(ops: Vec<Value>) -> Result<Vec<SyncOp>> {
    ops.into_iter()
        .enumerate()
        .map(|(i, v)| from_json(&format!("ops[{i}]"), v))
        .collect()
}

fn signing_key(b: &[u8]) -> Result<SigningKey> {
    let seed = Zeroizing::new(arr::<32>("signingKey", b)?);
    Ok(SigningKey::from_bytes(&seed))
}

/// Fresh device key material for enrollment. Store the private halves in
/// the OS keystore; publish `deviceId`, `signPublicKey` and `kemPublicKey`
/// in a roster entry.
#[napi(object)]
pub struct SyncDeviceKeys {
    /// 32 hex chars.
    pub device_id: String,
    /// Ed25519 seed (secret).
    pub signing_key: Buffer,
    pub sign_public_key: Buffer,
    /// X25519 private key (secret).
    pub kem_private_key: Buffer,
    pub kem_public_key: Buffer,
}

/// Generates a device id, an Ed25519 signing key, and an X25519 KEM key.
#[napi]
pub fn generate_sync_device_keys() -> SyncDeviceKeys {
    let mut seed = Zeroizing::new([0u8; 32]);
    fill_random_bytes(seed.as_mut());
    let sk = SigningKey::from_bytes(&seed);
    let mut ikm = Zeroizing::new([0u8; 32]);
    fill_random_bytes(ikm.as_mut());
    let (kem_sk, kem_pk) = derive_broker_keypair(ikm.as_ref());
    SyncDeviceKeys {
        device_id: DeviceId::random().to_hex(),
        signing_key: Buffer::from(seed.to_vec()),
        sign_public_key: Buffer::from(sk.verifying_key().to_bytes().to_vec()),
        kem_private_key: Buffer::from(kem_sk.to_vec()),
        kem_public_key: Buffer::from(kem_pk.to_vec()),
    }
}

/// Ed25519 public key for a 32-byte signing seed (e.g. the root identity
/// key the client derives from its local root key).
#[napi]
pub fn sync_signing_public_key(signing_key: Buffer) -> Result<Buffer> {
    Ok(Buffer::from(
        self::signing_key(&signing_key)?
            .verifying_key()
            .to_bytes()
            .to_vec(),
    ))
}

/// `namespace_id = HMAC-SHA256(metaKey, kgId)` (32 bytes).
#[napi]
pub fn derive_namespace_id(meta_key: Buffer, kg_id: String) -> Result<Buffer> {
    let key = Zeroizing::new(arr::<32>("metaKey", &meta_key)?);
    Ok(Buffer::from(namespace_id(&key, &kg_id).to_vec()))
}

/// Deterministic `memory_pairs.id` (UUIDv5 over `userId \0 firestorePairId`).
#[napi]
pub fn sync_memory_pair_row_id(user_id: String, firestore_pair_id: String) -> String {
    memory_pair_row_id(&user_id, &firestore_pair_id)
}

/// Deterministic `subjects.id` (UUIDv5 over `userId \0 kgId \0 canonical(subjectText)`).
#[napi]
pub fn sync_subject_row_id(user_id: String, kg_id: String, subject_text: String) -> String {
    subject_row_id(&user_id, &kg_id, &subject_text)
}

/// Input for [`sign_roster_entry`].
#[napi(object)]
pub struct SignRosterEntryInput {
    pub user_id: String,
    /// The current roster head entry (omit for the genesis entry).
    pub prev: Option<Value>,
    /// `"ADD"` or `"REVOKE"`.
    pub action: String,
    pub device_id: String,
    pub sign_public_key: Buffer,
    pub kem_public_key: Buffer,
    pub epoch: u32,
    /// `"root"`, or the hex device id of the active signing device.
    pub signer: String,
    /// Ed25519 seed of the signer (root identity key or device key).
    pub signer_key: Buffer,
}

/// Builds and signs the next roster entry; returns its JSON form.
#[napi]
pub fn sign_roster_entry(input: SignRosterEntryInput) -> Result<Value> {
    let prev: Option<RosterEntry> = input.prev.map(|v| from_json("prev", v)).transpose()?;
    let action = match input.action.as_str() {
        "ADD" | "add" => RosterAction::Add,
        "REVOKE" | "revoke" => RosterAction::Revoke,
        other => {
            return Err(js_err(format!(
                "action must be ADD or REVOKE, got {other:?}"
            )))
        }
    };
    let signer = if input.signer == "root" {
        RosterSigner::Root
    } else {
        RosterSigner::Device(parse_device("signer", &input.signer)?)
    };
    let entry = RosterEntry::sign_next(
        &input.user_id,
        prev.as_ref(),
        action,
        parse_device("deviceId", &input.device_id)?,
        arr("signPublicKey", &input.sign_public_key)?,
        arr("kemPublicKey", &input.kem_public_key)?,
        input.epoch,
        signer,
        &signing_key(&input.signer_key)?,
    )
    .map_err(sync_err)?;
    to_json(&entry)
}

fn verify_roster(
    user_id: &str,
    root_public_key: &[u8],
    entries: Vec<Value>,
    pin: Option<Value>,
) -> Result<ditto_harness::sync::VerifiedRoster> {
    let entries: Vec<RosterEntry> = entries
        .into_iter()
        .enumerate()
        .map(|(i, v)| from_json(&format!("roster[{i}]"), v))
        .collect::<Result<_>>()?;
    let pin: Option<RosterPin> = pin.map(|v| from_json("pin", v)).transpose()?;
    verify_roster_chain(
        user_id,
        &arr("rootPublicKey", root_public_key)?,
        &entries,
        pin.as_ref(),
    )
    .map_err(sync_err)
}

/// Verifies the signed append-only device roster from genesis. Returns
/// `{ userId, devices: { [deviceId]: {...} }, head: { entrySeq, entryHash } }`;
/// persist `head` and pass it back as `pin` to detect truncation. Throws
/// `RosterInvalid: ...` on any ghost, forged, reordered or truncated entry.
#[napi(js_name = "verifyRosterChain")]
pub fn verify_roster_chain_js(
    user_id: String,
    root_public_key: Buffer,
    entries: Vec<Value>,
    pin: Option<Value>,
) -> Result<Value> {
    to_json(&verify_roster(&user_id, &root_public_key, entries, pin)?)
}

/// Input for [`seal_sync_batch`].
#[napi(object)]
pub struct SealSyncBatchInput {
    pub user_id: String,
    /// 32-byte opaque namespace id ([`derive_namespace_id`]).
    pub namespace_id: Buffer,
    pub epoch: u32,
    /// Sending device id (hex).
    pub device_id: String,
    /// Device Ed25519 seed.
    pub signing_key: Buffer,
    /// `EK[ns, epoch]`; required for the first envelope of a chain.
    pub epoch_key: Option<Buffer>,
    /// Sender chain state returned by the previous call.
    pub chain_state: Option<Buffer>,
    /// `"memory_pairs"`, `"subjects"`, `"subject_memory_pair_links"`, or
    /// `"tombstones"`.
    pub table: String,
    /// `"delta_batch"` (default) or `"tombstone"`.
    pub op_kind: Option<String>,
    /// Batch HLC `{ physicalMs, logical, deviceId }`.
    pub hlc: Value,
    pub ops: Vec<Value>,
}

/// Result of [`seal_sync_batch`].
#[napi(object)]
pub struct SealSyncBatchResult {
    /// Canonical CBOR `dse1` envelope for the relay.
    pub envelope: Buffer,
    pub envelope_hash: Buffer,
    pub seq: i64,
    /// Updated sender chain state (secret; persist it, discard the old one).
    pub chain_state: Buffer,
}

fn parse_op_kind(raw: Option<&str>) -> Result<OpKind> {
    match raw.unwrap_or("delta_batch") {
        "delta_batch" => Ok(OpKind::DeltaBatch),
        "tombstone" => Ok(OpKind::Tombstone),
        other => Err(js_err(format!(
            "opKind must be \"delta_batch\" or \"tombstone\", got {other:?}"
        ))),
    }
}

fn load_chain(
    chain_state: Option<&[u8]>,
    epoch_key: Option<&[u8]>,
    ctx: ChainContext,
) -> Result<ChainState> {
    match (chain_state, epoch_key) {
        (Some(bytes), _) => {
            let state = ChainState::from_bytes(bytes).map_err(sync_err)?;
            if state.ctx != ctx {
                return Err(sync_err(SyncError::ContextMismatch(
                    "chainState belongs to another (user, namespace, epoch, device)".to_string(),
                )));
            }
            Ok(state)
        }
        (None, Some(ek)) => {
            let ek = Zeroizing::new(arr::<32>("epochKey", ek)?);
            ChainState::init(&ek, ctx).map_err(sync_err)
        }
        (None, None) => Err(js_err("either chainState or epochKey is required")),
    }
}

/// Seals a batch of sync ops into the next `dse1` envelope of this device's
/// chain (zstd + bucket padding, ratcheted AES-256-GCM, Ed25519 signature,
/// `prev_env_hash` chaining).
#[napi]
pub fn seal_sync_batch(input: SealSyncBatchInput) -> Result<SealSyncBatchResult> {
    let ctx = ChainContext {
        user_id: input.user_id,
        namespace_id: arr("namespaceId", &input.namespace_id)?,
        epoch: input.epoch,
        device_id: parse_device("deviceId", &input.device_id)?,
    };
    let mut state = load_chain(
        input.chain_state.as_deref(),
        input.epoch_key.as_deref(),
        ctx,
    )?;
    let table: SyncTable = input.table.parse().map_err(sync_err)?;
    let hlc: Hlc = from_json("hlc", input.hlc)?;
    let ops = parse_ops(input.ops)?;
    let env = seal_batch(
        &mut state,
        &signing_key(&input.signing_key)?,
        table,
        parse_op_kind(input.op_kind.as_deref())?,
        hlc,
        &ops,
    )
    .map_err(sync_err)?;
    Ok(SealSyncBatchResult {
        envelope: Buffer::from(env.to_cbor().map_err(sync_err)?),
        envelope_hash: Buffer::from(env.hash().map_err(sync_err)?.to_vec()),
        seq: env.header.seq as i64,
        chain_state: Buffer::from(state.to_bytes().map_err(sync_err)?.to_vec()),
    })
}

/// Input for [`open_sync_batch`].
#[napi(object)]
pub struct OpenSyncBatchInput {
    pub envelope: Buffer,
    /// Authenticated user; the envelope must be for this user.
    pub user_id: String,
    pub namespace_id: Buffer,
    pub epoch: u32,
    /// Sending device id (hex): selects the receiver chain.
    pub device_id: String,
    /// `EK[ns, epoch]`; required for the first envelope of a chain.
    pub epoch_key: Option<Buffer>,
    /// Receiver chain state for this sender from the previous call.
    pub chain_state: Option<Buffer>,
    /// Root identity Ed25519 public key (trust anchor for the roster).
    pub root_public_key: Buffer,
    /// Full roster chain (JSON entries from genesis).
    pub roster: Vec<Value>,
    /// Previously verified roster head `{ entrySeq, entryHash }`.
    pub roster_pin: Option<Value>,
}

/// Result of [`open_sync_batch`].
#[napi(object)]
pub struct OpenSyncBatchResult {
    pub seq: i64,
    pub table: String,
    pub op_kind: String,
    pub hlc: Value,
    pub ops: Vec<Value>,
    pub envelope_hash: Buffer,
    /// Updated receiver chain state (secret; persist it).
    pub chain_state: Buffer,
}

/// Verifies (roster, signature, chain order, AEAD, padding, `prev_env_hash`)
/// and decrypts the next envelope from one sender. Throws with a stable code
/// prefix: `SyncChainGap`, `SyncReplay`, `UnknownDevice`, `RevokedDevice`,
/// `BadSignature`, `AeadFailure`, `ContextMismatch`, `RosterInvalid`, ...
#[napi]
pub fn open_sync_batch(input: OpenSyncBatchInput) -> Result<OpenSyncBatchResult> {
    let roster = verify_roster(
        &input.user_id,
        &input.root_public_key,
        input.roster,
        input.roster_pin,
    )?;
    let ctx = ChainContext {
        user_id: input.user_id,
        namespace_id: arr("namespaceId", &input.namespace_id)?,
        epoch: input.epoch,
        device_id: parse_device("deviceId", &input.device_id)?,
    };
    let mut state = load_chain(
        input.chain_state.as_deref(),
        input.epoch_key.as_deref(),
        ctx,
    )?;
    let opened = open_batch(&mut state, &roster, &input.envelope).map_err(sync_err)?;
    Ok(OpenSyncBatchResult {
        seq: opened.header.seq as i64,
        table: opened.header.table.as_str().to_string(),
        op_kind: match opened.header.op_kind {
            OpKind::DeltaBatch => "delta_batch",
            OpKind::Tombstone => "tombstone",
            OpKind::SnapshotChunk => "snapshot_chunk",
            OpKind::EpochRotate => "epoch_rotate",
        }
        .to_string(),
        hlc: to_json(&opened.hlc)?,
        ops: opened.ops.iter().map(to_json).collect::<Result<Vec<_>>>()?,
        envelope_hash: Buffer::from(opened.envelope_hash.to_vec()),
        chain_state: Buffer::from(state.to_bytes().map_err(sync_err)?.to_vec()),
    })
}

/// Result of `mergeSyncOps`.
#[napi(object)]
pub struct MergeSyncOpsResult {
    /// Full CRDT replica state (pass back as `state` next time).
    pub state: Value,
    /// Visible rows `{ memoryPairs, subjects, links }`.
    pub view: Value,
}

/// Deterministically merges ops into a CRDT replica (LWW-Element-Set for
/// memory pairs and subjects, LWW-2P-Set for links). Pure: no database.
#[napi(js_name = "mergeSyncOps")]
pub fn merge_sync_ops_js(state: Option<Value>, ops: Vec<Value>) -> Result<MergeSyncOpsResult> {
    let state: Option<CrdtState> = state.map(|v| from_json("state", v)).transpose()?;
    let merged = merge_sync_ops(state, &parse_ops(ops)?).map_err(sync_err)?;
    Ok(MergeSyncOpsResult {
        view: to_json(&merged.view())?,
        state: to_json(&merged)?,
    })
}

/// One Shamir share.
#[napi(object)]
pub struct MpcShare {
    pub set_id: Buffer,
    pub index: u32,
    pub threshold: u32,
    /// Secret share bytes.
    pub data: Buffer,
}

fn share_from_js(s: &MpcShare) -> Result<Share> {
    let small = |field: &str, v: u32| {
        u8::try_from(v).map_err(|_| js_err(format!("{field} {v} out of range")))
    };
    Ok(Share {
        set_id: arr("setId", &s.set_id)?,
        index: small("index", s.index)?,
        threshold: small("threshold", s.threshold)?,
        data: s.data.to_vec(),
    })
}

fn share_to_js(s: &Share) -> MpcShare {
    MpcShare {
        set_id: Buffer::from(s.set_id.to_vec()),
        index: s.index as u32,
        threshold: s.threshold as u32,
        data: Buffer::from(s.data.clone()),
    }
}

/// Splits `secret` into `total` GF(256) Shamir shares, any `threshold` of
/// which recover it (`2 <= threshold <= total <= 16`).
#[napi]
pub fn split_mpc_shares(secret: Buffer, threshold: u32, total: u32) -> Result<Vec<MpcShare>> {
    let t = u8::try_from(threshold).map_err(|_| js_err("threshold out of range"))?;
    let n = u8::try_from(total).map_err(|_| js_err("total out of range"))?;
    let shares = split_secret(&secret, t, n).map_err(sync_err)?;
    Ok(shares.iter().map(share_to_js).collect())
}

/// Recovers the secret from at least `threshold` shares of one split.
/// Throws on fewer than `threshold` shares.
#[napi]
pub fn combine_mpc_shares(shares: Vec<MpcShare>) -> Result<Buffer> {
    let shares: Vec<Share> = shares.iter().map(share_from_js).collect::<Result<_>>()?;
    let secret = combine_shares(&shares).map_err(sync_err)?;
    Ok(Buffer::from(secret.to_vec()))
}

/// Binding context for sealed shares.
#[napi(object)]
pub struct MpcShareContext {
    pub user_id: String,
    pub purpose: String,
    pub broker_id: String,
}

impl From<&MpcShareContext> for ShareContext {
    fn from(c: &MpcShareContext) -> Self {
        ShareContext {
            user_id: c.user_id.clone(),
            purpose: c.purpose.clone(),
            broker_id: c.broker_id.clone(),
        }
    }
}

/// A share HPKE-sealed to one broker.
#[napi(object)]
pub struct SealedMpcShare {
    pub broker_id: String,
    pub set_id: Buffer,
    pub index: u32,
    pub threshold: u32,
    pub enc: Buffer,
    pub ciphertext: Buffer,
}

/// HPKE-seals a share to a broker's X25519 public key (RFC 9180 base mode,
/// DHKEM(X25519, HKDF-SHA256) / HKDF-SHA256 / AES-256-GCM).
#[napi]
pub fn seal_mpc_share(
    share: MpcShare,
    broker_public_key: Buffer,
    context: MpcShareContext,
) -> Result<SealedMpcShare> {
    let sealed = seal_share(
        &share_from_js(&share)?,
        &arr("brokerPublicKey", &broker_public_key)?,
        &(&context).into(),
    )
    .map_err(sync_err)?;
    Ok(SealedMpcShare {
        broker_id: sealed.broker_id,
        set_id: Buffer::from(sealed.set_id.to_vec()),
        index: sealed.index as u32,
        threshold: sealed.threshold as u32,
        enc: Buffer::from(sealed.enc.to_vec()),
        ciphertext: Buffer::from(sealed.ciphertext),
    })
}

/// Opens a sealed share with the broker's X25519 private key.
#[napi]
pub fn open_mpc_share(
    sealed: SealedMpcShare,
    broker_private_key: Buffer,
    context: MpcShareContext,
) -> Result<MpcShare> {
    let small = |field: &str, v: u32| {
        u8::try_from(v).map_err(|_| js_err(format!("{field} {v} out of range")))
    };
    let sealed = SealedShare {
        broker_id: sealed.broker_id,
        set_id: arr("setId", &sealed.set_id)?,
        index: small("index", sealed.index)?,
        threshold: small("threshold", sealed.threshold)?,
        enc: arr("enc", &sealed.enc)?,
        ciphertext: sealed.ciphertext.to_vec(),
    };
    let sk = Zeroizing::new(arr::<32>("brokerPrivateKey", &broker_private_key)?);
    let share = open_sealed_share(&sealed, &sk, &(&context).into()).map_err(sync_err)?;
    Ok(share_to_js(&share))
}

/// Fields of an accepted SEV-SNP report.
#[napi(object)]
pub struct SnpReportCheck {
    pub version: u32,
    pub measurement: Buffer,
    pub report_data: Buffer,
}

/// Checks an SEV-SNP attestation report's launch measurement against an
/// allowlist, rejects debug policy, and requires `REPORT_DATA` to bind the
/// broker HPKE key (and `nonce`, when given). Does NOT verify the report
/// signature or AMD certificate chain; verify those first.
#[napi]
pub fn check_snp_report(
    report: Buffer,
    allowed_measurements: Vec<Buffer>,
    broker_public_key: Buffer,
    nonce: Option<Buffer>,
) -> Result<SnpReportCheck> {
    let allowed: Vec<[u8; 48]> = allowed_measurements
        .iter()
        .map(|m| arr::<48>("allowedMeasurements[]", m))
        .collect::<Result<_>>()?;
    let nonce = nonce.map(|n| arr::<32>("nonce", &n)).transpose()?;
    let fields = check_snp_report_binding(
        &report,
        &allowed,
        &arr("brokerPublicKey", &broker_public_key)?,
        nonce.as_ref(),
    )
    .map_err(sync_err)?;
    Ok(SnpReportCheck {
        version: fields.version,
        measurement: Buffer::from(fields.measurement.to_vec()),
        report_data: Buffer::from(fields.report_data.to_vec()),
    })
}
