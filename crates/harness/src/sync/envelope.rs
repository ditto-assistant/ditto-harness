// SPDX-License-Identifier: MIT
//! `dse1` client-side sync envelopes.
//!
//! Sealing a batch of [`SyncOp`]s:
//!
//! 1. Inner payload `{0: hlc, 1: prev_env_hash, 2: schema_version, 3: ops}`
//!    is CBOR-encoded, zstd-compressed (level 3), and padded with ISO/IEC
//!    7816-4 (`0x80 0x00 ...`) to a power-of-two bucket between 256 B and
//!    1 MiB, so ciphertext length reveals only the bucket.
//! 2. The device's sender ratchet yields a single-use message key:
//!    `CK_0 = HKDF-Expand(EK, "ditto-sync-chain-v1" || ctx)`,
//!    `MK_i = HKDF-Expand(CK_i, "dse1-msg")`,
//!    `CK_{i+1} = HKDF-Expand(CK_i, "dse1-step")`; `CK_i`/`MK_i` are
//!    zeroized after use (forward secrecy within an epoch).
//! 3. AES-256-GCM with `MK_seq`, a fresh 96-bit CSPRNG nonce, and the
//!    canonical length-prefixed NUL-delimited AAD over
//!    `magic, user_id, namespace_id, device_id, table, epoch, seq, op_kind,
//!    cipher_suite`.
//! 4. `device_sig = Ed25519(SHA-256("dse1-sig" || 0x00 || AAD || nonce ||
//!    ciphertext))`.
//!
//! Opening verifies, in order: expected context, roster authorization (no
//! ghost or revoked devices), `device_sig`, the sequence number (gaps and
//! reorders are [`SyncError::SyncChainGap`]), AEAD, padding, decompression
//! bounds, the inner `prev_env_hash` link, and that every op belongs to the
//! envelope's user, table and sending device (op HLCs carry the sender's
//! id). Only then does the receiver chain advance.

use aes_gcm::aead::{Aead, KeyInit, Payload};
use aes_gcm::{Aes256Gcm, Nonce};
use ciborium::value::{Integer, Value};
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use hkdf::Hkdf;
use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use zeroize::{Zeroize, Zeroizing};

use super::crdt::SyncOp;
use super::hlc::{DeviceId, Hlc};
use super::roster::VerifiedRoster;
use super::{fill_random, put_lp16, to_array, SyncError, SyncResult, SyncTable};

/// Envelope magic.
pub const MAGIC: &[u8; 4] = b"dse1";
/// Wire format version.
pub const VERSION: u16 = 1;
/// `cipher_suite` value for AES-256-GCM.
pub const CIPHER_SUITE_AES_256_GCM: u8 = 1;
/// Inner payload schema version.
pub const INNER_SCHEMA_VERSION: u16 = 1;
/// Smallest padding bucket.
pub const MIN_BUCKET: usize = 256;
/// Largest padding bucket (and maximum padded plaintext).
pub const MAX_BUCKET: usize = 1 << 20;
/// Decompression ceiling for one envelope's inner payload.
pub const MAX_DECOMPRESSED: usize = 16 << 20;
/// Largest accepted wire envelope (max bucket + tag + header slack).
pub const MAX_WIRE: usize = MAX_BUCKET + 16 + 4096;
const ZSTD_LEVEL: i32 = 3;
const GCM_TAG_LEN: usize = 16;

/// Envelope `op_kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpKind {
    DeltaBatch = 1,
    Tombstone = 2,
    SnapshotChunk = 3,
    EpochRotate = 4,
}

impl OpKind {
    pub fn from_u8(v: u8) -> SyncResult<OpKind> {
        Ok(match v {
            1 => OpKind::DeltaBatch,
            2 => OpKind::Tombstone,
            3 => OpKind::SnapshotChunk,
            4 => OpKind::EpochRotate,
            other => return Err(SyncError::Malformed(format!("unknown op_kind {other}"))),
        })
    }
}

/// Derives the opaque `namespace_id = HMAC-SHA256(MetaKey, kg_id)`.
pub fn namespace_id(meta_key: &[u8; 32], kg_id: &str) -> [u8; 32] {
    let mut mac =
        <Hmac<Sha256> as Mac>::new_from_slice(meta_key).expect("HMAC accepts 32-byte keys");
    mac.update(kg_id.as_bytes());
    mac.finalize().into_bytes().into()
}

/// Outer routing header. Every field is authenticated as AAD.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnvelopeHeader {
    pub version: u16,
    pub cipher_suite: u8,
    pub user_id: String,
    pub namespace_id: [u8; 32],
    pub epoch: u32,
    pub device_id: DeviceId,
    pub seq: u64,
    pub table: SyncTable,
    pub op_kind: OpKind,
}

impl EnvelopeHeader {
    /// Canonical AAD (RFC section 4.1).
    pub fn aad(&self) -> SyncResult<Vec<u8>> {
        let mut out = Vec::with_capacity(128 + self.user_id.len());
        out.extend_from_slice(MAGIC);
        out.push(0);
        put_lp16(&mut out, self.user_id.as_bytes())?;
        out.push(0);
        put_lp16(&mut out, &self.namespace_id)?;
        out.push(0);
        put_lp16(&mut out, self.device_id.as_bytes())?;
        out.push(0);
        put_lp16(&mut out, self.table.as_str().as_bytes())?;
        out.push(0);
        out.extend_from_slice(&self.epoch.to_be_bytes());
        out.push(0);
        out.extend_from_slice(&self.seq.to_be_bytes());
        out.push(0);
        out.push(self.op_kind as u8);
        out.push(0);
        out.push(self.cipher_suite);
        Ok(out)
    }
}

/// A sealed `dse1` envelope.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Envelope {
    pub header: EnvelopeHeader,
    pub nonce: [u8; 12],
    pub ciphertext: Vec<u8>,
    pub device_sig: [u8; 64],
}

fn int(v: u64) -> Value {
    Value::Integer(Integer::from(v))
}

fn want_u64(v: &Value, field: &str) -> SyncResult<u64> {
    match v {
        Value::Integer(i) => {
            u64::try_from(*i).map_err(|_| SyncError::Malformed(format!("{field}: not a u64")))
        }
        _ => Err(SyncError::Malformed(format!("{field}: expected integer"))),
    }
}

fn want_bytes<'a>(v: &'a Value, field: &str) -> SyncResult<&'a [u8]> {
    match v {
        Value::Bytes(b) => Ok(b),
        _ => Err(SyncError::Malformed(format!("{field}: expected bytes"))),
    }
}

fn want_text<'a>(v: &'a Value, field: &str) -> SyncResult<&'a str> {
    match v {
        Value::Text(t) => Ok(t),
        _ => Err(SyncError::Malformed(format!("{field}: expected text"))),
    }
}

/// Reads a CBOR map whose keys are exactly `0..n` in order.
fn int_keyed_map(v: Value, n: u64, what: &str) -> SyncResult<Vec<Value>> {
    let Value::Map(entries) = v else {
        return Err(SyncError::Malformed(format!("{what}: expected map")));
    };
    if entries.len() as u64 != n {
        return Err(SyncError::Malformed(format!(
            "{what}: expected {n} fields, got {}",
            entries.len()
        )));
    }
    let mut out = Vec::with_capacity(entries.len());
    for (i, (k, val)) in entries.into_iter().enumerate() {
        if want_u64(&k, what)? != i as u64 {
            return Err(SyncError::Malformed(format!(
                "{what}: keys must be 0..{n} in order"
            )));
        }
        out.push(val);
    }
    Ok(out)
}

fn cbor_encode(v: &Value) -> SyncResult<Vec<u8>> {
    let mut out = Vec::new();
    ciborium::into_writer(v, &mut out)
        .map_err(|e| SyncError::Malformed(format!("cbor encode: {e}")))?;
    Ok(out)
}

fn cbor_decode(bytes: &[u8]) -> SyncResult<Value> {
    ciborium::from_reader(bytes).map_err(|e| SyncError::Malformed(format!("cbor decode: {e}")))
}

impl Envelope {
    fn to_value(&self) -> Value {
        let h = &self.header;
        Value::Map(vec![
            (int(0), Value::Bytes(MAGIC.to_vec())),
            (int(1), int(h.version as u64)),
            (int(2), int(h.cipher_suite as u64)),
            (int(3), Value::Text(h.user_id.clone())),
            (int(4), Value::Bytes(h.namespace_id.to_vec())),
            (int(5), int(h.epoch as u64)),
            (int(6), Value::Bytes(h.device_id.as_bytes().to_vec())),
            (int(7), int(h.seq)),
            (int(8), Value::Text(h.table.as_str().to_string())),
            (int(9), int(h.op_kind as u64)),
            (int(10), Value::Bytes(self.nonce.to_vec())),
            (int(11), Value::Bytes(self.ciphertext.clone())),
            (int(12), Value::Bytes(self.device_sig.to_vec())),
        ])
    }

    /// Canonical CBOR wire bytes.
    pub fn to_cbor(&self) -> SyncResult<Vec<u8>> {
        cbor_encode(&self.to_value())
    }

    /// Strictly decodes wire bytes; rejects non-canonical encodings so an
    /// envelope has exactly one byte representation (and one hash).
    pub fn from_cbor(wire: &[u8]) -> SyncResult<Envelope> {
        if wire.len() > MAX_WIRE {
            return Err(SyncError::PayloadTooLarge(format!(
                "envelope is {} bytes, max {MAX_WIRE}",
                wire.len()
            )));
        }
        let f = int_keyed_map(cbor_decode(wire)?, 13, "envelope")?;
        if want_bytes(&f[0], "magic")? != MAGIC {
            return Err(SyncError::Malformed("bad magic".to_string()));
        }
        let version = u16::try_from(want_u64(&f[1], "version")?)
            .map_err(|_| SyncError::Malformed("version".to_string()))?;
        if version != VERSION {
            return Err(SyncError::Malformed(format!(
                "unsupported version {version}"
            )));
        }
        let cipher_suite = u8::try_from(want_u64(&f[2], "cipher_suite")?)
            .map_err(|_| SyncError::Malformed("cipher_suite".to_string()))?;
        if cipher_suite != CIPHER_SUITE_AES_256_GCM {
            return Err(SyncError::Malformed(format!(
                "unsupported cipher_suite {cipher_suite}"
            )));
        }
        let header = EnvelopeHeader {
            version,
            cipher_suite,
            user_id: want_text(&f[3], "user_id")?.to_string(),
            namespace_id: to_array(want_bytes(&f[4], "namespace_id")?)?,
            epoch: u32::try_from(want_u64(&f[5], "epoch")?)
                .map_err(|_| SyncError::Malformed("epoch".to_string()))?,
            device_id: DeviceId(to_array(want_bytes(&f[6], "device_id")?)?),
            seq: want_u64(&f[7], "seq")?,
            table: want_text(&f[8], "table")?
                .parse()
                .map_err(|e: SyncError| SyncError::Malformed(e.to_string()))?,
            op_kind: OpKind::from_u8(
                u8::try_from(want_u64(&f[9], "op_kind")?)
                    .map_err(|_| SyncError::Malformed("op_kind".to_string()))?,
            )?,
        };
        let env = Envelope {
            header,
            nonce: to_array(want_bytes(&f[10], "nonce")?)?,
            ciphertext: want_bytes(&f[11], "ciphertext")?.to_vec(),
            device_sig: to_array(want_bytes(&f[12], "device_sig")?)?,
        };
        if env.to_cbor()? != wire {
            return Err(SyncError::Malformed(
                "non-canonical CBOR encoding".to_string(),
            ));
        }
        Ok(env)
    }

    /// `SHA-256("dse1-env" || 0x00 || canonical wire bytes)`; the value the
    /// next envelope's `prev_env_hash` must carry.
    pub fn hash(&self) -> SyncResult<[u8; 32]> {
        let mut h = Sha256::new();
        h.update(b"dse1-env");
        h.update([0u8]);
        h.update(self.to_cbor()?);
        Ok(h.finalize().into())
    }

    /// The digest `device_sig` signs.
    pub fn signature_digest(
        header: &EnvelopeHeader,
        nonce: &[u8; 12],
        ciphertext: &[u8],
    ) -> SyncResult<[u8; 32]> {
        let mut h = Sha256::new();
        h.update(b"dse1-sig");
        h.update([0u8]);
        h.update(header.aad()?);
        h.update(nonce);
        h.update(ciphertext);
        Ok(h.finalize().into())
    }
}

/// ISO/IEC 7816-4 padding to the smallest power-of-two bucket >= 256 B.
pub fn pad_to_bucket(data: &[u8]) -> SyncResult<Vec<u8>> {
    let needed = data.len() + 1;
    if needed > MAX_BUCKET {
        return Err(SyncError::PayloadTooLarge(format!(
            "compressed payload is {} bytes; max {}",
            data.len(),
            MAX_BUCKET - 1
        )));
    }
    let bucket = needed.next_power_of_two().max(MIN_BUCKET);
    let mut out = Vec::with_capacity(bucket);
    out.extend_from_slice(data);
    out.push(0x80);
    out.resize(bucket, 0);
    Ok(out)
}

/// Removes ISO/IEC 7816-4 padding, requiring a valid bucket size.
pub fn unpad_bucket(padded: &[u8]) -> SyncResult<&[u8]> {
    let len = padded.len();
    if !(MIN_BUCKET..=MAX_BUCKET).contains(&len) || !len.is_power_of_two() {
        return Err(SyncError::Malformed(format!(
            "padded length {len} is not a bucket"
        )));
    }
    let end = padded
        .iter()
        .rposition(|&b| b != 0)
        .ok_or_else(|| SyncError::Malformed("padding marker missing".to_string()))?;
    if padded[end] != 0x80 {
        return Err(SyncError::Malformed("bad padding marker".to_string()));
    }
    Ok(&padded[..end])
}

/// Identifies one sender chain: `(user, namespace, epoch, device)`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChainContext {
    pub user_id: String,
    #[serde(with = "super::hex_array")]
    pub namespace_id: [u8; 32],
    pub epoch: u32,
    pub device_id: DeviceId,
}

/// `(MK_i, CK_{i+1})`.
type StepKeys = (Zeroizing<[u8; 32]>, Zeroizing<[u8; 32]>);

/// Sender or receiver ratchet state for one chain. Persist it (it holds
/// `CK_next`) in the device's protected key store between calls.
#[derive(Clone, PartialEq, Eq)]
pub struct ChainState {
    pub ctx: ChainContext,
    /// Sequence number of the next envelope.
    pub next_seq: u64,
    /// Hash of the last envelope in the chain (zeros before `seq == 0`).
    pub last_hash: [u8; 32],
    chain_key: Zeroizing<[u8; 32]>,
}

impl std::fmt::Debug for ChainState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChainState")
            .field("ctx", &self.ctx)
            .field("next_seq", &self.next_seq)
            .field("chain_key", &"<redacted>")
            .finish()
    }
}

fn hkdf_expand(prk: &[u8; 32], info: &[&[u8]]) -> SyncResult<Zeroizing<[u8; 32]>> {
    let hk =
        Hkdf::<Sha256>::from_prk(prk).map_err(|e| SyncError::Crypto(format!("hkdf prk: {e}")))?;
    let mut okm = Zeroizing::new([0u8; 32]);
    hk.expand_multi_info(info, okm.as_mut())
        .map_err(|e| SyncError::Crypto(format!("hkdf expand: {e}")))?;
    Ok(okm)
}

impl ChainState {
    /// Initializes `CK_0` for a chain from the epoch key `EK[ns, e]`.
    pub fn init(epoch_key: &[u8; 32], ctx: ChainContext) -> SyncResult<ChainState> {
        let mut info = Vec::with_capacity(96 + ctx.user_id.len());
        info.extend_from_slice(b"ditto-sync-chain-v1");
        info.push(0);
        put_lp16(&mut info, ctx.user_id.as_bytes())?;
        info.push(0);
        put_lp16(&mut info, &ctx.namespace_id)?;
        info.push(0);
        info.extend_from_slice(&ctx.epoch.to_be_bytes());
        info.push(0);
        put_lp16(&mut info, ctx.device_id.as_bytes())?;
        let chain_key = hkdf_expand(epoch_key, &[&info])?;
        Ok(ChainState {
            ctx,
            next_seq: 0,
            last_hash: [0u8; 32],
            chain_key,
        })
    }

    /// `(MK_i, CK_{i+1})` for the current chain key, without mutating.
    fn derive_step(&self) -> SyncResult<StepKeys> {
        let mk = hkdf_expand(&self.chain_key, &[b"dse1-msg"])?;
        let next = hkdf_expand(&self.chain_key, &[b"dse1-step"])?;
        Ok((mk, next))
    }

    /// Commits one ratchet step; the old chain key is zeroized on drop.
    fn commit(&mut self, next_chain_key: Zeroizing<[u8; 32]>, env_hash: [u8; 32]) {
        self.chain_key = next_chain_key;
        self.next_seq += 1;
        self.last_hash = env_hash;
    }

    /// Serializes the state (including the secret chain key) as CBOR.
    pub fn to_bytes(&self) -> SyncResult<Zeroizing<Vec<u8>>> {
        let v = Value::Map(vec![
            (int(0), Value::Bytes(b"dse1-chain".to_vec())),
            (int(1), Value::Text(self.ctx.user_id.clone())),
            (int(2), Value::Bytes(self.ctx.namespace_id.to_vec())),
            (int(3), int(self.ctx.epoch as u64)),
            (int(4), Value::Bytes(self.ctx.device_id.as_bytes().to_vec())),
            (int(5), int(self.next_seq)),
            (int(6), Value::Bytes(self.last_hash.to_vec())),
            (int(7), Value::Bytes(self.chain_key.to_vec())),
        ]);
        Ok(Zeroizing::new(cbor_encode(&v)?))
    }

    /// Restores state serialized by [`ChainState::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> SyncResult<ChainState> {
        let mut f = int_keyed_map(cbor_decode(bytes)?, 8, "chain state")?;
        if want_bytes(&f[0], "tag")? != b"dse1-chain" {
            return Err(SyncError::Malformed("not a dse1 chain state".to_string()));
        }
        let chain_key = Zeroizing::new(to_array::<32>(want_bytes(&f[7], "chain_key")?)?);
        if let Value::Bytes(b) = &mut f[7] {
            b.zeroize();
        }
        Ok(ChainState {
            ctx: ChainContext {
                user_id: want_text(&f[1], "user_id")?.to_string(),
                namespace_id: to_array(want_bytes(&f[2], "namespace_id")?)?,
                epoch: u32::try_from(want_u64(&f[3], "epoch")?)
                    .map_err(|_| SyncError::Malformed("epoch".to_string()))?,
                device_id: DeviceId(to_array(want_bytes(&f[4], "device_id")?)?),
            },
            next_seq: want_u64(&f[5], "next_seq")?,
            last_hash: to_array(want_bytes(&f[6], "last_hash")?)?,
            chain_key,
        })
    }
}

fn encode_inner(hlc: &Hlc, prev_env_hash: &[u8; 32], ops: &[SyncOp]) -> SyncResult<Vec<u8>> {
    let ops_value =
        Value::serialized(ops).map_err(|e| SyncError::Malformed(format!("ops: {e}")))?;
    let v = Value::Map(vec![
        (
            int(0),
            Value::Map(vec![
                (int(0), int(hlc.physical_ms)),
                (int(1), int(hlc.logical as u64)),
                (int(2), Value::Bytes(hlc.device_id.as_bytes().to_vec())),
            ]),
        ),
        (int(1), Value::Bytes(prev_env_hash.to_vec())),
        (int(2), int(INNER_SCHEMA_VERSION as u64)),
        (int(3), ops_value),
    ]);
    cbor_encode(&v)
}

fn decode_inner(bytes: &[u8]) -> SyncResult<(Hlc, [u8; 32], Vec<SyncOp>)> {
    let mut f = int_keyed_map(cbor_decode(bytes)?, 4, "inner payload")?;
    let h = int_keyed_map(f[0].clone(), 3, "hlc")?;
    let hlc = Hlc {
        physical_ms: want_u64(&h[0], "hlc.physical_ms")?,
        logical: u32::try_from(want_u64(&h[1], "hlc.logical")?)
            .map_err(|_| SyncError::Malformed("hlc.logical".to_string()))?,
        device_id: DeviceId(to_array(want_bytes(&h[2], "hlc.device_id")?)?),
    };
    let prev = to_array(want_bytes(&f[1], "prev_env_hash")?)?;
    let schema = want_u64(&f[2], "schema_version")?;
    if schema != INNER_SCHEMA_VERSION as u64 {
        return Err(SyncError::Malformed(format!(
            "unsupported inner schema {schema}"
        )));
    }
    let ops: Vec<SyncOp> = f
        .remove(3)
        .deserialized()
        .map_err(|e| SyncError::Malformed(format!("ops: {e}")))?;
    Ok((hlc, prev, ops))
}

/// Checks that ops may travel in an envelope with this header.
fn check_ops(header: &EnvelopeHeader, ops: &[SyncOp]) -> SyncResult<()> {
    match header.op_kind {
        OpKind::DeltaBatch | OpKind::Tombstone => {}
        other => {
            return Err(SyncError::InvalidArgument(format!(
                "op_kind {other:?} does not carry logical ops"
            )))
        }
    }
    for op in ops {
        op.validate()?;
        if op.hlc().device_id != header.device_id {
            return Err(SyncError::ContextMismatch(format!(
                "op stamped by device {} inside an envelope from {}",
                op.hlc().device_id,
                header.device_id
            )));
        }
        if op.user_id() != header.user_id {
            return Err(SyncError::ContextMismatch(format!(
                "op for user {:?} inside envelope for {:?}",
                op.user_id(),
                header.user_id
            )));
        }
        let ok = match header.op_kind {
            OpKind::Tombstone => header.table == SyncTable::Tombstones && op.is_removal(),
            _ => op.table() == header.table,
        };
        if !ok {
            return Err(SyncError::ContextMismatch(format!(
                "{} op not allowed in a {:?} envelope for table {}",
                op.table(),
                header.op_kind,
                header.table
            )));
        }
    }
    Ok(())
}

/// Seals `ops` as the next envelope of `state`'s chain, signed with the
/// device key. `state` advances only on success.
pub fn seal_batch(
    state: &mut ChainState,
    signing_key: &SigningKey,
    table: SyncTable,
    op_kind: OpKind,
    hlc: Hlc,
    ops: &[SyncOp],
) -> SyncResult<Envelope> {
    if hlc.device_id != state.ctx.device_id {
        return Err(SyncError::ContextMismatch(
            "batch HLC device differs from the chain device".to_string(),
        ));
    }
    let header = EnvelopeHeader {
        version: VERSION,
        cipher_suite: CIPHER_SUITE_AES_256_GCM,
        user_id: state.ctx.user_id.clone(),
        namespace_id: state.ctx.namespace_id,
        epoch: state.ctx.epoch,
        device_id: state.ctx.device_id,
        seq: state.next_seq,
        table,
        op_kind,
    };
    check_ops(&header, ops)?;
    let inner = Zeroizing::new(encode_inner(&hlc, &state.last_hash, ops)?);
    let compressed = Zeroizing::new(
        zstd::bulk::compress(&inner, ZSTD_LEVEL)
            .map_err(|e| SyncError::Crypto(format!("zstd: {e}")))?,
    );
    let padded = Zeroizing::new(pad_to_bucket(&compressed)?);
    let aad = header.aad()?;
    let (mk, next_ck) = state.derive_step()?;
    let mut nonce = [0u8; 12];
    fill_random(&mut nonce);
    let cipher =
        Aes256Gcm::new_from_slice(mk.as_ref()).map_err(|e| SyncError::Crypto(e.to_string()))?;
    let ciphertext = cipher
        .encrypt(
            Nonce::from_slice(&nonce),
            Payload {
                msg: &padded,
                aad: &aad,
            },
        )
        .map_err(|_| SyncError::Crypto("AES-256-GCM encrypt failed".to_string()))?;
    let digest = Envelope::signature_digest(&header, &nonce, &ciphertext)?;
    let device_sig = signing_key.sign(&digest).to_bytes();
    let env = Envelope {
        header,
        nonce,
        ciphertext,
        device_sig,
    };
    let hash = env.hash()?;
    state.commit(next_ck, hash);
    Ok(env)
}

/// A verified, decrypted batch.
#[derive(Clone, Debug, PartialEq)]
pub struct OpenedBatch {
    pub header: EnvelopeHeader,
    pub hlc: Hlc,
    pub ops: Vec<SyncOp>,
    pub envelope_hash: [u8; 32],
}

/// Verifies and decrypts the next envelope of `state`'s chain (the receiver
/// copy of the sender's chain). `state` advances only on success.
pub fn open_batch(
    state: &mut ChainState,
    roster: &VerifiedRoster,
    wire: &[u8],
) -> SyncResult<OpenedBatch> {
    let env = Envelope::from_cbor(wire)?;
    let h = &env.header;
    let ctx = &state.ctx;
    if h.user_id != ctx.user_id || roster.user_id != ctx.user_id {
        return Err(SyncError::ContextMismatch(format!(
            "envelope user {:?} is not the expected user",
            h.user_id
        )));
    }
    if !bool::from(h.namespace_id.ct_eq(&ctx.namespace_id)) {
        return Err(SyncError::ContextMismatch(
            "envelope namespace differs".to_string(),
        ));
    }
    if h.epoch != ctx.epoch {
        return Err(SyncError::ContextMismatch(format!(
            "envelope epoch {} != chain epoch {}",
            h.epoch, ctx.epoch
        )));
    }
    if h.device_id != ctx.device_id {
        return Err(SyncError::ContextMismatch(
            "envelope device differs from the chain".to_string(),
        ));
    }
    let device = roster.authorized_device(&h.device_id, h.epoch)?;
    let verifying = VerifyingKey::from_bytes(&device.sign_pub)
        .map_err(|e| SyncError::BadSignature(format!("device key: {e}")))?;
    let digest = Envelope::signature_digest(h, &env.nonce, &env.ciphertext)?;
    verifying
        .verify_strict(&digest, &Signature::from_bytes(&env.device_sig))
        .map_err(|_| SyncError::BadSignature("device_sig does not verify".to_string()))?;

    if h.seq < state.next_seq {
        return Err(SyncError::SyncReplay {
            expected_seq: state.next_seq,
            got_seq: h.seq,
        });
    }
    if h.seq > state.next_seq {
        return Err(SyncError::SyncChainGap {
            expected_seq: state.next_seq,
            got_seq: h.seq,
            detail: "envelope(s) missing or reordered".to_string(),
        });
    }
    if env.ciphertext.len() < GCM_TAG_LEN + MIN_BUCKET {
        return Err(SyncError::Malformed(
            "ciphertext shorter than one bucket".to_string(),
        ));
    }
    let aad = h.aad()?;
    let (mk, next_ck) = state.derive_step()?;
    let cipher =
        Aes256Gcm::new_from_slice(mk.as_ref()).map_err(|e| SyncError::Crypto(e.to_string()))?;
    let padded = Zeroizing::new(
        cipher
            .decrypt(
                Nonce::from_slice(&env.nonce),
                Payload {
                    msg: &env.ciphertext,
                    aad: &aad,
                },
            )
            .map_err(|_| {
                SyncError::AeadFailure("envelope failed AES-256-GCM authentication".to_string())
            })?,
    );
    let compressed = unpad_bucket(&padded)?;
    let inner = Zeroizing::new(
        zstd::bulk::decompress(compressed, MAX_DECOMPRESSED)
            .map_err(|e| SyncError::PayloadTooLarge(format!("zstd decompress: {e}")))?,
    );
    let (hlc, prev, ops) = decode_inner(&inner)?;
    if !bool::from(prev.ct_eq(&state.last_hash)) {
        return Err(SyncError::SyncChainGap {
            expected_seq: state.next_seq,
            got_seq: h.seq,
            detail: "prev_env_hash does not match the previous envelope".to_string(),
        });
    }
    if hlc.device_id != h.device_id {
        return Err(SyncError::ContextMismatch(
            "batch HLC device differs from sender".to_string(),
        ));
    }
    check_ops(h, &ops)?;
    let envelope_hash = env.hash()?;
    state.commit(next_ck, envelope_hash);
    Ok(OpenedBatch {
        header: env.header,
        hlc,
        ops,
        envelope_hash,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sync::crdt::tests::{offline_scenario, pair};
    use crate::sync::hlc::HybridClock;
    use crate::sync::roster::tests::{root, two_device_roster, TestDevice};
    use crate::sync::roster::{verify_roster_chain, RosterAction, RosterEntry, RosterSigner};

    const EK: [u8; 32] = [0x11; 32];
    const USER: &str = "user-1";

    fn ns() -> [u8; 32] {
        namespace_id(&[0x22; 32], "user_memories_user-1")
    }

    fn ctx(dev: &TestDevice, epoch: u32) -> ChainContext {
        ChainContext {
            user_id: USER.into(),
            namespace_id: ns(),
            epoch,
            device_id: dev.id,
        }
    }

    fn setup() -> (VerifiedRoster, TestDevice, TestDevice, Vec<RosterEntry>) {
        let (entries, a, b) = two_device_roster(USER);
        let r =
            verify_roster_chain(USER, &root().verifying_key().to_bytes(), &entries, None).unwrap();
        (r, a, b, entries)
    }

    fn pair_ops(dev: &TestDevice, n: usize) -> Vec<(Hlc, Vec<SyncOp>)> {
        let mut c = HybridClock::new(dev.id);
        (0..n)
            .map(|i| {
                let h = c.tick(1000 + i as u64);
                (
                    h,
                    vec![SyncOp::MemoryPairUpsert {
                        hlc: h,
                        record: pair(USER, &format!("p{i}"), "t"),
                    }],
                )
            })
            .collect()
    }

    fn seal_n(dev: &TestDevice, n: usize) -> Vec<Vec<u8>> {
        let mut s = ChainState::init(&EK, ctx(dev, 1)).unwrap();
        pair_ops(dev, n)
            .into_iter()
            .map(|(h, ops)| {
                seal_batch(
                    &mut s,
                    &dev.sign,
                    SyncTable::MemoryPairs,
                    OpKind::DeltaBatch,
                    h,
                    &ops,
                )
                .unwrap()
                .to_cbor()
                .unwrap()
            })
            .collect()
    }

    /// Re-signs a tampered header with the legitimate device key so the
    /// AEAD binding is tested on its own (a compromised signing key alone
    /// still cannot move ciphertext across contexts).
    fn resign(env: &mut Envelope, key: &SigningKey) {
        let d = Envelope::signature_digest(&env.header, &env.nonce, &env.ciphertext).unwrap();
        env.device_sig = key.sign(&d).to_bytes();
    }

    #[test]
    fn seal_open_round_trip_with_ratchet_and_chain() {
        let (roster, a, _, _) = setup();
        let wires = seal_n(&a, 3);
        let mut rx = ChainState::init(&EK, ctx(&a, 1)).unwrap();
        for (i, w) in wires.iter().enumerate() {
            let opened = open_batch(&mut rx, &roster, w).unwrap();
            assert_eq!(opened.header.seq, i as u64);
            assert_eq!(opened.ops.len(), 1);
        }
        assert_eq!(rx.next_seq, 3);
        // Ciphertext length is a bucket (+ tag), never the raw length.
        let env = Envelope::from_cbor(&wires[0]).unwrap();
        let padded_len = env.ciphertext.len() - GCM_TAG_LEN;
        assert!(
            padded_len >= MIN_BUCKET && padded_len.is_power_of_two(),
            "{padded_len}"
        );
        // Distinct single-use keys and nonces per envelope.
        let e1 = Envelope::from_cbor(&wires[1]).unwrap();
        assert_ne!(env.nonce, e1.nonce);
        // Persisted receiver state resumes mid-chain.
        let restored = ChainState::from_bytes(&rx.to_bytes().unwrap()).unwrap();
        assert_eq!(restored, rx);
    }

    #[test]
    fn dropped_envelope_is_a_sync_chain_gap() {
        let (roster, a, _, _) = setup();
        let wires = seal_n(&a, 3);
        let mut rx = ChainState::init(&EK, ctx(&a, 1)).unwrap();
        open_batch(&mut rx, &roster, &wires[0]).unwrap();
        // Relay withholds seq 1 and delivers seq 2.
        let err = open_batch(&mut rx, &roster, &wires[2]).unwrap_err();
        assert_eq!(err.code(), "SyncChainGap", "{err}");
        assert_eq!(rx.next_seq, 1, "state did not advance");
        // Replay of an already-consumed envelope.
        let err = open_batch(&mut rx, &roster, &wires[0]).unwrap_err();
        assert_eq!(err.code(), "SyncReplay");
        // Delivering in order recovers.
        open_batch(&mut rx, &roster, &wires[1]).unwrap();
        open_batch(&mut rx, &roster, &wires[2]).unwrap();
    }

    #[test]
    fn substituted_history_breaks_prev_env_hash() {
        // A malicious sender-side fork: two different seq-0 envelopes. The
        // receiver accepts one; seq 1 sealed after the other must be rejected.
        let (roster, a, _, _) = setup();
        let ops = pair_ops(&a, 2);
        let mut fork1 = ChainState::init(&EK, ctx(&a, 1)).unwrap();
        let mut fork2 = ChainState::init(&EK, ctx(&a, 1)).unwrap();
        let e0a = seal_batch(
            &mut fork1,
            &a.sign,
            SyncTable::MemoryPairs,
            OpKind::DeltaBatch,
            ops[0].0,
            &ops[0].1,
        )
        .unwrap();
        let _e0b = seal_batch(
            &mut fork2,
            &a.sign,
            SyncTable::MemoryPairs,
            OpKind::DeltaBatch,
            ops[0].0,
            &ops[0].1,
        )
        .unwrap();
        let e1b = seal_batch(
            &mut fork2,
            &a.sign,
            SyncTable::MemoryPairs,
            OpKind::DeltaBatch,
            ops[1].0,
            &ops[1].1,
        )
        .unwrap();
        let mut rx = ChainState::init(&EK, ctx(&a, 1)).unwrap();
        open_batch(&mut rx, &roster, &e0a.to_cbor().unwrap()).unwrap();
        let err = open_batch(&mut rx, &roster, &e1b.to_cbor().unwrap()).unwrap_err();
        assert_eq!(err.code(), "SyncChainGap");
        assert!(err.to_string().contains("prev_env_hash"));
    }

    #[test]
    fn aad_binds_user_namespace_epoch_table_and_seq() {
        let (roster, a, _, _) = setup();
        let wire = seal_n(&a, 1).remove(0);
        let base = Envelope::from_cbor(&wire).unwrap();

        // Unsigned tamper: device_sig fails first.
        let mut t = base.clone();
        t.header.epoch = 2;
        let mut rx = ChainState::init(&EK, ctx(&a, 2)).unwrap();
        assert_eq!(
            open_batch(&mut rx, &roster, &t.to_cbor().unwrap())
                .unwrap_err()
                .code(),
            "BadSignature"
        );

        // Re-signed tampers (compromised signing key): AEAD rejects each.
        type Tamper = fn(&mut EnvelopeHeader);
        let cases: Vec<(&str, Tamper)> = vec![
            ("cross-namespace", |h| {
                h.namespace_id = namespace_id(&[0x22; 32], "other-space")
            }),
            ("cross-epoch", |h| h.epoch = 2),
            ("cross-table", |h| h.table = SyncTable::Subjects),
            ("op_kind", |h| h.op_kind = OpKind::Tombstone),
        ];
        for (name, tamper) in cases {
            let mut t = base.clone();
            tamper(&mut t.header);
            resign(&mut t, &a.sign);
            let mut c = ctx(&a, t.header.epoch);
            c.namespace_id = t.header.namespace_id;
            // Receiver derives the chain for the claimed context with the
            // same epoch key (worst case: the attacker knows EK too).
            let mut rx = ChainState::init(&EK, c).unwrap();
            let err = open_batch(&mut rx, &roster, &t.to_cbor().unwrap()).unwrap_err();
            assert_eq!(err.code(), "AeadFailure", "{name}: {err}");
        }

        // Cross-user: the AAD covers user_id, so even with the chain derived
        // for the other user under the same EK, authentication fails.
        let mut t = base.clone();
        t.header.user_id = "user-2".into();
        resign(&mut t, &a.sign);
        let (entries2, _, _) = two_device_roster("user-2");
        let roster2 = verify_roster_chain(
            "user-2",
            &root().verifying_key().to_bytes(),
            &entries2,
            None,
        )
        .unwrap();
        let mut c = ctx(&a, 1);
        c.user_id = "user-2".into();
        let mut rx = ChainState::init(&EK, c).unwrap();
        assert_eq!(
            open_batch(&mut rx, &roster2, &t.to_cbor().unwrap())
                .unwrap_err()
                .code(),
            "AeadFailure"
        );

        // And with the AAD isolated from the ratchet: the right message key
        // but a different AAD still fails.
        let rx = ChainState::init(&EK, ctx(&a, 1)).unwrap();
        let (mk, _) = rx.derive_step().unwrap();
        let cipher = Aes256Gcm::new_from_slice(mk.as_ref()).unwrap();
        let mut other = base.header.clone();
        other.user_id = "user-2".into();
        assert!(cipher
            .decrypt(
                Nonce::from_slice(&base.nonce),
                Payload {
                    msg: &base.ciphertext,
                    aad: &other.aad().unwrap()
                }
            )
            .is_err());
        assert!(cipher
            .decrypt(
                Nonce::from_slice(&base.nonce),
                Payload {
                    msg: &base.ciphertext,
                    aad: &base.header.aad().unwrap()
                }
            )
            .is_ok());

        // The receiver refuses envelopes for a context it did not ask for.
        let mut rx = ChainState::init(&EK, ctx(&a, 1)).unwrap();
        rx.ctx.user_id = "user-2".into();
        assert_eq!(
            open_batch(&mut rx, &roster, &wire).unwrap_err().code(),
            "ContextMismatch"
        );
        // Ciphertext bit-flip.
        let mut t = base.clone();
        t.ciphertext[3] ^= 1;
        resign(&mut t, &a.sign);
        let mut rx = ChainState::init(&EK, ctx(&a, 1)).unwrap();
        assert_eq!(
            open_batch(&mut rx, &roster, &t.to_cbor().unwrap())
                .unwrap_err()
                .code(),
            "AeadFailure"
        );
    }

    #[test]
    fn ghost_and_revoked_devices_cannot_inject_envelopes() {
        let (roster, a, b, mut entries) = setup();
        // Ghost: a relay-held device id that is not in the verified roster.
        let ghost = crate::sync::roster::tests::device(9);
        let wire = seal_n(&ghost, 1).remove(0);
        let mut rx = ChainState::init(&EK, ctx(&ghost, 1)).unwrap();
        assert_eq!(
            open_batch(&mut rx, &roster, &wire).unwrap_err().code(),
            "UnknownDevice"
        );

        // Ghost signing as an enrolled device id: signature fails.
        let mut s = ChainState::init(&EK, ctx(&a, 1)).unwrap();
        let (h, ops) = pair_ops(&a, 1).remove(0);
        let forged = seal_batch(
            &mut s,
            &ghost.sign,
            SyncTable::MemoryPairs,
            OpKind::DeltaBatch,
            h,
            &ops,
        )
        .unwrap();
        let mut rx = ChainState::init(&EK, ctx(&a, 1)).unwrap();
        assert_eq!(
            open_batch(&mut rx, &roster, &forged.to_cbor().unwrap())
                .unwrap_err()
                .code(),
            "BadSignature"
        );

        // Revoked at epoch 2: epoch-2 envelopes from B are rejected.
        entries.push(
            RosterEntry::sign_next(
                USER,
                entries.last(),
                RosterAction::Revoke,
                b.id,
                b.sign.verifying_key().to_bytes(),
                b.kem_pub,
                2,
                RosterSigner::Root,
                &root(),
            )
            .unwrap(),
        );
        let roster =
            verify_roster_chain(USER, &root().verifying_key().to_bytes(), &entries, None).unwrap();
        let mut s = ChainState::init(&[0x33; 32], ctx(&b, 2)).unwrap();
        let (h, ops) = pair_ops(&b, 1).remove(0);
        let env = seal_batch(
            &mut s,
            &b.sign,
            SyncTable::MemoryPairs,
            OpKind::DeltaBatch,
            h,
            &ops,
        )
        .unwrap();
        let mut rx = ChainState::init(&[0x33; 32], ctx(&b, 2)).unwrap();
        assert_eq!(
            open_batch(&mut rx, &roster, &env.to_cbor().unwrap())
                .unwrap_err()
                .code(),
            "RevokedDevice"
        );
    }

    #[test]
    fn ops_must_match_envelope_user_and_table() {
        let (_, a, _, _) = setup();
        let mut s = ChainState::init(&EK, ctx(&a, 1)).unwrap();
        let (h, _) = pair_ops(&a, 1).remove(0);
        let other_user = vec![SyncOp::MemoryPairUpsert {
            hlc: h,
            record: pair("user-2", "p", "t"),
        }];
        let err = seal_batch(
            &mut s,
            &a.sign,
            SyncTable::MemoryPairs,
            OpKind::DeltaBatch,
            h,
            &other_user,
        )
        .unwrap_err();
        assert_eq!(err.code(), "ContextMismatch");
        let mine = vec![SyncOp::MemoryPairUpsert {
            hlc: h,
            record: pair(USER, "p", "t"),
        }];
        let err = seal_batch(
            &mut s,
            &a.sign,
            SyncTable::Subjects,
            OpKind::DeltaBatch,
            h,
            &mine,
        )
        .unwrap_err();
        assert_eq!(err.code(), "ContextMismatch");
        // A device cannot author ops stamped with another device's clock.
        let foreign = HybridClock::new(DeviceId([0xee; 16])).tick(5);
        let spoofed = vec![SyncOp::MemoryPairUpsert {
            hlc: foreign,
            record: pair(USER, "p", "t"),
        }];
        let err = seal_batch(
            &mut s,
            &a.sign,
            SyncTable::MemoryPairs,
            OpKind::DeltaBatch,
            h,
            &spoofed,
        )
        .unwrap_err();
        assert_eq!(err.code(), "ContextMismatch");
        assert_eq!(s.next_seq, 0, "failed seals do not advance the chain");
        // A tombstone envelope carries removals of any table.
        let (_, b_ops) = offline_scenario();
        let removals: Vec<SyncOp> = b_ops.into_iter().filter(|o| o.is_removal()).collect();
        let mut s = ChainState::init(
            &EK,
            ChainContext {
                device_id: removals[0].hlc().device_id,
                ..ctx(&a, 1)
            },
        )
        .unwrap();
        assert!(seal_batch(
            &mut s,
            &a.sign,
            SyncTable::Tombstones,
            OpKind::Tombstone,
            removals[0].hlc(),
            &removals
        )
        .is_ok());
    }

    #[test]
    fn padding_buckets_and_limits() {
        assert_eq!(pad_to_bucket(&[]).unwrap().len(), 256);
        assert_eq!(pad_to_bucket(&[1; 255]).unwrap().len(), 256);
        assert_eq!(pad_to_bucket(&[1; 256]).unwrap().len(), 512);
        assert_eq!(pad_to_bucket(&[1; 5000]).unwrap().len(), 8192);
        assert_eq!(
            pad_to_bucket(&[1; MAX_BUCKET - 1]).unwrap().len(),
            MAX_BUCKET
        );
        assert_eq!(
            pad_to_bucket(&[1; MAX_BUCKET]).unwrap_err().code(),
            "PayloadTooLarge"
        );
        let data = [0u8, 0x80, 0, 7, 0];
        assert_eq!(unpad_bucket(&pad_to_bucket(&data).unwrap()).unwrap(), &data);
        assert!(unpad_bucket(&[0u8; 256]).is_err());
        assert!(unpad_bucket(&[0x80u8; 300]).is_err(), "not a bucket size");
    }

    #[test]
    fn non_canonical_wire_is_rejected() {
        let (_, a, _, _) = setup();
        let mut wire = seal_n(&a, 1).remove(0);
        wire.push(0); // trailing byte
        assert_eq!(Envelope::from_cbor(&wire).unwrap_err().code(), "Malformed");
        assert!(Envelope::from_cbor(b"not cbor").is_err());
    }
}
