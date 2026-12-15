// SPDX-License-Identifier: MIT
//! Path B client primitives: `t-of-n` Shamir secret sharing over GF(2^8)
//! and HPKE sealing of each share to an independent broker.
//!
//! - [`split_secret`] / [`combine_shares`]: byte-wise Shamir over GF(2^8)
//!   with the AES polynomial `x^8 + x^4 + x^3 + x + 1`; share `x`
//!   coordinates are `1..=n`, `2 <= t <= n <= 16`. Arithmetic is
//!   branch-free on secret data (no log/exp tables). Fewer than `t` shares
//!   reveal nothing: for every candidate secret there is exactly one
//!   polynomial consistent with them.
//! - [`seal_share`] / [`open_sealed_share`]: RFC 9180 HPKE base mode with
//!   `DHKEM(X25519, HKDF-SHA256)`, `HKDF-SHA256`, `AES-256-GCM`; the info
//!   string binds user, purpose and broker, and the AAD binds the share set,
//!   index and threshold, so a broker cannot swap or relabel shares.
//! - [`check_snp_report_binding`]: checks an AMD SEV-SNP attestation
//!   report's launch measurement against an allowlist, rejects debug
//!   policy, and checks that `REPORT_DATA` binds the broker's HPKE key.
//!   It does **not** verify the report signature or the VCEK/ASK/ARK
//!   certificate chain; the caller must do that before trusting the fields.

use hpke::aead::AesGcm256;
use hpke::kdf::HkdfSha256;
use hpke::kem::X25519HkdfSha256;
use hpke::{Deserializable, Kem as KemTrait, OpModeR, OpModeS, Serializable};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use zeroize::{Zeroize, Zeroizing};

use super::{fill_random, put_lp16, to_array, SyncError, SyncResult};

/// Maximum number of shares.
pub const MAX_SHARES: u8 = 16;
/// Maximum secret length (bytes).
pub const MAX_SECRET_LEN: usize = 64 * 1024;

/// One Shamir share. `data` is zeroized on drop.
#[derive(Clone, PartialEq, Eq)]
pub struct Share {
    /// Random id of the split this share belongs to.
    pub set_id: [u8; 16],
    /// `x` coordinate, `1..=n`.
    pub index: u8,
    /// Threshold `t` of the split.
    pub threshold: u8,
    /// `f(index)` for every secret byte.
    pub data: Vec<u8>,
}

impl Drop for Share {
    fn drop(&mut self) {
        self.data.zeroize();
    }
}

impl std::fmt::Debug for Share {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Share")
            .field("index", &self.index)
            .field("threshold", &self.threshold)
            .field("len", &self.data.len())
            .finish()
    }
}

/// GF(2^8) multiply, branch-free (Russian-peasant with masks).
fn gf_mul(mut a: u8, mut b: u8) -> u8 {
    let mut p = 0u8;
    for _ in 0..8 {
        p ^= a & 0u8.wrapping_sub(b & 1);
        let hi = a >> 7;
        a <<= 1;
        a ^= 0x1b & 0u8.wrapping_sub(hi);
        b >>= 1;
    }
    p
}

/// GF(2^8) inverse as `a^254` (fixed exponent: no secret-dependent branch).
fn gf_inv(a: u8) -> u8 {
    let mut result = 1u8;
    let mut base = a;
    let mut e = 254u8;
    for _ in 0..8 {
        let mask = 0u8.wrapping_sub(e & 1);
        let prod = gf_mul(result, base);
        result = (prod & mask) | (result & !mask);
        base = gf_mul(base, base);
        e >>= 1;
    }
    result
}

/// Splits `secret` into `total` shares, any `threshold` of which recover it.
pub fn split_secret(secret: &[u8], threshold: u8, total: u8) -> SyncResult<Vec<Share>> {
    if !(2..=MAX_SHARES).contains(&threshold) || threshold > total || total > MAX_SHARES {
        return Err(SyncError::InvalidArgument(format!(
            "need 2 <= threshold ({threshold}) <= total ({total}) <= {MAX_SHARES}"
        )));
    }
    if secret.is_empty() || secret.len() > MAX_SECRET_LEN {
        return Err(SyncError::InvalidArgument(format!(
            "secret length {} not in 1..={MAX_SECRET_LEN}",
            secret.len()
        )));
    }
    let mut set_id = [0u8; 16];
    fill_random(&mut set_id);
    let degree = (threshold - 1) as usize;
    let mut shares: Vec<Share> = (1..=total)
        .map(|x| Share {
            set_id,
            index: x,
            threshold,
            data: Vec::with_capacity(secret.len()),
        })
        .collect();
    let mut coeffs = Zeroizing::new(vec![0u8; degree]);
    for &s in secret {
        fill_random(&mut coeffs);
        for share in shares.iter_mut() {
            // Horner: f(x) = s + c1 x + ... + c_{t-1} x^{t-1}.
            let mut y = 0u8;
            for &c in coeffs.iter().rev() {
                y = gf_mul(y, share.index) ^ c;
            }
            y = gf_mul(y, share.index) ^ s;
            share.data.push(y);
        }
    }
    Ok(shares)
}

/// Recovers the secret from at least `threshold` shares of one split.
/// Errors on fewer than `threshold`, mixed splits, duplicate or zero
/// indices, or inconsistent lengths. Uses the `threshold` lowest-indexed
/// shares.
pub fn combine_shares(shares: &[Share]) -> SyncResult<Zeroizing<Vec<u8>>> {
    let first = shares
        .first()
        .ok_or_else(|| SyncError::InvalidArgument("no shares".to_string()))?;
    let t = first.threshold;
    if !(2..=MAX_SHARES).contains(&t) {
        return Err(SyncError::InvalidArgument(format!("invalid threshold {t}")));
    }
    if shares.len() < t as usize {
        return Err(SyncError::InvalidArgument(format!(
            "need at least {t} shares, got {}",
            shares.len()
        )));
    }
    let len = first.data.len();
    let mut seen = [false; 256];
    for s in shares {
        if s.set_id != first.set_id {
            return Err(SyncError::InvalidArgument(
                "shares come from different splits".to_string(),
            ));
        }
        if s.threshold != t || s.data.len() != len || len == 0 {
            return Err(SyncError::InvalidArgument(
                "inconsistent shares".to_string(),
            ));
        }
        if s.index == 0 || s.index > MAX_SHARES {
            return Err(SyncError::InvalidArgument(format!(
                "invalid share index {}",
                s.index
            )));
        }
        if seen[s.index as usize] {
            return Err(SyncError::InvalidArgument(format!(
                "duplicate share index {}",
                s.index
            )));
        }
        seen[s.index as usize] = true;
    }
    let mut chosen: Vec<&Share> = shares.iter().collect();
    chosen.sort_by_key(|s| s.index);
    chosen.truncate(t as usize);
    // Lagrange basis at 0: l_i = prod_{j != i} x_j / (x_j - x_i); in GF(2^8)
    // subtraction is XOR.
    let basis: Vec<u8> = chosen
        .iter()
        .map(|si| {
            chosen
                .iter()
                .filter(|sj| sj.index != si.index)
                .fold(1u8, |acc, sj| {
                    gf_mul(acc, gf_mul(sj.index, gf_inv(sj.index ^ si.index)))
                })
        })
        .collect();
    let mut out = Zeroizing::new(vec![0u8; len]);
    for (k, byte) in out.iter_mut().enumerate() {
        let mut acc = 0u8;
        for (s, l) in chosen.iter().zip(&basis) {
            acc ^= gf_mul(s.data[k], *l);
        }
        *byte = acc;
    }
    Ok(out)
}

/// Binding context for HPKE-sealed shares.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShareContext {
    pub user_id: String,
    /// What the secret is for, e.g. `"lfrk-recovery-v1"`.
    pub purpose: String,
    pub broker_id: String,
}

impl ShareContext {
    fn info(&self) -> SyncResult<Vec<u8>> {
        let mut out = Vec::with_capacity(64);
        out.extend_from_slice(b"ditto-mpc-share-v1");
        out.push(0);
        put_lp16(&mut out, self.user_id.as_bytes())?;
        out.push(0);
        put_lp16(&mut out, self.purpose.as_bytes())?;
        out.push(0);
        put_lp16(&mut out, self.broker_id.as_bytes())?;
        Ok(out)
    }
}

fn share_aad(set_id: &[u8; 16], index: u8, threshold: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(32);
    out.extend_from_slice(b"ditto-mpc-share-aad-v1");
    out.push(0);
    out.extend_from_slice(set_id);
    out.push(index);
    out.push(threshold);
    out
}

/// A share sealed to one broker's X25519 public key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SealedShare {
    pub broker_id: String,
    pub set_id: [u8; 16],
    pub index: u8,
    pub threshold: u8,
    /// HPKE encapsulated key.
    pub enc: [u8; 32],
    pub ciphertext: Vec<u8>,
}

/// A broker X25519 keypair `(private, public)` derived from `ikm` (RFC 9180
/// `DeriveKeyPair`); for tests and broker provisioning.
pub fn derive_broker_keypair(ikm: &[u8]) -> (Zeroizing<[u8; 32]>, [u8; 32]) {
    let (sk, pk) = X25519HkdfSha256::derive_keypair(ikm);
    let sk_bytes = Zeroizing::new(to_array::<32>(&sk.to_bytes()).expect("x25519 sk is 32 bytes"));
    let pk_bytes = to_array::<32>(&pk.to_bytes()).expect("x25519 pk is 32 bytes");
    (sk_bytes, pk_bytes)
}

/// HPKE-seals `share` to `broker_pub` under `ctx`.
pub fn seal_share(
    share: &Share,
    broker_pub: &[u8; 32],
    ctx: &ShareContext,
) -> SyncResult<SealedShare> {
    let pk = <X25519HkdfSha256 as KemTrait>::PublicKey::from_bytes(broker_pub)
        .map_err(|e| SyncError::InvalidArgument(format!("broker public key: {e:?}")))?;
    let mut plaintext = Zeroizing::new(Vec::with_capacity(share.data.len()));
    plaintext.extend_from_slice(&share.data);
    let (enc, ciphertext) = hpke::single_shot_seal::<AesGcm256, HkdfSha256, X25519HkdfSha256, _>(
        &OpModeS::Base,
        &pk,
        &ctx.info()?,
        &plaintext,
        &share_aad(&share.set_id, share.index, share.threshold),
        &mut rand_core::OsRng,
    )
    .map_err(|e| SyncError::Crypto(format!("hpke seal: {e:?}")))?;
    Ok(SealedShare {
        broker_id: ctx.broker_id.clone(),
        set_id: share.set_id,
        index: share.index,
        threshold: share.threshold,
        enc: to_array(&enc.to_bytes())?,
        ciphertext,
    })
}

/// Opens a sealed share with the broker's private key.
pub fn open_sealed_share(
    sealed: &SealedShare,
    broker_priv: &[u8; 32],
    ctx: &ShareContext,
) -> SyncResult<Share> {
    if sealed.broker_id != ctx.broker_id {
        return Err(SyncError::ContextMismatch(
            "sealed share is for another broker".to_string(),
        ));
    }
    let sk = <X25519HkdfSha256 as KemTrait>::PrivateKey::from_bytes(broker_priv)
        .map_err(|e| SyncError::InvalidArgument(format!("broker private key: {e:?}")))?;
    let enc = <X25519HkdfSha256 as KemTrait>::EncappedKey::from_bytes(&sealed.enc)
        .map_err(|e| SyncError::Malformed(format!("hpke enc: {e:?}")))?;
    let data = hpke::single_shot_open::<AesGcm256, HkdfSha256, X25519HkdfSha256>(
        &OpModeR::Base,
        &sk,
        &enc,
        &ctx.info()?,
        &sealed.ciphertext,
        &share_aad(&sealed.set_id, sealed.index, sealed.threshold),
    )
    .map_err(|_| SyncError::AeadFailure("sealed share failed HPKE authentication".to_string()))?;
    Ok(Share {
        set_id: sealed.set_id,
        index: sealed.index,
        threshold: sealed.threshold,
        data,
    })
}

/// SEV-SNP `ATTESTATION_REPORT` size (ABI spec, Table 22).
pub const SNP_REPORT_LEN: usize = 0x4A0;
const SNP_OFF_VERSION: usize = 0x00;
const SNP_OFF_POLICY: usize = 0x08;
const SNP_OFF_REPORT_DATA: usize = 0x50;
const SNP_OFF_MEASUREMENT: usize = 0x90;
/// Guest policy bit 19: debugging allowed.
const SNP_POLICY_DEBUG: u64 = 1 << 19;

/// Fields read from an SEV-SNP report by [`check_snp_report_binding`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnpReportFields {
    pub version: u32,
    pub policy: u64,
    pub measurement: [u8; 48],
    pub report_data: [u8; 64],
}

/// `REPORT_DATA[0..32]` a broker must publish for its HPKE public key.
pub fn snp_key_binding(broker_pub: &[u8; 32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"ditto-mpc-broker-v1");
    h.update([0u8]);
    h.update(broker_pub);
    h.finalize().into()
}

/// Checks an SEV-SNP report's measurement and key binding (not its
/// signature; see the module docs). `nonce`, when given, must equal
/// `REPORT_DATA[32..64]` (freshness).
pub fn check_snp_report_binding(
    report: &[u8],
    allowed_measurements: &[[u8; 48]],
    broker_pub: &[u8; 32],
    nonce: Option<&[u8; 32]>,
) -> SyncResult<SnpReportFields> {
    if report.len() != SNP_REPORT_LEN {
        return Err(SyncError::AttestationRejected(format!(
            "report is {} bytes, want {SNP_REPORT_LEN}",
            report.len()
        )));
    }
    let version = u32::from_le_bytes(to_array(&report[SNP_OFF_VERSION..SNP_OFF_VERSION + 4])?);
    if version < 2 {
        return Err(SyncError::AttestationRejected(format!(
            "report version {version} < 2"
        )));
    }
    let policy = u64::from_le_bytes(to_array(&report[SNP_OFF_POLICY..SNP_OFF_POLICY + 8])?);
    if policy & SNP_POLICY_DEBUG != 0 {
        return Err(SyncError::AttestationRejected(
            "guest policy allows debugging".to_string(),
        ));
    }
    let measurement: [u8; 48] = to_array(&report[SNP_OFF_MEASUREMENT..SNP_OFF_MEASUREMENT + 48])?;
    let report_data: [u8; 64] = to_array(&report[SNP_OFF_REPORT_DATA..SNP_OFF_REPORT_DATA + 64])?;
    let allowed = allowed_measurements
        .iter()
        .fold(subtle::Choice::from(0u8), |acc, m| {
            acc | m.ct_eq(&measurement)
        });
    if !bool::from(allowed) {
        return Err(SyncError::AttestationRejected(
            "measurement is not allowlisted".to_string(),
        ));
    }
    if !bool::from(report_data[..32].ct_eq(&snp_key_binding(broker_pub))) {
        return Err(SyncError::AttestationRejected(
            "REPORT_DATA does not bind the broker HPKE key".to_string(),
        ));
    }
    if let Some(n) = nonce {
        if !bool::from(report_data[32..].ct_eq(n)) {
            return Err(SyncError::AttestationRejected(
                "REPORT_DATA nonce mismatch".to_string(),
            ));
        }
    }
    Ok(SnpReportFields {
        version,
        policy,
        measurement,
        report_data,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gf256_field_axioms() {
        for a in 1..=255u8 {
            assert_eq!(gf_mul(a, gf_inv(a)), 1, "inverse of {a}");
            assert_eq!(gf_mul(a, 1), a);
            assert_eq!(gf_mul(a, 0), 0);
        }
        // Known AES value: {57} x {83} = {c1}.
        assert_eq!(gf_mul(0x57, 0x83), 0xc1);
    }

    fn subsets(n: usize, k: usize) -> Vec<Vec<usize>> {
        let mut out = Vec::new();
        for mask in 0u32..(1 << n) {
            if mask.count_ones() as usize == k {
                out.push((0..n).filter(|i| mask & (1 << i) != 0).collect());
            }
        }
        out
    }

    #[test]
    fn two_of_three_and_three_of_five_recover_from_every_subset() {
        let secret: Vec<u8> = (0..=255u8).chain(0..32).collect();
        for (t, n) in [(2u8, 3u8), (3, 5)] {
            let shares = split_secret(&secret, t, n).unwrap();
            assert_eq!(shares.len(), n as usize);
            for k in t as usize..=n as usize {
                for subset in subsets(n as usize, k) {
                    let picked: Vec<Share> = subset.iter().map(|&i| shares[i].clone()).collect();
                    assert_eq!(
                        &*combine_shares(&picked).unwrap(),
                        &secret,
                        "t={t} n={n} {subset:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn fewer_than_threshold_is_refused_and_information_theoretically_hiding() {
        let secret = [0xa5u8; 32];
        let shares = split_secret(&secret, 3, 5).unwrap();
        let err = combine_shares(&shares[..2]).unwrap_err();
        assert_eq!(err.code(), "InvalidArgument");

        // Even forcing interpolation with t-1 shares (relabelled threshold),
        // the output is not the secret except by chance (1/256 per byte).
        let mut forged: Vec<Share> = shares[..2].to_vec();
        for s in forged.iter_mut() {
            s.threshold = 2;
        }
        assert_ne!(&*combine_shares(&forged).unwrap(), &secret);

        // Perfect secrecy: for t-1 = 2 fixed shares of a 1-byte secret, every
        // candidate secret s has exactly one degree-2 polynomial through
        // (0, s) and both shares, so the shares carry no information.
        let one = split_secret(&[0x42], 3, 5).unwrap();
        let (p1, p2) = (&one[0], &one[1]);
        for s in 0..=255u8 {
            let mut count = 0;
            // Enumerate all (c1, c2) and count polynomials matching.
            for c1 in 0..=255u8 {
                // Solve c2 from share 1: y1 = s + c1 x1 + c2 x1^2.
                let x1 = p1.index;
                let rhs = p1.data[0] ^ s ^ gf_mul(c1, x1);
                let c2 = gf_mul(rhs, gf_inv(gf_mul(x1, x1)));
                let x2 = p2.index;
                let y2 = s ^ gf_mul(c1, x2) ^ gf_mul(c2, gf_mul(x2, x2));
                if y2 == p2.data[0] {
                    count += 1;
                }
            }
            assert_eq!(
                count, 1,
                "secret {s} must have exactly one consistent polynomial"
            );
        }
    }

    #[test]
    fn combine_rejects_mixed_duplicate_and_bad_inputs() {
        let a = split_secret(b"secret-a", 2, 3).unwrap();
        let b = split_secret(b"secret-b", 2, 3).unwrap();
        assert!(
            combine_shares(&[a[0].clone(), b[1].clone()]).is_err(),
            "mixed splits"
        );
        assert!(
            combine_shares(&[a[0].clone(), a[0].clone()]).is_err(),
            "duplicate index"
        );
        let mut zero = a[1].clone();
        zero.index = 0;
        assert!(
            combine_shares(&[a[0].clone(), zero]).is_err(),
            "x = 0 would be the secret"
        );
        assert!(split_secret(b"x", 1, 3).is_err());
        assert!(split_secret(b"x", 4, 3).is_err());
        assert!(split_secret(b"x", 2, 17).is_err());
        assert!(split_secret(b"", 2, 3).is_err());
        assert!(split_secret(b"x", 16, 16).is_ok());
    }

    fn ctx(broker: &str) -> ShareContext {
        ShareContext {
            user_id: "user-1".into(),
            purpose: "lfrk-recovery-v1".into(),
            broker_id: broker.into(),
        }
    }

    #[test]
    fn hpke_sealed_shares_round_trip_to_independent_brokers() {
        let secret = [7u8; 32];
        let shares = split_secret(&secret, 2, 3).unwrap();
        let brokers: Vec<_> = (0..3u8)
            .map(|i| (format!("broker-{i}"), derive_broker_keypair(&[i + 1; 32])))
            .collect();
        let sealed: Vec<SealedShare> = shares
            .iter()
            .zip(&brokers)
            .map(|(s, (id, (_, pk)))| seal_share(s, pk, &ctx(id)).unwrap())
            .collect();
        let opened: Vec<Share> = sealed
            .iter()
            .zip(&brokers)
            .skip(1)
            .map(|(ss, (id, (sk, _)))| open_sealed_share(ss, sk, &ctx(id)).unwrap())
            .collect();
        assert_eq!(&*combine_shares(&opened).unwrap(), &secret);

        // Broker 1 cannot open broker 0's share.
        let err = open_sealed_share(&sealed[0], &brokers[1].1 .0, &ctx("broker-0")).unwrap_err();
        assert_eq!(err.code(), "AeadFailure");
        // Relabelling the index (AAD) or user (info) fails authentication.
        let mut relabelled = sealed[0].clone();
        relabelled.index = 3;
        assert!(open_sealed_share(&relabelled, &brokers[0].1 .0, &ctx("broker-0")).is_err());
        let mut other_user = ctx("broker-0");
        other_user.user_id = "user-2".into();
        assert!(open_sealed_share(&sealed[0], &brokers[0].1 .0, &other_user).is_err());
    }

    fn fake_report(
        measurement: [u8; 48],
        broker_pub: &[u8; 32],
        policy: u64,
        nonce: [u8; 32],
    ) -> Vec<u8> {
        let mut r = vec![0u8; SNP_REPORT_LEN];
        r[0..4].copy_from_slice(&3u32.to_le_bytes());
        r[SNP_OFF_POLICY..SNP_OFF_POLICY + 8].copy_from_slice(&policy.to_le_bytes());
        r[SNP_OFF_REPORT_DATA..SNP_OFF_REPORT_DATA + 32]
            .copy_from_slice(&snp_key_binding(broker_pub));
        r[SNP_OFF_REPORT_DATA + 32..SNP_OFF_REPORT_DATA + 64].copy_from_slice(&nonce);
        r[SNP_OFF_MEASUREMENT..SNP_OFF_MEASUREMENT + 48].copy_from_slice(&measurement);
        r
    }

    #[test]
    fn snp_report_binding_checks() {
        let (_, pk) = derive_broker_keypair(&[1; 32]);
        let good = [0xabu8; 48];
        let nonce = [9u8; 32];
        let r = fake_report(good, &pk, 0x30000, nonce);
        let f = check_snp_report_binding(&r, &[[0u8; 48], good], &pk, Some(&nonce)).unwrap();
        assert_eq!(f.measurement, good);

        let code = |r: &[u8], pk: &[u8; 32]| {
            check_snp_report_binding(r, &[good], pk, Some(&nonce))
                .unwrap_err()
                .code()
        };
        assert_eq!(
            code(&fake_report([0xcd; 48], &pk, 0x30000, nonce), &pk),
            "AttestationRejected"
        );
        assert_eq!(
            code(
                &fake_report(good, &pk, 0x30000 | SNP_POLICY_DEBUG, nonce),
                &pk
            ),
            "AttestationRejected"
        );
        let (_, other_pk) = derive_broker_keypair(&[2; 32]);
        assert_eq!(code(&r, &other_pk), "AttestationRejected");
        assert_eq!(
            code(&fake_report(good, &pk, 0x30000, [0; 32]), &pk),
            "AttestationRejected"
        );
        assert_eq!(code(&r[..100], &pk), "AttestationRejected");
    }
}
