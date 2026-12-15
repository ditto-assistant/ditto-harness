// SPDX-License-Identifier: MIT
//! Hybrid logical clocks.
//!
//! An [`Hlc`] orders by `(physical_ms, logical, device_id)`, so two devices
//! never produce equal stamps and every replica breaks ties the same way
//! (lexicographic `device_id`). [`Hlc::encode`] renders a fixed-width string
//! whose byte order equals that tuple order, for the `_sync_state` columns.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use super::{from_hex_array, to_hex, SyncError, SyncResult};

/// 16-byte enrolled device id. Serialized as 32 lowercase hex chars.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct DeviceId(pub [u8; 16]);

impl DeviceId {
    /// A fresh random device id.
    pub fn random() -> DeviceId {
        let mut b = [0u8; 16];
        super::fill_random(&mut b);
        DeviceId(b)
    }

    pub fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }

    pub fn to_hex(&self) -> String {
        to_hex(&self.0)
    }
}

impl fmt::Debug for DeviceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "DeviceId({})", self.to_hex())
    }
}

impl fmt::Display for DeviceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

impl FromStr for DeviceId {
    type Err = SyncError;

    fn from_str(s: &str) -> SyncResult<Self> {
        let s = s.strip_prefix("dev_").unwrap_or(s);
        Ok(DeviceId(from_hex_array::<16>(s)?))
    }
}

impl Serialize for DeviceId {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.to_hex())
    }
}

impl<'de> Deserialize<'de> for DeviceId {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let s = String::deserialize(d)?;
        s.parse().map_err(serde::de::Error::custom)
    }
}

/// Hybrid logical clock stamp. Field order is the comparison order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Hlc {
    pub physical_ms: u64,
    pub logical: u32,
    pub device_id: DeviceId,
}

impl Hlc {
    /// Fixed-width sortable text: `{physical:016x}.{logical:08x}.{device:32hex}`.
    pub fn encode(&self) -> String {
        format!(
            "{:016x}.{:08x}.{}",
            self.physical_ms,
            self.logical,
            self.device_id.to_hex()
        )
    }

    /// Parses [`Hlc::encode`] output.
    pub fn decode(s: &str) -> SyncResult<Hlc> {
        let mut parts = s.split('.');
        let (Some(p), Some(l), Some(d), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return Err(SyncError::Malformed(format!("invalid hlc {s:?}")));
        };
        if p.len() != 16 || l.len() != 8 || d.len() != 32 {
            return Err(SyncError::Malformed(format!("invalid hlc widths {s:?}")));
        }
        let physical_ms = u64::from_str_radix(p, 16)
            .map_err(|e| SyncError::Malformed(format!("hlc physical: {e}")))?;
        let logical = u32::from_str_radix(l, 16)
            .map_err(|e| SyncError::Malformed(format!("hlc logical: {e}")))?;
        Ok(Hlc {
            physical_ms,
            logical,
            device_id: d.parse()?,
        })
    }
}

/// Default maximum tolerated lead of a remote clock over local wall time.
pub const DEFAULT_MAX_DRIFT_MS: u64 = 5 * 60 * 1000;

/// A device's hybrid logical clock.
#[derive(Clone, Debug)]
pub struct HybridClock {
    device_id: DeviceId,
    physical_ms: u64,
    logical: u32,
    max_drift_ms: u64,
}

impl HybridClock {
    pub fn new(device_id: DeviceId) -> HybridClock {
        HybridClock {
            device_id,
            physical_ms: 0,
            logical: 0,
            max_drift_ms: DEFAULT_MAX_DRIFT_MS,
        }
    }

    /// Restores a clock from the last stamp this device issued or observed.
    pub fn resume(device_id: DeviceId, last: Hlc) -> HybridClock {
        HybridClock {
            device_id,
            physical_ms: last.physical_ms,
            logical: last.logical,
            max_drift_ms: DEFAULT_MAX_DRIFT_MS,
        }
    }

    pub fn with_max_drift_ms(mut self, max_drift_ms: u64) -> HybridClock {
        self.max_drift_ms = max_drift_ms;
        self
    }

    /// Issues a stamp for a local event at wall time `wall_ms`.
    pub fn tick(&mut self, wall_ms: u64) -> Hlc {
        if wall_ms > self.physical_ms {
            self.physical_ms = wall_ms;
            self.logical = 0;
        } else {
            self.bump_logical();
        }
        self.current()
    }

    /// Merges a received stamp so later local stamps sort after it.
    ///
    /// Rejects stamps more than `max_drift_ms` ahead of `wall_ms`, and never
    /// returns a stamp past that same ceiling: when merging would overflow
    /// the logical counter and push `physical_ms` past `wall_ms +
    /// max_drift_ms` (a remote at the ceiling with a saturated logical
    /// counter), it returns [`SyncError::ClockDrift`] instead, so a peer with
    /// the same wall time and drift bound never fails its drift check on a
    /// stamp this clock issued. Honest clocks never come near `u32::MAX`
    /// logical ticks in one millisecond; this only stops a crafted stamp.
    /// On error the clock is left unchanged.
    pub fn observe(&mut self, remote: &Hlc, wall_ms: u64) -> SyncResult<Hlc> {
        let ceiling = wall_ms.saturating_add(self.max_drift_ms);
        if remote.physical_ms > ceiling {
            return Err(SyncError::ClockDrift {
                remote_ms: remote.physical_ms,
                local_ms: wall_ms,
                max_drift_ms: self.max_drift_ms,
            });
        }
        let mut next = self.clone();
        let max_phys = wall_ms.max(next.physical_ms).max(remote.physical_ms);
        if max_phys == next.physical_ms && max_phys == remote.physical_ms {
            next.logical = next.logical.max(remote.logical);
            next.bump_logical();
        } else if max_phys == next.physical_ms {
            next.bump_logical();
        } else if max_phys == remote.physical_ms {
            next.physical_ms = max_phys;
            next.logical = remote.logical;
            next.bump_logical();
        } else {
            next.physical_ms = max_phys;
            next.logical = 0;
        }
        if next.physical_ms > max_phys && next.physical_ms > ceiling {
            // Only a logical overflow moves physical time past `max_phys`.
            return Err(SyncError::ClockDrift {
                remote_ms: next.physical_ms,
                local_ms: wall_ms,
                max_drift_ms: self.max_drift_ms,
            });
        }
        *self = next;
        Ok(self.current())
    }

    fn bump_logical(&mut self) {
        match self.logical.checked_add(1) {
            Some(l) => self.logical = l,
            None => {
                // Logical overflow: advance physical time by 1 ms instead.
                self.physical_ms = self.physical_ms.saturating_add(1);
                self.logical = 0;
            }
        }
    }

    fn current(&self) -> Hlc {
        Hlc {
            physical_ms: self.physical_ms,
            logical: self.logical,
            device_id: self.device_id,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dev(b: u8) -> DeviceId {
        DeviceId([b; 16])
    }

    #[test]
    fn encode_preserves_order() {
        let stamps = [
            Hlc {
                physical_ms: 1,
                logical: 0,
                device_id: dev(9),
            },
            Hlc {
                physical_ms: 1,
                logical: 1,
                device_id: dev(0),
            },
            Hlc {
                physical_ms: 2,
                logical: 0,
                device_id: dev(0),
            },
            Hlc {
                physical_ms: 2,
                logical: 0,
                device_id: dev(1),
            },
            Hlc {
                physical_ms: u64::MAX,
                logical: u32::MAX,
                device_id: dev(0xff),
            },
        ];
        for w in stamps.windows(2) {
            assert!(w[0] < w[1]);
            assert!(w[0].encode() < w[1].encode());
        }
        for s in stamps {
            assert_eq!(Hlc::decode(&s.encode()).unwrap(), s);
        }
        assert!(Hlc::decode("nope").is_err());
    }

    #[test]
    fn clock_is_monotonic_across_wall_regression_and_observe() {
        let mut c = HybridClock::new(dev(1));
        let a = c.tick(1000);
        let b = c.tick(900); // wall clock went backwards
        assert!(b > a);
        let remote = Hlc {
            physical_ms: 1500,
            logical: 7,
            device_id: dev(2),
        };
        let seen = c.observe(&remote, 1000).unwrap();
        assert!(seen > remote);
        let next = c.tick(1000);
        assert!(next > seen);
    }

    #[test]
    fn observe_rejects_far_future_stamps() {
        let mut c = HybridClock::new(dev(1)).with_max_drift_ms(1000);
        let remote = Hlc {
            physical_ms: 10_000,
            logical: 0,
            device_id: dev(2),
        };
        let err = c.observe(&remote, 1000).unwrap_err();
        assert_eq!(err.code(), "ClockDrift");
    }

    #[test]
    fn logical_overflow_never_issues_a_stamp_past_the_drift_bound() {
        let wall = 1_000;
        let drift = 1_000;
        let ceiling = wall + drift;

        // Remote at the drift ceiling with a saturated logical counter:
        // merging it would overflow into physical_ms = ceiling + 1, which a
        // peer at the same wall time rejects. Refuse it and keep the clock.
        let mut c = HybridClock::new(dev(1)).with_max_drift_ms(drift);
        let before = c.tick(wall);
        let saturated = Hlc {
            physical_ms: ceiling,
            logical: u32::MAX,
            device_id: dev(2),
        };
        let err = c.observe(&saturated, wall).unwrap_err();
        assert_eq!(err.code(), "ClockDrift");
        assert_eq!(c.current(), before, "clock unchanged on error");

        // One below saturation merges to (ceiling, u32::MAX): still within
        // the bound, so it is accepted.
        let nearly = Hlc {
            logical: u32::MAX - 1,
            ..saturated
        };
        let out = c.clone().observe(&nearly, wall).unwrap();
        assert_eq!((out.physical_ms, out.logical), (ceiling, u32::MAX));

        // Same when the local clock itself sits at the ceiling.
        let mut at_ceiling = HybridClock::resume(
            dev(1),
            Hlc {
                physical_ms: ceiling,
                logical: 7,
                device_id: dev(1),
            },
        )
        .with_max_drift_ms(drift);
        assert!(at_ceiling.observe(&saturated, wall).is_err());

        // Every stamp observe() returns passes the drift check of a peer at
        // the same wall time, including when overflow advanced physical time.
        for (phys, logical) in [
            (ceiling, u32::MAX - 2),
            (ceiling - 1, u32::MAX),
            (wall, u32::MAX),
        ] {
            let mut c = HybridClock::new(dev(1)).with_max_drift_ms(drift);
            let remote = Hlc {
                physical_ms: phys,
                logical,
                device_id: dev(2),
            };
            let out = c.observe(&remote, wall).unwrap();
            assert!(out > remote, "{phys}/{logical}");
            assert!(out.physical_ms <= ceiling, "{phys}/{logical}: {out:?}");
            let mut peer = HybridClock::new(dev(3)).with_max_drift_ms(drift);
            peer.observe(&out, wall)
                .unwrap_or_else(|e| panic!("{phys}/{logical}: peer rejected {out:?}: {e}"));
        }
    }
}
