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
    /// Rejects stamps more than `max_drift_ms` ahead of `wall_ms`.
    pub fn observe(&mut self, remote: &Hlc, wall_ms: u64) -> SyncResult<Hlc> {
        if remote.physical_ms > wall_ms.saturating_add(self.max_drift_ms) {
            return Err(SyncError::ClockDrift {
                remote_ms: remote.physical_ms,
                local_ms: wall_ms,
                max_drift_ms: self.max_drift_ms,
            });
        }
        let max_phys = wall_ms.max(self.physical_ms).max(remote.physical_ms);
        if max_phys == self.physical_ms && max_phys == remote.physical_ms {
            self.logical = self.logical.max(remote.logical);
            self.bump_logical();
        } else if max_phys == self.physical_ms {
            self.bump_logical();
        } else if max_phys == remote.physical_ms {
            self.physical_ms = max_phys;
            self.logical = remote.logical;
            self.bump_logical();
        } else {
            self.physical_ms = max_phys;
            self.logical = 0;
        }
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
}
