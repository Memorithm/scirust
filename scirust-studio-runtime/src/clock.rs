//! Wall-clock UTC timestamps for run records, on `std` alone.
//!
//! This replaces the `chrono` dependency (RUSTSEC-2026-0543, unmaintained).
//! Studio only ever needs "now, in UTC" rendered two ways, so the civil-date
//! conversion is done here instead of pulling in a calendar crate:
//!
//! - [`UtcTimestamp::to_rfc3339`] reproduces `chrono::DateTime<Utc>::to_rfc3339`
//!   byte for byte (`+00:00` suffix, fractional seconds trimmed to 0, 3, 6
//!   or 9 digits), so existing `started_at_rfc3339` / `completed_at_rfc3339`
//!   fields keep their exact serialized shape;
//! - [`UtcTimestamp::to_compact`] renders `%Y%m%dT%H%M%SZ` for run ids.

use std::time::{SystemTime, UNIX_EPOCH};

/// A UTC instant with nanosecond precision, measured from the Unix epoch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct UtcTimestamp {
    secs: i64,
    nanos: u32,
}

impl UtcTimestamp {
    /// The current system time.
    pub fn now() -> Self {
        Self::from(SystemTime::now())
    }

    /// Build from seconds and nanoseconds since the Unix epoch.
    ///
    /// Panics if `nanos >= 1_000_000_000`.
    pub fn from_unix(secs: i64, nanos: u32) -> Self {
        assert!(nanos < 1_000_000_000, "nanos out of range: {nanos}");
        Self { secs, nanos }
    }

    /// Milliseconds since the Unix epoch.
    pub fn unix_millis(&self) -> i64 {
        self.secs * 1000 + i64::from(self.nanos / 1_000_000)
    }

    fn civil(&self) -> (i64, u32, u32, u32, u32, u32) {
        let days = self.secs.div_euclid(86_400);
        let sod = self.secs.rem_euclid(86_400) as u32;
        let (y, m, d) = civil_from_days(days);
        (y, m, d, sod / 3600, (sod / 60) % 60, sod % 60)
    }

    /// RFC 3339 with a `+00:00` offset, identical to chrono's `to_rfc3339`.
    pub fn to_rfc3339(&self) -> String {
        let (y, mo, d, h, mi, s) = self.civil();
        let frac = if self.nanos == 0
        {
            String::new()
        }
        else if self.nanos.is_multiple_of(1_000_000)
        {
            format!(".{:03}", self.nanos / 1_000_000)
        }
        else if self.nanos.is_multiple_of(1_000)
        {
            format!(".{:06}", self.nanos / 1_000)
        }
        else
        {
            format!(".{:09}", self.nanos)
        };
        format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{s:02}{frac}+00:00")
    }

    /// Compact basic-format stamp `YYYYMMDDTHHMMSSZ` (whole seconds).
    pub fn to_compact(&self) -> String {
        let (y, mo, d, h, mi, s) = self.civil();
        format!("{y:04}{mo:02}{d:02}T{h:02}{mi:02}{s:02}Z")
    }
}

impl From<SystemTime> for UtcTimestamp {
    fn from(t: SystemTime) -> Self {
        match t.duration_since(UNIX_EPOCH)
        {
            Ok(d) => Self {
                secs: d.as_secs() as i64,
                nanos: d.subsec_nanos(),
            },
            Err(e) =>
            {
                // Before 1970: floor to the earlier whole second.
                let d = e.duration();
                let (secs, nanos) = if d.subsec_nanos() == 0
                {
                    (-(d.as_secs() as i64), 0)
                }
                else
                {
                    (-(d.as_secs() as i64) - 1, 1_000_000_000 - d.subsec_nanos())
                };
                Self { secs, nanos }
            },
        }
    }
}

/// Proleptic Gregorian (year, month, day) from days since 1970-01-01
/// (H. Hinnant, `civil_from_days`).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epoch() {
        let t = UtcTimestamp::from_unix(0, 0);
        assert_eq!(t.to_rfc3339(), "1970-01-01T00:00:00+00:00");
        assert_eq!(t.to_compact(), "19700101T000000Z");
    }

    #[test]
    fn fraction_digits_match_chrono_autosi() {
        // 2026-12-07T22:44:30Z
        let s = 1_796_683_470;
        assert_eq!(
            UtcTimestamp::from_unix(s, 0).to_rfc3339(),
            "2026-12-07T22:44:30+00:00"
        );
        assert_eq!(
            UtcTimestamp::from_unix(s, 120_000_000).to_rfc3339(),
            "2026-12-07T22:44:30.120+00:00"
        );
        assert_eq!(
            UtcTimestamp::from_unix(s, 123_456_000).to_rfc3339(),
            "2026-12-07T22:44:30.123456+00:00"
        );
        assert_eq!(
            UtcTimestamp::from_unix(s, 123_456_789).to_rfc3339(),
            "2026-12-07T22:44:30.123456789+00:00"
        );
        assert_eq!(
            UtcTimestamp::from_unix(s, 0).to_compact(),
            "20261207T224430Z"
        );
    }

    #[test]
    fn leap_day_and_century_boundaries() {
        // 2000-02-29T12:00:00Z and 2100-03-01T00:00:00Z
        assert_eq!(
            UtcTimestamp::from_unix(951_825_600, 0).to_rfc3339(),
            "2000-02-29T12:00:00+00:00"
        );
        assert_eq!(
            UtcTimestamp::from_unix(4_107_542_400, 0).to_rfc3339(),
            "2100-03-01T00:00:00+00:00"
        );
    }

    #[test]
    fn pre_epoch_floors() {
        let t = UtcTimestamp::from(UNIX_EPOCH - std::time::Duration::from_millis(1500));
        assert_eq!(t.to_rfc3339(), "1969-12-31T23:59:58.500+00:00");
        assert_eq!(t.unix_millis(), -1500);
    }

    #[test]
    fn millis() {
        assert_eq!(
            UtcTimestamp::from_unix(1_796_683_470, 987_654_321).unix_millis(),
            1_796_683_470_987
        );
    }
}
