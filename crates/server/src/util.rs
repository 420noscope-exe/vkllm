//! Time formatting, durations and small helpers.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

fn civil(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

/// RFC 3339 in UTC with nanoseconds, like Go's time.Time JSON encoding.
pub fn rfc3339(t: SystemTime) -> String {
    let d = t.duration_since(UNIX_EPOCH).unwrap_or_default();
    let secs = d.as_secs() as i64;
    let (y, mo, da) = civil(secs.div_euclid(86400));
    let rem = secs.rem_euclid(86400);
    format!(
        "{y:04}-{mo:02}-{da:02}T{:02}:{:02}:{:02}.{:09}Z",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60,
        d.subsec_nanos()
    )
}

pub fn now_rfc3339() -> String {
    rfc3339(SystemTime::now())
}

pub fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

pub fn http_date() -> String {
    const DAYS: [&str; 7] = ["Thu", "Fri", "Sat", "Sun", "Mon", "Tue", "Wed"];
    const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    let secs = unix_now() as i64;
    let days = secs.div_euclid(86400);
    let (y, m, d) = civil(days);
    let rem = secs.rem_euclid(86400);
    format!(
        "{}, {d:02} {} {y} {:02}:{:02}:{:02} GMT",
        DAYS[days.rem_euclid(7) as usize],
        MONTHS[m as usize - 1],
        rem / 3600,
        rem % 3600 / 60,
        rem % 60
    )
}

/// How long to keep a model loaded after a request.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum KeepAlive {
    /// Never unload (negative `keep_alive`).
    Forever,
    /// Unload after this long idle (zero: right after the request).
    For(Duration),
}

/// Parses Ollama's `keep_alive`: seconds as a number, or "5m", "1h30m", "-1", "0".
pub fn parse_keep_alive(v: &serde_json::Value) -> Option<KeepAlive> {
    match v {
        serde_json::Value::Number(n) => {
            let s = n.as_f64()?;
            Some(if s < 0.0 { KeepAlive::Forever } else { KeepAlive::For(Duration::from_secs_f64(s)) })
        }
        serde_json::Value::String(s) => parse_duration(s),
        _ => None,
    }
}

/// Numbers are seconds; units `h`, `m`, `s`, `ms` can be combined;
/// a leading `-` means forever. `None` for empty or malformed input.
pub fn parse_duration(s: &str) -> Option<KeepAlive> {
    let s = s.trim();
    if s.is_empty() {
        return None;
    }
    if s.starts_with('-') {
        return Some(KeepAlive::Forever);
    }
    if let Ok(secs) = s.parse::<f64>() {
        return Some(KeepAlive::For(Duration::from_secs_f64(secs)));
    }
    let mut total = 0f64;
    let mut num = String::new();
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c.is_ascii_digit() || c == '.' {
            num.push(c);
            continue;
        }
        let mut unit = c.to_string();
        if c == 'm' && chars.peek() == Some(&'s') {
            unit.push(chars.next().unwrap());
        }
        let v: f64 = num.parse().ok()?;
        num.clear();
        total += v * match unit.as_str() {
            "h" => 3600.0,
            "m" => 60.0,
            "s" => 1.0,
            "ms" => 0.001,
            _ => return None,
        };
    }
    if !num.is_empty() {
        total += num.parse::<f64>().ok()?;
    }
    Some(KeepAlive::For(Duration::from_secs_f64(total)))
}

/// "494.03M", "7.6B": Ollama's parameter_size.
pub fn param_size(n: u64) -> String {
    let n = n as f64;
    if n >= 1e9 {
        format!("{:.1}B", n / 1e9)
    } else if n >= 1e6 {
        format!("{:.2}M", n / 1e6)
    } else {
        format!("{:.0}K", n / 1e3)
    }
}

/// Random-looking id suffix for OpenAI responses.
pub fn short_id() -> String {
    let t = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos() as u64;
    let mut z = t ^ 0x9E37_79B9_7F4A_7C15;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    format!("{:x}", z ^ (z >> 31))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn durations() {
        assert_eq!(parse_duration("5m"), Some(KeepAlive::For(Duration::from_secs(300))));
        assert_eq!(parse_duration("1h30m"), Some(KeepAlive::For(Duration::from_secs(5400))));
        assert_eq!(parse_duration("-1"), Some(KeepAlive::Forever));
        assert_eq!(parse_duration("0"), Some(KeepAlive::For(Duration::ZERO)));
        assert_eq!(rfc3339(UNIX_EPOCH + Duration::from_secs(86400 * 365)), "1971-01-01T00:00:00.000000000Z");
    }
}

/// Standard base64 (with padding).
pub fn base64(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            out.push(if i <= c.len() { T[(n >> (18 - 6 * i)) as usize & 63] as char } else { '=' });
        }
    }
    out
}

/// Decodes standard or URL-safe base64, with or without padding; spaces
/// and line breaks are skipped. A `data:...;base64,` prefix is dropped, so
/// data URLs decode too. `None` if anything else is in the way.
pub fn decode_base64(s: &str) -> Option<Vec<u8>> {
    let s = s.trim();
    let s = match s.strip_prefix("data:") {
        Some(rest) => rest.split_once(";base64,")?.1,
        None => s,
    };
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    let (mut acc, mut bits) = (0u32, 0u32);
    let mut pad = false;
    for c in s.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' => {
                pad = true;
                continue;
            }
            b' ' | b'\t' | b'\r' | b'\n' => continue,
            _ => return None,
        };
        if pad {
            return None;
        }
        acc = acc << 6 | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    // Leftover bits must be zero padding of the last byte, and never a whole 6-bit group.
    (bits < 6 && acc == 0).then_some(out)
}

#[cfg(test)]
mod base64_tests {
    use super::*;

    #[test]
    fn round_trip() {
        for data in [&b""[..], b"f", b"fo", b"foo", b"foob", b"fooba", b"foobar", &[0xff, 0xfe, 0x00, 0x80]] {
            let enc = base64(data);
            assert_eq!(decode_base64(&enc).as_deref(), Some(data), "{enc}");
            assert_eq!(decode_base64(enc.trim_end_matches('=')).as_deref(), Some(data));
        }
        assert_eq!(decode_base64("data:image/png;base64,Zm9v\n").as_deref(), Some(&b"foo"[..]));
        assert_eq!(decode_base64("_-8").as_deref(), Some(&[0xff, 0xef][..]));
        assert_eq!(decode_base64("Zm9v!"), None);
        assert_eq!(decode_base64("Zm=9v"), None);
        assert_eq!(decode_base64("Z"), None);
        assert_eq!(decode_base64("http://example.com/a.png"), None);
    }
}
