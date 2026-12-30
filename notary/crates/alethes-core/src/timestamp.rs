//! Answers from public timestamp services, as carried in beacon blocks.
//!
//! What is read here is what a token says: the hash it covers and the
//! service's time. No signature or certificate chain is verified.
use crate::types::Hash32;
use sha2::{Digest, Sha512};

pub const RFC3161: &str = "rfc3161/";
pub const ROUGHTIME: &str = "roughtime/";
pub const OTS: &str = "ots/";

/// Whether a beacon source is a timestamp service, whose blocks link the tick they cover.
pub fn is_service(source: &str) -> bool {
    [RFC3161, ROUGHTIME, OTS]
        .iter()
        .any(|kind| source.starts_with(kind))
}

/// What a token vouches for: a hash, and the time the service put on it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stamp {
    pub covers: Vec<u8>,
    pub time_ms: u64,
}

/// Reads a timestamp beacon's value. `Ok(None)` is a kind that says nothing
/// that can be read without the service: an OpenTimestamps pending attestation.
pub fn read(source: &str, value: &[u8]) -> Result<Option<Stamp>, String> {
    if source.starts_with(RFC3161) {
        let stamp = rfc3161_read(value).ok_or("not a timestamp token that can be read")?;
        Ok(Some(stamp))
    } else if source.starts_with(ROUGHTIME) {
        let stamp = roughtime_read(value).ok_or("not a Roughtime exchange that can be read")?;
        Ok(Some(stamp))
    } else if source.starts_with(OTS) {
        Ok(None)
    } else {
        Err("not a timestamp service".into())
    }
}

pub fn der(tag: u8, content: &[u8]) -> Vec<u8> {
    let mut out = vec![tag];
    match content.len() {
        n if n < 0x80 => out.push(n as u8),
        n => {
            let bytes = n.to_be_bytes();
            let skip = bytes.iter().take_while(|b| **b == 0).count();
            out.push(0x80 | (bytes.len() - skip) as u8);
            out.extend(&bytes[skip..]);
        }
    }
    out.extend(content);
    out
}

// one element: its tag, its content, and what follows it
fn tlv(input: &[u8]) -> Option<(u8, &[u8], &[u8])> {
    let (&tag, rest) = input.split_first()?;
    let (&first, rest) = rest.split_first()?;
    let (len, rest) = if first < 0x80 {
        (first as usize, rest)
    } else {
        let n = (first & 0x7f) as usize;
        // indefinite lengths are not DER, and nothing here is over 4 GiB
        if n == 0 || n > 4 || rest.len() < n {
            return None;
        }
        let len = rest[..n]
            .iter()
            .fold(0usize, |acc, b| acc << 8 | *b as usize);
        (len, &rest[n..])
    };
    (rest.len() >= len).then(|| (tag, &rest[..len], &rest[len..]))
}

fn expect(input: &[u8], tag: u8) -> Option<(&[u8], &[u8])> {
    let (found, content, rest) = tlv(input)?;
    (found == tag).then_some((content, rest))
}

const SEQUENCE: u8 = 0x30;
const SET: u8 = 0x31;
const INTEGER: u8 = 0x02;
const OCTETS: u8 = 0x04;
const OID: u8 = 0x06;
const EXPLICIT_0: u8 = 0xa0;
pub(crate) const SHA256: [u8; 9] = [0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x01];
pub(crate) const SIGNED_DATA: [u8; 9] = [0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x07, 0x02];
pub(crate) const TST_INFO: [u8; 11] = [
    0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x09, 0x10, 0x01, 0x04,
];

/// An RFC 3161 request for a SHA-256 imprint, asking for the signer's certificate.
pub fn rfc3161_request(digest: &Hash32) -> Vec<u8> {
    let algorithm = der(SEQUENCE, &[der(OID, &SHA256), der(0x05, &[])].concat());
    let imprint = der(SEQUENCE, &[algorithm, der(OCTETS, &digest.0)].concat());
    let cert_req = der(0x01, &[0xff]);
    der(SEQUENCE, &[der(INTEGER, &[1]), imprint, cert_req].concat())
}

/// The token inside a granted RFC 3161 response.
pub fn rfc3161_token(response: &[u8]) -> Option<&[u8]> {
    let (resp, _) = expect(response, SEQUENCE)?;
    let (status, token) = expect(resp, SEQUENCE)?;
    let (granted, _) = expect(status, INTEGER)?;
    // 0 granted, 1 granted with modifications
    let ok = matches!(granted, [0] | [1]);
    let (_, _, after) = tlv(token)?;
    (ok && after.is_empty()).then_some(token)
}

/// The imprint and time in an RFC 3161 token.
pub fn rfc3161_read(token: &[u8]) -> Option<Stamp> {
    let (content_info, _) = expect(token, SEQUENCE)?;
    let (oid, rest) = expect(content_info, OID)?;
    if oid != SIGNED_DATA {
        return None;
    }
    let (wrapped, _) = expect(rest, EXPLICIT_0)?;
    let (signed, _) = expect(wrapped, SEQUENCE)?;
    let (_, rest) = expect(signed, INTEGER)?;
    let (_, rest) = expect(rest, SET)?;
    let (encap, _) = expect(rest, SEQUENCE)?;
    let (oid, rest) = expect(encap, OID)?;
    if oid != TST_INFO {
        return None;
    }
    let (wrapped, _) = expect(rest, EXPLICIT_0)?;
    let (info, _) = expect(wrapped, OCTETS)?;
    let (info, _) = expect(info, SEQUENCE)?;
    let (_, rest) = expect(info, INTEGER)?;
    let (_, rest) = expect(rest, OID)?;
    let (imprint, rest) = expect(rest, SEQUENCE)?;
    let (_, hashed) = expect(imprint, SEQUENCE)?;
    let (covers, _) = expect(hashed, OCTETS)?;
    let (_, rest) = expect(rest, INTEGER)?;
    let (time, _) = expect(rest, 0x18)?;
    Some(Stamp {
        covers: covers.to_vec(),
        time_ms: generalized_time(std::str::from_utf8(time).ok()?)?,
    })
}

// "YYYYMMDDHHMMSS[.f...]Z" as milliseconds since 1970
fn generalized_time(text: &str) -> Option<u64> {
    let text = text.strip_suffix('Z')?;
    let (whole, fraction) = text.split_once('.').unwrap_or((text, ""));
    if whole.len() != 14 || !whole.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let part = |from: usize, to: usize| whole[from..to].parse::<u64>().ok();
    let (y, m, d) = (part(0, 4)?, part(4, 6)?, part(6, 8)?);
    let (hh, mm, ss) = (part(8, 10)?, part(10, 12)?, part(12, 14)?);
    if y < 1970 || !(1..=12).contains(&m) || !(1..=31).contains(&d) || hh > 23 || mm > 59 || ss > 60
    {
        return None;
    }
    // days from civil, for the proleptic Gregorian calendar
    let y_adj = if m <= 2 { y - 1 } else { y };
    let era = y_adj / 400;
    let yoe = y_adj - era * 400;
    let doy = (153 * ((m + 9) % 12) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = (era * 146_097 + doe).checked_sub(719_468)?;
    let mut ms = 0;
    for (i, digit) in fraction.bytes().take(3).enumerate() {
        if !digit.is_ascii_digit() {
            return None;
        }
        ms += (digit - b'0') as u64 * [100, 10, 1][i];
    }
    Some((days * 86_400 + hh * 3600 + mm * 60 + ss) * 1000 + ms)
}

const ROUGHTIME_MAGIC: &[u8; 8] = b"ROUGHTIM";
const ROUGHTIME_VERSION: u32 = 0x8000_000b;

/// A Roughtime message: tags in ascending order, each with its value.
pub fn roughtime_map(tags: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let mut out = (tags.len() as u32).to_le_bytes().to_vec();
    let mut end = 0u32;
    for (_, value) in &tags[..tags.len().saturating_sub(1)] {
        end += value.len() as u32;
        out.extend(end.to_le_bytes());
    }
    for (tag, _) in tags {
        out.extend(*tag);
    }
    for (_, value) in tags {
        out.extend(*value);
    }
    out
}

pub fn roughtime_frame(message: &[u8]) -> Vec<u8> {
    let mut out = ROUGHTIME_MAGIC.to_vec();
    out.extend((message.len() as u32).to_le_bytes());
    out.extend(message);
    out
}

/// A Roughtime request carrying `nonce`, padded to the size a server will answer.
pub fn roughtime_request(nonce: &Hash32) -> Vec<u8> {
    let padding = [0u8; 952];
    let version = ROUGHTIME_VERSION.to_le_bytes();
    roughtime_frame(&roughtime_map(&[
        (b"VER\0", &version),
        (b"NONC", &nonce.0),
        (b"ZZZZ", &padding),
    ]))
}

fn roughtime_get<'a>(message: &'a [u8], tag: &[u8; 4]) -> Option<&'a [u8]> {
    let word = |at: usize| -> Option<usize> {
        let bytes = message.get(at..at + 4)?;
        Some(u32::from_le_bytes(bytes.try_into().ok()?) as usize)
    };
    let n = word(0)?;
    if n == 0 || n > 64 {
        return None;
    }
    let (tags, values) = (4 * n, 8 * n);
    let i = (0..n).find(|i| message.get(tags + 4 * i..tags + 4 * i + 4) == Some(tag))?;
    let from = if i == 0 { 0 } else { word(4 * i)? };
    let to = if i + 1 == n {
        message.len().checked_sub(values)?
    } else {
        word(4 * (i + 1))?
    };
    message.get(values + from..values + to)
}

// one framed message, and what follows it
fn roughtime_unframe(packet: &[u8]) -> Option<(&[u8], &[u8])> {
    let rest = packet.strip_prefix(ROUGHTIME_MAGIC)?;
    let len = u32::from_le_bytes(rest.get(..4)?.try_into().ok()?) as usize;
    let message = rest.get(4..4 + len)?;
    Some((message, &rest[4 + len..]))
}

/// The Merkle leaf a Roughtime server signs for one nonce.
pub fn roughtime_leaf(nonce: &[u8]) -> [u8; 32] {
    sha512_32(&[&[0], nonce])
}

fn sha512_32(parts: &[&[u8]]) -> [u8; 32] {
    let mut hasher = Sha512::new();
    for part in parts {
        hasher.update(part);
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(&hasher.finalize()[..32]);
    out
}

/// The nonce and time of a Roughtime exchange: the request as sent, then the
/// response. The nonce counts only if it leads to the root the server signed.
pub fn roughtime_read(exchange: &[u8]) -> Option<Stamp> {
    let (request, response) = roughtime_unframe(exchange)?;
    let (response, after) = roughtime_unframe(response)?;
    if !after.is_empty() {
        return None;
    }
    let nonce = roughtime_get(request, b"NONC")?;
    let signed = roughtime_get(response, b"SREP")?;
    let root = roughtime_get(signed, b"ROOT")?;
    let path = roughtime_get(response, b"PATH")?;
    let index = roughtime_get(response, b"INDX")?;
    let index = u32::from_le_bytes(index.try_into().ok()?);
    if path.len() % 32 != 0 || path.len() > 32 * 32 {
        return None;
    }
    // drafts differ on which side a sibling goes; either way the nonce is bound to the root
    let leads = [false, true].iter().any(|flip| {
        let mut hash = sha512_32(&[&[0], nonce]);
        for (level, node) in path.chunks(32).enumerate() {
            let right = (index >> level & 1 == 1) != *flip;
            hash = if right {
                sha512_32(&[&[1], node, &hash])
            } else {
                sha512_32(&[&[1], &hash, node])
            };
        }
        hash == root
    });
    let midpoint = roughtime_get(signed, b"MIDP")?;
    let seconds = u64::from_le_bytes(midpoint.try_into().ok()?);
    leads.then(|| Stamp {
        covers: nonce.to_vec(),
        time_ms: seconds.saturating_mul(1000),
    })
}

// long-term keys of the servers whose signatures can be checked here
const ROUGHTIME_KEYS: [(&str, &str); 1] = [(
    "roughtime/roughtime.cloudflare.com",
    "d060fb737c8ff3111ce19976cdeb8dd9294bbc3555a1c8ec3d22fcfd197fef38",
)];

/// Whether the server's long-term key stands behind a Roughtime exchange; None where that key is not known.
pub fn roughtime_signed(source: &str, exchange: &[u8]) -> Option<bool> {
    let (_, key) = ROUGHTIME_KEYS.iter().find(|(name, _)| *name == source)?;
    let key = Hash32::from_hex(key).expect("a constant");
    Some(roughtime_vouched(&key, exchange).unwrap_or(false))
}

// The long-term key signs a short-lived one and the days it is for; that one signs the answer.
fn roughtime_vouched(key: &Hash32, exchange: &[u8]) -> Option<bool> {
    let stamp = roughtime_read(exchange)?;
    let (_, response) = roughtime_unframe(exchange)?;
    let (response, _) = roughtime_unframe(response)?;
    let cert = roughtime_get(response, b"CERT")?;
    let delegation = roughtime_get(cert, b"DELE")?;
    let online = Hash32(roughtime_get(delegation, b"PUBK")?.try_into().ok()?);
    let time = |tag| -> Option<u64> {
        let bytes = roughtime_get(delegation, tag)?;
        Some(u64::from_le_bytes(bytes.try_into().ok()?))
    };
    let seconds = stamp.time_ms / 1000;
    let in_time = (time(b"MINT")?..=time(b"MAXT")?).contains(&seconds);
    let signed = |by: &Hash32, context: &[u8], message: &[u8], sig: &[u8]| {
        let sig = ed25519_dalek::Signature::from_slice(sig).ok()?;
        let key = ed25519_dalek::VerifyingKey::from_bytes(&by.0).ok()?;
        Some(
            key.verify_strict(&[context, message].concat(), &sig)
                .is_ok(),
        )
    };
    // later drafts dropped two dashes
    let mut delegated = false;
    for context in [
        &b"RoughTime v1 delegation signature\0"[..],
        &b"RoughTime v1 delegation signature--\0"[..],
    ] {
        delegated |= signed(key, context, delegation, roughtime_get(cert, b"SIG\0")?)?;
    }
    let answered = signed(
        &online,
        b"RoughTime v1 response signature\0",
        roughtime_get(response, b"SREP")?,
        roughtime_get(response, b"SIG\0")?,
    )?;
    Some(in_time && delegated && answered)
}

#[cfg(test)]
mod tests {
    use super::*;

    macro_rules! fixture {
        ($name:literal) => {
            include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/fixtures/",
                $name
            ))
        };
    }

    // the digest every fixture was asked to cover
    fn digest() -> Hash32 {
        Hash32::from_hex(include_str!("../tests/fixtures/digest.hex").trim()).unwrap()
    }

    #[test]
    fn rfc3161_request_is_what_openssl_writes() {
        // openssl ts -query -digest <digest> -sha256 -cert -no_nonce
        let want = format!(
            "30390201013031300d060960864801650304020105000420{}0101ff",
            digest()
        );
        assert_eq!(hex::encode(rfc3161_request(&digest())), want);
    }

    #[test]
    fn rfc3161_tokens_from_three_services_are_read() {
        // times as `openssl ts -reply -text` prints them for the same files
        let cases: [(&[u8], u64); 3] = [
            (fixture!("timestamp.digicert.com.tsr"), 1_797_949_032_000),
            (fixture!("freetsa.org.tsr"), 1_797_949_032_537),
            (
                fixture!("rfc3161timestamp.globalsign.com.tsr"),
                1_797_949_033_000,
            ),
        ];
        for (response, time_ms) in cases {
            let token = rfc3161_token(response).unwrap();
            let stamp = rfc3161_read(token).unwrap();
            assert_eq!(stamp.covers, digest().0);
            assert_eq!(stamp.time_ms, time_ms);
            assert_eq!(read("rfc3161/host", token), Ok(Some(stamp)));
            // a token cut short is not read as something else
            assert!(rfc3161_read(&token[..token.len() - 1]).is_none());
        }
        let refused = der(SEQUENCE, &der(SEQUENCE, &der(INTEGER, &[2])));
        assert!(rfc3161_token(&refused).is_none());
    }

    #[test]
    fn generalized_time_is_read_to_the_millisecond() {
        assert_eq!(generalized_time("19700101000000Z"), Some(0));
        assert_eq!(generalized_time("20000229120000Z"), Some(951_825_600_000));
        assert_eq!(
            generalized_time("20261222141712.537Z"),
            Some(1_797_949_032_537)
        );
        assert_eq!(
            generalized_time("20261222141712.5Z"),
            Some(1_797_949_032_500)
        );
        assert_eq!(generalized_time("20261222141712"), None);
        assert_eq!(generalized_time("2026122214171Z"), None);
    }

    #[test]
    fn roughtime_exchange_binds_the_nonce_to_the_signed_root() {
        let request = roughtime_request(&digest());
        assert_eq!(request.len(), 1024);
        assert_eq!(request, fixture!("rough.req"));
        let mut exchange = request.clone();
        exchange.extend(fixture!("rough.resp"));
        let stamp = roughtime_read(&exchange).unwrap();
        assert_eq!(stamp.covers, digest().0);
        assert_eq!(stamp.time_ms, 1_797_949_033_000);

        let cloudflare = "roughtime/roughtime.cloudflare.com";
        assert_eq!(roughtime_signed(cloudflare, &exchange), Some(true));
        assert_eq!(roughtime_signed("roughtime/elsewhere", &exchange), None);
        // what is not signed can be changed, but then the answer still says the same
        for at in (request.len() + 12..exchange.len()) {
            let mut changed = exchange.clone();
            changed[at] ^= 1;
            if roughtime_signed(cloudflare, &changed) == Some(true) {
                assert_eq!(roughtime_read(&changed), Some(stamp.clone()), "{at}");
            }
        }

        // the same response does not vouch for another nonce
        let mut other = roughtime_request(&Hash32([7; 32]));
        other.extend(fixture!("rough.resp"));
        assert!(roughtime_read(&other).is_none());
        assert!(roughtime_read(&request).is_none());
    }

    #[test]
    fn an_opentimestamps_answer_says_nothing_readable() {
        assert_eq!(
            read("ots/a.pool.opentimestamps.org", fixture!("ots.bin")),
            Ok(None)
        );
        assert!(read("drand/x", b"").is_err());
        assert!(is_service("roughtime/roughtime.cloudflare.com") && !is_service("solana"));
    }
}
