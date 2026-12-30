//! The log's records. A tick's number, its `prev` and its root follow from what comes before it in the
//! file, so only what is its own is written: about 110 bytes, where its JSON takes a thousand.
use crate::store::{Accepted, Seen, Tag};
use alethes_core::*;
use std::io::{ErrorKind, Read};

pub(crate) const MAGIC: &[u8; 8] = b"boreal\x02\n";

const TICK: u8 = 1;
const LEAF: u8 = 2;
const ENTRY: u8 = 3;
// far more than a notary has beacon sources and peers; it bounds what one record can take up
pub(crate) const MAX_LINKS: usize = 100;
pub(crate) const MAX_RECORD: u64 = 1 + 8 + 32 + 2 + 33 * MAX_LINKS as u64 + 64;

pub(crate) enum Record {
    /// Time, entropy, the links besides `prev`, signature.
    Tick(u64, Hash32, Vec<Link>, Sig),
    /// A receipt's id.
    Leaf(Hash32),
    /// What the journal keeps of an entry.
    Entry(Accepted),
}

pub(crate) fn tick(t: &Signed) -> Vec<u8> {
    let b = &t.block;
    let own = || b.links.iter().filter(|l| l.rel != rel::PREV);
    let data = b.tick_data().expect("a tick");
    assert!(own().count() <= MAX_LINKS, "the notary makes no such tick");
    let mut out = vec![TICK];
    out.extend(b.time_ms.to_be_bytes());
    out.extend(data.entropy.0);
    out.extend((own().count() as u16).to_be_bytes());
    for l in own() {
        out.push(l.rel);
        out.extend(l.id.0);
    }
    out.extend(t.sig.expect("ticks are signed").0);
    out
}

pub(crate) fn leaf(id: &Hash32) -> Vec<u8> {
    [&[LEAF][..], &id.0].concat()
}

/// Ties a journal entry to its leaf: neither is any use if the other did not arrive whole.
pub(crate) fn sum(a: &Accepted, leaf: &Hash32) -> [u8; 8] {
    let all = [&fields(a)[..], &leaf.0].concat();
    h(&all).0[..8].try_into().unwrap()
}

/// Whether the leaf an entry counts on is in the log where the entry says.
pub(crate) fn vouches(a: &Accepted, log: &std::fs::File) -> bool {
    use std::os::unix::fs::FileExt;
    let mut there = [0; 33];
    let at = a.log_end.checked_sub(there.len() as u64);
    at.is_some_and(|at| log.read_exact_at(&mut there, at).is_ok())
        && there[0] == LEAF
        && sum(a, &Hash32(there[1..].try_into().unwrap())) == a.sum
}

pub(crate) fn kept(a: &Accepted) -> Vec<u8> {
    [&fields(a)[..], &a.sum].concat()
}

fn fields(a: &Accepted) -> Vec<u8> {
    let mut out = vec![ENTRY, a.kind];
    out.extend(a.seq.to_be_bytes());
    for tag in [&a.author, &a.session, &a.entry] {
        out.extend(tag);
    }
    out.extend(a.seen.time_ms.to_be_bytes());
    out.extend(a.seen.seq.to_be_bytes());
    out.extend(a.seen.tick.0);
    out.extend(a.log_end.to_be_bytes());
    out
}

fn take<const N: usize>(r: &mut impl Read) -> std::io::Result<[u8; N]> {
    let mut b = [0; N];
    r.read_exact(&mut b)?;
    Ok(b)
}

fn bad(why: &str) -> std::io::Error {
    std::io::Error::new(ErrorKind::InvalidData, why)
}

/// The next record and its length; `None` at the end of the file, a record cut short included.
pub(crate) fn read(r: &mut impl Read) -> std::io::Result<Option<(Record, u64)>> {
    match whole(r) {
        Ok(found) => Ok(Some(found)),
        Err(e) if e.kind() == ErrorKind::UnexpectedEof => Ok(None),
        Err(e) => Err(e),
    }
}

fn whole(r: &mut impl Read) -> std::io::Result<(Record, u64)> {
    let [kind] = take::<1>(r)?;
    Ok(match kind {
        TICK => {
            let time_ms = u64::from_be_bytes(take(r)?);
            let entropy = Hash32(take(r)?);
            let n = u16::from_be_bytes(take(r)?);
            if n as usize > MAX_LINKS {
                return Err(bad("a tick with too many links"));
            }
            let mut links = Vec::with_capacity(n as usize);
            for _ in 0..n {
                let [rel] = take::<1>(r)?;
                links.push(Link::to(rel, Hash32(take(r)?)));
            }
            let sig = Sig(take(r)?);
            let size = 1 + 8 + 32 + 2 + 33 * u64::from(n) + 64;
            (Record::Tick(time_ms, entropy, links, sig), size)
        }
        LEAF => (Record::Leaf(Hash32(take(r)?)), 33),
        ENTRY => {
            let [kind] = take::<1>(r)?;
            let seq = u64::from_be_bytes(take(r)?);
            let (author, session, entry): (Tag, Tag, Tag) = (take(r)?, take(r)?, take(r)?);
            let time_ms = u64::from_be_bytes(take(r)?);
            let seen = Seen {
                seq: u64::from_be_bytes(take(r)?),
                tick: Hash32(take(r)?),
                time_ms,
            };
            let a = Accepted {
                kind,
                seq,
                author,
                session,
                entry,
                seen,
                log_end: u64::from_be_bytes(take(r)?),
                sum: take(r)?,
            };
            (Record::Entry(a), 1 + 1 + 8 + 48 + 16 + 32 + 8 + 8)
        }
        _ => return Err(bad("an unknown record")),
    })
}
