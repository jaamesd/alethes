use crate::block::*;
use crate::bundle::Manifest;
use crate::enc::h;
use crate::evidence::{self, Carried};
use crate::pattern::{
    ACTIONS, Pattern, action, asks, epoch, epoch2, held_payload, parse_synthetic, patterns,
    shown_from,
};
use crate::timestamp::is_service;
use crate::types::*;
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::path::Path;

#[derive(Clone, Debug, Serialize)]
pub struct Policy {
    pub trusted: Vec<Hash32>,
    pub min_notaries: usize,
    pub max_window_ms: u64,
    /// how old, by its notary's clock, a receipt mixed into a slot may be
    pub max_receipt_age_ms: u64,
    pub min_slot_ms: u32,
    pub min_segment_ms: u32,
    /// longest stretch of slots no notary anchors that still passes; 0 accepts none
    pub max_gap_ms: u64,
    /// notaries that went back on what they signed: the recording is judged as if they had not been there
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub disowned: Vec<Hash32>,
}

impl Default for Policy {
    fn default() -> Self {
        Policy {
            trusted: vec![],
            min_notaries: 1,
            max_window_ms: 5000,
            max_receipt_age_ms: 1000,
            min_slot_ms: MIN_SLOT_MS,
            min_segment_ms: MIN_SEGMENT_MS,
            max_gap_ms: 0,
            disowned: vec![],
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Check {
    pub name: &'static str,
    pub ok: bool,
    pub detail: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct PartReport {
    pub rel: &'static str,
    pub id: Hash32,
    pub len: u64,
    /// bundle-relative, from `manifest.files`
    pub file: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct SegmentReport {
    pub index: u64,
    pub commit: Hash32,
    pub slots: usize,
    pub witnesses: usize,
    pub notaries: usize,
    pub recv_time_ms: Option<u64>,
    pub window_ms_min: Option<i64>,
    pub window_ms_max: Option<i64>,
    pub receipt_age_ms_max: Option<u64>,
    pub parts: Vec<PartReport>,
}

#[derive(Clone, Debug, Serialize)]
pub struct SlotReport {
    pub index: u64,
    /// the slot whose seed sets this slot's upper colour and torch level
    pub epoch: u64,
    /// the slot whose seed sets this slot's lower colour
    pub epoch2: u64,
    pub commit_index: u64,
    pub t_ms: u64,
    pub seed: Hash32,
    pub color_index: u8,
    pub color_name: &'static str,
    pub rgb: [u8; 3],
    pub color2_index: u8,
    pub color2_name: &'static str,
    pub rgb2: [u8; 3],
    pub torch_level: f64,
    pub qr: String,
    /// which symbol shows `qr`: 0 upper, 1 lower
    pub symbol: u8,
    /// under `EMIT_STEADY`, the text this slot puts on the lower symbol, if it changes that one
    #[serde(skip_serializing_if = "Option::is_none")]
    pub qr2: Option<String>,
    pub tick_time_ms: Option<u64>,
    pub window_ms: Option<i64>,
    /// false where enough notaries did not bound when this pattern was made
    pub anchored: bool,
}

/// One thing the person was asked to do, from the slot that first asked for it.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct ActionReport {
    pub slot: u64,
    pub t_ms: u64,
    pub index: u8,
    pub name: &'static str,
}

/// A run of slots that are not anchored: order and continuity hold, timing does not.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct GapReport {
    pub from_slot: u64,
    pub to_slot: u64,
    /// from the last tick before to the first receipt after, as enough notaries saw it
    pub ms: Option<u64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Report {
    pub ok: bool,
    pub session: Hash32,
    pub session_pk: Hash32,
    pub mode: u8,
    pub emitters: u8,
    pub witnesses: Vec<Hash32>,
    pub notaries: Vec<Hash32>,
    pub checks: Vec<Check>,
    pub segments: Vec<SegmentReport>,
    pub slots: Vec<SlotReport>,
    pub gaps: Vec<GapReport>,
    /// What the person was asked to do, if prompts were on.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub actions: Vec<ActionReport>,
    pub parts_verified: usize,
    pub parts_missing: usize,
    /// Whether `capture.json` is the one the recorder committed to: "signed", "changed", or "unsigned" if it
    /// committed to none that is here. None without that file.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub capture: Option<&'static str>,
    /// The session was closed right after its last commit. If not, what is here holds, but more may
    /// have followed it: an end cut off can be replaced by a close made later.
    pub closed: bool,
    /// Whether the recording itself holds all there is to check, or who else would have to be asked.
    pub evidence: Carried,
}

impl Report {
    pub fn failed(&self) -> Vec<&'static str> {
        self.checks
            .iter()
            .filter(|c| !c.ok)
            .map(|c| c.name)
            .collect()
    }
}

/// `capture.json` lies beside the parts and `files` cannot name it, so `read` is asked for it by this.
const CAPTURE: &str = "../capture.json";
/// What the `info` part that holds a copy of it starts with.
const CAPTURE_PART: &[u8] = b"CAP1";

/// The session's chain and everything its blocks and the notaries' lead to. A notary's own block needs nothing that
/// leads to it, since it is signed: a recorder keeps a few more ticks than it used.
fn belonging(
    chain: impl Iterator<Item = Hash32>,
    all: &HashMap<Hash32, &Block>,
) -> HashSet<Hash32> {
    let signed = all
        .iter()
        .filter(|(_, b)| matches!(b.kind, kind::TICK | kind::RECEIPT));
    let mut next: Vec<Hash32> = chain.chain(signed.map(|(id, _)| *id)).collect();
    let mut found = HashSet::new();
    while let Some(id) = next.pop() {
        if let Some(b) = all.get(&id).filter(|_| !found.contains(&id)) {
            found.insert(id);
            let links = b.links.iter().filter(|l| l.rel < rel::RAW);
            // a receipt for something else does not make that a part of this
            next.extend(links.filter(|l| l.rel != rel::ENTRY).map(|l| l.id));
        }
    }
    found
}

#[derive(Default)]
struct Acc {
    // a failure tagged with slots is one of liveness there, which an accepted gap covers
    fails: Vec<(String, Option<[u64; 2]>)>,
    leads: Vec<(String, Option<[u64; 2]>)>,
    seen: usize,
}

// how much later `a` is than `b`, for any two times somebody may claim
fn apart(a: u64, b: u64) -> i64 {
    let d = i128::from(a) - i128::from(b);
    d.clamp(i64::MIN.into(), i64::MAX.into()) as i64
}

impl Acc {
    fn fail(&mut self, msg: impl Into<String>) {
        self.fails.push((msg.into(), None));
    }
    // ahead of the per-slot failures it sums up
    fn lead(&mut self, msg: String) {
        self.leads.push((msg, None));
    }
    fn soft(&mut self, slots: [u64; 2], msg: impl Into<String>) {
        self.fails.push((msg.into(), Some(slots)));
    }
    fn unanchored(&self) -> impl Iterator<Item = u64> + '_ {
        self.fails.iter().filter_map(|(_, at)| *at).flatten()
    }
    fn done(self, name: &'static str) -> Check {
        self.done_past(name, &HashMap::new())
    }
    fn done_past(mut self, name: &'static str, accepted: &HashMap<u64, u64>) -> Check {
        self.leads.reverse();
        self.leads.append(&mut self.fails);
        self.fails = self.leads;
        let covered = |at: &[u64; 2]| at.iter().any(|slot| accepted.contains_key(slot));
        self.fails
            .retain(|(_, at)| !at.as_ref().is_some_and(covered));
        let ok = self.fails.is_empty();
        let detail = if ok {
            format!("{} checked", self.seen)
        } else {
            let more = self.fails.len().saturating_sub(3);
            let first: Vec<&str> = self.fails.iter().take(3).map(|f| f.0.as_str()).collect();
            let mut d = first.join("; ");
            if more > 0 {
                d.push_str(&format!("; and {more} more"));
            }
            d
        };
        Check { name, ok, detail }
    }
}

struct Segment<'a> {
    id: Hash32,
    block: &'a Block,
    index: u64,
    // ascending slot number: the links themselves are in id order
    slots: Vec<&'a Block>,
}

pub fn verify(m: &Manifest, parts_dir: Option<&Path>, p: &Policy) -> Report {
    verify_with(m, &|name| std::fs::read(parts_dir?.join(name)).ok(), p)
}

/// `read` returns the bytes of a file named in `manifest.files`, if supplied.
pub fn verify_with(m: &Manifest, read: &dyn Fn(&str) -> Option<Vec<u8>>, p: &Policy) -> Report {
    let mut trusted: HashSet<Hash32> = p.trusted.iter().copied().collect();
    trusted.retain(|key| !p.disowned.contains(key));
    // ids of what such a notary signed, and for its receipts the block they are for
    let mut disowned: HashMap<Hash32, Option<Hash32>> = HashMap::new();
    let mut checks = Vec::new();

    // every block is looked up by its recomputed id; `problems` holds the ones that are not valid
    let listed: Vec<(Hash32, &Block)> = m.blocks.iter().map(|s| (s.id(), &s.block)).collect();
    let all: HashMap<Hash32, &Block> = listed.iter().copied().collect();
    let head = all.get(&m.head).copied();
    let sid = match head {
        Some(b) if b.kind == kind::OPEN => m.head,
        Some(b) => b.link(rel::SESSION).unwrap_or(Hash32::ZERO),
        None => Hash32::ZERO,
    };
    let open = all.get(&sid).copied().filter(|b| b.kind == kind::OPEN);
    let od = open.and_then(|b| b.open_data());
    let pk = open.map_or(Hash32::ZERO, |b| b.author);
    let version = od.as_ref().map_or(OLDEST_SESSION, |o| o.version);
    let mut problems: HashMap<Hash32, String> = HashMap::new();
    for s in &m.blocks {
        if let Err(why) = s.check_told(version) {
            problems.insert(s.id(), why);
        }
    }
    // what a receipt names as its entry leads to the block that was meant, and to no block if none here was told that way
    let session_kinds = [kind::OPEN, kind::COMMIT, kind::CLOSE];
    let ours = listed
        .iter()
        .filter(|(_, b)| session_kinds.contains(&b.kind));
    let meant: HashMap<Hash32, Hash32> = ours.map(|(id, b)| (b.told(version), *id)).collect();
    let entry_of = |receipt: &Block| {
        let entry = receipt.link(rel::ENTRY)?;
        Some(meant.get(&entry).copied().unwrap_or(Hash32::ZERO))
    };

    let mut a = Acc {
        seen: 1,
        ..Default::default()
    };
    if m.version != VERSION {
        a.fail("unsupported bundle version");
    }
    match &od {
        Some(o) => {
            if let Some(why) = problems.get(&sid) {
                a.fail(format!("open block: {why}"));
            }
            if !(OLDEST_SESSION..=SESSION_VERSION).contains(&o.version) {
                a.fail("unsupported version");
            }
            // a policy can ask for slower slots, never for faster than the protocol allows
            let floor = p.min_slot_ms.max(MIN_SLOT_MS);
            if o.slot_ms < floor {
                a.fail(format!(
                    "slot_ms {} is below the minimum {floor}",
                    o.slot_ms
                ));
            }
            let floor = p.min_segment_ms.max(MIN_SEGMENT_MS);
            if o.segment_ms < floor {
                a.fail(format!(
                    "segment_ms {} is below the minimum {floor}",
                    o.segment_ms
                ));
            }
            if o.mode > MODE_PROJECTED {
                a.fail(format!("unknown mode {}", o.mode));
            }
        }
        None => a.fail("head does not lead to an open block in the bundle"),
    }
    checks.push(a.done("open"));

    let mut a = Acc::default();
    if trusted.is_empty() {
        a.fail("no trusted notaries configured");
    }
    let mut tick_by_id: HashMap<Hash32, &Block> = HashMap::new();
    let mut beacon_by_id: HashMap<Hash32, BeaconData> = HashMap::new();
    for (id, b) in &listed {
        match b.kind {
            kind::TICK if p.disowned.contains(&b.author) => {
                disowned.insert(*id, None);
            }
            kind::TICK => {
                a.seen += 1;
                if !trusted.contains(&b.author) {
                    a.fail(format!(
                        "tick {} is from untrusted notary {}",
                        b.seq,
                        b.author.short()
                    ));
                } else if let Some(why) = problems.get(id) {
                    a.fail(format!("tick {}: {why}", b.seq));
                } else {
                    tick_by_id.insert(*id, b);
                }
            }
            kind::BEACON => {
                a.seen += 1;
                match (problems.get(id), b.beacon_data()) {
                    (None, Some(d)) => {
                        beacon_by_id.insert(*id, d);
                    }
                    (why, _) => a.fail(format!(
                        "beacon {}: {}",
                        b.seq,
                        why.map_or("malformed", |w| w.as_str())
                    )),
                }
            }
            _ => {}
        }
    }
    checks.push(a.done("ticks"));

    let mut a = Acc::default();
    let mut receipt_by_id: HashMap<Hash32, &Block> = HashMap::new();
    let mut receipts_for: HashMap<Hash32, Vec<&Block>> = HashMap::new();
    for (id, b) in listed.iter().filter(|(_, b)| b.kind == kind::RECEIPT) {
        if p.disowned.contains(&b.author) {
            disowned.insert(*id, entry_of(b));
            continue;
        }
        a.seen += 1;
        if !trusted.contains(&b.author) {
            a.fail(format!(
                "receipt from untrusted notary {}",
                b.author.short()
            ));
            continue;
        }
        if let Some(why) = problems.get(id) {
            a.fail(format!("receipt: {why}"));
            continue;
        }
        let (Some(entry), Some(tick)) = (entry_of(b), b.link(rel::TICK)) else {
            continue;
        };
        match tick_by_id.get(&tick) {
            Some(t) if t.author == b.author && t.seq == b.seq => {
                if b.time_ms < t.time_ms {
                    a.fail("receipt predates the tick it links");
                    continue;
                }
            }
            _ => {
                a.fail(format!(
                    "receipt links tick {} which is not in the bundle",
                    b.seq
                ));
                continue;
            }
        }
        receipt_by_id.insert(*id, b);
        // a notary that lost a block gives a second receipt for it: the first one counts, in whatever order they come
        let list = receipts_for.entry(entry).or_default();
        match list.iter_mut().find(|x| x.author == b.author) {
            Some(old) if b.time_ms < old.time_ms => *old = b,
            Some(_) => {}
            None => list.push(b),
        }
    }
    checks.push(a.done("receipts"));

    let mut a = Acc::default();
    for (id, b) in &listed {
        let session_kind = !matches!(b.kind, kind::TICK | kind::RECEIPT | kind::BEACON);
        if let (true, Some(why)) = (session_kind && *id != sid, problems.get(id)) {
            a.fail(format!("{} {}: {why}", b.kind_name(), b.seq));
        }
    }
    // from the head back to the open block
    let mut walked: Vec<(Hash32, &Block)> = Vec::new();
    let mut reached_open = false;
    let mut cur = m.head;
    for _ in 0..=m.blocks.len() {
        let Some(b) = all.get(&cur).copied() else {
            a.fail(format!(
                "block {} of the session chain is not in the bundle",
                cur.short()
            ));
            break;
        };
        a.seen += 1;
        if b.kind == kind::OPEN {
            reached_open = cur == sid;
            break;
        }
        let name = format!("{} {}", b.kind_name(), b.seq);
        if b.kind != kind::COMMIT && !(b.kind == kind::CLOSE && cur == m.head) {
            a.fail(format!("{name} cannot be on a session chain here"));
            break;
        }
        if b.author != pk {
            a.fail(format!("{name} is not by the session key"));
        }
        if b.link(rel::SESSION) != Some(sid) {
            a.fail(format!("{name} belongs to another session"));
        }
        walked.push((cur, b));
        let Some(prev) = b.link(rel::PREV) else {
            break;
        };
        if let Some(pb) = all.get(&prev) {
            if pb.seq.checked_add(1) != Some(b.seq) {
                a.fail(format!("{name} does not follow seq {}", pb.seq));
            }
        }
        cur = prev;
    }
    if !reached_open && a.fails.is_empty() {
        a.fail("the session chain does not end at its open block");
    }
    walked.reverse();
    let close = walked
        .last()
        .filter(|(_, b)| b.kind == kind::CLOSE)
        .copied();
    let mut segments: Vec<Segment> = Vec::new();
    let mut claimed: HashSet<Hash32> = HashSet::new();
    let mut next_slot = 0u64;
    // slots are one chain of their own, which starts at the open block
    let mut last_slot = sid;
    for (id, c) in walked.iter().filter(|(_, b)| b.kind == kind::COMMIT) {
        let i = c.seq.saturating_sub(1);
        let mut slots = Vec::new();
        for slot_id in c.links_of(rel::SLOT) {
            if !claimed.insert(slot_id) {
                a.fail(format!("commit {i} links a slot another commit links"));
                continue;
            }
            match all.get(&slot_id).copied() {
                Some(s) if s.kind == kind::SLOT => {
                    if s.author != pk {
                        a.fail(format!("slot {} is not by the session key", s.seq));
                    }
                    slots.push((slot_id, s));
                }
                _ => a.fail(format!("commit {i} links a slot that is not in the bundle")),
            }
        }
        slots.sort_by_key(|(_, s)| s.seq);
        for (slot_id, s) in &slots {
            if s.seq != next_slot {
                a.fail(format!(
                    "commit {i}: slot seq {} where {next_slot} was expected",
                    s.seq
                ));
            }
            if s.link(rel::PREV) != Some(last_slot) {
                a.fail(format!(
                    "slot {} does not follow the slot before it back to this session's open block",
                    s.seq
                ));
            }
            next_slot = s.seq.wrapping_add(1);
            last_slot = *slot_id;
        }
        let slots: Vec<&Block> = slots.into_iter().map(|(_, s)| s).collect();
        segments.push(Segment {
            id: *id,
            block: c,
            index: i,
            slots,
        });
    }
    checks.push(a.done("chain"));

    // position on the session chain: 0 for the open, seq for a commit
    let mut order: HashMap<Hash32, u64> = HashMap::from([(sid, 0)]);
    order.extend(segments.iter().map(|g| (g.id, g.block.seq)));

    let mut a = Acc::default();
    let mut last_seq: HashMap<Hash32, u64> = HashMap::new();
    for s in segments.iter().flat_map(|g| &g.slots) {
        a.seen += 1;
        if s.links_of(rel::TICK).next().is_none() {
            a.soft([s.seq; 2], format!("slot {} links no tick", s.seq));
        }
        let mut seen = HashSet::new();
        for id in s.links_of(rel::TICK) {
            if disowned.contains_key(&id) {
                continue;
            }
            let Some(t) = tick_by_id.get(&id) else {
                a.fail(format!(
                    "slot {} links a tick that is missing or untrusted",
                    s.seq
                ));
                continue;
            };
            if !seen.insert(t.author) {
                a.fail(format!("slot {} links two ticks from one notary", s.seq));
            }
            let last = last_seq.entry(t.author).or_insert(0);
            if t.seq < *last {
                a.fail(format!("slot {} goes back to an older tick", s.seq));
            }
            *last = t.seq;
        }
        let mut sources = HashSet::new();
        for id in s.links_of(rel::BEACON) {
            match beacon_by_id.get(&id) {
                Some(d) if !sources.insert(&d.source) => {
                    a.fail(format!("slot {} links two beacons from one source", s.seq))
                }
                Some(_) => {}
                None => a.fail(format!(
                    "slot {} links a beacon that is not in the bundle",
                    s.seq
                )),
            }
        }
    }
    // these four are finished once it is known which slots an accepted gap covers
    let mut open_checks: Vec<(usize, &'static str, Acc)> = Vec::new();
    fn later(
        open_checks: &mut Vec<(usize, &'static str, Acc)>,
        checks: &mut Vec<Check>,
        name: &'static str,
        a: Acc,
    ) {
        open_checks.push((checks.len(), name, a));
        let detail = String::new();
        checks.push(Check {
            name,
            ok: true,
            detail,
        });
    }
    later(&mut open_checks, &mut checks, "slots.ticks", a);

    let receipt_from = |entry: &Hash32, notary: &Hash32| -> Option<&Block> {
        receipts_for
            .get(entry)?
            .iter()
            .find(|r| &r.author == notary)
            .copied()
    };
    let mut a = Acc::default();
    let mut age_max: HashMap<Hash32, u64> = HashMap::new();
    // by each notary's clock, the newest receipt any slot so far has shown the recorder held
    let mut held: HashMap<Hash32, u64> = HashMap::new();
    let mut newest_named = 0u64;
    for g in &segments {
        for s in &g.slots {
            a.seen += 1;
            if s.links_of(rel::RECEIPT).next().is_none() {
                a.fail(format!("slot {} links no receipt", s.seq));
            }
            // k-of-n: a notary that fell behind contributes an old receipt, which is
            // harmless as long as enough recent ones are mixed in too
            let mut recent: HashSet<Hash32> = HashSet::new();
            let mut seen = HashSet::new();
            let mut freshest: Option<u64> = None;
            let mut newest: Option<(u64, Option<Hash32>)> = None;
            // a receipt's age is read against the tick the slot links from the same notary
            let ticks: HashMap<Hash32, u64> = s
                .links_of(rel::TICK)
                .filter_map(|id| tick_by_id.get(&id))
                .map(|t| (t.author, t.time_ms))
                .collect();
            for rid in s.links_of(rel::RECEIPT) {
                if disowned.contains_key(&rid) {
                    continue;
                }
                let r = receipt_by_id.get(&rid);
                if r.is_some_and(|r| !seen.insert(r.author)) {
                    a.fail(format!("slot {} links two receipts from one notary", s.seq));
                }
                match r.and_then(|r| order.get(&entry_of(r)?)) {
                    Some(&ord) if ord < g.block.seq => {
                        let r = r.unwrap();
                        newest = newest.max(Some((ord, entry_of(r))));
                        let h = held.entry(r.author).or_insert(0);
                        *h = (*h).max(r.time_ms);
                        if let Some(tick_ms) = ticks.get(&r.author) {
                            let age = tick_ms.saturating_sub(r.time_ms);
                            freshest = Some(freshest.map_or(age, |f| f.min(age)));
                            if age <= p.max_receipt_age_ms {
                                recent.insert(r.author);
                            }
                        }
                    }
                    Some(_) => a.fail(format!("slot {} uses a receipt from its own future", s.seq)),
                    None => a.fail(format!(
                        "slot {} uses a receipt that is not a valid receipt for this session",
                        s.seq
                    )),
                }
            }
            // `latest` may only name what a notary has signed for: anything else could be reworked
            let latest: Vec<Hash32> = s.links_of(rel::LATEST).collect();
            let receipted = s
                .links_of(rel::RECEIPT)
                .filter_map(|rid| entry_of(receipt_by_id.get(&rid)?))
                .chain(
                    s.links_of(rel::RECEIPT)
                        .filter_map(|rid| *disowned.get(&rid)?),
                )
                .any(|entry| latest.first() == Some(&entry));
            match latest.as_slice() {
                [] => a.fail(format!("slot {} links no latest block", s.seq)),
                [id] if !receipted => {
                    let unreceipted = format!(
                        "slot {} names a latest block that none of its receipts is for",
                        s.seq
                    );
                    if s.links_of(rel::TICK).next().is_some() {
                        // with a notary in reach only a receipted block will do
                        a.fail(unreceipted);
                    } else {
                        // Cut off from every notary a recorder names its newest block as it
                        // is. That is a gap in the timing, and it has to be a real one.
                        a.soft([s.seq; 2], unreceipted);
                        let named = order.get(id).copied().filter(|ord| *ord < g.block.seq);
                        match named {
                            None => a.fail(format!(
                                "slot {} names a latest block that is not an earlier block of this session",
                                s.seq
                            )),
                            Some(ord) if ord < newest_named => a.fail(format!(
                                "slot {} names a latest block older than an earlier slot named",
                                s.seq
                            )),
                            Some(_) => {}
                        }
                        let ages = held.iter().filter_map(|(notary, held_ms)| {
                            let after = receipt_from(&g.id, notary)?.time_ms;
                            Some(after.saturating_sub(*held_ms))
                        });
                        if let Some(age) = ages.min().filter(|age| *age <= p.max_receipt_age_ms) {
                            a.fail(format!(
                                "slot {} claims an outage while holding a receipt at most {age} ms old",
                                s.seq
                            ));
                        }
                    }
                }
                [id] if newest.is_some_and(|(ord, entry)| {
                    // the newest may have been for a receipt that does not count any more
                    entry != Some(*id)
                        && (p.disowned.is_empty() || order.get(id).is_none_or(|named| *named < ord))
                }) =>
                {
                    a.fail(format!(
                        "slot {} names a latest block older than one of its receipts is for",
                        s.seq
                    ))
                }
                [_] => {}
                _ => a.fail(format!("slot {} links more than one latest block", s.seq)),
            }
            let named = latest.first().and_then(|id| order.get(id));
            newest_named = newest_named.max(named.copied().unwrap_or(0));
            if let Some(age) = freshest {
                let e = age_max.entry(g.id).or_insert(0);
                *e = (*e).max(age);
            }
            if recent.len() < p.min_notaries {
                let msg = format!(
                    "slot {} mixes in {} receipts no more than {} ms old, needs {}",
                    s.seq,
                    recent.len(),
                    p.max_receipt_age_ms,
                    p.min_notaries
                );
                a.soft([s.seq; 2], msg);
            }
        }
    }
    later(&mut open_checks, &mut checks, "slots.receipts", a);

    let mut a = Acc::default();
    let mut entry_ids = vec![("open".to_string(), sid)];
    entry_ids.extend(
        segments
            .iter()
            .map(|g| (format!("commit {}", g.index), g.id)),
    );
    if let Some((id, _)) = close {
        entry_ids.push(("close".to_string(), id));
    }
    for (name, id) in &entry_ids {
        a.seen += 1;
        let n = receipts_for.get(id).map_or(0, |v| v.len());
        if n < p.min_notaries {
            a.fail(format!(
                "{name} has {n} valid receipts, needs {}",
                p.min_notaries
            ));
        }
    }
    let mut last_recv: HashMap<Hash32, u64> = HashMap::new();
    for (name, id) in &entry_ids {
        for r in receipts_for.get(id).into_iter().flatten() {
            let last = last_recv.entry(r.author).or_insert(0);
            if r.time_ms < *last {
                a.fail(format!("{name} was received before its predecessor"));
            }
            *last = r.time_ms;
        }
    }
    checks.push(a.done("receipts.coverage"));

    let mut a = Acc::default();
    let window_of =
        |a: &mut Acc, what: &str, entry: &Hash32, linker: &Block| -> (Option<u64>, Option<i64>) {
            let mut good = 0;
            let mut tick_time = None;
            let mut worst: Option<i64> = None;
            let mut why = String::from("no notary supplied both the tick and the receipt");
            for id in linker.links_of(rel::TICK) {
                let Some(t) = tick_by_id.get(&id) else {
                    // a slot's are judged by `slots.ticks`
                    if linker.kind == kind::OPEN && !disowned.contains_key(&id) {
                        a.fail(format!("{what} links a tick that is missing or untrusted"));
                    }
                    continue;
                };
                let Some(r) = receipt_from(entry, &t.author) else {
                    continue;
                };
                let w = apart(r.time_ms, t.time_ms);
                // link order is id order, so take the newest rather than whichever came last
                tick_time = tick_time.max(Some(t.time_ms));
                worst = Some(worst.map_or(w, |x: i64| x.max(w)));
                if t.seq > r.seq || w < 0 {
                    why = format!(
                        "links tick {} which did not exist when it was received",
                        t.seq
                    );
                } else if w as u64 > p.max_window_ms {
                    why = format!("window {w} ms exceeds {} ms", p.max_window_ms);
                } else {
                    good += 1;
                }
            }
            if good < p.min_notaries {
                match linker.kind {
                    kind::SLOT => a.soft([linker.seq; 2], format!("{what}: {why}")),
                    _ => a.fail(format!("{what}: {why}")),
                }
            }
            (tick_time, worst)
        };

    a.seen += 1;
    if let Some(o) = open {
        window_of(&mut a, "open", &sid, o);
    }
    let file_of = |id: &Hash32| -> Option<&String> {
        m.files
            .get(&id.to_hex())
            .filter(|n| !n.contains('/') && !n.contains(".."))
    };
    let slot_ms = od.as_ref().map_or(0, |o| o.slot_ms);
    let steady = od.as_ref().is_some_and(|o| o.emitters & EMIT_STEADY != 0);
    // the seeds are one running mix, so they are derived once, in slot order
    let own: HashMap<u64, Pattern> = {
        let chain = || segments.iter().flat_map(|g| g.slots.iter().copied());
        let derived = patterns(&sid, chain());
        chain().map(|s| s.seq).zip(derived).collect()
    };
    let mut segment_reports = Vec::new();
    let mut slot_reports = Vec::new();
    for g in &segments {
        let mut wmin: Option<i64> = None;
        let mut wmax: Option<i64> = None;
        for s in &g.slots {
            a.seen += 1;
            let (tick_time, w) = window_of(
                &mut a,
                &format!("commit {} slot {}", g.index, s.seq),
                &g.id,
                s,
            );
            if let Some(w) = w {
                wmin = Some(wmin.map_or(w, |x| x.min(w)));
                wmax = Some(wmax.map_or(w, |x| x.max(w)));
            }
            for rid in s.links_of(rel::RECEIPT) {
                let Some(used) = receipt_by_id.get(&rid) else {
                    continue;
                };
                if let Some(mine) = receipt_from(&g.id, &used.author) {
                    if used.time_ms > mine.time_ms {
                        a.fail(format!(
                            "slot {} uses a receipt issued after its own commit",
                            s.seq
                        ));
                    }
                }
            }
            let (held, held2) = (epoch(s.seq, slot_ms), epoch2(s.seq, slot_ms));
            let from = |seq: u64| own.get(&seq).unwrap_or(&own[&s.seq]);
            let pat = shown_from(&own[&s.seq], from(held), from(held2));
            slot_reports.push(SlotReport {
                index: s.seq,
                epoch: held,
                epoch2: held2,
                commit_index: g.index,
                t_ms: s.time_ms,
                seed: pat.seed,
                color_index: pat.color_index,
                color_name: pat.color_name,
                rgb: pat.rgb,
                color2_index: pat.color2_index,
                color2_name: pat.color2_name,
                rgb2: pat.rgb2,
                torch_level: pat.torch_level,
                qr: pat.qr,
                symbol: if steady { 0 } else { pat.symbol },
                qr2: (steady && held2 == s.seq).then(|| held_payload(&sid, s.seq, &pat.seed)),
                tick_time_ms: tick_time,
                window_ms: w,
                anchored: true,
            });
        }
        let rs = receipts_for.get(&g.id);
        segment_reports.push(SegmentReport {
            index: g.index,
            commit: g.id,
            slots: g.slots.len(),
            witnesses: rs.map_or(0, |v| v.len()),
            notaries: rs.map_or(0, |v| v.len()),
            recv_time_ms: rs.and_then(|v| v.iter().map(|r| r.time_ms).min()),
            window_ms_min: wmin,
            window_ms_max: wmax,
            receipt_age_ms_max: age_max.get(&g.id).copied(),
            parts: g
                .block
                .raw_links()
                .map(|l| PartReport {
                    rel: rel::name(l.rel).unwrap_or("unknown"),
                    id: l.id,
                    len: l.len,
                    file: file_of(&l.id).map(|n| format!("parts/{n}")),
                })
                .collect(),
        });
    }
    // Slots that failed a test of liveness are unanchored. A run of them is a gap,
    // as long as the last tick before it and the first receipt after it say it was.
    let mut unanchored: HashSet<u64> = a.unanchored().collect();
    for (_, _, earlier) in &open_checks {
        unanchored.extend(earlier.unanchored());
    }
    let mut gaps: Vec<GapReport> = Vec::new();
    // the slots of an accepted gap, and how long it was
    let mut accepted: HashMap<u64, u64> = HashMap::new();
    let mut ticked: HashMap<Hash32, u64> = HashMap::new();
    let saw = |ticked: &mut HashMap<Hash32, u64>, b: &Block| {
        for t in b.links_of(rel::TICK).filter_map(|id| tick_by_id.get(&id)) {
            let newest = ticked.entry(t.author).or_insert(0);
            *newest = (*newest).max(t.time_ms);
        }
    };
    if let Some(o) = open {
        saw(&mut ticked, o);
    }
    let mut run: Option<(usize, HashMap<Hash32, u64>)> = None;
    let in_order: Vec<(&Block, &Segment)> = segments
        .iter()
        .flat_map(|g| g.slots.iter().map(move |s| (*s, g)))
        .collect();
    for (i, (s, g)) in in_order.iter().enumerate() {
        if !unanchored.contains(&s.seq) {
            saw(&mut ticked, s);
            continue;
        }
        // its own tick may be fresh again, which says nothing about how long nobody was there
        let (first, before) = run.take().unwrap_or_else(|| (i, ticked.clone()));
        saw(&mut ticked, s);
        if in_order
            .get(i + 1)
            .is_some_and(|(next, _)| unanchored.contains(&next.seq))
        {
            run = Some((first, before));
            continue;
        }
        let from_slot = in_order[first].0.seq;
        // each notary's reading of the gap; enough of them have to agree it was this short
        let mut spans: Vec<u64> = before
            .iter()
            .filter_map(|(notary, tick_ms)| {
                receipt_from(&g.id, notary)?.time_ms.checked_sub(*tick_ms)
            })
            .collect();
        spans.sort();
        let ms = spans.get(p.min_notaries.max(1) - 1).copied();
        if p.max_gap_ms > 0 {
            match ms {
                Some(ms) if ms <= p.max_gap_ms => {
                    accepted.extend(in_order[first..=i].iter().map(|(s, _)| (s.seq, ms)))
                }
                Some(ms) => a.lead(format!(
                    "slots {from_slot} to {} are unanchored for {ms} ms, more than {} ms",
                    s.seq, p.max_gap_ms
                )),
                None => a.lead(format!(
                    "slots {from_slot} to {} are unanchored and too few notaries bound the gap",
                    s.seq
                )),
            }
        }
        gaps.push(GapReport {
            from_slot,
            to_slot: s.seq,
            ms,
        });
    }
    for slot in slot_reports.iter_mut() {
        slot.anchored = !unanchored.contains(&slot.index);
    }
    later(&mut open_checks, &mut checks, "timing.window", a);

    // challenges keep coming: one pattern followed by slot-less commits is not a session
    let mut a = Acc::default();
    let bound = od
        .as_ref()
        .map_or(0, |o| o.slot_ms as u64 + 2 * o.segment_ms as u64)
        .saturating_add(p.max_window_ms);
    let near = |a: &mut Acc, slots: [u64; 2], what: String, from: &Segment, to: &Segment| {
        a.seen += 1;
        if from.id == to.id {
            return;
        }
        // a gap excuses what is as long as it was, not a stretch without patterns beside it
        let gap_ms = slots.iter().filter_map(|slot| accepted.get(slot)).max();
        let excused = bound.saturating_add(gap_ms.copied().unwrap_or(0));
        let (mut good, mut short, mut long) = (0, 0, 0);
        let mut why = String::from("no notary receipted both commits");
        for r in receipts_for.get(&to.id).into_iter().flatten() {
            let Some(f) = receipt_from(&from.id, &r.author) else {
                continue;
            };
            let gap = r.time_ms.saturating_sub(f.time_ms);
            if gap <= bound {
                good += 1;
            } else {
                why = format!("{gap} ms apart, more than {bound} ms");
            }
            if gap <= excused {
                short += 1;
            } else {
                long += 1;
            }
        }
        if good < p.min_notaries {
            // receipts on either side of a gap are as far apart as the gap is long
            let msg = format!("{what}: commits {} and {}: {why}", from.index, to.index);
            if long > 0 && short < p.min_notaries {
                a.fail(msg);
            } else {
                a.soft(slots, msg);
            }
        }
    };
    let linking: Vec<(u64, &Segment)> = segments
        .iter()
        .flat_map(|g| g.slots.iter().map(move |s| (s.seq, g)))
        .collect();
    for w in linking.windows(2) {
        let what = format!("slots {} and {}", w[0].0, w[1].0);
        near(&mut a, [w[0].0, w[1].0], what, w[0].1, w[1].1);
    }
    match (linking.last(), segments.last()) {
        (Some((seq, from)), Some(to)) => {
            near(&mut a, [*seq; 2], format!("after slot {seq}"), from, to)
        }
        (None, Some(_)) => a.fail("no commit links a slot"),
        _ => {}
    }
    later(&mut open_checks, &mut checks, "slots.cadence", a);

    // The same notary has to have been there for the last pattern, the last commit and the close, each soon
    // after the other: one that came back later and got them all at once knows nothing of the end.
    let end = segments.last().map_or(sid, |g| g.id);
    let in_time = |close: &&&Block| {
        let Some(last) = receipt_from(&end, &close.author) else {
            return false;
        };
        let lit = in_order.last().is_none_or(|(s, g)| {
            let ticks = s.links_of(rel::TICK).filter_map(|id| tick_by_id.get(&id));
            let newest = ticks
                .filter(|t| t.author == close.author)
                .map(|t| t.time_ms);
            let seen = receipt_from(&g.id, &close.author);
            newest.max().zip(seen).is_some_and(|(tick_ms, seen)| {
                seen.time_ms.saturating_sub(tick_ms) <= p.max_window_ms
                    && last.time_ms.saturating_sub(seen.time_ms) <= bound
            })
        });
        lit && close.time_ms.saturating_sub(last.time_ms) <= bound
    };
    let closed = close.is_some_and(|(id, _)| {
        let given = receipts_for.get(&id).into_iter().flatten();
        given.filter(in_time).count() >= p.min_notaries.max(1)
    });
    for (at, name, acc) in open_checks {
        checks[at] = acc.done_past(name, &accepted);
    }

    let mut a = Acc::default();
    let mut pat = Acc::default();
    let mut any_synthetic = false;
    let mut missing = 0;
    let mut needed = 0;
    let mut described = None;
    for g in &segments {
        for part in g.block.raw_links() {
            let Some(data) = file_of(&part.id).and_then(|name| read(name)) else {
                missing += 1;
                // an info part may be kept back, such as the place
                needed += usize::from(part.rel != rel::INFO);
                continue;
            };
            a.seen += 1;
            if h(&data) != part.id || data.len() as u64 != part.len {
                a.fail(format!(
                    "commit {} {} does not match its committed hash",
                    g.index,
                    rel::name(part.rel).unwrap_or("part")
                ));
                continue;
            }
            if part.rel == rel::INFO && data.starts_with(CAPTURE_PART) {
                described = Some(data[CAPTURE_PART.len()..].to_vec());
            }
            if part.rel == rel::SYNTHETIC {
                any_synthetic = true;
                pat.seen += 1;
                let want: Vec<(u32, Hash32)> = g
                    .slots
                    .iter()
                    .map(|s| (s.seq as u32, own[&s.seq].seed))
                    .collect();
                if parse_synthetic(&data).as_ref() != Some(&want) {
                    pat.fail(format!(
                        "commit {}: displayed pattern is not the one the slots derive",
                        g.index
                    ));
                }
            }
        }
    }
    let parts_verified = a.seen - a.fails.len();
    if needed > 0 && a.seen > 0 {
        let of = a.seen + missing;
        a.fail(format!("{needed} of {of} files are missing"));
    }
    let mut parts = a.done("parts");
    if parts.ok {
        parts.detail = format!("{parts_verified} verified, {missing} not supplied");
    }
    checks.push(parts);
    if any_synthetic {
        checks.push(pat.done("pattern.synthetic"));
    }

    // What timestamp services said about the ticks in this bundle. Only what a
    // token states is read: no signature or certificate chain is verified.
    let mut a = Acc::default();
    let (mut pending, mut offsets) = (0, Vec::new());
    for (id, b) in &listed {
        let Some(d) = beacon_by_id.get(id).filter(|d| is_service(&d.source)) else {
            continue;
        };
        a.seen += 1;
        let covered = b.link(rel::TICK);
        match crate::timestamp::read(&d.source, &d.value.0) {
            Err(why) => a.fail(format!("{} {}: {why}", d.source, b.seq)),
            Ok(None) => pending += 1,
            Ok(Some(stamp)) if covered.is_none_or(|c| c.0[..] != stamp.covers[..]) => {
                a.fail(format!("{} {}: not for the tick it links", d.source, b.seq))
            }
            Ok(Some(stamp)) if stamp.time_ms != b.seq => a.fail(format!(
                "{} {}: the service's time is {}",
                d.source, b.seq, stamp.time_ms
            )),
            Ok(Some(stamp)) => {
                let tick = covered.and_then(|c| tick_by_id.get(&c));
                offsets.extend(tick.map(|t| apart(stamp.time_ms, t.time_ms)));
            }
        }
    }
    if a.seen > 0 {
        let mut timestamps = a.done("beacons.timestamps");
        if timestamps.ok {
            let spread = match (offsets.iter().min(), offsets.iter().max()) {
                (Some(lo), Some(hi)) => {
                    format!(
                        "service time {lo}..{hi} ms after the notary's for {}",
                        offsets.len()
                    )
                }
                _ => "none for a tick in the bundle".to_string(),
            };
            timestamps.detail = format!(
                "{} read, {spread}; {pending} pending attestations not read; signatures not verified",
                timestamps.detail.trim_end_matches(" checked")
            );
        }
        checks.push(timestamps);
    }

    let prompted = od.as_ref().is_some_and(|o| o.emitters & EMIT_ACTIONS != 0);
    let asked = slot_reports
        .iter()
        .filter(|s| prompted && asks(s.index, slot_ms));
    let actions = asked
        .map(|s| {
            let index = action(&s.seed);
            ActionReport {
                slot: s.index,
                t_ms: s.t_ms,
                index,
                name: ACTIONS[index as usize],
            }
        })
        .collect();

    let told = read(CAPTURE);
    let capture = told.as_ref().map(|told| match &described {
        Some(signed) if signed == told => "signed",
        Some(_) => "changed",
        None => "unsigned",
    });
    if described.is_some() && told.is_some() {
        let mut a = Acc {
            seen: 1,
            ..Default::default()
        };
        if capture == Some("changed") {
            a.fail("capture.json is not the one that was committed to");
        }
        checks.push(a.done("capture"));
    }

    let mut a = Acc::default();
    let chain = walked.iter().map(|(id, _)| *id).chain([sid]);
    let belong = belonging(chain, &all);
    let mut there = HashSet::new();
    for (id, b) in &listed {
        a.seen += 1;
        if !there.insert(*id) {
            a.fail(format!("{} {} is there twice", b.kind_name(), b.seq));
        } else if !belong.contains(id) {
            a.fail(format!(
                "nothing in the recording leads to {} {}",
                b.kind_name(),
                b.seq
            ));
        }
    }
    let raw: HashSet<String> = segments
        .iter()
        .flat_map(|g| g.block.raw_links().map(|l| l.id.to_hex()))
        .collect();
    for (id, name) in m.files.iter().filter(|(id, _)| !raw.contains(*id)) {
        a.seen += 1;
        a.fail(format!("no commit has the file {name} ({id:.8})"));
    }
    checks.push(a.done("bundle"));

    let (shown, carried) = match p.disowned.is_empty() {
        true => evidence::check(m, &p.trusted),
        // as if they had not been there
        false => {
            let mut rest = m.clone();
            let theirs = |b: &Block| p.disowned.contains(&b.author);
            rest.blocks.retain(|s| !theirs(&s.block));
            if let Some(e) = &mut rest.evidence {
                e.ticks.retain(|t| !theirs(&t.block));
                e.received.retain(|r| !p.disowned.contains(&r.notary));
            }
            evidence::check(&rest, &trusted.iter().copied().collect::<Vec<_>>())
        }
    };
    checks.extend(shown);

    let mut notaries: Vec<Hash32> = receipt_by_id.values().map(|r| r.author).collect();
    notaries.sort();
    notaries.dedup();

    Report {
        ok: checks.iter().all(|c| c.ok),
        session: sid,
        session_pk: pk,
        mode: od.as_ref().map_or(0, |o| o.mode),
        emitters: od.as_ref().map_or(0, |o| o.emitters),
        witnesses: notaries.clone(),
        notaries,
        checks,
        segments: segment_reports,
        slots: slot_reports,
        actions,
        gaps,
        parts_verified,
        parts_missing: missing,
        capture,
        closed,
        evidence: carried,
    }
}
