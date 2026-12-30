//! What a recording carries so that nobody has to be asked about it later: which notary received
//! which hash, the place of every receipt in that notary's log, the stretch of log itself, and the
//! signatures of public beacons.
use crate::block::*;
use crate::bundle::Manifest;
use crate::enc::{dh, h};
use crate::merkle;
use crate::timestamp;
use crate::types::*;
use crate::verify::Check;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

pub const DRAND_QUICKNET: &str = "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971";
const DRAND_KEY: &str = "83cf0f2896adee7eb8b5f01fcad3912212c437e0073e911fb90022d3e760183c8c4b450b6a0a6c3ac6a5776a2d1064510d1fec758c921cc22b0e17e63aaf4bcb5ed66304de9cf809bd274ca73bab4af5a6e9c76a4bc09e76eae8991ef5ece45a";
const DRAND_DOMAIN: &[u8] = b"BLS_SIG_BLS12381G1_XMD:SHA-256_SSWU_RO_NUL_";
const DRAND_GENESIS_MS: u64 = 1_692_803_367_000;
const DRAND_PERIOD_MS: u64 = 3000;
// further apart than this, a notary's clock and the world's cannot both be right
const CLOCK_SLACK_MS: u64 = 5000;
// what a notary's clock may be set back by between a receipt and the next tick
const CLOCK_STEP_MS: u64 = 100;
/// Of so long a stretch of a recording at least one receipt is shown in each notary's log.
pub const SHOWN_MS: u64 = 1000;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Evidence {
    /// one receipt of each notary is shown for so many blocks of the chain; 1 for every receipt there is
    #[serde(default = "one")]
    pub every: u32,
    /// one for each receipt that is shown
    pub received: Vec<Received>,
    /// ticks beyond those in `blocks`: over the receipts that are shown, each notary's from the last one needed to where
    /// the others linked it, and those that did. With `every` 1, each notary's ticks are one unbroken run, and ticks that others
    /// linked and that are in no run are here too
    pub ticks: Vec<Signed>,
    /// drand's signature for a beacon in the bundle, by the beacon's id
    #[serde(default)]
    pub beacons: BTreeMap<String, HexBytes>,
}

fn one() -> u32 {
    1
}

/// That a notary received a hash, and where in its log it says so.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Received {
    pub entry: Hash32,
    pub notary: Hash32,
    pub receipt: Hash32,
    /// number of the tick whose root covers the receipt
    pub tick: u64,
    pub index: u32,
    /// from the leaf up
    pub path: Vec<Hash32>,
}

/// How far a recording can be checked with nothing but itself and the notaries' keys.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Carried {
    pub complete: bool,
    /// as in the evidence; None without any
    pub every: Option<u32>,
    /// what would have to be asked for; says nothing against the recording
    pub missing: Vec<String>,
}

/// Open block, commits and close, each naming the one before; None if that is not what they do.
pub fn chain(m: &Manifest) -> Option<Vec<&Signed>> {
    let by_id: HashMap<Hash32, &Signed> = m.blocks.iter().map(|s| (s.id(), s)).collect();
    let mut out: Vec<&Signed> = vec![];
    let mut next = Some(m.head);
    while let Some(id) = next {
        if out.len() > m.blocks.len() {
            return None;
        }
        let s = by_id.get(&id)?;
        out.push(s);
        next = match s.block.kind {
            kind::OPEN => None,
            _ => Some(s.block.link(rel::PREV)?),
        };
    }
    out.reverse();
    Some(out)
}

/// Which version of the protocol the session of a chain follows; the oldest if that cannot be told.
pub fn session_version<'a>(mut blocks: impl Iterator<Item = &'a Block>) -> u8 {
    let open = blocks.find_map(|b| b.open_data());
    open.map_or(OLDEST_SESSION, |o| o.version)
}

/// For what a receipt can name as its entry, the id of the block that was meant.
pub fn told(m: &Manifest) -> HashMap<Hash32, Hash32> {
    let version = match chain(m) {
        Some(chain) => session_version(chain.iter().map(|s| &s.block)),
        None => session_version(m.blocks.iter().map(|s| &s.block)),
    };
    let ours = |b: &&Block| matches!(b.kind, kind::OPEN | kind::COMMIT | kind::CLOSE);
    let blocks = m.blocks.iter().map(|s| &s.block).filter(ours);
    blocks.map(|b| (b.told(version), b.id())).collect()
}

/// By block and notary. Of two receipts for one block the first says when it was there.
type Receipts<'a> = HashMap<(Hash32, Hash32), (Hash32, &'a Block)>;

fn first_receipts(m: &Manifest) -> Receipts<'_> {
    let (mut out, told) = (Receipts::new(), told(m));
    for s in m.blocks.iter().filter(|s| s.block.kind == kind::RECEIPT) {
        let Some(entry) = s.block.link(rel::ENTRY).and_then(|id| told.get(&id)) else {
            continue;
        };
        let this = (s.id(), &s.block);
        let first = out.entry((*entry, s.block.author)).or_insert(this);
        if (this.1.time_ms, this.0) < (first.1.time_ms, first.0) {
            *first = this;
        }
    }
    out
}

fn covering(receipt: &Block) -> u64 {
    receipt.seq.saturating_add(1)
}

/// Of every so many blocks of a chain one commit with a slot, or None where there is none, as the ticks with
/// the ids `deciding` draw them.
pub fn moments(chain: &[&Block], every: u32, deciding: &[Hash32]) -> Vec<Option<usize>> {
    let mut ids = deciding.to_vec();
    ids.sort();
    let seed = dh(
        "alethes/moments",
        &ids.iter().flat_map(|id| id.0).collect::<Vec<u8>>(),
    );
    let every = every.max(1) as usize;
    let one = |(n, part): (usize, &[&Block])| {
        let with = |b: &Block| b.kind == kind::COMMIT && b.link(rel::SLOT).is_some();
        let of: Vec<usize> = (0..part.len()).filter(|i| with(part[*i])).collect();
        let drawn = h(&[&seed.0[..], &(n as u64).to_be_bytes()].concat());
        let drawn = u64::from_be_bytes(drawn.0[..8].try_into().expect("eight"));
        let i = of.get((drawn % of.len().max(1) as u64) as usize)?;
        Some(n * every + i)
    };
    chain.chunks(every).enumerate().map(one).collect()
}

/// Notaries of which the bundle has two different signed ticks with one number: proof against them by
/// their own hand, whoever put it there.
pub fn two_faced(m: &Manifest) -> BTreeSet<Hash32> {
    let mut held: HashMap<(Hash32, u64), Hash32> = HashMap::new();
    let more = m.evidence.iter().flat_map(|e| &e.ticks);
    let ticks = m.blocks.iter().chain(more);
    let mut out = BTreeSet::new();
    for t in ticks.filter(|t| t.block.kind == kind::TICK && t.check().is_ok()) {
        let id = t.id();
        let first = held.entry((t.block.author, t.block.seq)).or_insert(id);
        if *first != id {
            out.insert(t.block.author);
        }
    }
    out
}

/// Which receipts have to be shown in the notaries' logs. Because each block names the one before it, a receipt
/// for one is a receipt for all up to it, so a few are enough. The ticks over the last block's receipts decide which:
/// they come after everything they choose from, so the recorder cannot know them.
pub struct Draw<'a> {
    chain: Vec<&'a Signed>,
    receipts: Receipts<'a>,
    notaries: Vec<Hash32>,
}

impl<'a> Draw<'a> {
    pub fn new(m: &'a Manifest, notaries: &[Hash32]) -> Draw<'a> {
        let mut notaries = notaries.to_vec();
        notaries.sort();
        notaries.dedup();
        Draw {
            chain: chain(m).unwrap_or_default(),
            receipts: first_receipts(m),
            notaries,
        }
    }

    // from the first receipt to the last by the clock on which that was longest
    fn took_ms(&self) -> u64 {
        let took = self.notaries.iter().filter_map(|n| {
            let of = |s: &&Signed| Some(self.receipts.get(&(s.id(), *n))?.1.time_ms);
            let times: Vec<u64> = self.chain.iter().filter_map(of).collect();
            Some(times.iter().max()? - times.iter().min()?)
        });
        took.max().unwrap_or(0)
    }

    /// The largest `every` that shows a receipt for each `SHOWN_MS`.
    pub fn every(&self) -> u32 {
        let blocks = self.chain.len() as u128 * u128::from(SHOWN_MS);
        let every = blocks / u128::from(self.took_ms().max(1));
        every.clamp(1, 1 << 20) as u32
    }

    /// The numbers of the ticks that decide, by notary.
    pub fn deciding(&self) -> Vec<(Hash32, u64)> {
        let Some(last) = self.chain.last().map(|s| s.id()) else {
            return vec![];
        };
        let of = |n: &Hash32| Some((*n, covering(self.receipts.get(&(last, *n))?.1)));
        self.notaries.iter().filter_map(of).collect()
    }

    /// The receipts to show, given the ids of those ticks.
    pub fn shown(&self, every: u32, deciding: &[Hash32]) -> Vec<(Hash32, &'a Block)> {
        let chain: Vec<&Block> = self.chain.iter().map(|s| &s.block).collect();
        let at: BTreeSet<usize> = moments(&chain, every, deciding)
            .into_iter()
            .flatten()
            .collect();
        let mut out = vec![];
        for n in &self.notaries {
            let receipt = |i: usize| self.receipts.get(&(self.chain.get(i)?.id(), *n)).copied();
            let signed = |i: &usize| receipt(*i).is_some();
            let mut at = at.clone();
            at.extend((0..self.chain.len()).find(signed));
            // nothing later could stand in for the last one
            at.extend((0..self.chain.len()).rev().find(signed));
            out.extend(at.into_iter().filter_map(receipt));
        }
        out
    }
}

#[derive(Default)]
struct Found {
    seen: usize,
    fails: Vec<String>,
}

impl Found {
    fn check(self, name: &'static str) -> Check {
        let ok = self.fails.is_empty();
        let detail = if ok {
            format!("{} checked", self.seen)
        } else {
            self.fails[..self.fails.len().min(3)].join("; ")
        };
        Check { name, ok, detail }
    }
}

/// The numbers of the ticks a recording needs of one notary: from the first it names to the one that
/// covers its last receipt.
pub fn span(m: &Manifest, notary: &Hash32) -> Option<(u64, u64)> {
    let by = |k: u8| {
        let mine = m.blocks.iter().map(|s| &s.block);
        mine.filter(move |b| b.kind == k && b.author == *notary)
    };
    let needed = (by(kind::TICK).map(|b| b.seq)).chain(by(kind::RECEIPT).map(covering));
    let (lo, hi) = (needed.clone().min()?, needed.max()?);
    Some((lo, hi))
}

/// Whether drand's network signed this value for this round.
pub fn drand_signed(round: u64, value: &[u8], signature: &[u8]) -> bool {
    use blst::BLST_ERROR::BLST_SUCCESS;
    use blst::min_sig::{PublicKey, Signature};
    let key = hex::decode(DRAND_KEY).expect("a constant");
    let key = PublicKey::from_bytes(&key).expect("a constant");
    let Ok(sig) = Signature::from_bytes(signature) else {
        return false;
    };
    let message = crate::h(&round.to_be_bytes());
    crate::h(signature).0[..] == *value
        && sig.verify(true, &message.0, DRAND_DOMAIN, &[], &key, true) == BLST_SUCCESS
}

/// What a notary's log gave for one recording.
#[derive(Clone, Debug)]
pub struct Log {
    pub notary: Hash32,
    pub ticks: BTreeMap<u64, Signed>,
    /// the receipt ids under each tick that has any
    pub leaves: HashMap<u64, Vec<Hash32>>,
}

/// Puts together what a recording has to carry for `trusted`, of whom `logs` may show only some. `others` are ticks
/// known from elsewhere: linked by some notary, or carried before.
pub fn gather(
    m: &Manifest,
    trusted: &[Hash32],
    logs: &[Log],
    others: &[Signed],
    beacons: BTreeMap<String, HexBytes>,
    every: u32,
) -> Evidence {
    let all = every <= 1;
    let log = |notary: &Hash32| logs.iter().find(|l| l.notary == *notary);
    let needed: Vec<Option<(u64, u64)>> = logs.iter().map(|l| span(m, &l.notary)).collect();
    let in_blocks = m.blocks.iter().filter(|s| s.block.kind == kind::TICK);
    let pool: HashMap<Hash32, &Signed> = in_blocks
        .chain(logs.iter().flat_map(|l| l.ticks.values()))
        .chain(others)
        .map(|t| (t.id(), t))
        .collect();
    let mut of_whom: HashMap<Hash32, Vec<(Hash32, &Signed)>> = HashMap::new();
    for (id, t) in &pool {
        of_whom.entry(t.block.author).or_default().push((*id, *t));
    }
    let shown: Option<HashSet<Hash32>> = (!all).then(|| {
        let draw = Draw::new(m, trusted);
        let decided = draw.deciding().into_iter().filter_map(|(n, seq)| {
            let mine = of_whom.get(&n)?.iter();
            mine.filter(|(_, t)| t.block.seq == seq)
                .map(|(id, _)| *id)
                .min()
        });
        let shown = draw.shown(every, &decided.collect::<Vec<_>>());
        shown.into_iter().map(|(id, _)| id).collect()
    });
    // each run goes on just far enough for every other notary to have linked it
    let mut ends: Vec<u64> = needed.iter().map(|n| n.map_or(0, |(_, hi)| hi)).collect();
    let mut linked: Vec<Hash32> = vec![];
    for (of, l) in logs.iter().enumerate() {
        let Some((_, hi)) = needed[of] else { continue };
        let run: HashMap<Hash32, u64> = unbroken(&l.ticks, hi).map(|(n, t)| (t.id(), n)).collect();
        for by in logs.iter().filter(|by| by.notary != l.notary) {
            let theirs = || {
                let ticks = of_whom.get(&by.notary).into_iter().flatten();
                ticks.flat_map(|(id, t)| {
                    t.block
                        .links_of(rel::TICK)
                        .map(move |to| (*id, t.block.seq, to))
                })
            };
            let near = theirs().filter_map(|(id, seq, to)| Some((run.get(&to)?, seq, id)));
            if let Some((n, _, id)) = near.min() {
                ends[of] = ends[of].max(*n);
                linked.push(id);
            }
            // Any may have been shown another log. A tick of that and the one with its number here are proof of it.
            let two = theirs().filter_map(|(id, seq, to)| {
                let other = pool.get(&to).filter(|t| t.block.author == l.notary)?;
                let here = l.ticks.get(&other.block.seq)?.id();
                (here != to).then_some((seq, id, to, here))
            });
            linked.extend(
                two.min()
                    .map(|(_, id, to, here)| [id, to, here])
                    .into_iter()
                    .flatten(),
            );
        }
    }
    let carried: std::collections::HashSet<Hash32> = m
        .blocks
        .iter()
        .filter(|s| s.block.kind == kind::TICK)
        .map(|s| s.id())
        .collect();
    let mut ticks: BTreeMap<(Hash32, u64, Hash32), Signed> = BTreeMap::new();
    let mut keep = |t: &Signed| {
        let id = t.id();
        if !carried.contains(&id) {
            ticks.insert((t.block.author, t.block.seq, id), t.clone());
        }
    };
    for (i, l) in logs.iter().enumerate() {
        let Some((lo, hi)) = needed[i] else { continue };
        let from = if all { lo } else { hi };
        for t in l.ticks.range(from..=ends[i]).map(|(_, t)| t) {
            keep(t);
            if all {
                linked.extend(t.block.links_of(rel::TICK));
            }
        }
    }
    for t in linked.iter().filter_map(|id| pool.get(id)) {
        keep(t);
    }
    let mut received = vec![];
    for s in m.blocks.iter().filter(|s| s.block.kind == kind::RECEIPT) {
        let (b, id) = (&s.block, s.id());
        if shown.as_ref().is_some_and(|shown| !shown.contains(&id)) {
            continue;
        }
        let tick = covering(b);
        let Some(log) = log(&b.author) else { continue };
        log.ticks.get(&tick).into_iter().for_each(&mut keep);
        let leaves = log.leaves.get(&tick);
        let index = leaves.and_then(|l| l.iter().position(|leaf| *leaf == id));
        if let (Some(leaves), Some(index), Some(entry)) = (leaves, index, b.link(rel::ENTRY)) {
            received.push(Received {
                entry,
                notary: b.author,
                receipt: id,
                tick,
                index: index as u32,
                path: merkle::proof(leaves, index),
            });
        }
    }
    Evidence {
        every: every.max(1),
        received,
        ticks: ticks.into_values().collect(),
        beacons,
    }
}

/// The ticks from this one on, for as long as there is one after another.
pub fn unbroken<T>(ticks: &BTreeMap<u64, T>, from: u64) -> impl Iterator<Item = (u64, &T)> {
    let mut next = Some(from);
    ticks.range(from..).map_while(move |(seq, t)| {
        (next == Some(*seq)).then(|| {
            next = seq.checked_add(1);
            (*seq, t)
        })
    })
}

/// Everything sound in either; the newer counts where both are. What is wrong is left out, so nothing is lost by
/// collecting again. A place under a tick that neither has stays, the older one first, unless there is a better one.
pub fn merged(m: &Manifest, new: Evidence, old: Evidence) -> Evidence {
    let sound = |t: &Signed| t.block.kind == kind::TICK && t.check().is_ok();
    let mut ids: HashSet<Hash32> = m.blocks.iter().map(|t| t.id()).collect();
    let ticks = new.ticks.into_iter().chain(old.ticks);
    let ticks: Vec<Signed> = ticks.filter(|t| sound(t) && ids.insert(t.id())).collect();
    let mut at: HashMap<(Hash32, u64), Vec<TickData>> = HashMap::new();
    for b in m
        .blocks
        .iter()
        .chain(&ticks)
        .filter(|t| sound(t))
        .map(|t| &t.block)
    {
        at.entry((b.author, b.seq))
            .or_default()
            .extend(b.tick_data());
    }
    let receipts = m.blocks.iter().filter(|s| s.block.kind == kind::RECEIPT);
    let receipts: HashMap<Hash32, &Block> = receipts.map(|s| (s.id(), &s.block)).collect();
    // None if there is no tick to tell by
    let right = |r: &Received| {
        let b = receipts.get(&r.receipt);
        let says = |b: &&Block| {
            (b.author, b.link(rel::ENTRY), covering(b)) == (r.notary, Some(r.entry), r.tick)
        };
        if !b.is_some_and(says) {
            return Some(false);
        }
        let under = |d: &TickData| {
            merkle::verify(
                &r.receipt,
                r.index as usize,
                d.count as usize,
                &r.path,
                &d.root,
            )
        };
        Some(at.get(&(r.notary, r.tick))?.iter().any(under))
    };
    let places: Vec<Received> = new.received.into_iter().chain(old.received).collect();
    let told: Vec<Option<bool>> = places.iter().map(right).collect();
    let mut placed: HashSet<Hash32> = HashSet::new();
    let mut received = vec![];
    let mut keep = |r: &Received| {
        if placed.insert(r.receipt) {
            received.push(r.clone());
        }
    };
    let these = |wanted| {
        places
            .iter()
            .zip(&told)
            .filter(move |(_, told)| **told == wanted)
    };
    these(Some(true)).for_each(|(r, _)| keep(r));
    these(None).rev().for_each(|(r, _)| keep(r));
    let mut beacons = BTreeMap::new();
    for b in m
        .blocks
        .iter()
        .map(|s| &s.block)
        .filter(|b| b.kind == kind::BEACON)
    {
        let (id, Some(d)) = (b.id().to_hex(), b.beacon_data()) else {
            continue;
        };
        let held = [&new.beacons, &old.beacons]
            .into_iter()
            .filter_map(|b| b.get(&id));
        let signed = held
            .into_iter()
            .find(|sig| drand_signed(b.seq, &d.value.0, &sig.0));
        if let Some(sig) = signed {
            beacons.insert(id, sig.clone());
        }
    }
    Evidence {
        every: new.every,
        received,
        ticks,
        beacons,
    }
}

struct Run<'a> {
    ticks: BTreeMap<u64, (Hash32, &'a Block)>,
    from: u64,
    needed: u64,
}

/// What the bundle's evidence shows for the notaries in `trusted`. No checks without evidence.
pub fn check(m: &Manifest, trusted: &[Hash32]) -> (Vec<Check>, Carried) {
    let Some(e) = &m.evidence else {
        let missing = vec!["the notaries' logs".to_string()];
        let carried = Carried {
            complete: false,
            every: None,
            missing,
        };
        return (vec![], carried);
    };
    let (mut chain, mut incl, mut links) = (Found::default(), Found::default(), Found::default());
    let mut missing: BTreeSet<String> = BTreeSet::new();

    // two signed ticks with one number are proof against their notary, wherever they were found
    let mut known: HashMap<Hash32, &Block> = HashMap::new();
    let mut by_notary: HashMap<Hash32, BTreeMap<u64, (Hash32, &Block)>> = HashMap::new();
    let in_blocks = m.blocks.iter().filter(|s| s.block.kind == kind::TICK);
    for t in in_blocks.chain(&e.ticks) {
        let b = &t.block;
        // the bundle's own ticks are judged by `ticks`
        if b.kind != kind::TICK || t.check().is_err() {
            chain
                .fails
                .push(format!("tick {} is not a valid tick", b.seq));
            continue;
        }
        let id = t.id();
        known.insert(id, b);
        let mine = by_notary.entry(b.author).or_default();
        match mine.get(&b.seq) {
            Some((other, _)) if *other != id => links.fails.push(format!(
                "notary {} signed two ticks {}",
                b.author.short(),
                b.seq
            )),
            _ => {
                mine.insert(b.seq, (id, b));
            }
        }
    }

    let every = e.every.max(1);
    let all = every == 1;
    let mut runs: Vec<(Hash32, Run)> = vec![];
    let mut keys: Vec<Hash32> = trusted.to_vec();
    keys.sort();
    keys.dedup();
    for key in &keys {
        let held = by_notary.entry(*key).or_default();
        let mut prev: Option<(u64, Hash32, u64)> = None;
        for (seq, (id, b)) in held.iter() {
            let follows = |(before, p, at): (u64, Hash32, u64)| {
                b.time_ms >= at && (before + 1 < *seq || b.link(rel::PREV) == Some(p))
            };
            if prev.is_some_and(|prev| !follows(prev)) {
                let why = format!(
                    "tick {seq} of {} does not follow the one before",
                    key.short()
                );
                chain.fails.push(why);
            }
            prev = Some((*seq, *id, b.time_ms));
            chain.seen += 1;
        }
        let Some((lo, hi)) = span(m, key) else {
            continue;
        };
        // from the first tick needed on, or the last if not all are shown
        let from = if all { lo } else { hi };
        let run: BTreeMap<u64, (Hash32, &Block)> =
            unbroken(held, from).map(|(seq, t)| (seq, *t)).collect();
        if !run.contains_key(&from) || !run.contains_key(&hi) {
            missing.insert(match all {
                true => format!("ticks {lo} to {hi} of {} in one run", key.short()),
                false => format!("tick {hi} of {}", key.short()),
            });
        }
        runs.push((
            *key,
            Run {
                ticks: run,
                from,
                needed: hi,
            },
        ));
    }

    let shown: Option<HashSet<Hash32>> = (!all).then(|| {
        let draw = Draw::new(m, &keys);
        if every > draw.every() {
            missing.insert(format!("more receipts than one in {every}"));
        }
        let decided = draw.deciding().into_iter();
        let decided = decided.filter_map(|(n, seq)| Some(by_notary.get(&n)?.get(&seq)?.0));
        let shown = draw.shown(every, &decided.collect::<Vec<_>>());
        shown.into_iter().map(|(id, _)| id).collect()
    });
    let mut places: HashMap<Hash32, &Received> = HashMap::new();
    for r in &e.received {
        if places.insert(r.receipt, r).is_some_and(|other| other != r) {
            let why = format!("receipt {} is said to be in two places", r.receipt.short());
            incl.fails.push(why);
        }
    }
    let mut placed: HashSet<Hash32> = HashSet::new();
    for s in m.blocks.iter().filter(|s| s.block.kind == kind::RECEIPT) {
        let b = &s.block;
        if !runs.iter().any(|(key, _)| *key == b.author) {
            continue;
        }
        let id = s.id();
        let Some(at) = places.get(&id) else {
            if shown.as_ref().is_some_and(|shown| !shown.contains(&id)) {
                continue;
            }
            missing.insert(format!(
                "the place of a receipt in the log of {}",
                b.author.short()
            ));
            continue;
        };
        placed.insert(id);
        let covering = covering(b);
        let held = by_notary.get(&b.author).and_then(|h| h.get(&covering));
        if held.is_none() {
            missing.insert(format!("the tick over a receipt of {}", b.author.short()));
        }
        if at.tick != covering || at.notary != b.author || b.link(rel::ENTRY) != Some(at.entry) {
            incl.fails.push(format!(
                "what is said of receipt {} is not what it says",
                id.short()
            ));
            continue;
        }
        let Some((_, covers)) = held else { continue };
        let tick = covers.tick_data().expect("only valid ticks are held");
        if b.time_ms > covers.time_ms.saturating_add(CLOCK_STEP_MS) {
            incl.fails.push(format!(
                "receipt {} says it was given after the tick it is under",
                id.short()
            ));
        }
        incl.seen += 1;
        let (index, count) = (at.index as usize, tick.count as usize);
        if !merkle::verify(&id, index, count, &at.path, &tick.root) {
            incl.fails.push(format!(
                "receipt {} is not under tick {covering} of {}",
                id.short(),
                b.author.short()
            ));
        }
    }
    // an entry for a notary that is not trusted here is nobody's claim; any other names a receipt that is not there
    let unheard = |r: &&Received| !placed.contains(&r.receipt) && keys.contains(&r.notary);
    if places.values().any(|r| unheard(&r)) {
        incl.fails
            .push("a hash is said to be received, without its receipt".into());
    }

    // Each notary's word for every other: a tick of it has to link one at or past the last one needed of the
    // other's, on the run shown. Without that a notary could be showing this recorder a log of its own.
    for (by, run) in &runs {
        let mut reached: HashMap<Hash32, u64> = HashMap::new();
        let mut strange = 0;
        for (seq, (_, t)) in by_notary.get(by).into_iter().flatten() {
            for id in t.links_of(rel::TICK) {
                let Some(b) = known.get(&id) else {
                    strange += usize::from(all && *seq >= run.from && *seq <= run.needed);
                    continue;
                };
                let of = runs.iter().find(|(key, _)| *key == b.author);
                if of.is_some_and(|(_, r)| r.ticks.get(&b.seq).is_some_and(|(here, _)| *here == id))
                {
                    let newest = reached.entry(b.author).or_default();
                    *newest = (*newest).max(b.seq);
                }
            }
        }
        for (of, other) in runs.iter().filter(|(of, _)| of != by) {
            if reached
                .get(of)
                .is_some_and(|newest| *newest >= other.needed)
            {
                links.seen += 1;
            } else {
                missing.insert(format!(
                    "a tick in which {} links the last ones of {}",
                    by.short(),
                    of.short()
                ));
            }
        }
        if strange > 0 {
            missing.insert(format!("{strange} ticks that {} links", by.short()));
        }
    }

    let mut out = vec![
        chain.check("evidence.ticks"),
        incl.check("evidence.inclusion"),
    ];
    if links.seen > 0 || !links.fails.is_empty() {
        out.push(links.check("evidence.links"));
    }
    out.extend(outside(m, e, &keys, &known, &mut missing));
    let carried = Carried {
        complete: missing.is_empty(),
        every: Some(every),
        missing: missing.into_iter().collect(),
    };
    (out, carried)
}

// Beacons whose signature anybody can check, held against the clocks of the notaries that linked them.
fn outside(
    m: &Manifest,
    e: &Evidence,
    trusted: &[Hash32],
    known: &HashMap<Hash32, &Block>,
    missing: &mut BTreeSet<String>,
) -> Option<Check> {
    let mut found = Found::default();
    let (mut drand, mut roughtime, mut unsigned) = (0, 0, 0);
    let mut first_linked: HashMap<Hash32, u64> = HashMap::new();
    let ticks = || known.iter().filter(|(_, t)| trusted.contains(&t.author));
    for (_, t) in ticks() {
        for id in t.links_of(rel::BEACON) {
            let at = first_linked.entry(id).or_insert(u64::MAX);
            *at = (*at).min(t.time_ms);
        }
    }
    let tick_time: HashMap<Hash32, u64> = ticks().map(|(id, t)| (*id, t.time_ms)).collect();
    for b in m.blocks.iter().map(|s| &s.block) {
        let Some(d) = b.beacon_data().filter(|_| b.kind == kind::BEACON) else {
            continue;
        };
        let id = b.id();
        if d.source.strip_prefix("drand/") == Some(DRAND_QUICKNET) {
            let Some(sig) = e.beacons.get(&id.to_hex()) else {
                missing.insert(format!("drand's signature for round {}", b.seq));
                continue;
            };
            drand += 1;
            if !drand_signed(b.seq, &d.value.0, &sig.0) {
                found
                    .fails
                    .push(format!("drand did not sign this value for round {}", b.seq));
            }
            let made = DRAND_GENESIS_MS
                .saturating_add(b.seq.saturating_sub(1).saturating_mul(DRAND_PERIOD_MS));
            if first_linked
                .get(&id)
                .is_some_and(|at| at.saturating_add(CLOCK_SLACK_MS) < made)
            {
                found.fails.push(format!(
                    "a tick links drand round {} from before it was made",
                    b.seq
                ));
            }
        } else if d.source.starts_with(timestamp::ROUGHTIME) {
            match timestamp::roughtime_signed(&d.source, &d.value.0) {
                None => unsigned += 1,
                Some(false) => found
                    .fails
                    .push(format!("{} did not sign its answer", d.source)),
                Some(true) => {
                    roughtime += 1;
                    let covered = b.link(rel::TICK).and_then(|t| tick_time.get(&t));
                    if covered.is_some_and(|at| b.seq.saturating_add(CLOCK_SLACK_MS) < *at) {
                        found.fails.push(format!(
                            "{} saw a tick before its notary's clock says it was made",
                            d.source
                        ));
                    }
                }
            }
        } else {
            unsigned += 1;
        }
    }
    if drand + roughtime + unsigned == 0 && found.fails.is_empty() {
        return None;
    }
    let mut check = found.check("evidence.beacons");
    if check.ok {
        check.detail = format!(
            "{drand} drand and {roughtime} Roughtime signatures checked; {unsigned} other beacons on the notaries' word"
        );
    }
    Some(check)
}
