//! What a film carries with it: the chain its hashes are on, and some of what the notaries signed.
//!
//! A few signatures are enough, because each block names the one before it: a receipt for one is a
//! receipt for everything up to it. Which moments are kept is decided by the ticks that came after the
//! end, so neither the recorder nor a single notary has a say in it, and what holds for them can be
//! taken to hold for the rest. Beside each receipt stands the notary's own signed tick with the receipt
//! under its root: that it had the receipt in its log, in its own hand.
use crate::block::{Block, Signed};
use crate::bundle::Manifest;
use crate::enc::{Canon, Dec, Enc, h};
use crate::evidence::{self, Draw, Received, moments};
use crate::types::*;
use crate::{kind, merkle, rel};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

const MAGIC: &[u8; 8] = b"alethes1";
/// The box a proof is in: players skip boxes they do not know.
const BOX: &[u8; 16] = b"alethes.proof.v1";

/// The tick after a receipt, and the receipt's place under its root.
#[derive(Clone, Debug, PartialEq)]
pub struct Logged {
    pub tick: Signed,
    pub index: u32,
    pub path: Vec<Hash32>,
}

impl Logged {
    /// Whether the notary that signed the receipt also signed that it is in its log.
    pub fn holds(&self, receipt: &Signed) -> bool {
        let (t, r) = (&self.tick.block, &receipt.block);
        let follows = t.kind == kind::TICK
            && t.author == r.author
            && Some(t.seq) == r.seq.checked_add(1)
            && t.link(rel::PREV) == r.link(rel::TICK);
        follows
            && self.tick.check().is_ok()
            && t.tick_data().is_some_and(|d| {
                let at = self.index as usize;
                merkle::verify(&receipt.id(), at, d.count as usize, &self.path, &d.root)
            })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Kept {
    pub receipt: Signed,
    /// absent if the notary could not show it when the proof was made
    pub logged: Option<Logged>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Proof {
    /// one moment is kept of so many blocks
    pub every: u32,
    /// open, commits and close in order. Only the first and the last are signed here: each names the one before.
    pub chain: Vec<Block>,
    pub open_sig: Sig,
    pub last_sig: Sig,
    pub slots: Vec<Block>,
    pub ticks: Vec<Signed>,
    pub kept: Vec<Kept>,
}

impl Proof {
    /// What is kept of a whole recording: of its evidence the receipts that are shown, or if it shows every one
    /// about one a second.
    pub fn of(m: &Manifest) -> Option<Proof> {
        let e = m.evidence.as_ref()?;
        let chain = evidence::chain(m)?;
        let by_id: HashMap<Hash32, &Signed> = m.blocks.iter().map(|s| (s.id(), s)).collect();
        let more = e.ticks.iter().chain(&m.blocks);
        let numbered: HashMap<(Hash32, u64), &Signed> = more
            .filter(|t| t.block.kind == kind::TICK)
            .map(|t| ((t.block.author, t.block.seq), t))
            .collect();
        let of_receipts = m.blocks.iter().filter(|s| s.block.kind == kind::RECEIPT);
        let notaries: BTreeSet<Hash32> = of_receipts.map(|s| s.block.author).collect();
        let draw = Draw::new(m, &notaries.into_iter().collect::<Vec<_>>());
        let every = match e.every {
            0 | 1 => draw.every(),
            every => every,
        };
        let deciding = draw.deciding().into_iter();
        let deciding: Vec<Hash32> = deciding
            .filter_map(|at| Some(numbered.get(&at)?.id()))
            .collect();
        let shown = draw.shown(every, &deciding);
        if shown.is_empty() {
            return None;
        }
        let (mut receipts, told) = (HashMap::<Hash32, Vec<Hash32>>::new(), evidence::told(m));
        for (id, r) in shown {
            let of = *told.get(&r.link(rel::ENTRY)?)?;
            receipts.entry(of).or_default().push(id);
        }
        let places: HashMap<Hash32, &Received> =
            e.received.iter().map(|r| (r.receipt, r)).collect();

        let (mut slots, mut ticks, mut kept) = (vec![], BTreeMap::new(), vec![]);
        for s in &chain {
            let of_it = s.block.links_of(rel::SLOT);
            let mine: Vec<&Signed> = of_it
                .map(|id| by_id.get(&id).copied())
                .collect::<Option<_>>()?;
            if let Some(given) = receipts.remove(&s.id()) {
                let linking = mine.iter().copied().chain([*s]);
                for id in linking.flat_map(|b| b.block.links_of(rel::TICK)) {
                    ticks.extend(by_id.get(&id).map(|t| (id, (*t).clone())));
                }
                kept.extend(given.iter().map(|id| {
                    let receipt = by_id[id].clone();
                    let logged = places.get(id).and_then(|at| {
                        let tick = (*numbered.get(&(at.notary, at.tick))?).clone();
                        let (index, path) = (at.index, at.path.clone());
                        Some(Logged { tick, index, path }).filter(|l| l.holds(&receipt))
                    });
                    Kept { receipt, logged }
                }));
            }
            slots.extend(mine.iter().map(|s| s.block.clone()));
        }
        Some(Proof {
            every,
            open_sig: chain[0].sig?,
            last_sig: chain.last()?.sig?,
            chain: chain.iter().map(|s| s.block.clone()).collect(),
            slots,
            ticks: ticks.into_values().collect(),
            kept,
        })
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut e = Enc(MAGIC.to_vec());
        let blocks = |e: &mut Enc, list: &[Block]| {
            e.u32(list.len() as u32);
            list.iter().for_each(|b| {
                e.bytes(&b.canon());
            });
        };
        let signed = |e: &mut Enc, s: &Signed| {
            e.bytes(&s.block.canon());
            e.0.extend(s.sig.expect("notaries sign").0);
        };
        e.u32(self.every);
        blocks(&mut e, &self.chain);
        e.0.extend(self.open_sig.0);
        e.0.extend(self.last_sig.0);
        blocks(&mut e, &self.slots);
        e.u32(self.ticks.len() as u32);
        self.ticks.iter().for_each(|t| signed(&mut e, t));
        e.u32(self.kept.len() as u32);
        for k in &self.kept {
            signed(&mut e, &k.receipt);
            e.u8(u8::from(k.logged.is_some()));
            if let Some(l) = &k.logged {
                signed(&mut e, &l.tick);
                e.u32(l.index).list(&l.path);
            }
        }
        e.0
    }

    pub fn decode(bytes: &[u8]) -> Result<Proof, String> {
        let rest = bytes.strip_prefix(MAGIC).ok_or("not a proof")?;
        let mut d = Dec(rest);
        let out = Proof::read(&mut d).ok_or("the proof is cut short or malformed")?;
        if !d.done() {
            return Err("there is more after the proof".into());
        }
        Ok(out)
    }

    fn read(d: &mut Dec) -> Option<Proof> {
        fn many<T>(d: &mut Dec, one: impl Fn(&mut Dec) -> Option<T>) -> Option<Vec<T>> {
            // no room is set aside for what is only announced
            (0..d.u32()?).map(|_| one(d)).collect()
        }
        let block = |d: &mut Dec| Block::decode(d.bytes()?).ok();
        fn sig(d: &mut Dec) -> Option<Sig> {
            let (a, b) = (d.b32()?, d.b32()?);
            Some(Sig([a.0, b.0].concat().try_into().ok()?))
        }
        let signed = |d: &mut Dec| {
            Some(Signed {
                block: block(d)?,
                sig: Some(sig(d)?),
            })
        };
        Some(Proof {
            every: d.u32()?,
            chain: many(d, block)?,
            open_sig: sig(d)?,
            last_sig: sig(d)?,
            slots: many(d, block)?,
            ticks: many(d, signed)?,
            kept: many(d, |d| {
                let receipt = signed(d)?;
                let logged = match d.u8()? {
                    0 => None,
                    1 => Some(Logged {
                        tick: signed(d)?,
                        index: d.u32()?,
                        path: many(d, |d| d.b32())?,
                    }),
                    _ => return None,
                };
                Some(Kept { receipt, logged })
            })?,
        })
    }
}

/// A film as a player reads it, taken apart into what was hashed.
#[derive(Debug, PartialEq)]
pub struct Film<'a> {
    pub init: &'a [u8],
    pub parts: Vec<&'a [u8]>,
    pub proof: Option<&'a [u8]>,
}

impl<'a> Film<'a> {
    pub fn read(file: &'a [u8]) -> Result<Film<'a>, String> {
        let (mut at, mut starts, mut proof) = (0, vec![], None);
        while at < file.len() {
            let short = || format!("not an MP4 file: a box is cut short at byte {at}");
            let rest = &file[at..];
            let head = rest.get(..8).ok_or_else(short)?;
            let size = u32::from_be_bytes(head[..4].try_into().expect("four")) as u64;
            let (size, from) = match size {
                0 => (rest.len() as u64, 8),
                1 => {
                    let long = rest.get(8..16).ok_or_else(short)?;
                    (u64::from_be_bytes(long.try_into().expect("eight")), 16)
                }
                n => (n, 8),
            };
            let size = usize::try_from(size).map_err(|_| short())?;
            let this = rest.get(..size).filter(|b| b.len() >= from);
            let this = this.ok_or_else(short)?;
            if head[4..] == *b"moof" {
                starts.push(at);
            }
            if head[4..] == *b"uuid" && this[from..].starts_with(BOX) {
                // what comes after it was not hashed by anyone
                if at + size != file.len() {
                    return Err("there is something after the proof".into());
                }
                proof = Some(&this[from + BOX.len()..]);
                break;
            }
            at += size;
        }
        let first = *starts.first().ok_or("not a film in fragments")?;
        starts.push(at);
        Ok(Film {
            init: &file[..first],
            parts: starts.windows(2).map(|w| &file[w[0]..w[1]]).collect(),
            proof,
        })
    }
}

/// What is put after a film to give it its proof.
pub fn boxed(proof: &Proof) -> Vec<u8> {
    let inside = proof.encode();
    let size = 16 + BOX.len() + inside.len();
    // always the long form, so there is one way to write it
    let mut out = [&1u32.to_be_bytes()[..], b"uuid"].concat();
    out.extend((size as u64).to_be_bytes());
    out.extend(BOX);
    out.extend(inside);
    out
}

#[derive(Clone, Debug, Serialize)]
pub struct Word {
    pub notary: Hash32,
    /// receipts it signed that are kept here
    pub signed: usize,
    /// those of them it also signed to have in its log
    pub logged: usize,
    /// the film was made in between, by its clock
    pub from_ms: Option<u64>,
    pub to_ms: Option<u64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct FilmReport {
    pub ok: bool,
    pub problems: Vec<String>,
    pub session: Hash32,
    /// parts of the film, and how many there were of it when it was made
    pub parts: usize,
    pub recorded: usize,
    /// Its recorder ended it here. How soon after the last picture, only the whole recording shows.
    pub closed: bool,
    pub notaries: Vec<Word>,
    /// how closely each part is dated by enough notaries: half of the parts, and the worst
    pub within_ms: Option<[u64; 2]>,
    /// The same at the moments drawn, which stand for the rest. None if nobody but the recorder can have
    /// chosen them.
    pub drawn: Option<Drawn>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Drawn {
    pub moments: usize,
    /// those with the receipts and ticks of enough notaries
    pub held: usize,
    pub within_ms: Option<[u64; 2]>,
}

/// Checks a film against the proof it carries. `disowned` are notaries whose word is not to count.
pub fn check(
    film: &Film,
    proof: &Proof,
    trusted: &[Hash32],
    disowned: &HashSet<Hash32>,
    min_notaries: usize,
) -> FilmReport {
    // a key that is trusted twice is still one notary
    let trusted: BTreeSet<Hash32> = trusted.iter().copied().collect();
    let mut problems: Vec<String> = vec![];
    let mut said = |why: &str| {
        if problems.len() < 8 && !problems.iter().any(|p| p == why) {
            problems.push(why.into());
        }
    };
    let ids: Vec<Hash32> = proof.chain.iter().map(|b| b.id()).collect();
    // what was signed and receipted for each of them
    let version = evidence::session_version(proof.chain.iter());
    if !(OLDEST_SESSION..=SESSION_VERSION).contains(&version) {
        said("unsupported version");
    }
    let told: Vec<Hash32> = proof.chain.iter().map(|b| b.told(version)).collect();
    let at: HashMap<Hash32, usize> = told.iter().enumerate().map(|(i, id)| (*id, i)).collect();
    let session = ids.first().copied().unwrap_or(Hash32::ZERO);
    let last = proof.chain.len().saturating_sub(1);
    for (i, b) in proof.chain.iter().enumerate() {
        let kind_fits = match b.kind {
            kind::OPEN => i == 0,
            kind::COMMIT => i > 0,
            kind::CLOSE => i > 0 && i == last,
            _ => false,
        };
        let follows = i == 0 || b.link(rel::PREV) == Some(ids[i - 1]);
        let ours = b.author == proof.chain[0].author
            && (i == 0 || b.link(rel::SESSION) == Some(session))
            && b.seq == i as u64;
        if !kind_fits || !follows || !ours || b.check().is_err() {
            said("the chain of hashes is broken");
        }
    }
    if let (Some(first), Some(end)) = (proof.chain.first(), proof.chain.last()) {
        let signed = verify_sig(&first.author, &told[0], &proof.open_sig)
            && verify_sig(&end.author, &told[last], &proof.last_sig);
        if !signed {
            said("the chain of hashes is not signed by its recorder");
        }
    } else {
        said("there is no chain of hashes");
    }

    // which camera's film this is follows from what its first part was called when it was hashed
    let init = h(film.init);
    let named = |rel: u8, id: Hash32| proof.chain.iter().any(|b| b.link(rel) == Some(id));
    let one = film.parts.first().map(|p| h(p));
    let mut cameras = vec![(rel::INIT, rel::VIDEO), (rel::INIT2, rel::VIDEO2)];
    cameras.retain(|(head, _)| named(*head, init));
    // two cameras of one make can begin alike
    let camera = cameras
        .iter()
        .find(|(_, video)| one.is_some_and(|id| named(*video, id)))
        .or(cameras.first())
        .copied();
    let recorded: Vec<(usize, Hash32)> = camera.map_or(vec![], |(_, video)| {
        let of = |(i, b): (usize, &Block)| b.link(video).map(|id| (i, id));
        proof.chain.iter().enumerate().filter_map(of).collect()
    });
    if camera.is_none() {
        said("the film does not begin as it was recorded");
    }
    let mut parts: Vec<usize> = vec![];
    let mut rest = recorded.iter();
    for part in &film.parts {
        let id = h(part);
        match rest.find(|(_, there)| *there == id) {
            Some((i, _)) => parts.push(*i),
            None => {
                said("part of the film was changed, added or moved");
                break;
            }
        }
    }

    let by_id: HashMap<Hash32, &Signed> = proof
        .ticks
        .iter()
        .filter(|t| t.block.kind == kind::TICK && t.check().is_ok())
        .map(|t| (t.id(), t))
        .collect();
    let slots: HashMap<Hash32, &Block> = proof
        .slots
        .iter()
        .filter(|b| b.kind == kind::SLOT && b.check().is_ok())
        .map(|b| (b.id(), b))
        .collect();
    let need = min_notaries.max(1);
    let last_ticks: Vec<&Kept> = proof
        .kept
        .iter()
        .filter(|k| k.receipt.block.link(rel::ENTRY) == told.last().copied())
        .filter(|k| trusted.contains(&k.receipt.block.author) && k.receipt.check().is_ok())
        .collect();
    let mut by_whom: BTreeMap<Hash32, Hash32> = BTreeMap::new();
    for k in last_ticks {
        let l = k.logged.as_ref().filter(|l| l.holds(&k.receipt));
        by_whom.extend(l.map(|l| (k.receipt.block.author, l.tick.id())));
    }
    let blocks: Vec<&Block> = proof.chain.iter().collect();
    let deciding: Vec<Hash32> = by_whom.values().copied().collect();
    let counted = by_whom.keys().filter(|key| !disowned.contains(key)).count();
    let places: Option<Vec<Option<usize>>> =
        (counted >= need).then(|| moments(&blocks, proof.every, &deciding));
    // at each of them, how closely every notary saw that very block
    let mut at_places: Vec<Vec<u64>> = vec![vec![]; places.as_ref().map_or(0, |p| p.len())];
    let mut notaries = vec![];
    let mut dated: Vec<Vec<Option<(u64, u64)>>> = vec![];
    for notary in &trusted {
        // not made before the newest tick a pattern up to here was made from
        let mut after: Vec<Option<u64>> = vec![];
        for b in &proof.chain {
            let of_it = b.links_of(rel::SLOT);
            let mixed = of_it.filter_map(|id| slots.get(&id).copied()).chain([b]);
            let ticks = mixed
                .flat_map(|b| b.links_of(rel::TICK))
                .filter_map(|id| by_id.get(&id))
                .filter(|t| t.block.author == *notary);
            let newest = ticks.map(|t| t.block.time_ms).max();
            after.push(newest.max(after.last().copied().flatten()));
        }
        // and not after the first receipt for something that names it
        let mut before: Vec<Option<u64>> = vec![None; proof.chain.len()];
        let own_tick = |i: usize| -> Option<u64> {
            let mixed = proof.chain[i]
                .links_of(rel::SLOT)
                .filter_map(|id| slots.get(&id));
            let ticks = mixed
                .flat_map(|b| b.links_of(rel::TICK))
                .filter_map(|id| by_id.get(&id));
            let theirs = ticks.filter(|t| t.block.author == *notary);
            theirs.map(|t| t.block.time_ms).max()
        };
        let (mut signed, mut logged) = (0, 0);
        for k in proof
            .kept
            .iter()
            .filter(|k| k.receipt.block.author == *notary)
        {
            let r = &k.receipt.block;
            let entry = r.link(rel::ENTRY).and_then(|id| at.get(&id));
            let Some(i) = entry.filter(|_| r.kind == kind::RECEIPT && k.receipt.check().is_ok())
            else {
                said("a receipt is not one for this film");
                continue;
            };
            signed += 1;
            match &k.logged {
                Some(l) if l.holds(&k.receipt) => logged += 1,
                Some(_) => said("a receipt is not in the log its notary signed"),
                None => {}
            }
            before[*i] = Some(before[*i].map_or(r.time_ms, |t| t.min(r.time_ms)));
        }
        for (place, seen) in places.iter().flatten().zip(&mut at_places) {
            let near = place.and_then(|i| before[i]?.checked_sub(own_tick(i)?));
            seen.extend(near.filter(|_| !disowned.contains(notary)));
        }
        for i in (0..last).rev() {
            before[i] = match (before[i], before[i + 1]) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
        }
        let span = |i: usize| after[i].zip(before[i]);
        if (0..proof.chain.len()).any(|i| span(i).is_some_and(|(a, b)| a > b)) {
            said("a notary's receipt is older than what it is for");
        }
        if signed > 0 {
            let (first, end) = (parts.first(), parts.last());
            notaries.push(Word {
                notary: *notary,
                signed,
                logged,
                from_ms: first.and_then(|i| after[*i]),
                to_ms: end.and_then(|i| before[*i]),
            });
        }
        if !disowned.contains(notary) {
            dated.push(parts.iter().map(|i| span(*i)).collect());
        }
    }
    let drawn = places.map(|places| {
        let mut near: Vec<u64> = at_places
            .into_iter()
            .filter_map(|mut seen| {
                seen.sort();
                seen.get(need - 1).copied()
            })
            .collect();
        near.sort();
        Drawn {
            moments: places.len(),
            held: near.len(),
            within_ms: near.last().map(|worst| [near[near.len() / 2], *worst]),
        }
    });
    let mut widths: Vec<u64> = vec![];
    for n in 0..parts.len() {
        let mut each: Vec<u64> = dated
            .iter()
            .filter_map(|d| d[n])
            .map(|(a, b)| b.saturating_sub(a))
            .collect();
        each.sort();
        match each.get(need - 1) {
            Some(w) => widths.push(*w),
            None => said("too few notaries signed for all of it"),
        }
    }
    widths.sort();
    let within_ms = widths
        .last()
        .map(|worst| [widths[widths.len() / 2], *worst])
        .filter(|_| widths.len() == parts.len());
    FilmReport {
        ok: problems.is_empty(),
        problems,
        session,
        parts: parts.len(),
        recorded: recorded.len(),
        closed: proof.chain.last().is_some_and(|b| b.kind == kind::CLOSE),
        notaries,
        within_ms,
        drawn,
    }
}
