//! The proof a film carries: what it holds up against, and what it says when it does not.
use alethes_core::bundle::Manifest;
use alethes_core::evidence::{Log, gather};
use alethes_core::proof::*;
use alethes_core::*;
use std::collections::{BTreeMap, HashSet};

struct Recording {
    manifest: Manifest,
    film: Vec<u8>,
    leaves: BTreeMap<Hash32, (Signed, Vec<Hash32>)>,
    keys: Vec<Hash32>,
}

fn part(kind: &[u8; 4], inside: &[u8]) -> Vec<u8> {
    let size = (8 + inside.len()) as u32;
    [&size.to_be_bytes()[..], kind, inside].concat()
}

// `n` pictures 10 ms apart, each hashed 5 ms after a tick and signed for 5 ms later by both notaries
fn record(n: u64) -> Recording {
    let me = Keypair::generate();
    let theirs = [Keypair::generate(), Keypair::generate()];
    let tick = |k: &Keypair, seq: u64, prev: Option<Hash32>, leaves: &[Hash32]| {
        let data = TickData {
            entropy: h(&seq.to_be_bytes()),
            root: merkle::root(leaves),
            count: leaves.len() as u32,
        };
        Signed::sign(
            Block::tick(k.public(), seq, 1000 + 10 * seq, prev, vec![], &data),
            k,
        )
    };
    let mut newest: Vec<Signed> = theirs.iter().map(|k| tick(k, 0, None, &[])).collect();
    let mut blocks = newest.clone();
    let mut leaves = BTreeMap::new();
    let data = OpenData {
        version: SESSION_VERSION,
        mode: MODE_DIRECT,
        emitters: EMIT_SCREEN,
        slot_ms: 16,
        segment_ms: 16,
        nonce: h(b"nonce"),
        device: "test".into(),
    };
    let ids: Vec<Hash32> = newest.iter().map(|t| t.id()).collect();
    let open = Signed::told(Block::open(me.public(), 1005, &ids, &data), &me);
    let sid = open.id();
    let init = [part(b"ftyp", b"isom"), part(b"moov", b"tracks")].concat();
    let mut film = init.clone();
    let (mut chain, mut last_slot) = (vec![open], sid);
    let mut held: Vec<Hash32> = vec![];
    for seq in 0..=n + 1 {
        if seq > 0 {
            let at = 1005 + 10 * seq;
            let prev = chain.last().unwrap().id();
            let block = if seq <= n {
                let mut mixed = vec![
                    Link::to(rel::LATEST, prev),
                    Link::to(rel::TICK, newest[0].id()),
                    Link::to(rel::TICK, newest[1].id()),
                ];
                mixed.extend(held.iter().map(|id| Link::to(rel::RECEIPT, *id)));
                let slot =
                    Signed::sign(Block::slot(me.public(), seq - 1, at, last_slot, mixed), &me);
                last_slot = slot.id();
                let shot = [
                    part(b"moof", &seq.to_be_bytes()),
                    part(b"mdat", &[seq as u8; 100]),
                ]
                .concat();
                let mut raw = vec![Link::raw(rel::VIDEO, h(&shot), shot.len() as u64)];
                if seq == 1 {
                    raw.push(Link::raw(rel::INIT, h(&init), init.len() as u64));
                }
                film.extend(shot);
                blocks.push(slot);
                Block::commit(me.public(), seq, at, prev, sid, &[last_slot], &raw, at)
            } else {
                Block::close(me.public(), seq, at, prev, sid)
            };
            chain.push(Signed::told(block, &me));
        }
        let entry = chain.last().unwrap().block.told(SESSION_VERSION);
        held.clear();
        for (k, t) in theirs.iter().zip(&mut newest) {
            let from = (t.id(), t.block.seq);
            let salt = Some(h(&[entry.0, k.public().0].concat()));
            let receipt = Block::receipt(k.public(), 1009 + 10 * seq, entry, from, salt);
            let receipt = Signed::sign(receipt, k);
            // somebody else's receipts are under the same tick
            let under = vec![h(b"a"), receipt.id(), h(b"b"), h(b"c"), h(b"d")];
            *t = tick(k, seq + 1, Some(from.0), &under);
            leaves.insert(receipt.id(), (t.clone(), under));
            held.push(receipt.id());
            blocks.extend([receipt, t.clone()]);
        }
    }
    let head = chain.last().unwrap().id();
    blocks.extend(chain);
    Recording {
        manifest: Manifest {
            version: VERSION,
            head,
            blocks,
            files: BTreeMap::new(),
            evidence: None,
        },
        film,
        leaves,
        keys: theirs.iter().map(|k| k.public()).collect(),
    }
}

// as the recorder does it: asks each notary's log, which draws one receipt of `every` blocks
fn with_evidence(r: &Recording, every: u32) -> Manifest {
    let mut m = r.manifest.clone();
    let logs: Vec<Log> = (r.keys.iter())
        .map(|key| {
            let mine = || r.leaves.values().filter(|(t, _)| t.block.author == *key);
            Log {
                notary: *key,
                ticks: mine().map(|(t, _)| (t.block.seq, t.clone())).collect(),
                leaves: mine().map(|(t, l)| (t.block.seq, l.clone())).collect(),
            }
        })
        .collect();
    m.evidence = Some(gather(&m, &r.keys, &logs, &[], BTreeMap::new(), every));
    m
}

fn sealed(r: &Recording, every: u32) -> Proof {
    Proof::of(&with_evidence(r, every)).unwrap()
}

// every receipt with its place, for a recorder that would rather choose by itself
fn sealed_whole(r: &Recording) -> Vec<Kept> {
    let every = |k: &Signed| Kept {
        receipt: k.clone(),
        logged: None,
    };
    let receipts = r.manifest.blocks.iter();
    receipts
        .filter(|b| b.block.kind == kind::RECEIPT)
        .map(every)
        .collect()
}

fn judge(film: &[u8], proof: &Proof, keys: &[Hash32], need: usize) -> FilmReport {
    check(
        &Film::read(film).unwrap(),
        proof,
        keys,
        &HashSet::new(),
        need,
    )
}

#[test]
fn a_few_signatures_vouch_for_all_of_a_film() {
    let r = record(600);
    let proof = sealed(&r, 100);
    // one a second for six seconds, the first and the last, from each of two
    assert!(
        (14..=20).contains(&proof.kept.len()),
        "{}",
        proof.kept.len()
    );
    let mut file = r.film.clone();
    file.extend(boxed(&proof));
    let film = Film::read(&file).unwrap();
    assert_eq!(film.parts.len(), 600);
    let back = Proof::decode(film.proof.unwrap()).unwrap();
    assert_eq!(back, proof);
    let said = check(&film, &back, &r.keys, &HashSet::new(), 2);
    assert!(said.ok && said.closed, "{said:#?}");
    assert_eq!((said.parts, said.recorded), (600, 600));
    assert!(said.notaries.iter().all(|n| n.logged == n.signed));
    let [half, worst] = said.within_ms.unwrap();
    assert!(half <= 2000 && worst <= 2100, "{half} {worst}");
    // evidence that shows every receipt gives a film no more than about one a second
    let all = Proof::of(&with_evidence(&r, 1)).unwrap();
    assert!(all.kept.len() <= 20, "{}", all.kept.len());
    assert!(judge(&r.film, &all, &r.keys, 2).ok);
    // and without any there is nothing to put in
    assert!(Proof::of(&r.manifest).is_none());
}

#[test]
fn the_recorder_does_not_choose_what_is_kept() {
    let r = record(600);
    let honest = sealed(&r, 100);
    let film = Film::read(&r.film).unwrap();
    let drawn = |p: &Proof| check(&film, p, &r.keys, &HashSet::new(), 2).drawn;
    let d = drawn(&honest).unwrap();
    assert_eq!((d.moments, d.held), (7, 7));
    assert!(d.within_ms.unwrap()[1] <= 20, "{d:?}");
    // the end is kept whatever is drawn
    let end = Some(honest.chain.last().unwrap().told(SESSION_VERSION));
    let kept: Vec<Option<Hash32>> = honest
        .kept
        .iter()
        .map(|k| k.receipt.block.link(rel::ENTRY))
        .collect();
    assert_eq!(kept.iter().filter(|e| **e == end).count(), 2);

    // moments of its own choosing are not the ones the last ticks draw
    let mut own = honest.clone();
    let all = sealed_whole(&r);
    let near = |k: &&Kept| k.receipt.block.time_ms % 1000 == 9;
    own.kept.retain(|k| k.receipt.block.link(rel::ENTRY) == end);
    own.kept.extend(all.iter().filter(near).cloned());
    assert!(drawn(&own).unwrap().held <= 2);
    // and without the ticks nothing was drawn
    let mut bare = sealed(&r, 100);
    bare.kept.iter_mut().for_each(|k| k.logged = None);
    assert!(drawn(&bare).is_none());
}

#[test]
fn a_film_that_was_changed_is_told() {
    let r = record(60);
    let proof = sealed(&r, 20);
    let film = Film::read(&r.film).unwrap();
    let put = |parts: &[&[u8]]| [film.init, &parts.concat()].concat();
    let tells = |file: Vec<u8>| {
        let said = judge(&file, &proof, &r.keys, 2);
        assert!(!said.ok);
        said.problems.join("; ")
    };
    let mut other = film.parts.clone();
    let made_up = [part(b"moof", b"x"), part(b"mdat", b"y")].concat();
    other[30] = &made_up;
    assert!(tells(put(&other)).contains("changed"));
    let mut moved = film.parts.clone();
    moved.swap(10, 11);
    assert!(tells(put(&moved)).contains("changed"));
    let mut twice = film.parts.clone();
    twice.insert(5, film.parts[5]);
    assert!(tells(put(&twice)).contains("changed"));
    let mut head = r.film.clone();
    head[10] ^= 1;
    assert!(tells(head).contains("does not begin"));
    // something slipped in between two parts belongs to the part before it
    let extra = part(b"free", b"hidden");
    let mut slipped = film.parts.clone();
    slipped.insert(3, &extra);
    assert!(tells(put(&slipped)).contains("changed"));
    // an excerpt is true, and said to be one
    let said = judge(&put(&film.parts[10..20]), &proof, &r.keys, 2);
    assert!(said.ok);
    assert_eq!((said.parts, said.recorded), (10, 60));
}

#[test]
fn signatures_only_count_for_what_they_were_given() {
    let (r, other) = (record(60), record(60));
    let tells = |change: &dyn Fn(&mut Proof)| {
        let mut p = sealed(&r, 20);
        change(&mut p);
        let said = judge(&r.film, &p, &r.keys, 2);
        assert!(!said.ok, "{said:#?}");
        said.problems.join("; ")
    };
    // another recording's receipts, and a forged one
    assert!(
        tells(&|p| p.kept.push(Kept {
            receipt: other_by(&other, &r),
            logged: None
        }))
        .contains("receipt")
    );
    assert!(tells(&|p| p.kept[3].receipt.block.time_ms -= 100).contains("receipt"));
    // a place in the log it does not have
    assert!(tells(&|p| p.kept[3].logged.as_mut().unwrap().index ^= 1).contains("log"));
    assert!(
        tells(&|p| {
            let of_another = p.kept[5].logged.clone();
            p.kept[3].logged = of_another;
        })
        .contains("log")
    );
    // a chain with a block left out, or not signed by who opened it
    assert!(tells(&|p| drop(p.chain.remove(7))).contains("chain"));
    assert!(tells(&|p| p.last_sig.0[3] ^= 1).contains("not signed"));
    // the signatures at the end are what covers the end
    assert!(
        tells(&|p| {
            let last = p.chain.last().unwrap().time_ms - 100;
            p.kept.retain(|k| k.receipt.block.time_ms < last);
        })
        .contains("too few")
    );
}

// a receipt by a notary of `r`'s would be needed; one by a stranger is not even looked at
fn other_by(other: &Recording, r: &Recording) -> Signed {
    let theirs = other
        .manifest
        .blocks
        .iter()
        .find(|b| b.block.kind == kind::RECEIPT)
        .unwrap();
    let mut out = theirs.clone();
    out.block.author = r.keys[0];
    out
}

#[test]
fn the_others_are_enough_or_they_are_not() {
    let r = record(60);
    let proof = sealed(&r, 20);
    let film = Film::read(&r.film).unwrap();
    let gone = HashSet::from([r.keys[0]]);
    assert!(check(&film, &proof, &r.keys, &gone, 1).ok);
    assert!(!check(&film, &proof, &r.keys, &gone, 2).ok);
    // one key named twice is one notary
    let twice = [r.keys[1], r.keys[1]];
    assert!(!check(&film, &proof, &twice, &HashSet::new(), 2).ok);
    assert!(!check(&film, &proof, &[], &HashSet::new(), 0).ok);
}

#[test]
fn what_is_not_a_proof_or_a_film_is_refused_without_harm() {
    let r = record(20);
    let bytes = sealed(&r, 10).encode();
    for cut in 0..bytes.len().min(3000) {
        assert!(Proof::decode(&bytes[..cut]).is_err());
    }
    assert!(Proof::decode(&[&bytes[..], b"x"].concat()).is_err());
    // a count that nothing stands behind sets no memory aside
    let mut many = bytes[..8].to_vec();
    many.extend(u32::MAX.to_be_bytes());
    assert!(Proof::decode(&many).is_err());
    for n in 0..2000usize {
        let mut wrong = bytes.clone();
        let at = n * 7919 % wrong.len();
        wrong[at] ^= 1 << (n % 8);
        if let Ok(p) = Proof::decode(&wrong) {
            let _ = judge(&r.film, &p, &r.keys, 2);
        }
    }
    let mut file = r.film.clone();
    file.extend(boxed(&sealed(&r, 100)));
    file.extend(part(b"moof", b"after"));
    assert!(Film::read(&file).is_err());
    for cut in [0, 5, r.film.len() - 1] {
        assert!(Film::read(&r.film[..cut]).is_err());
    }
    let huge = [&1u32.to_be_bytes()[..], b"mdat", &u64::MAX.to_be_bytes()].concat();
    assert!(Film::read(&huge).is_err());
}
