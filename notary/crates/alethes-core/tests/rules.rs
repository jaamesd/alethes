use alethes_core::pattern::{patterns, seeds, slot_seed};
use alethes_core::vectors::{DRAND_SOURCE, Sim, T0, after_a_gap, cut_off, quick, rechain};
use alethes_core::verify::{Policy, Report, verify_with};
use alethes_core::*;

fn honest() -> Sim {
    Sim::standard(&|_, _, _| {})
}

fn report(sim: &Sim, m: &bundle::Manifest) -> Report {
    verify_with(m, &|name| sim.parts.get(name).cloned(), &sim.policy())
}

fn detail(r: &Report, name: &str) -> String {
    let c = r.checks.iter().find(|c| c.name == name).unwrap();
    c.detail.clone()
}

#[test]
fn standard_session_verifies() {
    let sim = honest();
    let r = report(&sim, &sim.manifest());
    assert!(r.ok, "{:#?}", r.checks);
    assert_eq!(r.segments.len(), 2);
    assert_eq!(
        r.slots.iter().map(|s| s.index).collect::<Vec<_>>(),
        [0, 1, 2, 3]
    );
    assert_eq!(
        r.slots.iter().map(|s| s.commit_index).collect::<Vec<_>>(),
        [0, 0, 1, 1]
    );
    assert!(
        r.segments
            .iter()
            .all(|s| s.notaries == 2 && s.parts.len() == 2)
    );
    assert_eq!(r.segments[0].parts[1].rel, "synthetic");
    assert_eq!(
        r.segments[0].parts[1].file.as_deref(),
        Some("parts/seg_00000.bsyn")
    );
}

#[test]
fn json_uses_names_and_typed_data() {
    let sim = honest();
    let open = sim.find(kind::OPEN, sim.session.public(), 0);
    let v = serde_json::to_value(open).unwrap();
    assert_eq!(v["block"]["kind"], "open");
    assert_eq!(v["block"]["links"][0]["rel"], "tick");
    assert_eq!(v["block"]["data"]["slot_ms"], 500);
    assert_eq!(serde_json::from_value::<Signed>(v.clone()).unwrap(), *open);

    let mut extra = v.clone();
    extra["block"]["data"]["surprise"] = 1.into();
    assert!(serde_json::from_value::<Signed>(extra).is_err());
    let mut renamed = v.clone();
    renamed["block"]["kind"] = "session".into();
    assert!(serde_json::from_value::<Signed>(renamed).is_err());
    let mut numbered = v;
    numbered["block"]["links"][0]["rel"] = 3.into();
    assert!(serde_json::from_value::<Signed>(numbered).is_err());
}

#[test]
fn seed_does_not_depend_on_slot_time() {
    let sim = honest();
    let slot = sim.slots[0].clone();
    let later = Block {
        time_ms: slot.time_ms + 250,
        ..slot.clone()
    };
    let seed = slot_seed(&slot, &sim.sid);
    assert_ne!(slot.id(), later.id());
    assert_eq!(seed, slot_seed(&later, &sim.sid));

    let renumbered = Block {
        seq: slot.seq + 1,
        ..slot.clone()
    };
    assert_ne!(seed, slot_seed(&renumbered, &sim.sid));
    let mut fewer = slot.clone();
    fewer.links.retain(|l| l.rel != rel::BEACON);
    assert_ne!(seed, slot_seed(&fewer, &sim.sid));
    // the chain starts from the session, and nothing else names it
    assert_ne!(seed, slot_seed(&slot, &h(b"another session")));
    // which slot came before is in the seed already, so the prev link is left out
    let mixed = pattern::mixed_links(&slot);
    let elsewhere = Block::slot(slot.author, slot.seq, slot.time_ms, h(b"x"), mixed);
    assert_ne!(slot.id(), elsewhere.id());
    assert_eq!(seed, slot_seed(&elsewhere, &sim.sid));
}

#[test]
fn seeds_are_one_running_mix() {
    let sim = honest();
    let base = seeds(&sim.sid, &sim.slots);
    assert_eq!(base.len(), 4);
    assert_eq!(base[0], slot_seed(&sim.slots[0], &sim.sid));
    assert_eq!(base[2], slot_seed(&sim.slots[2], &base[1]));

    // the recorder's clock reaches no seed, though it changes every later slot's id
    let later = rechain(&sim.sid, &sim.slots, &|s| s.time_ms += 250);
    assert_eq!(later[0].id(), sim.slots[0].id());
    assert!((1..4).all(|k| later[k].id() != sim.slots[k].id()));
    assert_eq!(seeds(&sim.sid, &later), base);

    // one link fewer in slot 1 changes it and everything after it
    let fewer = rechain(&sim.sid, &sim.slots, &|s| {
        s.links.retain(|l| l.rel != rel::BEACON)
    });
    let changed = seeds(&sim.sid, &fewer);
    assert_eq!(changed[0], base[0]);
    assert!((1..4).all(|k| changed[k] != base[k]));

    // the verifier derives the same chain
    let r = report(&sim, &sim.manifest());
    assert_eq!(r.slots.iter().map(|s| s.seed).collect::<Vec<_>>(), base);
    let relinked = Sim::standard(&|_, slot, links| {
        if slot == 1 {
            links.retain(|l| l.rel != rel::BEACON);
        }
    });
    let other = report(&relinked, &relinked.manifest());
    assert!(other.ok, "{:#?}", other.checks);
    assert_eq!(other.slots[0].seed, base[0]);
    assert!((1..4).all(|k| other.slots[k].seed != base[k]));
}

fn relatest(links: &mut Vec<Link>, id: Option<Hash32>) {
    links.retain(|l| l.rel != rel::LATEST);
    links.extend(id.map(|id| Link::to(rel::LATEST, id)));
}

#[test]
fn latest_names_the_newest_block_a_linked_receipt_is_for() {
    let sim = honest();
    let pk = sim.session.public();
    let commit1 = sim.find(kind::COMMIT, pk, 1).id();
    // slots 0 and 1 hold the open receipts, slots 2 and 3 the first commit's
    let named: Vec<Hash32> = sim
        .slots
        .iter()
        .map(|s| s.link(rel::LATEST).unwrap())
        .collect();
    assert_eq!(named, [sim.sid, sim.sid, commit1, commit1]);
    let json = serde_json::to_value(&sim.slots[0]).unwrap();
    assert!(
        json["links"]
            .as_array()
            .unwrap()
            .iter()
            .any(|l| l["rel"] == "latest")
    );
    let mut without = sim.slots[2].clone();
    without.links.retain(|l| l.rel != rel::LATEST);
    assert_ne!(
        slot_seed(&sim.slots[2], &sim.sid),
        slot_seed(&without, &sim.sid)
    );

    let failing = |tweak: &dyn Fn(&Sim, u64, &mut Vec<Link>)| {
        let sim = Sim::standard(tweak);
        let r = report(&sim, &sim.manifest());
        assert_eq!(r.failed(), ["slots.receipts"], "{:#?}", r.checks);
        detail(&r, "slots.receipts")
    };

    let missing = failing(&|_, slot, links| {
        if slot == 2 {
            relatest(links, None);
        }
    });
    assert!(
        missing.contains("slot 2 links no latest block"),
        "{missing}"
    );

    // the grinding attack: a commit of the recorder's own that no notary has signed for
    let unreceipted = failing(&|s, slot, links| {
        if slot == 2 {
            let pk = s.session.public();
            let draft = Block::commit(pk, 2, T0 + 1740, s.head, s.sid, &[], &[], T0 + 1700);
            relatest(links, Some(draft.id()));
        }
    });
    assert!(unreceipted.contains("slot 2 names a latest block that none of its receipts is for"));

    // a receipted block, but not one this slot links a receipt for
    let elsewhere = failing(&|s, slot, links| {
        if slot == 1 {
            relatest(links, Some(s.notaries[0].ticks[0].id()));
        }
    });
    assert!(elsewhere.contains("slot 1 names a latest block that none of its receipts is for"));

    // one notary's receipt is for the commit, the other's still for the open block
    let stale = |latest_is_open: bool| {
        let sim = Sim::standard(&|s, slot, links| {
            if slot == 2 {
                let b = s.notaries[1].pk();
                let open_receipt = s
                    .blocks
                    .iter()
                    .find(|r| {
                        r.block.kind == kind::RECEIPT
                            && r.block.author == b
                            && r.block.link(rel::ENTRY) == Some(s.told(&s.sid))
                    })
                    .unwrap()
                    .id();
                let newer = s
                    .blocks
                    .iter()
                    .find(|r| {
                        r.block.kind == kind::RECEIPT
                            && r.block.author == b
                            && r.block.link(rel::ENTRY) == Some(s.told(&s.head))
                    })
                    .unwrap()
                    .id();
                links.retain(|l| l.id != newer);
                links.push(Link::to(rel::RECEIPT, open_receipt));
                if latest_is_open {
                    relatest(links, Some(s.sid));
                }
            }
        });
        let p = alethes_core::verify::Policy {
            min_notaries: 1,
            ..sim.policy()
        };
        verify_with(&sim.manifest(), &|name| sim.parts.get(name).cloned(), &p)
    };
    let r = stale(false);
    assert!(r.ok, "{:#?}", r.checks);
    let r = stale(true);
    assert_eq!(r.failed(), ["slots.receipts"], "{:#?}", r.checks);
    assert!(
        detail(&r, "slots.receipts")
            .contains("slot 2 names a latest block older than one of its receipts is for")
    );

    let twice = failing(&|s, slot, links| {
        if slot == 2 {
            links.push(Link::to(rel::LATEST, s.sid));
        }
    });
    assert!(
        twice.contains("slot 2 links more than one latest block"),
        "{twice}"
    );
}

#[test]
fn unsorted_links_are_rejected() {
    let sim = honest();
    let slot = sim.find(kind::SLOT, sim.session.public(), 0).block.clone();
    slot.check().unwrap();
    let mut unsorted = slot.clone();
    unsorted.links.reverse();
    assert!(unsorted.check().is_err());
    assert!(Block::decode(&unsorted.canon()).is_err());
    let json = serde_json::to_string(&unsorted).unwrap();
    assert!(serde_json::from_str::<Block>(&json).is_err());

    let mut doubled = slot.clone();
    doubled.links.insert(0, doubled.links[0]);
    assert!(doubled.check().is_err());
    assert!(Block::decode(&doubled.canon()).is_err());

    // construction sorts, so an author's ordering never reaches the id
    let rebuilt = Block::new(
        unsorted.kind,
        unsorted.author,
        unsorted.seq,
        unsorted.time_ms,
        unsorted.links.clone(),
        unsorted.data.clone(),
    );
    assert_eq!(rebuilt, slot);

    let mut m = sim.manifest();
    let at = m.blocks.iter().position(|s| s.block == slot).unwrap();
    m.blocks[at].block = unsorted;
    let r = report(&sim, &m);
    assert!(!r.ok && r.failed().contains(&"chain"), "{:#?}", r.checks);
}

#[test]
fn slot_with_two_ticks_from_one_notary_is_rejected() {
    let sim = Sim::standard(&|s, seq, links| {
        if seq == 1 {
            links.push(Link::to(rel::TICK, s.notaries[0].ticks[1].id()));
        }
    });
    let r = report(&sim, &sim.manifest());
    assert_eq!(r.failed(), ["slots.ticks"], "{:#?}", r.checks);
    assert!(detail(&r, "slots.ticks").contains("slot 1 links two ticks from one notary"));
}

#[test]
fn slot_with_two_receipts_from_one_notary_is_rejected() {
    let sim = Sim::standard(&|s, seq, links| {
        if seq == 2 {
            let pk = s.notaries[0].pk();
            links.push(Link::to(rel::RECEIPT, s.find(kind::RECEIPT, pk, 0).id()));
        }
    });
    let r = report(&sim, &sim.manifest());
    assert_eq!(r.failed(), ["slots.receipts"], "{:#?}", r.checks);
    assert!(detail(&r, "slots.receipts").contains("two receipts from one notary"));
}

#[test]
fn slot_with_two_beacons_from_one_source_is_rejected() {
    let other = Block::beacon(DRAND_SOURCE, 35_044_072, &h(b"next round").0);
    let mut sim = Sim::standard(&|_, seq, links| {
        if seq == 3 {
            links.push(Link::to(rel::BEACON, other.id()));
        }
    });
    let missing = report(&sim, &sim.manifest());
    assert_eq!(missing.failed(), ["slots.ticks"]);
    assert!(detail(&missing, "slots.ticks").contains("beacon that is not in the bundle"));

    sim.blocks.push(Signed::bare(other.clone()));
    let r = report(&sim, &sim.manifest());
    assert_eq!(r.failed(), ["slots.ticks"], "{:#?}", r.checks);
    assert!(detail(&r, "slots.ticks").contains("two beacons from one source"));
}

#[test]
fn commit_signed_by_a_key_other_than_its_author_is_rejected() {
    let sim = honest();
    let mut m = sim.manifest();
    let stranger = Keypair::from_seed([9; 32]);
    let commit = m
        .blocks
        .iter_mut()
        .find(|s| s.block.kind == kind::COMMIT && s.block.seq == 1)
        .unwrap();
    commit.sig = Some(stranger.sign_id(&commit.id()));
    let r = report(&sim, &m);
    assert_eq!(r.failed(), ["chain"], "{:#?}", r.checks);
    assert!(detail(&r, "chain").contains("signature does not verify against the author"));
}

#[test]
fn receipt_signed_by_an_untrusted_key_does_not_count_toward_coverage() {
    let sim = honest();
    let mut m = sim.manifest();
    let impostor = Keypair::from_seed([9; 32]);
    let b = sim.notaries[1].pk();
    let close = sim.told(&m.head);
    let receipt = m
        .blocks
        .iter_mut()
        .find(|s| s.block.author == b && s.block.link(rel::ENTRY) == Some(close))
        .unwrap();
    let tick = sim.notaries[1].ticks.last().unwrap();
    *receipt = Signed::sign(
        Block::receipt(
            impostor.public(),
            receipt.block.time_ms,
            close,
            (tick.id(), tick.block.seq),
            None,
        ),
        &impostor,
    );
    receipt.check().unwrap();
    let r = report(&sim, &m);
    assert_eq!(
        r.failed(),
        ["receipts", "receipts.coverage"],
        "{:#?}",
        r.checks
    );
    assert!(detail(&r, "receipts.coverage").contains("close has 1 valid receipts, needs 2"));

    // the same holds when the real notary's key is used to forge nothing but trust is withheld
    let mut p = sim.policy();
    p.trusted.truncate(1);
    let r = verify_with(&sim.manifest(), &|_| None, &p);
    assert!(r.failed().contains(&"receipts.coverage"));
    assert!(r.segments.iter().all(|s| s.notaries == 1));
}

#[test]
fn chain_must_run_from_head_to_open() {
    let sim = honest();
    let mut m = sim.manifest();
    m.blocks
        .retain(|s| !(s.block.kind == kind::COMMIT && s.block.seq == 1));
    let r = report(&sim, &m);
    assert!(r.failed().contains(&"chain"), "{:#?}", r.checks);
    assert!(detail(&r, "chain").contains("is not in the bundle"));

    let mut m = sim.manifest();
    m.head = Hash32([7; 32]);
    let r = report(&sim, &m);
    assert!(r.failed().contains(&"open") && r.failed().contains(&"chain"));
}

#[test]
fn colour_holds_for_an_epoch_while_the_qr_follows_the_slot() {
    assert_eq!(
        (0..10).map(|k| pattern::epoch(k, 50)).collect::<Vec<_>>(),
        [0, 0, 0, 0, 4, 4, 4, 4, 8, 8]
    );
    assert_eq!(
        (0..9).map(|k| pattern::epoch(k, 33)).collect::<Vec<_>>(),
        [0, 0, 0, 0, 0, 0, 0, 7, 7]
    );
    assert_eq!(
        (0..9).map(|k| pattern::epoch(k, 100)).collect::<Vec<_>>(),
        [0, 0, 2, 2, 4, 4, 6, 6, 8]
    );
    assert_eq!(
        (0..5).map(|k| pattern::epoch(k, 150)).collect::<Vec<_>>(),
        [0, 0, 2, 2, 4]
    );
    assert_eq!(
        (0..4).map(|k| pattern::epoch(k, 199)).collect::<Vec<_>>(),
        [0, 0, 2, 2]
    );
    assert_eq!(
        (0..3).map(|k| pattern::epoch(k, 200)).collect::<Vec<_>>(),
        [0, 1, 2]
    );
    assert_eq!(
        (0..3).map(|k| pattern::epoch(k, 1000)).collect::<Vec<_>>(),
        [0, 1, 2]
    );

    // the lower colour changes half an epoch out of step, and holds slot 0 until then
    assert_eq!(
        (0..14).map(|k| pattern::epoch2(k, 50)).collect::<Vec<_>>(),
        [0, 0, 2, 2, 2, 2, 6, 6, 6, 6, 10, 10, 10, 10]
    );
    assert_eq!(
        (0..7).map(|k| pattern::epoch2(k, 100)).collect::<Vec<_>>(),
        [0, 1, 1, 3, 3, 5, 5]
    );
    assert_eq!(
        (0..3).map(|k| pattern::epoch2(k, 200)).collect::<Vec<_>>(),
        [0, 1, 2]
    );
    assert_eq!(pattern::TORCH_LEVELS, [0.0, 0.1, 0.2, 0.4]);

    let sim = Sim::fast();
    let r = report(&sim, &sim.manifest());
    assert!(r.ok, "{:#?}", r.checks);
    assert_eq!(r.slots.len(), 16);
    // a segment cut early links one slot and the next links three
    assert_eq!(
        r.segments.iter().map(|g| g.slots).collect::<Vec<_>>(),
        [2, 2, 1, 3, 2, 2, 2, 2]
    );
    let own = patterns(&sim.sid, &sim.slots);
    for (k, s) in r.slots.iter().enumerate() {
        let k64 = k as u64;
        assert_eq!(
            (s.index, s.epoch, s.epoch2),
            (k64, k64 / 4 * 4, pattern::epoch2(k64, 50))
        );
        let (up, low) = (&own[s.epoch as usize], &own[s.epoch2 as usize]);
        assert_eq!(
            (s.seed, &s.qr, s.symbol),
            (own[k].seed, &own[k].qr, (k % 2) as u8)
        );
        assert_eq!(
            (s.color_index, s.rgb, s.torch_level),
            (up.color_index, up.rgb, up.torch_level)
        );
        assert_eq!(
            (s.color2_index, s.color2_name, s.rgb2),
            (low.color2_index, low.color2_name, low.rgb2)
        );
        assert_eq!(low.color2_index, (low.seed.0[0] >> 3) & 7);
        assert_eq!(&s.qr[..6], &r.slots[0].qr[..6]);
    }
    let seeds: std::collections::HashSet<_> = r.slots.iter().map(|s| s.seed).collect();
    assert_eq!(seeds.len(), 16);
    let text = |k: usize| Some(own[k].qr.clone());
    assert_eq!(pattern::symbols(&own, 0), [text(0), None]);
    assert_eq!(pattern::symbols(&own, 1), [text(0), text(1)]);
    assert_eq!(pattern::symbols(&own, 2), [text(2), text(1)]);
}

#[test]
fn receipts_mixed_into_a_slot_must_be_recent_by_the_notary_clock() {
    // slot 1 links the open receipts 780 and 905 ms before its ticks
    let sim = honest();
    let with = |age: u64, min_notaries: usize| {
        let p = alethes_core::verify::Policy {
            max_receipt_age_ms: age,
            min_notaries,
            ..sim.policy()
        };
        verify_with(&sim.manifest(), &|name| sim.parts.get(name).cloned(), &p)
    };
    assert!(with(905, 2).ok);
    let r = with(904, 2);
    assert_eq!(r.failed(), ["slots.receipts"], "{:#?}", r.checks);
    assert!(
        detail(&r, "slots.receipts").contains("slot 1 mixes in 1 receipts no more than 904 ms old")
    );
    // one recent receipt is enough when one notary is enough
    assert!(with(904, 1).ok);
    assert_eq!(with(779, 1).failed(), ["slots.receipts"]);
    assert_eq!(r.segments[0].receipt_age_ms_max, Some(780));
    // a receipt newer than the tick it is read against has age zero
    assert_eq!(r.segments[1].receipt_age_ms_max, Some(280));
}

fn declared(change: impl Fn(&mut OpenData)) -> Vec<&'static str> {
    let mut sim = Sim::new();
    change(&mut sim.declared);
    sim.tick(0, T0);
    sim.tick(1, T0 + 30);
    sim.open(T0 + 40, [T0 + 45, T0 + 47]);
    let links = sim.mix();
    sim.slot(T0 + 50, links);
    sim.commit(T0 + 50, T0 + 150, [T0 + 155, T0 + 157]);
    report(&sim, &sim.manifest()).failed()
}

#[test]
fn open_limits_follow_the_cadence_rules() {
    let none: [&str; 0] = [];
    assert_eq!(declared(|_| {}), none);
    assert_eq!(declared(|o| (o.slot_ms, o.segment_ms) = (250, 250)), none);
    assert_eq!(declared(|o| (o.slot_ms, o.segment_ms) = (100, 250)), none);
    assert_eq!(declared(|o| (o.slot_ms, o.segment_ms) = (33, 33)), none);
    assert_eq!(declared(|o| (o.slot_ms, o.segment_ms) = (16, 16)), none);
    // the QR bit does not change the limit
    assert_eq!(declared(|o| o.slot_ms = 15), ["open"]);
    assert_eq!(
        declared(|o| (o.slot_ms, o.emitters) = (15, EMIT_SCREEN)),
        ["open"]
    );
    assert_eq!(declared(|o| o.segment_ms = 15), ["open"]);
    assert_eq!(declared(|o| o.mode = MODE_UNDECLARED), none);
    assert_eq!(declared(|o| o.mode = MODE_DIRECT), none);
    assert_eq!(declared(|o| o.mode = MODE_PROJECTED), none);
    assert_eq!(declared(|o| o.mode = 4), ["open"]);

    // a policy may raise the slot floor and cannot lower it
    let mut sim = Sim::new();
    sim.declared.slot_ms = 15;
    sim.tick(0, T0);
    sim.tick(1, T0 + 30);
    sim.open(T0 + 40, [T0 + 45, T0 + 47]);
    let links = sim.mix();
    sim.slot(T0 + 50, links);
    sim.commit(T0 + 50, T0 + 150, [T0 + 155, T0 + 157]);
    let with = |min_slot_ms: u32, sim: &Sim| {
        let p = alethes_core::verify::Policy {
            min_slot_ms,
            ..sim.policy()
        };
        verify_with(&sim.manifest(), &|name| sim.parts.get(name).cloned(), &p).failed()
    };
    assert_eq!(with(10, &sim), ["open"]);
    let standard = Sim::standard(&|_, _, _| {});
    assert!(with(500, &standard).is_empty());
    assert_eq!(with(501, &standard), ["open"]);
    let segment = |min_segment_ms: u32| {
        let p = alethes_core::verify::Policy {
            min_segment_ms,
            ..standard.policy()
        };
        verify_with(
            &standard.manifest(),
            &|name| standard.parts.get(name).cloned(),
            &p,
        )
        .failed()
    };
    assert!(segment(1000).is_empty());
    assert_eq!(segment(1001), ["open"]);
}

// one slot, then `coast` slot-less commits a second apart; the bound is 500 + 2000 + 2000 ms
fn coasting(coast: u64) -> (Sim, Report) {
    let mut sim = Sim::new();
    let t = T0;
    sim.tick(0, t);
    sim.tick(1, t + 30);
    sim.open(t + 40, [t + 45, t + 47]);
    let links = sim.mix();
    sim.slot(t + 50, links);
    sim.commit(t + 50, t + 1000, [t + 1010, t + 1012]);
    for i in 1..=coast {
        let at = t + 1000 * i;
        sim.tick(0, at + 900);
        sim.tick(1, at + 930);
        sim.commit(at, at + 1000, [at + 1010, at + 1012]);
    }
    let r = report(&sim, &sim.manifest());
    (sim, r)
}

#[test]
fn a_session_cannot_show_one_pattern_and_then_coast() {
    let (_, within) = coasting(4);
    assert!(within.ok, "{:#?}", within.checks);
    assert_eq!(within.segments.iter().map(|g| g.slots).sum::<usize>(), 1);

    let (_, beyond) = coasting(5);
    assert_eq!(beyond.failed(), ["slots.cadence"], "{:#?}", beyond.checks);
    assert!(
        detail(&beyond, "slots.cadence").contains("after slot 0: commits 0 and 5: 5000 ms apart")
    );

    // commits and no slot at all is the same thing from the first frame
    let mut sim = Sim::new();
    sim.tick(0, T0);
    sim.tick(1, T0 + 30);
    sim.open(T0 + 40, [T0 + 45, T0 + 47]);
    sim.commit(T0 + 50, T0 + 1000, [T0 + 1010, T0 + 1012]);
    sim.blocks.retain(|s| s.block.kind != kind::BEACON);
    let r = report(&sim, &sim.manifest());
    assert_eq!(r.failed(), ["slots.cadence"], "{:#?}", r.checks);
}

#[test]
fn a_gap_between_two_slots_fails_cadence_unless_enough_notaries_saw_none() {
    let build = |late: [u64; 2]| {
        let mut sim = Sim::new();
        let t = T0;
        sim.tick(0, t);
        sim.tick(1, t + 30);
        sim.open(t + 40, [t + 45, t + 47]);
        let links = sim.mix();
        sim.slot(t + 50, links);
        sim.commit(t + 50, t + 1000, [t + 1010, t + 1012]);
        sim.tick(0, t + 5400 + late[0]);
        sim.tick(1, t + 5400 + late[1]);
        let links = sim.mix();
        sim.slot(t + 5450, links);
        sim.commit(t + 1000, t + 5500, [t + 5510 + late[0], t + 5512 + late[1]]);
        sim
    };
    let sim = build([0, 0]);
    let r = report(&sim, &sim.manifest());
    assert!(!r.failed().contains(&"slots.cadence"), "{:#?}", r.checks);

    let sim = build([1, 1]);
    let r = report(&sim, &sim.manifest());
    assert!(r.failed().contains(&"slots.cadence"), "{:#?}", r.checks);
    assert!(detail(&r, "slots.cadence").contains("slots 0 and 1"));

    // one notary's clock shows the gap: two-of-two fails, one-of-two does not
    let sim = build([0, 1]);
    assert!(
        report(&sim, &sim.manifest())
            .failed()
            .contains(&"slots.cadence")
    );
    let mut p = sim.policy();
    p.min_notaries = 1;
    let r = verify_with(&sim.manifest(), &|name| sim.parts.get(name).cloned(), &p);
    assert!(!r.failed().contains(&"slots.cadence"), "{:#?}", r.checks);
}

#[test]
fn depth_is_a_raw_part_like_imu() {
    let mut sim = Sim::new();
    let t = T0;
    sim.tick(0, t);
    sim.tick(1, t + 30);
    sim.open(t + 40, [t + 45, t + 47]);
    let links = sim.mix();
    let slot = sim.slot(t + 50, links);
    let depth = b"depth maps, opaque to the verifier".to_vec();
    let link = Link::raw(rel::DEPTH, h(&depth), depth.len() as u64);
    assert_eq!(serde_json::to_value(link).unwrap()["rel"], "depth");
    let pk = sim.session.public();
    let commit = Block::commit(
        pk,
        1,
        t + 1000,
        sim.sid,
        sim.sid,
        &[slot.id()],
        &[link],
        t + 50,
    );
    commit.check().unwrap();
    assert_eq!(
        serde_json::from_value::<Block>(serde_json::to_value(&commit).unwrap()).unwrap(),
        commit
    );
    let id = commit.id();
    sim.blocks.push(sim.sign(commit));
    let told = sim.told(&id);
    for n in 0..2 {
        let r = sim.notaries[n].receipt(told, t + 1010);
        sim.blocks.push(r);
    }
    sim.head = id;
    sim.files.insert(link.id.to_hex(), "depth_00000.bin".into());
    sim.parts.insert("depth_00000.bin".into(), depth);
    let r = report(&sim, &sim.manifest());
    assert!(r.ok, "{:#?}", r.checks);
    let part = &r.segments[0].parts[0];
    assert_eq!(
        (part.rel, part.len, part.file.as_deref()),
        ("depth", 34, Some("parts/depth_00000.bin"))
    );
    assert_eq!(r.parts_verified, 1);

    sim.parts
        .insert("depth_00000.bin".into(), b"something else".to_vec());
    assert_eq!(report(&sim, &sim.manifest()).failed(), ["parts"]);

    // the secondary camera's init segment is a raw part too
    let init2 = Link::raw(rel::INIT2, link.id, link.len);
    assert_eq!(serde_json::to_value(init2).unwrap()["rel"], "init2");
    let with_init2 = Block::commit(pk, 1, 0, sim.sid, sim.sid, &[], &[init2], 0);
    assert!(with_init2.check().is_ok());

    // so are sound, place and air pressure, and any number of them
    let info = Link::raw(rel::INFO, link.id, link.len);
    let more = Link::raw(rel::INFO, pk, 7);
    let with_info = Block::commit(pk, 1, 0, sim.sid, sim.sid, &[], &[info, more], 0);
    assert!(with_info.check().is_ok());
    // but not in a block of another kind
    let tick = Block::new(kind::TICK, pk, 0, 0, vec![info], vec![0; 68]);
    assert!(tick.check().is_err());
}

#[test]
fn slots_chain_back_to_the_open_block() {
    let sim = honest();
    assert_eq!(sim.slots[0].link(rel::PREV), Some(sim.sid));
    assert_eq!(sim.slots[3].link(rel::PREV), Some(sim.slots[2].id()));
    assert!(sim.slots.iter().all(|s| s.link(rel::SESSION).is_none()));

    // `wrong(k)` gives the prev link slot k claims instead of the true one
    let chained = |wrong: &dyn Fn(&Sim, u64) -> Option<Hash32>| {
        let mut s = Sim::new();
        s.tick(0, T0);
        s.tick(1, T0 + 30);
        s.open(T0 + 40, [T0 + 45, T0 + 47]);
        for k in 0..3u64 {
            let links = s.mix();
            let at = T0 + 100 + 100 * k;
            match wrong(&s, k) {
                Some(prev) => s.slot_after(prev, at, links),
                None => s.slot(at, links),
            };
        }
        s.commit(T0 + 100, T0 + 400, [T0 + 410, T0 + 412]);
        let r = report(&s, &s.manifest());
        (
            r.failed().iter().map(|c| c.to_string()).collect::<Vec<_>>(),
            detail(&r, "chain"),
        )
    };
    assert!(chained(&|_, _| None).0.is_empty());
    // slot 0 hangs off some other session's open block
    let (failed, why) = chained(&|_, k| (k == 0).then(|| h(b"another session")));
    assert!(failed.contains(&"chain".to_string()), "{failed:?}");
    assert!(why.contains("slot 0 does not follow"), "{why}");
    // slot 2 skips slot 1
    let (failed, why) = chained(&|s, k| (k == 2).then(|| s.slots[0].id()));
    assert!(failed.contains(&"chain".to_string()), "{failed:?}");
    assert!(why.contains("slot 2 does not follow"), "{why}");
    // slot 1 claims to be the first
    let (_, why) = chained(&|s, k| (k == 1).then_some(s.sid));
    assert!(why.contains("slot 1 does not follow"), "{why}");

    let pk = sim.session.public();
    // a slot with no prev link, or a session link in its place, is not a slot
    let mixed = pattern::mixed_links(&sim.slots[0]);
    let bare = Block::new(kind::SLOT, pk, 0, T0, mixed.clone(), vec![]);
    assert!(bare.check().is_err());
    let mut with_session = mixed;
    with_session.push(Link::to(rel::SESSION, sim.sid));
    assert!(
        Block::new(kind::SLOT, pk, 0, T0, with_session, vec![])
            .check()
            .is_err()
    );
}

fn outage(back: u64, during: &dyn Fn(&mut Sim, Vec<Link>, Hash32)) -> Sim {
    Sim::outage(back, during)
}

fn with_gap(sim: &Sim, max_gap_ms: u64) -> Report {
    let policy = Policy {
        max_gap_ms,
        ..sim.policy()
    };
    verify_with(
        &sim.manifest(),
        &|name| sim.parts.get(name).cloned(),
        &policy,
    )
}

#[test]
fn an_outage_is_a_gap_that_a_policy_may_accept() {
    let sim = outage(5000, &|s, held, cut| {
        s.slot(T0 + 4000, cut_off(held, cut));
    });
    // the patterns never stopped: the slot made in the dark has a seed like any other
    assert_eq!(sim.slots.len(), 5);
    assert!(sim.slots[3].links_of(rel::TICK).next().is_none());
    let chained = seeds(&sim.sid, &sim.slots);
    assert_eq!(chained[4], slot_seed(&sim.slots[4], &chained[3]));

    let strict = with_gap(&sim, 0);
    assert_eq!(
        strict.failed(),
        ["slots.ticks", "slots.receipts", "timing.window"]
    );
    assert!(detail(&strict, "slots.ticks").contains("slot 3 links no tick"));
    // order and continuity hold whatever the policy says about time
    let held = ["open", "ticks", "receipts", "chain", "receipts.coverage"];
    let ok = |r: &Report, name: &str| r.checks.iter().any(|c| c.name == name && c.ok);
    assert!(held.iter().all(|name| ok(&strict, name)));
    assert!(ok(&strict, "pattern.synthetic") && ok(&strict, "parts"));
    let anchored: Vec<bool> = strict.slots.iter().map(|s| s.anchored).collect();
    assert_eq!(anchored, [true, true, false, false, true]);
    // from the last tick before, at 620 and 625, to the first receipt after, at 5005 and 5007
    let gap = verify::GapReport {
        from_slot: 2,
        to_slot: 3,
        ms: Some(4385),
    };
    assert_eq!(strict.gaps, [gap.clone()]);
    let json = serde_json::to_value(&strict).unwrap();
    assert_eq!(
        json["gaps"],
        serde_json::json!([{ "from_slot": 2, "to_slot": 3, "ms": 4385 }])
    );
    assert_eq!(json["slots"][3]["anchored"], false);

    let lenient = with_gap(&sim, 5000);
    assert!(lenient.ok, "{:#?}", lenient.checks);
    assert_eq!(lenient.gaps, [gap]);
    assert_eq!(lenient.slots[2].anchored, false);

    let short = with_gap(&sim, 4000);
    assert!(short.failed().contains(&"timing.window"));
    assert!(
        detail(&short, "timing.window").contains("unanchored for 4385 ms"),
        "{}",
        detail(&short, "timing.window")
    );

    // one notary's word does not bound a gap for a policy that wants two
    let mut one = sim.manifest();
    let pk = sim.session.public();
    let late = [4, 5].map(|seq| sim.told(&sim.find(kind::COMMIT, pk, seq).id()));
    let b = sim.notaries[1].pk();
    one.blocks.retain(|s| {
        let r = &s.block;
        let for_late = r.link(rel::ENTRY).is_some_and(|e| late.contains(&e));
        !(r.kind == kind::RECEIPT && r.author == b && for_late)
    });
    let policy = Policy {
        max_gap_ms: 5000,
        ..sim.policy()
    };
    let r = verify_with(&one, &|name| sim.parts.get(name).cloned(), &policy);
    assert_eq!(r.gaps.last().unwrap().ms, None);
    assert!(
        detail(&r, "timing.window").contains("too few notaries bound the gap"),
        "{}",
        detail(&r, "timing.window")
    );
}

#[test]
fn an_outage_cannot_be_claimed_while_a_fresh_receipt_is_held() {
    // The notaries never went away. The recorder leaves the ticks out and names a
    // commit nobody has signed for, beside the receipt it got a moment ago.
    let sim = outage(3900, &|s, held, _| {
        let mut links = s.mix();
        links.retain(|l| l.rel != rel::TICK && l.rel != rel::LATEST);
        let draft = s.commit(T0 + 1600, T0 + 3950, [T0 + 4400, T0 + 4402]);
        links.push(Link::to(rel::LATEST, draft));
        s.slot(T0 + 4000, links);
        drop(held);
    });
    for max_gap_ms in [0, 60_000] {
        let r = with_gap(&sim, max_gap_ms);
        assert!(r.failed().contains(&"slots.receipts"), "{:#?}", r.checks);
        assert!(
            detail(&r, "slots.receipts").contains("slot 3 claims an outage while holding"),
            "{}",
            detail(&r, "slots.receipts")
        );
    }

    // with a tick in the slot there is no outage to claim at all
    let sim = outage(5000, &|s, held, cut| {
        let mut links = held;
        links.retain(|l| l.rel != rel::LATEST);
        links.push(Link::to(rel::LATEST, cut));
        s.slot(T0 + 4000, links);
    });
    let r = with_gap(&sim, 60_000);
    assert!(r.failed().contains(&"slots.receipts"), "{:#?}", r.checks);
    assert!(detail(&r, "slots.receipts").contains("none of its receipts is for"));

    // nor may the block named be one from outside the chain, or go backwards
    let sim = outage(5000, &|s, held, _| {
        s.slot(T0 + 4000, cut_off(held, h(b"not a block of this session")));
    });
    let r = with_gap(&sim, 60_000);
    assert!(detail(&r, "slots.receipts").contains("not an earlier block of this session"));
    let sim = outage(5000, &|s, held, cut| {
        s.slot(T0 + 3000, cut_off(held.clone(), cut));
        let open = s.sid;
        s.slot(T0 + 4000, cut_off(held, open));
    });
    let r = with_gap(&sim, 60_000);
    assert!(
        detail(&r, "slots.receipts").contains("older than an earlier slot named"),
        "{}",
        detail(&r, "slots.receipts")
    );
}

#[test]
fn patterns_cannot_fork_during_a_gap() {
    // In the dark the recorder makes slot 3 twice. The commit links one of them
    // and the patterns carry on from the other.
    let sim = outage(5000, &|s, held, cut| {
        let shown = cut_off(held.clone(), cut);
        let mut other = shown.clone();
        other.retain(|l| l.rel != rel::BEACON);
        let before = s.slots[2].id();
        let fork = Block::slot(s.session.public(), 3, T0 + 4000, before, other);
        s.slot(T0 + 4000, shown);
        s.blocks.push(Signed::bare(fork.clone()));
        let links = cut_off(held, cut);
        s.slot_after(fork.id(), T0 + 4050, links);
    });
    for max_gap_ms in [0, 60_000] {
        let r = with_gap(&sim, max_gap_ms);
        assert!(r.failed().contains(&"chain"), "{:#?}", r.checks);
        assert!(
            detail(&r, "chain").contains("slot 4 does not follow"),
            "{}",
            detail(&r, "chain")
        );
    }
}

#[test]
fn timestamp_tokens_are_read_against_the_tick_they_link() {
    use alethes_core::vectors::unsigned_token;
    // a session whose second tick from notary 0 links what a service said about the first
    let stamped = |token_for: &dyn Fn(Hash32) -> Hash32, seq: u64| {
        let mut s = Sim::new();
        let first = s.tick(0, T0);
        let token = unsigned_token(&token_for(first), "20231114221320.250Z");
        let service = Block::timestamp("rfc3161/tsa.example", seq, &token, first);
        let pending = Block::timestamp("ots/calendar.example", T0 + 90, b"pending", first);
        for b in [&service, &pending] {
            s.notaries[0].mix(Link::to(rel::BEACON, b.id()));
            s.blocks.push(Signed::bare(b.clone()));
        }
        s.tick(1, T0 + 30);
        s.open(T0 + 40, [T0 + 45, T0 + 47]);
        s.tick(0, T0 + 300);
        let links = s.mix();
        s.slot(T0 + 320, links);
        s.commit(T0 + 100, T0 + 600, [T0 + 610, T0 + 612]);
        s.close(T0 + 620, [T0 + 630, T0 + 632]);
        report(&s, &s.manifest())
    };
    // T0 is 2023-11-14 22:13:20 UTC, so the token's time is 250 ms after the tick's
    let r = stamped(&|tick| tick, T0 + 250);
    assert!(r.ok, "{:#?}", r.checks);
    let said = detail(&r, "beacons.timestamps");
    assert!(said.starts_with("2 read, service time 250..250 ms after the notary's for 1"));
    assert!(said.contains("1 pending attestations not read"), "{said}");
    assert!(said.ends_with("signatures not verified"), "{said}");

    let r = stamped(&|_| h(b"some other tick"), T0 + 250);
    assert_eq!(r.failed(), ["beacons.timestamps"]);
    assert!(detail(&r, "beacons.timestamps").contains("not for the tick it links"));
    let r = stamped(&|tick| tick, T0 + 9000);
    assert_eq!(r.failed(), ["beacons.timestamps"]);
    assert!(detail(&r, "beacons.timestamps").contains("the service's time is"));

    // a session with no such tokens has no such check
    let plain = report(&honest(), &honest().manifest());
    assert!(plain.checks.iter().all(|c| c.name != "beacons.timestamps"));
}

fn failed_evidence(r: &Report) -> Vec<&str> {
    let failed = r.checks.iter().filter(|c| !c.ok).map(|c| c.name);
    failed.collect()
}

#[test]
fn a_recording_carries_what_its_notaries_would_be_asked() {
    let mut sim = honest();
    let bare = report(&sim, &sim.manifest());
    assert!(bare.ok && !bare.evidence.complete);
    let whole = sim.whole();
    let r = report(&sim, &whole);
    assert!(r.ok, "{:#?}", r.checks);
    // the simulated drand value has no signature anybody could carry
    assert_eq!(
        r.evidence.missing,
        ["drand's signature for round 35044071"],
        "{:#?}",
        r.evidence
    );
    assert_eq!(detail(&r, "evidence.inclusion"), "8 checked");
    assert_eq!(detail(&r, "evidence.links"), "2 checked");
    // who received which hash is read straight off
    let e = whole.evidence.as_ref().unwrap();
    for s in &sim.blocks {
        if matches!(s.block.kind, kind::OPEN | kind::COMMIT | kind::CLOSE) {
            let by = e.received.iter().filter(|r| r.entry == sim.told(&s.id()));
            assert_eq!(by.count(), 2);
        }
    }
    let text = serde_json::to_string(&whole).unwrap();
    let back: bundle::Manifest = serde_json::from_str(&text).unwrap();
    assert_eq!(back.evidence, whole.evidence);
}

#[test]
fn evidence_that_was_changed_does_not_pass() {
    let mut sim = honest();
    let whole = sim.whole();
    let tried = |change: &dyn Fn(&mut evidence::Evidence)| {
        let mut m = whole.clone();
        change(m.evidence.as_mut().unwrap());
        report(&sim, &m)
    };
    let inclusion = ["evidence.inclusion"];
    let r = tried(&|e| e.received[2].index ^= 1);
    assert_eq!(failed_evidence(&r), inclusion);
    let r = tried(&|e| e.received[2].entry = e.received[0].entry);
    assert_eq!(failed_evidence(&r), inclusion);
    let r = tried(&|e| e.received[2].notary = e.received[3].notary);
    assert_eq!(failed_evidence(&r), inclusion);
    // a hash said to be received by a trusted notary that never signed for it
    let r = tried(&|e| {
        let mut made_up = e.received[0].clone();
        made_up.receipt = h(b"no such receipt");
        e.received.push(made_up);
    });
    assert_eq!(failed_evidence(&r), inclusion);
    let r = tried(&|e| e.ticks[0].block.time_ms += 1);
    assert_eq!(failed_evidence(&r)[0], "evidence.ticks");

    // what is left out is said to be missing, and is no proof of anything
    let r = tried(&|e| drop(e.received.pop()));
    assert!(r.ok && r.evidence.missing.len() == 2, "{:#?}", r.evidence);
    let r = tried(&|e| e.ticks.clear());
    assert!(r.ok && r.evidence.missing.len() > 2, "{:#?}", r.evidence);
}

#[test]
fn a_second_chain_of_a_notary_shows_in_what_another_linked() {
    let mut sim = honest();
    let mut whole = sim.whole();
    let last = sim.notaries[0].ticks.last().unwrap().clone();
    let mut other = last.block.clone();
    other.time_ms += 1;
    let other = Signed::sign(other, &sim.notaries[0].key);
    // the other notary was shown this one
    let b = sim.notaries[1].ticks.last().unwrap().clone();
    let (seq, time) = (b.block.seq + 1, b.block.time_ms + 100);
    let data = b.block.tick_data().unwrap();
    let links = vec![Link::to(rel::TICK, other.id())];
    let next = Block::tick(b.block.author, seq, time, Some(b.id()), links, &data);
    let e = whole.evidence.as_mut().unwrap();
    e.ticks.push(Signed::sign(next, &sim.notaries[1].key));
    let r = report(&sim, &whole);
    assert!(r.ok, "{:#?}", r.checks);
    whole.evidence.as_mut().unwrap().ticks.extend([other, last]);
    let r = report(&sim, &whole);
    assert_eq!(failed_evidence(&r), ["evidence.links"]);
    assert!(detail(&r, "evidence.links").contains("signed two ticks"));
}

#[test]
fn a_forged_answer_fails_even_when_it_is_all_there_is() {
    let mut sim = honest();
    let mut whole = sim.whole();
    whole.blocks.retain(|s| s.block.kind != kind::BEACON);
    let forged = Block::beacon("roughtime/roughtime.cloudflare.com", T0, b"not an answer");
    whole.blocks.push(Signed {
        block: forged,
        sig: None,
    });
    let (checks, _) = evidence::check(&whole, &sim.policy().trusted);
    let of_beacons = checks.iter().find(|c| c.name == "evidence.beacons");
    assert!(of_beacons.is_some_and(|c| !c.ok), "{checks:#?}");
}

#[test]
fn a_log_that_no_other_notary_linked_is_not_complete() {
    let mut sim = honest();
    let whole = sim.whole();
    let [a, b] = [0, 1].map(|i| sim.notaries[i].pk());
    let said = format!(
        "a tick in which {} links the last ones of {}",
        b.short(),
        a.short()
    );
    let without = |drop: &dyn Fn(&Block) -> bool| {
        let mut m = whole.clone();
        let e = m.evidence.as_mut().unwrap();
        let had = e.ticks.len();
        e.ticks.retain(|t| !drop(&t.block));
        assert!(e.ticks.len() < had);
        let r = report(&sim, &m);
        assert!(r.ok && !r.evidence.complete, "{:#?}", r.evidence);
        assert!(
            r.evidence.missing.contains(&said),
            "{:#?}",
            r.evidence.missing
        );
    };
    // what the honest one linked is kept back
    without(&|t| t.author == b && t.links_of(rel::TICK).next().is_some());
    // it is there, but what it linked is not on the log shown
    let linked: Vec<Hash32> = sim.notaries[1]
        .ticks
        .iter()
        .flat_map(|t| t.block.links_of(rel::TICK))
        .collect();
    without(&|t| t.author == a && linked.contains(&t.id()));
}

#[test]
fn a_receipt_has_one_place_however_often_it_is_named() {
    let mut sim = honest();
    let mut whole = sim.whole();
    let first = whole.evidence.as_ref().unwrap().received[0].clone();
    let receipt = whole.blocks.iter().find(|s| s.id() == first.receipt);
    whole.blocks.push(receipt.unwrap().clone());
    let e = whole.evidence.as_mut().unwrap();
    e.received.push(first.clone());
    let r = report(&sim, &whole);
    assert_eq!(r.failed(), ["bundle"]);
    assert_eq!(r.evidence.missing.len(), 1, "{:#?}", r.evidence);
    whole.blocks.pop();

    let mut other = first;
    other.index ^= 1;
    whole.evidence.as_mut().unwrap().received.insert(0, other);
    let r = report(&sim, &whole);
    assert_eq!(failed_evidence(&r), ["evidence.inclusion"]);
    assert!(detail(&r, "evidence.inclusion").contains("in two places"));
}

#[test]
fn a_receipt_is_not_given_after_the_tick_it_is_under() {
    let build = |covering: u64| {
        let mut sim = Sim::new();
        let t = T0;
        sim.tick(0, t);
        sim.tick(1, t + 30);
        sim.open(t + 40, [t + 45, t + 47]);
        let links = sim.mix();
        sim.slot(t + 50, links);
        sim.commit(t + 50, t + 890, [t + 900, t + 902]);
        sim.tick(0, t + covering);
        let whole = sim.whole();
        let r = report(&sim, &whole);
        failed_evidence(&r).join(" ")
    };
    assert!(build(901).is_empty());
    assert_eq!(build(700), "evidence.inclusion");
}

#[test]
fn an_open_block_names_no_tick_that_is_not_there() {
    let sim = honest();
    let mut m = sim.manifest();
    let open = m.blocks.iter().find(|s| s.block.kind == kind::OPEN);
    let named = open.unwrap().block.links_of(rel::TICK).next().unwrap();
    m.blocks.retain(|s| s.id() != named);
    let mut p = sim.policy();
    p.min_notaries = 1;
    let r = verify_with(&m, &|name| sim.parts.get(name).cloned(), &p);
    assert!(
        detail(&r, "timing.window").contains("open links a tick that is missing"),
        "{:#?}",
        r.checks
    );
}

#[test]
fn a_short_gap_does_not_excuse_what_comes_after_it() {
    let r = with_gap(&after_a_gap(4), 5000);
    assert!(r.ok, "{:#?}", r.checks);
    let r = with_gap(&after_a_gap(30), 5000);
    assert_eq!(r.failed(), ["slots.cadence"], "{:#?}", r.checks);
    assert!(detail(&r, "slots.cadence").contains("after slot 1"));
}

#[test]
fn slot_numbers_and_times_may_be_anything() {
    let mut sim = outage(5000, &|s, held, cut| {
        s.slot(T0 + 4000, cut_off(held, cut));
    });
    let last = sim.slots[3].id();
    for s in sim.blocks.iter_mut().filter(|s| s.id() == last) {
        s.block.seq = 1 << 62;
    }
    assert!(!with_gap(&sim, u64::MAX).ok);

    let mut far = Sim::new();
    far.tick(0, u64::MAX);
    far.tick(1, i64::MAX as u64);
    far.open(1, [5, 1 << 63]);
    assert!(!report(&far, &far.manifest()).ok);
}

#[test]
fn a_few_receipts_drawn_afterwards_are_enough() {
    let mut sim = quick(20);
    let whole = sim.whole();
    let few = quick(20).shown(4);
    let (all, some) = (whole.evidence.unwrap(), few.evidence.clone().unwrap());
    // open, close and one of every four blocks, from both notaries
    let mut shown: Vec<Hash32> = some.received.iter().map(|r| r.entry).collect();
    shown.dedup();
    assert_eq!((some.received.len(), all.received.len()), (16, 44));
    assert!(
        [sim.sid, sim.head]
            .iter()
            .all(|b| shown.contains(&sim.told(b)))
    );
    let r = report(&sim, &few);
    assert!(r.ok, "{:#?}", r.checks);
    assert_eq!(r.evidence.every, Some(4));
    assert_eq!(r.evidence.missing, ["drand's signature for round 35044071"]);

    let tried = |change: &dyn Fn(&mut evidence::Evidence)| {
        let mut m = few.clone();
        change(m.evidence.as_mut().unwrap());
        let r = report(&sim, &m);
        assert!(r.ok, "{:#?}", r.checks);
        r.evidence.missing
    };
    // another receipt does not stand in for the one that was drawn
    let drawn: Vec<Hash32> = some.received.iter().map(|r| r.receipt).collect();
    let spare = all.received.iter().find(|r| !drawn.contains(&r.receipt));
    let missing = tried(&|e| e.received[4] = spare.unwrap().clone());
    assert!(
        missing.iter().any(|m| m.contains("the place of a receipt")),
        "{missing:?}"
    );
    // nor can the recorder have fewer drawn
    let missing = tried(&|e| e.every = 5);
    assert!(
        missing.contains(&"more receipts than one in 5".into()),
        "{missing:?}"
    );
    // or call it everything
    let missing = tried(&|e| e.every = 1);
    assert!(missing.len() > 1, "{missing:?}");
    // or keep back a tick
    for i in 0..some.ticks.len() {
        let missing = tried(&|e| drop(e.ticks.remove(i)));
        assert!(missing.len() > 1, "tick {i}: {missing:?}");
    }
}

#[test]
fn what_is_drawn_depends_on_the_ticks_after_the_end() {
    let sim = quick(40);
    let m = sim.manifest();
    let notaries = sim.policy().trusted;
    let draw = evidence::Draw::new(&m, &notaries);
    let ids = |seed: &[u8]| -> Vec<Hash32> {
        let shown = draw.shown(8, &[h(seed)]).into_iter();
        shown.map(|(id, _)| id).collect()
    };
    assert_eq!(ids(b"a"), ids(b"a"));
    assert_ne!(ids(b"a"), ids(b"b"));
    assert_eq!(draw.deciding().len(), 2);
    // nothing to draw from is no reason to stop
    let mut torn = m.clone();
    torn.blocks.retain(|s| s.block.kind != kind::OPEN);
    let draw = evidence::Draw::new(&torn, &notaries);
    assert!(draw.shown(u32::MAX, &[]).is_empty() && draw.every() == 1);
}

#[test]
fn a_notary_that_came_late_or_left_early_shows_its_first_and_last() {
    let mut sim = quick(20);
    let (first, second) = (sim.policy().trusted[0], sim.policy().trusted[1]);
    let mut m = sim.shown(4);
    let mut chain: Vec<&Block> = m.blocks.iter().map(|s| &s.block).collect();
    chain.retain(|b| b.kind == kind::RECEIPT && b.author == second);
    chain.sort_by_key(|b| b.time_ms);
    let (from, to) = (chain[3].time_ms, chain[15].time_ms);
    m.blocks.retain(|s| {
        let b = &s.block;
        b.kind != kind::RECEIPT || b.author != second || (from..=to).contains(&b.time_ms)
    });
    let draw = evidence::Draw::new(&m, &[first, second]);
    assert_eq!(draw.deciding().len(), 1);
    let shown = draw.shown(4, &[]);
    let mut times = shown.iter().filter(|(_, b)| b.author == second);
    assert_eq!(times.next().unwrap().1.time_ms, from);
    assert_eq!(times.next_back().unwrap().1.time_ms, to);
    // with nobody there from beginning to end, the longest time anybody saw still counts
    let last = |s: &&Signed| s.block.kind == kind::RECEIPT && s.block.author == first;
    let last = m.blocks.iter().filter(last).map(|s| s.block.time_ms);
    let last = last.max().unwrap();
    m.blocks.retain(|s| {
        s.block.kind != kind::RECEIPT || s.block.author != first || s.block.time_ms < last
    });
    assert_eq!(evidence::Draw::new(&m, &[first, second]).every(), 4);
}

// a tick with nothing under it, from a log that is not shown
fn lone(key: &Keypair, seq: u64, time_ms: u64, links: Vec<Link>) -> Signed {
    let data = TickData {
        entropy: h(&seq.to_be_bytes()),
        root: merkle::root(&[]),
        count: 0,
    };
    let prev = (seq > 0).then(|| h(b"the one before"));
    Signed::sign(
        Block::tick(key.public(), seq, time_ms, prev, links, &data),
        key,
    )
}

#[test]
fn a_link_counts_only_on_the_log_that_is_shown() {
    let sim = honest();
    let (first, second) = (&sim.notaries[0], &sim.notaries[1]);
    // the second one's log is shown from its very first tick, and the first links one far from it
    let genesis = lone(&second.key, 0, T0, vec![]);
    let far = lone(&second.key, 9, T0 + 9000, vec![]);
    let link = vec![Link::to(rel::TICK, far.id())];
    let by = lone(&first.key, 9, T0 + 9100, link);
    let mut m = sim.manifest();
    m.blocks = vec![genesis, lone(&first.key, 8, T0 + 9000, vec![])];
    m.evidence = Some(evidence::Evidence {
        every: 1,
        received: vec![],
        ticks: vec![far, by],
        beacons: Default::default(),
    });
    let (_, said) = evidence::check(&m, &[first.pk(), second.pk()]);
    let links = said
        .missing
        .iter()
        .filter(|m| m.contains("links the last ones"));
    assert_eq!(links.count(), 2, "{:?}", said.missing);
}

#[test]
fn ticks_of_a_notary_that_took_no_part_are_checked_too() {
    let mut sim = honest();
    let mut m = sim.whole();
    let other = Keypair::from_seed([77; 32]);
    let e = m.evidence.as_mut().unwrap();
    e.ticks
        .extend([(5, 500), (7, 400)].map(|(seq, at)| lone(&other, seq, T0 + at, vec![])));
    let mut trusted = sim.policy().trusted;
    let ok = |trusted: &[Hash32]| evidence::check(&m, trusted).0.iter().all(|c| c.ok);
    assert!(ok(&trusted));
    trusted.push(other.public());
    assert!(!ok(&trusted));
}

#[test]
fn a_timestamp_is_counted_whether_or_not_a_tick_here_links_it() {
    let all: serde_json::Value =
        serde_json::from_str(include_str!("../../../vectors/v3.json")).unwrap();
    let sim = honest();
    let mut m = sim.manifest();
    let beacon = all["timestamps"]["beacon"]["json"].clone();
    m.blocks.push(serde_json::from_value(beacon).unwrap());
    let read = detail(&report(&sim, &m), "beacons.timestamps");
    let says = "1 read, service time 250..250 ms after the notary's for 1; ";
    assert!(read.starts_with(says), "{read}");
}

#[test]
fn collecting_again_keeps_what_was_right() {
    let mut sim = quick(20);
    let whole = sim.shown(4);
    let e = whole.evidence.clone().unwrap();
    let (mut old, mut new) = (e.clone(), e.clone());
    // each has what the other lacks, and one thing in the old one is wrong
    old.received.truncate(9);
    new.received.drain(..8);
    old.received[0].index ^= 1;
    old.ticks.truncate(e.ticks.len() / 2);
    new.ticks.drain(..e.ticks.len() / 2);
    let made = evidence::merged(&whole, new, old);
    let ids = |r: &[evidence::Received]| {
        let ids = r.iter().map(|r| r.receipt);
        ids.collect::<std::collections::BTreeSet<_>>()
    };
    assert_eq!(ids(&made.received), ids(&e.received[1..]));
    assert_eq!(made.ticks.len(), e.ticks.len());
    // whichever of the two is wrong
    let mut bad = e.clone();
    bad.received[2].path.clear();
    bad.ticks[0].sig = bad.ticks[1].sig;
    for (new, old) in [(&bad, &e), (&e, &bad)] {
        let mut m = whole.clone();
        let made = evidence::merged(&whole, new.clone(), old.clone());
        assert_eq!(ids(&made.received), ids(&e.received));
        m.evidence = Some(made);
        let r = report(&sim, &m);
        assert!(r.ok, "{:#?}", r.checks);
        assert_eq!(r.evidence.missing, ["drand's signature for round 35044071"]);
    }
    // a place whose tick is not there yet is kept until it is
    let mut waits = e.clone();
    let over = (waits.received[2].notary, waits.received[2].tick);
    let mut bare = whole.clone();
    let not_it = |s: &Signed| s.block.kind != kind::TICK || (s.block.author, s.block.seq) != over;
    bare.blocks.retain(not_it);
    waits.ticks.retain(not_it);
    let mut wrong = waits.clone();
    wrong.received[2].path.clear();
    let made = evidence::merged(&bare, wrong, waits);
    assert_eq!(ids(&made.received), ids(&e.received));
    assert!(made.received.contains(&e.received[2]));
}

#[test]
fn a_missing_tick_is_told_even_if_the_place_is_wrong_too() {
    let mut sim = quick(20);
    let mut m = sim.shown(4);
    let e = m.evidence.as_mut().unwrap();
    let over = (e.received[4].notary, e.received[4].tick);
    e.received[4].entry = e.received[0].entry;
    let not_it = |s: &Signed| s.block.kind != kind::TICK || (s.block.author, s.block.seq) != over;
    e.ticks.retain(not_it);
    m.blocks.retain(not_it);
    let missing = evidence::check(&m, &sim.policy().trusted).1.missing;
    assert!(
        missing.iter().any(|m| m.contains("the tick over")),
        "{missing:?}"
    );
}

#[test]
fn drand_signs_its_values() {
    // round 1000 of quicknet, as published
    let value =
        hex::decode("fe290beca10872ef2fb164d2aa4442de4566183ec51c56ff3cd603d930e54fdd").unwrap();
    let sig = hex::decode("b44679b9a59af2ec876b1a6b1ad52ea9b1615fc3982b19576350f93447cb1125e342b73a8dd2bacbe47e4b6b63ed5e39").unwrap();
    assert!(evidence::drand_signed(1000, &value, &sig));
    assert!(!evidence::drand_signed(1001, &value, &sig));
    assert!(!evidence::drand_signed(1000, &[0; 32], &sig));
    assert!(!evidence::drand_signed(1000, &value, &sig[1..]));
}

fn read<'a>(sim: &'a Sim, about: Option<&'a [u8]>) -> impl Fn(&str) -> Option<Vec<u8>> + 'a {
    move |name| match name {
        "../capture.json" => about.map(<[u8]>::to_vec),
        _ => sim.parts.get(name).cloned(),
    }
}

// the standard session with info parts in its last commit
fn told(infos: &[&[u8]]) -> Sim {
    let mut sim = honest();
    sim.blocks.retain(|s| s.block.kind != kind::CLOSE);
    let pk = sim.session.public();
    let links = infos
        .iter()
        .map(|i| Link::raw(rel::INFO, h(i), i.len() as u64));
    let links: Vec<Link> = links.collect();
    let last = sim.find(kind::COMMIT, pk, 2).clone();
    let after = last.block.time_ms + 5;
    let commit = Block::commit(pk, 3, after, last.id(), sim.sid, &[], &links, after);
    let id = commit.id();
    sim.blocks.push(sim.sign(commit));
    let told = sim.told(&id);
    for n in 0..2 {
        let r = sim.notaries[n].receipt(told, after + 20);
        sim.blocks.push(r);
    }
    sim.head = id;
    for (k, i) in infos.iter().enumerate() {
        sim.files.insert(h(i).to_hex(), format!("info_{k}.bin"));
        sim.parts.insert(format!("info_{k}.bin"), i.to_vec());
    }
    sim
}

#[test]
fn what_is_told_of_the_cameras_is_signed_too() {
    let sim = told(&[b"PLC1{}", b"CAP1{\"hfov_deg\": 73.7}"]);
    let m = sim.manifest();
    let tried = |about| verify_with(&m, &read(&sim, about), &sim.policy());
    let r = tried(Some(b"{\"hfov_deg\": 73.7}"));
    assert!(r.ok, "{:#?}", r.checks);
    assert_eq!(r.capture, Some("signed"));
    let r = tried(Some(b"{\"hfov_deg\": 73.8}"));
    assert_eq!((r.failed(), r.capture), (vec!["capture"], Some("changed")));
    let r = tried(None);
    assert!(r.ok && r.capture.is_none());
    // older recordings signed none, and say so
    let old = honest();
    let r = verify_with(&old.manifest(), &read(&old, Some(b"{}")), &old.policy());
    assert!(r.ok && r.capture == Some("unsigned"));
}

#[test]
fn a_file_taken_out_is_noticed() {
    let mut sim = told(&[b"PLC1{}", b"CAP1{}"]);
    // the place may be kept back
    sim.parts.remove("info_0.bin");
    let r = report(&sim, &sim.manifest());
    assert!(r.ok && r.parts_missing == 1, "{:#?}", r.checks);
    let (name, film) = sim.parts.remove_entry("seg_00001.bsyn").unwrap();
    let r = report(&sim, &sim.manifest());
    assert_eq!(r.failed(), ["parts"]);
    assert_eq!(detail(&r, "parts"), "1 of 6 files are missing");
    sim.parts.insert(name, film);
    // its name alone is as good as the file
    let mut m = sim.manifest();
    m.files.retain(|_, name| name != "seg_00001.bsyn");
    assert_eq!(report(&sim, &m).failed(), ["parts"]);
    // without any of the files the timing can still be checked
    sim.parts.clear();
    assert!(report(&sim, &sim.manifest()).ok);
}

#[test]
fn nothing_stands_in_a_recording_that_it_does_not_lead_to() {
    let sim = honest();
    let tried = |change: &dyn Fn(&mut bundle::Manifest)| {
        let mut m = sim.manifest();
        change(&mut m);
        report(&sim, &m)
    };
    let said = |r: &Report| detail(r, "bundle");
    let beacon = |m: &bundle::Manifest| {
        let b = m.blocks.iter().position(|s| s.block.kind == kind::BEACON);
        b.unwrap()
    };
    let r = tried(&|m| {
        let b = m.blocks[beacon(m)].clone();
        m.blocks.push(b);
    });
    assert_eq!(r.failed(), ["bundle"]);
    assert!(said(&r).contains("is there twice"));
    let r = tried(&|m| {
        let mut b = m.blocks[beacon(m)].clone();
        b.block.seq += 1;
        m.blocks.push(b);
    });
    assert_eq!(r.failed(), ["bundle"]);
    assert!(said(&r).starts_with("nothing in the recording leads to beacon"));
    let r = tried(&|m| {
        m.files.insert(h(b"other").to_hex(), "other.mp4".into());
    });
    assert_eq!(r.failed(), ["bundle"]);
    // a slot the recorder made and did not use would be a second pattern to choose from
    let spare = sim.slots.last().unwrap();
    let spare = Block::slot(spare.author, 4, spare.time_ms + 500, spare.id(), vec![]);
    let r = tried(&|m| m.blocks.push(Signed::bare(spare.clone())));
    assert_eq!(r.failed(), ["bundle"]);
}

// Every value in the manifest, one at a time: changed, and taken out. Nothing may pass as whole.
#[test]
fn no_value_can_be_changed_unnoticed() {
    use serde_json::Value;
    let mut sim = told(&[b"PLC1{}", b"CAP1{}"]);
    let whole = sim.whole();
    let before = report(&sim, &whole);
    assert!(before.ok, "{:#?}", before.checks);
    let lacks = before.evidence.missing.len();
    let v = &serde_json::to_value(&whole).unwrap();

    fn leaves(v: &Value, at: String, out: &mut Vec<String>) {
        let key = |k: &str| k.replace('~', "~0").replace('/', "~1");
        match v {
            Value::Object(o) if !o.is_empty() => {
                for (k, x) in o {
                    leaves(x, format!("{at}/{}", key(k)), out);
                }
            }
            Value::Array(a) if !a.is_empty() => {
                for (i, x) in a.iter().enumerate() {
                    leaves(x, format!("{at}/{i}"), out);
                }
            }
            _ => out.push(at),
        }
    }
    let other = |v: &Value| match v {
        Value::Number(n) => Value::from(n.as_u64().unwrap() + 1),
        Value::String(s) if s.is_empty() => Value::from("00"),
        Value::String(s) => {
            let (a, b) = s.split_at(s.len() / 2);
            let c = if b.starts_with('0') { '1' } else { '0' };
            Value::from(format!("{a}{c}{}", &b[1..]))
        }
        _ => Value::from(1),
    };
    let noticed = |x: Value| match serde_json::from_value::<bundle::Manifest>(x) {
        // leaving out what is empty or the default says the same
        Ok(m) if serde_json::to_value(&m).unwrap() == *v => true,
        Ok(m) => {
            let r = report(&sim, &m);
            !r.ok || r.evidence.missing.len() > lacks || r.parts_missing > before.parts_missing
        }
        Err(_) => true,
    };
    let mut all = vec![];
    leaves(v, String::new(), &mut all);
    assert!(all.len() > 500);
    let mut passed = vec![];
    for at in &all {
        let mut changed = v.clone();
        let x = changed.pointer_mut(at).unwrap();
        *x = other(x);
        if !noticed(changed) {
            passed.push(format!("{at} changed"));
        }
        let (up, last) = at.rsplit_once('/').unwrap();
        let mut without = v.clone();
        match without.pointer_mut(up).unwrap() {
            Value::Object(o) => drop(o.remove(last)),
            Value::Array(a) => drop(a.remove(last.parse().unwrap())),
            _ => unreachable!(),
        }
        if !noticed(without) {
            passed.push(format!("{at} taken out"));
        }
    }
    for list in ["/blocks", "/evidence/received", "/evidence/ticks"] {
        for i in 0..v.pointer(list).unwrap().as_array().unwrap().len() {
            let mut without = v.clone();
            let a = without.pointer_mut(list).unwrap().as_array_mut().unwrap();
            a.remove(i);
            if !noticed(without) {
                passed.push(format!("{list}/{i} left out"));
            }
        }
    }
    assert_eq!(passed, Vec::<String>::new());
}

// the standard session with every session block's signature and every receipt made for `told` of it instead
fn retold(
    sim: &Sim,
    told: &dyn Fn(&Block) -> Hash32,
    receipts: bool,
    sigs: bool,
) -> bundle::Manifest {
    let mut m = sim.manifest();
    let ours = |b: &Block| matches!(b.kind, kind::OPEN | kind::COMMIT | kind::CLOSE);
    let blocks: Vec<Block> = m.blocks.iter().map(|s| s.block.clone()).collect();
    for s in &mut m.blocks {
        if sigs && ours(&s.block) {
            s.sig = Some(sim.session.sign_id(&told(&s.block)));
        }
        if receipts && s.block.kind == kind::RECEIPT {
            let was = s.block.link(rel::ENTRY).unwrap();
            let of = |b: &&Block| ours(b) && b.told(sim.declared.version) == was;
            let of = blocks.iter().find(of).unwrap();
            let mut b = s.block.clone();
            b.links.retain(|l| l.rel != rel::ENTRY);
            b.links.push(Link::to(rel::ENTRY, told(of)));
            let key = sim.notaries.iter().find(|n| n.pk() == b.author).unwrap();
            let b = Block::new(b.kind, b.author, b.seq, b.time_ms, b.links, b.data);
            *s = Signed::sign(b, &key.key);
        }
    }
    m
}

#[test]
fn a_session_is_held_to_the_form_it_declares() {
    let sim = honest();
    let ok = |m: &bundle::Manifest| report(&sim, m).ok;
    // the blocks themselves signed, or receipted, in a session that says it only tells their hashes
    assert!(!ok(&retold(&sim, &Block::id, false, true)));
    assert!(!ok(&retold(&sim, &Block::id, true, false)));
    // a hash told under another number, or by another session, is not this one's
    let moved = |b: &Block| {
        let mut other = b.clone();
        other.seq += 1;
        Entry::sign(&sim.session, other.seq, b.id()).id()
    };
    assert!(!ok(&retold(&sim, &moved, true, false)));
    let stranger = Keypair::from_seed([9; 32]);
    let foreign = |b: &Block| Entry::sign(&stranger, b.seq, b.id()).id();
    assert!(!ok(&retold(&sim, &foreign, true, false)));
}

// Everything else stays right, so nothing but the form of these two receipts can give it away.
#[test]
fn a_receipt_in_the_old_form_does_not_count_in_a_new_session() {
    let sim = honest();
    let end = retold(&sim, &Block::id, true, false);
    let mut m = sim.manifest();
    let close = sim.head;
    let old = |s: &&Signed| s.block.link(rel::ENTRY) == Some(close);
    let told = m.blocks.iter().find(|s| s.id() == close).unwrap();
    let told = told.block.told(SESSION_VERSION);
    m.blocks.retain(|s| s.block.link(rel::ENTRY) != Some(told));
    m.blocks.extend(end.blocks.iter().filter(old).cloned());
    m.evidence = None;
    let r = report(&sim, &m);
    assert!(!r.ok && !r.closed);
    assert!(r.failed().contains(&"receipts.coverage"));
}

#[test]
fn an_old_session_is_held_to_the_old_form() {
    let v: serde_json::Value =
        serde_json::from_str(include_str!("../../../vectors/v2.json")).unwrap();
    let m: bundle::Manifest = serde_json::from_value(v["bundle"]["manifest"].clone()).unwrap();
    let sim = honest();
    let judged = |m: &bundle::Manifest| verify_with(m, &|_| None, &sim.policy()).ok;
    assert!(judged(&m));
    let mut newer = m.clone();
    for s in &mut newer.blocks {
        if matches!(s.block.kind, kind::OPEN | kind::COMMIT | kind::CLOSE) {
            s.sig = Some(sim.session.sign_id(&s.block.told(SESSION_VERSION)));
        }
    }
    assert!(!judged(&newer));
}

// A notary cannot tell a close from anything else, so it takes what comes after one.
#[test]
fn nothing_follows_a_close() {
    let mut sim = honest();
    let (at, end) = (T0 + 2900, sim.head);
    sim.commit(at - 10, at, [at + 5, at + 6]);
    assert!(!report(&sim, &sim.manifest()).ok);
    let mut m = sim.manifest();
    m.head = end;
    assert!(!report(&sim, &m).ok);
    sim.close(at + 20, [at + 25, at + 26]);
    assert!(!report(&sim, &sim.manifest()).ok);
}
