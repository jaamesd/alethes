//! Fetches, once, what a verifier would otherwise ask the notaries for, so that a recording carries it.
use crate::online::{
    LINKED_WITHIN_MS, LONGEST, PAGE, PAGES, Shown, ask, leaf_range, log_range, tick_at,
};
use alethes_core::bundle::Manifest;
use alethes_core::evidence::{self, DRAND_QUICKNET, Draw, Log};
use alethes_core::*;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::{Duration, Instant};

// notaries link each other about once a second
const LINKED_AFTER: Duration = Duration::from_millis(2500);
const COVERED_AFTER: Duration = Duration::from_secs(3);
const AGAIN: Duration = Duration::from_millis(100);
// ticks others linked that no log here has: more than a recording of some minutes needs
const OTHERS: usize = 2000;
const AT_ONCE: usize = 16;

type Logs<'a> = [(Shown<'a>, HashMap<u64, Vec<Hash32>>)];

/// Adds to the bundle what its notaries say about it. What they do not give is left out and found missing by `verify`;
/// what the bundle had and was right stays. `all` is for every receipt and every tick, instead of the few that are drawn.
pub async fn collect(
    c: &reqwest::Client,
    m: &mut Manifest,
    notaries: &[(String, Hash32)],
    all: bool,
) {
    let keys: Vec<Hash32> = notaries.iter().map(|(_, key)| *key).collect();
    let old = m.evidence.take();
    let had_all = old
        .as_ref()
        .is_some_and(|e| e.every <= 1 && !e.received.is_empty());
    let most = Draw::new(m, &keys).every();
    let every = match all || had_all {
        true => 1,
        // another one would draw others than are there already
        false => match &old {
            Some(e) if e.every > 1 && e.every <= most => e.every,
            _ => most,
        },
    };
    let had = old.iter().flat_map(|e| &e.ticks).chain(&m.blocks);
    let had = had.filter(|t| t.block.kind == kind::TICK && t.check().is_ok());
    let had: Vec<Signed> = had.cloned().collect();
    let all = every == 1;
    let logs = notaries
        .iter()
        .map(|(url, key)| one(c, m, &had, url, *key, all));
    let mut shown: Vec<(Shown, HashMap<u64, Vec<Hash32>>)> = futures_util::future::join_all(logs)
        .await
        .into_iter()
        .flatten()
        .collect();
    let twice = match all {
        true => vec![],
        false => drawn(c, m, &keys, &had, &mut shown, every).await,
    };
    // a recording made just now is linked by the other notaries a moment later
    let began = Instant::now();
    let mut others = had;
    let mut first = true;
    loop {
        futures_util::future::join_all(shown.iter_mut().map(|(s, _)| s.extend(c))).await;
        let last = began.elapsed() > LINKED_AFTER;
        // one that stopped receiving before the others is linked somewhere in the middle of their logs
        if last || first {
            for (of, by) in unlinked(m, &shown, &others) {
                others.extend(around(c, &shown[of].0, &shown[by].0, last).await);
            }
        }
        first = false;
        if last || unlinked(m, &shown, &others).is_empty() {
            break;
        }
        tokio::time::sleep(AGAIN).await;
    }
    if all || !unlinked(m, &shown, &others).is_empty() {
        let more = strangers(c, m, &shown, &others).await;
        others.extend(more);
    }
    let logs: Vec<Log> = shown
        .into_iter()
        .map(|(s, leaves)| Log {
            notary: s.key,
            ticks: s.ticks,
            leaves,
        })
        .collect();
    let beacons = signatures(c, m, notaries).await;
    let mut now = evidence::gather(m, &keys, &logs, &others, beacons, every);
    now.ticks.extend(twice);
    let Some(old) = old else {
        let none = evidence::Evidence {
            every,
            received: vec![],
            ticks: vec![],
            beacons: BTreeMap::new(),
        };
        m.evidence = Some(evidence::merged(m, now, none));
        return;
    };
    let now = evidence::merged(m, now, old.clone());
    let same = evidence::Evidence {
        every: old.every,
        ..now.clone()
    };
    let mut said = |e: &evidence::Evidence| {
        m.evidence = Some(e.clone());
        let (checks, said) = evidence::check(m, &keys);
        (checks.iter().all(|c| c.ok), said.complete)
    };
    // Nobody may have answered well enough for what was asked for: then what was whole before stays. But not if
    // something speaks against a notary now.
    let best = match said(&now) {
        (true, false) => [same, old].into_iter().find(|e| said(e) == (true, true)),
        _ => None,
    };
    m.evidence = Some(best.unwrap_or(now));
}

// Which notary's run no tick of which other links, as far as is known.
fn unlinked(m: &Manifest, shown: &Logs<'_>, others: &[Signed]) -> Vec<(usize, usize)> {
    let mut out = vec![];
    for (of, (o, _)) in shown.iter().enumerate() {
        let run = evidence::unbroken(&o.ticks, o.needed);
        let run: HashSet<Hash32> = run.map(|(_, t)| t.id()).collect();
        for (by, (b, _)) in shown.iter().enumerate().filter(|(by, _)| *by != of) {
            let ticks = m.blocks.iter().chain(others).chain(b.ticks.values());
            let mut links = ticks
                .filter(|t| t.block.kind == kind::TICK && t.block.author == b.key)
                .flat_map(|t| t.block.links_of(rel::TICK));
            if !links.any(|id| run.contains(&id)) {
                out.push((of, by));
            }
        }
    }
    out
}

// The ticks one notary made just after the last one needed of the other, unless they are not out yet.
async fn around(c: &reqwest::Client, of: &Shown<'_>, by: &Shown<'_>, now: bool) -> Vec<Signed> {
    let from_ms = of.ticks[&of.needed].block.time_ms;
    let Ok(head) = ask::<Signed>(c, &format!("{}/v2/head", by.url)).await else {
        return vec![];
    };
    let out_ms = from_ms.saturating_add(LINKED_AFTER.as_millis() as u64);
    if !now && head.block.time_ms < out_ms {
        return vec![];
    }
    let page = async |from: u64, limit: usize| {
        let at = format!("{}/v2/ticks?from={from}&limit={limit}", by.url);
        ask::<Vec<Signed>>(c, &at).await.unwrap_or_default()
    };
    let (mut lo, mut hi) = (0, head.block.seq);
    while hi.saturating_sub(lo) > PAGE as u64 / 4 {
        let mid = lo + (hi - lo) / 2;
        match page(mid, 1).await.first() {
            Some(t) if t.block.time_ms < from_ms => lo = mid,
            Some(_) => hi = mid,
            None => return vec![],
        }
    }
    let run: HashSet<Hash32> = of.ticks.range(of.needed..).map(|(_, t)| t.id()).collect();
    let mut out = vec![];
    for _ in 0..3 {
        let ticks = page(lo, PAGE).await;
        let Some(last) = ticks.last().map(|t| (t.block.seq, t.block.time_ms)) else {
            break;
        };
        let theirs = |t: &Signed| {
            t.block.kind == kind::TICK && t.block.author == by.key && t.check().is_ok()
        };
        let linking = ticks
            .into_iter()
            .filter(|t| t.block.links_of(rel::TICK).next().is_some());
        out.extend(linking.filter(theirs));
        let found = |t: &Signed| t.block.links_of(rel::TICK).any(|id| run.contains(&id));
        if last.0 < lo || last.1 > from_ms.saturating_add(LINKED_WITHIN_MS) || out.iter().any(found)
        {
            break;
        }
        lo = last.0.saturating_add(1);
    }
    out
}

// Ticks that some notary linked and that are in no log here.
async fn strangers(
    c: &reqwest::Client,
    m: &Manifest,
    shown: &Logs<'_>,
    others: &[Signed],
) -> Vec<Signed> {
    let held = || {
        let logs = shown.iter().flat_map(|(s, _)| s.ticks.values());
        m.blocks.iter().chain(others).chain(logs)
    };
    let mut known: HashSet<Hash32> = held().map(|t| t.id()).collect();
    let mut strange: Vec<(&str, Hash32)> = vec![];
    for t in held().filter(|t| t.block.kind == kind::TICK) {
        if let Some((s, _)) = shown.iter().find(|(s, _)| s.key == t.block.author) {
            let new = t.block.links_of(rel::TICK).filter(|id| known.insert(*id));
            strange.extend(new.map(|id| (s.url, id)));
        }
    }
    strange.truncate(OTHERS);
    let mut found: Vec<Signed> = vec![];
    for some in strange.chunks(AT_ONCE) {
        let held = some.iter().map(|(url, id)| async move {
            let t = ask::<Signed>(c, &format!("{url}/v2/block/{id}"))
                .await
                .ok()?;
            (t.id() == *id && t.block.kind == kind::TICK && t.check().is_ok()).then_some(t)
        });
        found.extend(
            futures_util::future::join_all(held)
                .await
                .into_iter()
                .flatten(),
        );
    }
    // a notary forgets what it linked, but whose it was still has it: from just before what is shown, or after
    let got: HashSet<Hash32> = found.iter().map(|t| t.id()).collect();
    let wanted: HashSet<Hash32> = strange
        .iter()
        .map(|(_, id)| *id)
        .filter(|id| !got.contains(id))
        .collect();
    if !wanted.is_empty() {
        let end_ms = held().map(|t| t.block.time_ms).max().unwrap_or(0);
        for (s, _) in shown {
            let lo = *s.ticks.keys().next().expect("has one");
            let (before, _) = log_range(
                c,
                s.url,
                lo.saturating_sub((PAGES * PAGE) as u64),
                lo.saturating_sub(1),
            )
            .await;
            let before = before.into_values();
            found.extend(before.filter(|t| wanted.contains(&t.id()) && t.check().is_ok()));
            let mut from = s
                .ticks
                .keys()
                .next_back()
                .expect("has one")
                .saturating_add(1);
            for _ in 0..PAGES {
                let at = format!("{}/v2/ticks?from={from}&limit={PAGE}", s.url);
                let page = ask::<Vec<Signed>>(c, &at).await.unwrap_or_default();
                let Some(last) = page.last().map(|t| (t.block.seq, t.block.time_ms)) else {
                    break;
                };
                let page = page.into_iter();
                found.extend(page.filter(|t| wanted.contains(&t.id()) && t.check().is_ok()));
                if last.0 < from || last.1 > end_ms {
                    break;
                }
                from = last.0.saturating_add(1);
            }
        }
    }
    found
}

// Fetches the ticks and leaves of the receipts that are drawn. Gives back ticks a notary signed twice, differently.
async fn drawn(
    c: &reqwest::Client,
    m: &Manifest,
    keys: &[Hash32],
    had: &[Signed],
    shown: &mut Logs<'_>,
    every: u32,
) -> Vec<Signed> {
    let draw = Draw::new(m, keys);
    let deciding = draw.deciding();
    let mut twice = fetch(c, shown, deciding.iter().copied()).await;
    let ids: Vec<Hash32> = deciding
        .iter()
        .filter_map(|(n, seq)| {
            let held = shown.iter().find(|(s, _)| s.key == *n);
            let held = held.and_then(|(s, _)| s.ticks.get(seq));
            // one that does not answer now decided all the same
            let before =
                |t: &&Signed| t.block.author == *n && t.block.seq == *seq && t.check().is_ok();
            Some(held.or_else(|| had.iter().find(before))?.id())
        })
        .collect();
    let picked = draw.shown(every, &ids);
    let picked = picked
        .iter()
        .map(|(_, r)| (r.author, r.seq.saturating_add(1)));
    twice.extend(fetch(c, shown, picked).await);
    twice
}

async fn fetch(
    c: &reqwest::Client,
    shown: &mut Logs<'_>,
    wanted: impl Iterator<Item = (Hash32, u64)>,
) -> Vec<Signed> {
    let mut twice = vec![];
    let of = |n: Hash32| shown.iter().position(|(s, _)| s.key == n);
    let mut wanted: Vec<(usize, u64)> = wanted.filter_map(|(n, seq)| Some((of(n)?, seq))).collect();
    wanted.sort();
    wanted.dedup();
    wanted.retain(|(i, seq)| !shown[*i].1.contains_key(seq));
    for some in wanted.chunks(AT_ONCE) {
        let got = some
            .iter()
            .map(|(i, seq)| tick_at(c, shown[*i].0.url, *seq));
        let got = futures_util::future::join_all(got).await;
        for ((i, seq), got) in some.iter().zip(got) {
            let (s, leaves) = &mut shown[*i];
            if let Some((tick, under)) =
                got.filter(|(t, _)| t.block.author == s.key && t.check().is_ok())
            {
                let before = s.ticks.insert(*seq, tick.clone());
                if let Some(before) = before.filter(|t| t.id() != tick.id()) {
                    twice.extend([before, tick]);
                }
                leaves.insert(*seq, under);
            }
        }
    }
    twice
}

async fn one<'a>(
    c: &reqwest::Client,
    m: &Manifest,
    had: &[Signed],
    url: &'a str,
    key: Hash32,
    all: bool,
) -> Option<(Shown<'a>, HashMap<u64, Vec<Hash32>>)> {
    let (first, hi) = evidence::span(m, &key)?;
    let lo = if all { first } else { hi };
    if hi - lo > LONGEST {
        return None;
    }
    let held = had
        .iter()
        .filter(|t| t.block.author == key && t.block.seq >= lo);
    let held: BTreeMap<u64, Signed> = held.map(|t| (t.block.seq, t.clone())).collect();
    let began = Instant::now();
    // the last receipt is covered by the tick after it, which may not be out yet
    let ticks = loop {
        let (log, _) = log_range(c, url, lo, hi).await;
        if log.contains_key(&hi) || held.contains_key(&hi) || began.elapsed() > COVERED_AFTER {
            break log;
        }
        tokio::time::sleep(AGAIN).await;
    };
    let (leaves, _) = match all {
        true => leaf_range(c, url, lo, hi).await,
        false => Default::default(),
    };
    let within = |(seq, _): &(u64, Signed)| (lo..=hi).contains(seq);
    let mut ticks: BTreeMap<u64, Signed> = ticks.into_iter().filter(within).collect();
    // what it does not give now it may have given before
    if !ticks.contains_key(&hi) {
        let after = evidence::unbroken(&held, hi).map(|(seq, _)| seq).last()?;
        for (seq, t) in held.range(lo..=after) {
            ticks.entry(*seq).or_insert_with(|| t.clone());
        }
    }
    let shown = Shown {
        url,
        key,
        ticks,
        needed: hi,
        late_ms: 0,
        broken: None,
    };
    Some((shown, leaves))
}

// The beacons are in the bundle already; only drand's signatures are not. A notary that relayed one
// lately has it, and drand's own servers have them all.
async fn signatures(
    c: &reqwest::Client,
    m: &Manifest,
    notaries: &[(String, Hash32)],
) -> BTreeMap<String, HexBytes> {
    let source = format!("drand/{DRAND_QUICKNET}");
    let mut wanted: BTreeMap<String, (u64, Vec<u8>)> = BTreeMap::new();
    for s in m.blocks.iter().filter(|s| s.block.kind == kind::BEACON) {
        if let Some(d) = s.block.beacon_data().filter(|d| d.source == source) {
            wanted.insert(s.id().to_hex(), (s.block.seq, d.value.0));
        }
    }
    let mut out = BTreeMap::new();
    for (url, _) in notaries {
        if out.len() == wanted.len() {
            break;
        }
        let at = format!("{url}/v2/signatures");
        let held = ask::<BTreeMap<String, HexBytes>>(c, &at)
            .await
            .unwrap_or_default();
        for (id, sig) in held {
            if wanted
                .get(&id)
                .is_some_and(|(round, value)| evidence::drand_signed(*round, value, &sig.0))
            {
                out.insert(id, sig);
            }
        }
    }
    wanted.retain(|id, _| !out.contains_key(id));
    let asked = wanted.into_iter().map(|(id, (round, value))| async move {
        let url = format!("https://api.drand.sh/{DRAND_QUICKNET}/public/{round}");
        let v: serde_json::Value = ask(c, &url).await.ok()?;
        let sig = hex::decode(v["signature"].as_str()?).ok()?;
        evidence::drand_signed(round, &value, &sig).then_some((id, HexBytes(sig)))
    });
    out.extend(
        futures_util::future::join_all(asked)
            .await
            .into_iter()
            .flatten(),
    );
    out
}
