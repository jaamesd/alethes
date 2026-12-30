//! Checks that need the notaries' logs: the bundle's ticks are on the published chain and its
//! receipts are under them, and the notaries have linked each other's chains as they are shown.
//! A notary publishes only leaves, so it is never told what is looked for.
use alethes_core::bundle::Manifest;
use alethes_core::evidence;
use alethes_core::proof::Proof;
use alethes_core::verify::{Check, Policy, Report, verify};
use alethes_core::*;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};

const ORIGIN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);
const ORIGIN_TRIES: usize = 6;
const ORIGIN_RETRY_AFTER: std::time::Duration = std::time::Duration::from_secs(2);

const NOTARY_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);
const NOTARY_TRIES: usize = 4;

// notaries look at each other about once a second
pub(crate) const LINKED_WITHIN_MS: u64 = 5000;
const LINKS_PATIENCE: std::time::Duration = std::time::Duration::from_secs(7);
const PEER_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(3);
// ticks in a recording of a day
pub(crate) const LONGEST: u64 = 20_000_000;
pub(crate) const PAGE: usize = 1000;
/// so many at a time, before looking at the clock again
pub(crate) const PAGES: usize = 40;
// links to ticks nobody showed us that are looked into, for each notary
const STRANGE_ASKED: usize = 8;

fn check(name: &'static str, seen: usize, fails: Vec<String>) -> Check {
    let ok = fails.is_empty();
    let detail = if ok {
        format!("{seen} checked")
    } else {
        fails.into_iter().take(3).collect::<Vec<_>>().join("; ")
    };
    Check { name, ok, detail }
}

/// Why a notary gave nothing. Silence says something about the network and nothing about the recording.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Miss {
    Refused,
    Silent,
}

/// The published ticks, and the number from which the notary stopped answering.
pub(crate) async fn log_range(
    c: &reqwest::Client,
    url: &str,
    from: u64,
    to: u64,
) -> (HashMap<u64, Signed>, Option<u64>) {
    let mut out = HashMap::new();
    let mut next = from;
    while next <= to {
        let at = format!("{url}/v2/ticks?from={next}&limit=1000");
        let batch = match ask::<Vec<Signed>>(c, &at).await {
            Ok(batch) => batch,
            Err(Miss::Silent) => return (out, Some(next)),
            Err(Miss::Refused) => break,
        };
        // an answer that does not lead on would be asked for for ever
        let Some(after) = batch.last().map(|t| t.block.seq.saturating_add(1)) else {
            break;
        };
        if after <= next {
            break;
        }
        next = after;
        out.extend(batch.into_iter().map(|t| (t.block.seq, t)));
    }
    (out, None)
}

#[derive(serde::Deserialize)]
struct Leaves {
    next: u64,
    ticks: Vec<TickLeaves>,
}

#[derive(serde::Deserialize)]
struct TickLeaves {
    seq: u64,
    leaves: Vec<Hash32>,
}

/// One tick and the leaves under it.
pub(crate) async fn tick_at(
    c: &reqwest::Client,
    url: &str,
    seq: u64,
) -> Option<(Signed, Vec<Hash32>)> {
    let (ticks, leaves) = (
        format!("{url}/v2/ticks?from={seq}&limit=1"),
        format!("{url}/v2/leaves?from={seq}&limit=1"),
    );
    let (ticks, page) =
        futures_util::join!(ask::<Vec<Signed>>(c, &ticks), ask::<Leaves>(c, &leaves));
    let tick = ticks.ok()?.into_iter().find(|t| t.block.seq == seq)?;
    let under = page.ok()?.ticks.into_iter().find(|t| t.seq == seq);
    Some((tick, under.map_or(vec![], |t| t.leaves)))
}

/// The leaves published for each tick that has any, and why the rest is missing.
pub(crate) async fn leaf_range(
    c: &reqwest::Client,
    url: &str,
    from: u64,
    to: u64,
) -> (HashMap<u64, Vec<Hash32>>, Option<(u64, Miss)>) {
    let mut out = HashMap::new();
    let mut next = from;
    while next <= to {
        let at = format!("{url}/v2/leaves?from={next}&limit=1000");
        let page = match ask::<Leaves>(c, &at).await {
            Ok(page) => page,
            Err(why) => return (out, Some((next, why))),
        };
        if page.next <= next {
            break;
        }
        next = page.next;
        out.extend(page.ticks.into_iter().map(|t| (t.seq, t.leaves)));
    }
    (out, None)
}

// An answer can stop halfway on a poor network and never go on, so each try has
// an end; the next one opens a connection of its own.
pub(crate) async fn ask<T: serde::de::DeserializeOwned>(
    c: &reqwest::Client,
    url: &str,
) -> Result<T, Miss> {
    for _ in 0..NOTARY_TRIES {
        let Ok(resp) = c.get(url).timeout(NOTARY_TIMEOUT).send().await else {
            continue;
        };
        // a notary in trouble has not said no
        if resp.status().is_server_error() {
            continue;
        }
        let refused = !resp.status().is_success();
        match resp.json().await {
            Ok(v) => return Ok(v),
            Err(_) if refused => return Err(Miss::Refused),
            Err(_) => {}
        }
    }
    Err(Miss::Silent)
}

// a receipt is included by the tick after it, which may not be out yet
async fn reached(c: &reqwest::Client, url: &str, tick: u64) {
    for _ in 0..30 {
        let head = get_json(c, format!("{url}/v2/head")).await;
        if head.map_or(true, |h| {
            h["block"]["seq"].as_u64().is_none_or(|seq| seq >= tick)
        }) {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
}

async fn get_json(c: &reqwest::Client, url: String) -> Result<Value, Miss> {
    ask(c, &url).await
}

// A value published seconds ago may not have reached every server of its
// origin yet, and an origin may stall: bounded tries, spaced out.
async fn origin_text(c: &reqwest::Client, url: &str) -> Option<String> {
    for attempt in 0..ORIGIN_TRIES {
        if attempt > 0 {
            tokio::time::sleep(ORIGIN_RETRY_AFTER).await;
        }
        let sent = c.get(url).timeout(ORIGIN_TIMEOUT).send().await;
        if let Ok(resp) = sent
            && resp.status().is_success()
            && let Ok(text) = resp.text().await
        {
            return Some(text);
        }
    }
    None
}

async fn origin_json(c: &reqwest::Client, url: &str) -> Option<Value> {
    serde_json::from_str(&origin_text(c, url).await?).ok()
}

// one JSON-RPC call to a chain's public endpoint, with the same bounded tries
async fn origin_rpc(c: &reqwest::Client, url: &str, method: &str, params: Value) -> Option<Value> {
    let call = serde_json::json!({ "jsonrpc": "2.0", "id": 1, "method": method, "params": params });
    // a block that is not there will not appear by asking again and again
    for attempt in 0..2 {
        if attempt > 0 {
            tokio::time::sleep(ORIGIN_RETRY_AFTER).await;
        }
        let sent = c.post(url).json(&call).timeout(ORIGIN_TIMEOUT).send().await;
        if let Ok(resp) = sent
            && resp.status().is_success()
            && let Ok(mut v) = resp.json::<Value>().await
            && !v["result"].is_null()
        {
            return Some(v["result"].take());
        }
    }
    None
}

// A chain's newest block can still be replaced or skipped, so until this long
// after the recording a block hash that the chain no longer shows is not a lie.
const FINAL_AFTER_MS: u64 = 15 * 60 * 1000;
const CHAINS: [&str; 5] = ["bitcoin", "ethereum", "arbitrum", "base", "solana"];
// answers from a timestamp service cannot be fetched again; `beacons.timestamps` reads them
const SERVICES: [&str; 3] = ["rfc3161/", "roughtime/", "ots/"];

const EVM_ORIGINS: [(&str, &str); 3] = [
    ("arbitrum", "https://arb1.arbitrum.io/rpc"),
    ("base", "https://mainnet.base.org"),
    ("ethereum", "https://ethereum-rpc.publicnode.com"),
];

/// The published value of a beacon, re-fetched from its origin.
async fn published(c: &reqwest::Client, source: &str, seq: u64) -> Result<Vec<u8>, String> {
    let unreachable = || format!("{source} {seq} could not be re-fetched");
    let evm = EVM_ORIGINS.iter().find(|(name, _)| *name == source);
    let text = if let Some(chain) = source.strip_prefix("drand/") {
        let v = origin_json(c, &format!("https://api.drand.sh/{chain}/public/{seq}")).await;
        v.and_then(|v| Some(v["randomness"].as_str()?.to_string()))
    } else if let Some(chain) = source.strip_prefix("nist/") {
        let url = format!("https://beacon.nist.gov/beacon/2.0/chain/{chain}/pulse/{seq}");
        let v = origin_json(c, &url).await;
        v.and_then(|v| Some(v["pulse"]["outputValue"].as_str()?.to_string()))
    } else if source == "bitcoin" {
        origin_text(c, &format!("https://mempool.space/api/block-height/{seq}")).await
    } else if let Some((_, url)) = evm {
        let params = serde_json::json!([format!("{seq:#x}"), false]);
        let v = origin_rpc(c, url, "eth_getBlockByNumber", params).await;
        v.and_then(|v| Some(v["hash"].as_str()?.strip_prefix("0x")?.to_string()))
    } else if source == "solana" {
        let brief = serde_json::json!({
            "transactionDetails": "none", "rewards": false,
            "maxSupportedTransactionVersion": 0, "commitment": "confirmed",
        });
        let url = "https://api.mainnet-beta.solana.com";
        let v = origin_rpc(c, url, "getBlock", serde_json::json!([seq, brief])).await;
        let hash = v.and_then(|v| base58(v["blockhash"].as_str()?));
        return hash.ok_or_else(unreachable);
    } else {
        return Err(format!(
            "{source} is not a source this verifier can re-fetch"
        ));
    };
    hex::decode(text.ok_or_else(unreachable)?.trim()).map_err(|_| unreachable())
}

fn base58(text: &str) -> Option<Vec<u8>> {
    const ALPHABET: &[u8] = b"123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
    let mut out: Vec<u8> = Vec::new();
    for ch in text.bytes() {
        let mut carry = ALPHABET.iter().position(|a| *a == ch)?;
        for byte in out.iter_mut().rev() {
            carry += *byte as usize * 58;
            *byte = carry as u8;
            carry >>= 8;
        }
        while carry > 0 {
            out.insert(0, carry as u8);
            carry >>= 8;
        }
    }
    let zeros = text.bytes().take_while(|ch| *ch == b'1').count();
    let mut bytes = vec![0u8; zeros];
    bytes.extend(out);
    Some(bytes)
}

/// What one notary showed us for a recording: its ticks, and the newest one the recording needs.
pub(crate) struct Shown<'a> {
    pub url: &'a str,
    pub key: Hash32,
    pub ticks: BTreeMap<u64, Signed>,
    pub needed: u64,
    /// when the last of the others was needed, if that is later
    pub late_ms: u64,
    pub broken: Option<String>,
}

impl Shown<'_> {
    fn until(&self) -> u64 {
        self.ticks[&self.needed]
            .block
            .time_ms
            .max(self.late_ms)
            .saturating_add(LINKED_WITHIN_MS)
    }

    pub fn complete(&self) -> bool {
        self.broken.is_some()
            || self
                .ticks
                .values()
                .next_back()
                .expect("has one")
                .block
                .time_ms
                >= self.until()
    }

    /// Goes on along the chain, so that what others link a little later can be found on it.
    pub async fn extend(&mut self, c: &reqwest::Client) {
        for _ in 0..PAGES {
            if self.complete() {
                return;
            }
            let last = self.ticks.values().next_back().expect("has one");
            let (from, mut prev) = (last.block.seq.saturating_add(1), last.id());
            let at = format!("{}/v2/ticks?from={from}&limit={PAGE}", self.url);
            let Ok(batch) = ask::<Vec<Signed>>(c, &at).await else {
                return;
            };
            // new ticks keep coming, so a page that is not full is the end for now
            let more = batch.len() == PAGE;
            for (i, t) in batch.into_iter().enumerate() {
                let (b, seq) = (&t.block, t.block.seq);
                let follows = from.checked_add(i as u64) == Some(seq);
                let next = b.kind == kind::TICK && b.author == self.key && follows;
                if !next || b.link(rel::PREV) != Some(prev) || t.check().is_err() {
                    let why = format!("{}: published log is not a valid chain at {seq}", self.url);
                    self.broken = Some(why);
                    return;
                }
                prev = t.id();
                self.ticks.insert(seq, t);
            }
            if !more {
                return;
            }
        }
    }

    pub fn linked(&self, from: u64) -> impl Iterator<Item = Hash32> + '_ {
        self.ticks
            .range(from..)
            .flat_map(|(_, t)| t.block.links_of(rel::TICK))
    }
}

/// The keys of the notaries this one says it follows; None for one that cannot be asked.
// whom the notary at `url` follows; `None` for one whose key isn't known
async fn follows(c: &reqwest::Client, url: &str) -> Vec<Option<Hash32>> {
    let info: Value = ask(c, &format!("{url}/v2/info")).await.unwrap_or_default();
    let peers: Vec<String> = ask(c, &format!("{url}/v2/peers")).await.unwrap_or_default();
    if let Some(known) = info["forwards_to"].as_array() {
        let keys = known.iter().map(|k| Hash32::from_hex(k.as_str()?));
        let missing = peers.len().saturating_sub(known.len());
        return keys.chain(std::iter::repeat_n(None, missing)).collect();
    }
    // an older notary doesn't say. Asking its peers would show them who is checking, which is
    // what somebody who comes through another notary wants to avoid
    if url.contains("/v2/to/") {
        return vec![None; peers.len()];
    }
    let keys = peers.iter().map(|peer| async move {
        let sent = c
            .get(format!("{peer}/v2/info"))
            .timeout(PEER_TIMEOUT)
            .send();
        let said: Value = sent.await.ok()?.json().await.ok()?;
        Hash32::from_hex(said["key"].as_str()?)
    });
    futures_util::future::join_all(keys).await
}

#[derive(Default)]
struct Links {
    seen: usize,
    /// a notary signed two different ticks with one number, or a chain that is none
    forged: Vec<String>,
    /// which ones did
    by: HashSet<Hash32>,
    /// a notary follows another, but nothing it signed leads to what the other shows
    unconfirmed: Vec<String>,
}

/// A notary could show us a chain it shows nobody else. The others link its ticks from their own
/// about once a second, so what it shows has to lead to a tick that each notary following it has linked.
async fn links(c: &reqwest::Client, mut shown: Vec<Shown<'_>>) -> Links {
    let mut out = Links::default();
    if shown.len() < 2 {
        return out;
    }
    let following: Vec<_> =
        futures_util::future::join_all(shown.iter().map(|s| follows(c, s.url))).await;
    let began = std::time::Instant::now();
    // the pairs in which one vouches for the other, and the links that lead nowhere we know
    let (vouched, known) = loop {
        futures_util::future::join_all(shown.iter_mut().map(|s| s.extend(c))).await;
        let known: HashMap<Hash32, (usize, u64)> = (shown.iter().enumerate())
            .flat_map(|(i, s)| s.ticks.iter().map(move |(seq, t)| (t.id(), (i, *seq))))
            .collect();
        let mut vouched = HashMap::new();
        for (by, s) in shown.iter().enumerate() {
            for (of, seq) in s.linked(0).filter_map(|id| known.get(&id)) {
                let whole = vouched.entry((by, *of)).or_insert(false);
                *whole |= *seq >= shown[*of].needed;
            }
        }
        // a recording made just now is linked a moment later
        if shown.iter().all(|s| s.complete()) || began.elapsed() > LINKS_PATIENCE {
            break (vouched, known);
        }
        let expected =
            |by: usize, of: usize| by != of && following[by].contains(&Some(shown[of].key));
        let pairs = (0..shown.len()).flat_map(|by| (0..shown.len()).map(move |of| (by, of)));
        if pairs.clone().any(|(by, of)| expected(by, of))
            && pairs
                .filter(|(by, of)| expected(*by, *of))
                .all(|pair| vouched.get(&pair) == Some(&true))
        {
            break (vouched, known);
        }
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
    };
    for s in &mut shown {
        out.by.extend(s.broken.is_some().then_some(s.key));
        out.forged.extend(s.broken.take());
    }
    for (by, s) in shown.iter().enumerate() {
        let strange: Vec<Hash32> = s.linked(0).filter(|id| !known.contains_key(id)).collect();
        // a notary keeps what it linked for some minutes, and then it can say whose it was
        let sample = strange
            .iter()
            .step_by(strange.len().div_ceil(STRANGE_ASKED).max(1));
        for id in sample {
            let Ok(held) = ask::<Signed>(c, &format!("{}/v2/block/{id}", s.url)).await else {
                continue;
            };
            let b = &held.block;
            if held.id() != *id || b.kind != kind::TICK || held.check().is_err() {
                continue;
            }
            let other = shown.iter().find(|o| o.key == b.author);
            if let Some(o) = other.filter(|o| o.ticks.contains_key(&b.seq)) {
                out.by.insert(o.key);
                out.forged.push(format!(
                    "{} signed two ticks {}: it shows one, and {} linked the other",
                    o.url, b.seq, s.url
                ));
            }
        }
        for (of, o) in shown.iter().enumerate().filter(|(of, _)| *of != by) {
            let maybe = !strange.is_empty() && following[by].contains(&None);
            let expected = following[by].contains(&Some(o.key)) || maybe;
            match vouched.get(&(by, of)) {
                Some(true) => out.seen += 1,
                None if !expected => {}
                _ => out.unconfirmed.push(format!(
                    "{} has not linked what {} shows for this recording",
                    s.url, o.url
                )),
            }
        }
    }
    out
}

/// The checks of a whole recording that need the notaries. A receipt is a notary's signature, so one that is
/// not in its log says that the notary went back on its word, or never logged what it signed. Either way it is the
/// notary that is not to be believed: the recording is judged by the others, if they are enough.
pub async fn judge(
    c: &reqwest::Client,
    m: &Manifest,
    parts: &std::path::Path,
    policy: &Policy,
    notaries: &[(String, Hash32)],
) -> Report {
    let judged = |mut report: Report, more: Vec<Check>| {
        report.checks.extend(more);
        report.ok = report.checks.iter().all(|c| c.ok);
        report
    };
    let (found, mut broke) = match notaries {
        // nobody is asked: what a notary signed twice, differently, is in the recording or it is not
        [] => Default::default(),
        _ => asked(c, m, notaries).await,
    };
    broke.extend(evidence::two_faced(m));
    let whole = judged(verify(m, Some(parts), policy), found);
    if whole.ok || broke.is_empty() {
        return whole;
    }
    let mut others = policy.clone();
    others.disowned.extend(&broke);
    let mut rest = notaries.to_vec();
    rest.retain(|(_, key)| !broke.contains(key));
    let without = verify(m, Some(parts), &others);
    if !without.ok || rest.is_empty() && !notaries.is_empty() {
        return whole;
    }
    let more = match &rest[..] {
        [] => vec![],
        rest => asked(c, m, rest).await.0,
    };
    let mut without = judged(without, more);
    let named: Vec<String> = broke
        .iter()
        .map(|key| {
            let known = notaries.iter().find(|(_, k)| k == key);
            known.map_or(key.short(), |(url, _)| url.clone())
        })
        .collect();
    without.checks.push(Check {
        name: "online.word",
        ok: true,
        detail: format!(
            "{} does not stand by what it signed and was left out: {}",
            named.join(" and "),
            whole
                .checks
                .iter()
                .find(
                    |c| !c.ok && (c.name.starts_with("online.") || c.name.starts_with("evidence."))
                )
                .map_or("", |c| c.detail.as_str())
        ),
    });
    without
}

/// Whether a notary still stands by the receipts a film carries.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Stands {
    ByAll,
    /// it gave no answer to some or all of it, which says nothing
    Silent,
    /// it denies what it signed, and how
    Denies(String),
}

pub async fn stands(c: &reqwest::Client, proof: &Proof, url: &str, key: Hash32) -> Stands {
    let mine: Vec<_> = proof
        .kept
        .iter()
        .filter(|k| k.receipt.block.author == key && k.receipt.check().is_ok())
        .collect();
    let seqs = mine
        .iter()
        .filter_map(|k| k.receipt.block.seq.checked_add(1));
    let (Some(lo), Some(hi)) = (seqs.clone().min(), seqs.max()) else {
        return Stands::Silent;
    };
    reached(c, url, hi).await;
    // all of the time in between is asked for, so it is not told which receipts were kept
    let ((log, silent_from), (leaves, missing)) =
        futures_util::join!(log_range(c, url, lo, hi), leaf_range(c, url, lo, hi));
    let mut unheard = false;
    for k in mine {
        let (r, seq) = (&k.receipt, k.receipt.block.seq + 1);
        let answered = silent_from.is_none_or(|from| seq < from)
            && missing.is_none_or(|(from, why)| seq < from || why == Miss::Refused);
        if !answered {
            unheard = true;
            continue;
        }
        let now = log.get(&seq).filter(|t| {
            let b = &t.block;
            b.kind == kind::TICK && b.author == key && b.seq == seq && t.check().is_ok()
        });
        let once = k.logged.as_ref().filter(|l| l.holds(r)).map(|l| &l.tick);
        if let (Some(now), Some(once)) = (now, once)
            && now.id() != once.id()
        {
            return Stands::Denies(format!("it signed two different ticks {seq}"));
        }
        let covered = now.and_then(|t| t.block.tick_data()).is_some_and(|d| {
            leaves
                .get(&seq)
                .is_some_and(|l| merkle::root(l) == d.root && l.contains(&r.id()))
        });
        if !covered {
            let when = ["", ", though it once showed that it is"][usize::from(once.is_some())];
            return Stands::Denies(format!(
                "receipt {} has its signature and is not in its log{when}",
                r.id().short()
            ));
        }
    }
    if unheard {
        Stands::Silent
    } else {
        Stands::ByAll
    }
}

pub async fn checks(
    c: &reqwest::Client,
    m: &Manifest,
    notaries: &[(String, Hash32)],
) -> Vec<Check> {
    asked(c, m, notaries).await.0
}

// the checks, and the notaries that do not stand by what they signed
async fn asked(
    c: &reqwest::Client,
    m: &Manifest,
    notaries: &[(String, Hash32)],
) -> (Vec<Check>, HashSet<Hash32>) {
    let mut broke: HashSet<Hash32> = HashSet::new();
    let (mut tick_fails, mut incl_fails) = (vec![], vec![]);
    let (mut tick_seen, mut incl_seen) = (0, 0);
    let mut unanswered = vec![];
    let mut shown = vec![];

    for (url, pk) in notaries {
        let faults = tick_fails.len() + incl_fails.len();
        let by = |k: u8| {
            m.blocks
                .iter()
                .filter(move |s| s.block.kind == k && s.block.author == *pk)
        };
        let mine: Vec<&Signed> = by(kind::TICK).collect();
        let receipts: Vec<&Signed> = by(kind::RECEIPT).collect();
        let seqs = mine
            .iter()
            .map(|t| t.block.seq)
            .chain(receipts.iter().map(|r| r.block.seq.saturating_add(1)));
        let (Some(lo), Some(hi)) = (seqs.clone().min(), seqs.max()) else {
            continue;
        };
        if hi - lo > LONGEST {
            tick_fails.push(format!("ticks {lo} to {hi} are no one recording's"));
            continue;
        }
        reached(c, url, hi).await;
        let to_leaves = receipts.iter().map(|r| r.block.seq.saturating_add(1));
        let (first, last) = (
            to_leaves.clone().min().unwrap_or(1),
            to_leaves.max().unwrap_or(0),
        );
        let ((log, silent_from), (published, missing)) =
            futures_util::join!(log_range(c, url, lo, hi), leaf_range(c, url, first, last));
        let unheard = |seq: u64| silent_from.is_some_and(|from| seq >= from);
        let mut silent = 0;

        let mut prev: Option<&Signed> = None;
        for seq in lo..=hi {
            let Some(t) = log.get(&seq) else {
                prev = None;
                if !unheard(seq) {
                    tick_fails.push(format!("{url} publishes no tick {seq}"));
                }
                continue;
            };
            let b = &t.block;
            let valid =
                b.kind == kind::TICK && b.author == *pk && b.seq == seq && t.check().is_ok();
            if !valid || prev.is_some_and(|p| b.link(rel::PREV) != Some(p.id())) {
                tick_fails.push(format!(
                    "{url}: published log is not a valid chain at {seq}"
                ));
            }
            prev = Some(t);
        }
        for t in mine {
            if unheard(t.block.seq) {
                silent += 1;
                continue;
            }
            tick_seen += 1;
            if log.get(&t.block.seq).map(|l| l.id()) != Some(t.id()) {
                tick_fails.push(format!(
                    "tick {} is not in the log {url} publishes",
                    t.block.seq
                ));
            }
        }

        // what a tick covers is only known once the leaves given for it make its root
        let covered = |seq: u64| -> Result<&[Hash32], String> {
            let tick = log.get(&seq).and_then(|t| t.block.tick_data());
            let tick = tick.ok_or_else(|| format!("{url} publishes no tick {seq}"))?;
            let leaves = published.get(&seq).map_or(&[][..], |l| l.as_slice());
            let whole = leaves.len() == tick.count as usize && merkle::root(leaves) == tick.root;
            whole.then_some(leaves).ok_or_else(|| {
                format!("the leaves {url} gives for tick {seq} do not make its root")
            })
        };
        let mut rooted: HashMap<u64, Result<&[Hash32], String>> = HashMap::new();
        for r in receipts {
            let seq = r.block.seq.saturating_add(1);
            let withheld = missing.filter(|(from, _)| seq >= *from);
            if unheard(seq) || withheld.is_some_and(|(_, why)| why == Miss::Silent) {
                silent += 1;
                continue;
            }
            if withheld.is_some() {
                incl_fails.push(format!("{url} does not publish its leaves"));
                continue;
            }
            incl_seen += 1;
            match rooted.entry(seq).or_insert_with(|| covered(seq)) {
                Ok(leaves) if leaves.contains(&r.id()) => {}
                Ok(_) => incl_fails.push(format!(
                    "receipt {} is not under tick {seq} of {url}",
                    r.id().short()
                )),
                Err(why) => incl_fails.push(why.clone()),
            }
        }
        if tick_fails.len() + incl_fails.len() > faults {
            broke.insert(*pk);
        }
        if silent > 0 {
            unanswered.push(format!("{url} did not answer {silent} questions"));
        } else if log.contains_key(&hi) {
            shown.push(Shown {
                url,
                key: *pk,
                // what a page has outside of that was not looked at; `extend` will
                ticks: log
                    .into_iter()
                    .filter(|(seq, _)| (lo..=hi).contains(seq))
                    .collect(),
                needed: hi,
                late_ms: 0,
                broken: None,
            });
        }
    }
    let last = shown.iter().map(|s| s.ticks[&s.needed].block.time_ms);
    let last = last.max().unwrap_or(0);
    shown.iter_mut().for_each(|s| s.late_ms = last);
    let links = links(c, shown).await;
    unanswered.extend(links.unconfirmed);
    broke.extend(&links.by);

    let mut out = vec![
        check("online.ticks", tick_seen, tick_fails),
        check("online.inclusion", incl_seen, incl_fails),
    ];
    if links.seen > 0 || !links.forged.is_empty() {
        out.push(check("online.links", links.seen, links.forged));
    }
    // no evidence against a recording, but not a confirmation of it either
    if !unanswered.is_empty() {
        out.push(check("online.reached", 0, unanswered));
    }

    // every beacon a slot links is re-fetched: one that is skipped must not read as confirmed
    let held: HashMap<Hash32, &Block> = m.blocks.iter().map(|s| (s.id(), &s.block)).collect();
    let mut linked: BTreeMap<Hash32, Option<(BeaconData, u64)>> = BTreeMap::new();
    for s in m.blocks.iter().filter(|s| s.block.kind == kind::SLOT) {
        for id in s.block.links_of(rel::BEACON) {
            let b = held.get(&id).filter(|b| b.check().is_ok());
            linked.insert(id, b.and_then(|b| Some((b.beacon_data()?, b.seq))));
        }
    }
    if !linked.is_empty() {
        let mut fails = vec![];
        // one source after another would take minutes; each origin is still asked one at a time
        let mut by_source: BTreeMap<&str, Vec<(&BeaconData, u64)>> = BTreeMap::new();
        for (id, beacon) in &linked {
            match beacon {
                Some((d, seq)) => by_source.entry(&d.source).or_default().push((d, *seq)),
                None => fails.push(format!("beacon {} is not in the bundle", id.short())),
            }
        }
        let recorded = m.blocks.iter().map(|s| s.block.time_ms).max().unwrap_or(0);
        let settled = now_ms().saturating_sub(recorded) > FINAL_AFTER_MS;
        let asked = by_source.into_values().map(|beacons| async move {
            let (mut fails, mut open) = (vec![], vec![]);
            for (d, seq) in beacons {
                let chain = CHAINS.contains(&d.source.as_str());
                if SERVICES.iter().any(|kind| d.source.starts_with(kind)) {
                    continue;
                }
                match published(c, &d.source, seq).await {
                    Ok(value) if value == d.value.0 => {}
                    // a block hash is an extra, not a root of trust: only a settled chain contradicts it
                    Ok(_) if chain && !settled => open.push(format!("{} {seq}", d.source)),
                    Ok(_) => fails.push(format!(
                        "{} {seq} does not match the published value",
                        d.source
                    )),
                    Err(_) if chain => open.push(format!("{} {seq}", d.source)),
                    Err(why) => fails.push(why),
                }
            }
            (fails, open)
        });
        let mut unconfirmed = vec![];
        for (failed, open) in futures_util::future::join_all(asked).await {
            fails.extend(failed);
            unconfirmed.extend(open);
        }
        let mut beacons = check("online.beacons", linked.len(), fails);
        if beacons.ok && !unconfirmed.is_empty() {
            let named: Vec<&str> = unconfirmed.iter().take(3).map(|s| s.as_str()).collect();
            beacons.detail = format!(
                "{} checked, {} could not be confirmed ({}{})",
                linked.len(),
                unconfirmed.len(),
                named.join(", "),
                if unconfirmed.len() > 3 { ", ..." } else { "" }
            );
        }
        out.push(beacons);
    }
    (out, broke)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[tokio::test]
    async fn whom_a_notary_follows_is_not_asked_of_the_others() {
        let other = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let peer = format!("http://{}", other.local_addr().unwrap());
        let key = Hash32([7; 32]);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move {
            while let Ok((mut tcp, _)) = listener.accept().await {
                let mut request = vec![0; 4096];
                let n = tcp.read(&mut request).await.unwrap();
                let body = if String::from_utf8_lossy(&request[..n]).contains("/v2/peers") {
                    serde_json::json!([peer, "http://127.0.0.1:1"]).to_string()
                } else {
                    serde_json::json!({ "forwards_to": [key] }).to_string()
                };
                let head = format!("HTTP/1.1 200 OK\r\ncontent-length: {}", body.len());
                let answer = format!("{head}\r\nconnection: close\r\n\r\n{body}");
                let _ = tcp.write_all(answer.as_bytes()).await;
            }
        });
        let known = follows(&reqwest::Client::new(), &url).await;
        assert_eq!(known, [Some(key), None]);
        let asked = tokio::time::timeout(std::time::Duration::from_millis(200), other.accept());
        assert!(asked.await.is_err(), "the other notary was contacted");
    }
}
