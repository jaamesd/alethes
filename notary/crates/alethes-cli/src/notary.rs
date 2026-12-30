//! One notary as the recorder sees it: its ticks coming in, the session's
//! blocks going out, and the receipts that come back.
use crate::STALE_AFTER;
use alethes_core::*;
use anyhow::{Context, Result, anyhow, bail};
use futures_util::{FutureExt, SinkExt, StreamExt};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::Notify;
use tokio_tungstenite::tungstenite::Message;

const RETRY_AFTER: Duration = Duration::from_millis(200);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(3);
// a notary makes a request wait up to four seconds for its address's rate
const POST_TIMEOUT: Duration = Duration::from_secs(10);
// sent and not answered yet: well inside what a notary remembers of a session, 2048 blocks
const MAX_IN_FLIGHT: usize = 512;
// A notary that crashed can have lost the last blocks it receipted, and then
// refuses all that follow. This many answered blocks go out again after a
// reconnect; for a block it still has, a notary returns the same receipt.
const RESENT_TAIL: usize = 64;

// OpenSSL reads every root certificate for each connector, and several at once wait for each other: 850 ms for eleven
fn tls() -> native_tls::TlsConnector {
    static ONCE: std::sync::OnceLock<native_tls::TlsConnector> = std::sync::OnceLock::new();
    ONCE.get_or_init(|| native_tls::TlsConnector::new().expect("the system's TLS"))
        .clone()
}

pub fn http() -> reqwest::Client {
    reqwest::Client::builder()
        .tls_backend_preconfigured(tls())
        .connect_timeout(Duration::from_secs(5))
        .build()
        .expect("http client")
}

pub async fn notary_key(c: &reqwest::Client, url: &str) -> Result<Hash32> {
    let v: Value = c
        .get(format!("{url}/v2/info"))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    let key = v["key"]
        .as_str()
        .and_then(Hash32::from_hex)
        .ok_or_else(|| anyhow!("{url} did not return a notary key"))?;
    // the notary on the way could answer for the one that was asked for
    if let Some((_, asked)) = url.rsplit_once("/v2/to/")
        && Hash32::from_hex(asked) != Some(key)
    {
        bail!("{url} answered with another notary's key");
    }
    Ok(key)
}

/// What a notary has said about one block handed to it.
#[derive(Clone, Debug)]
pub enum Reply {
    Receipt(Signed),
    /// final: the status and reason the notary gave
    Refused(String),
    Pending,
}

#[derive(Default)]
struct Ticks {
    list: Vec<Signed>,
    index: HashMap<Hash32, usize>,
}

// every block handed over, in chain order, and what came back for each
#[derive(Default)]
struct Outbox {
    queue: Vec<(Hash32, Entry)>,
    // everything before it is answered
    settled: usize,
    position: HashMap<Hash32, usize>,
    receipts: HashMap<Hash32, Signed>,
    refused: HashMap<Hash32, String>,
    // the receipt for the block furthest along the chain, with that block's position and hash
    newest: Option<(usize, Hash32, Signed)>,
    // when a receipt last came in, by this machine's clock
    arrived: Option<Instant>,
    // further receipts for blocks that already had one, from a notary that had forgotten them
    repeated: Vec<Signed>,
    // where the notary last asked to go on from, until it receipts something from there on: asking
    // again before that means going back does not help
    rewound: Option<usize>,
    // while answered blocks go out again: the next one to be receipted
    cursor: Option<usize>,
}

/// Why a notary did not receipt a block.
#[derive(Clone, Debug)]
pub struct Refusal {
    pub status: u64,
    pub why: String,
    /// The place in the chain of the block the notary wants next, if it said so.
    pub next: Option<u64>,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{} {}", self.status, self.why)
    }
}

impl std::error::Error for Refusal {}

impl Refusal {
    // a session it has forgotten, or a chain it has only the beginning of
    fn lost_blocks(&self) -> bool {
        matches!(self.status, 404 | 409)
    }
}

impl Outbox {
    fn settled(&self, id: &Hash32) -> bool {
        self.receipts.contains_key(id) || self.refused.contains_key(id)
    }

    fn first_unsettled(&mut self) -> usize {
        // an answer is never taken back, so this only ever moves on
        while (self.queue.get(self.settled)).is_some_and(|(id, _)| self.settled(id)) {
            self.settled += 1;
        }
        self.settled
    }

    /// Where sending starts on a new connection, and up to where blocks go out
    /// again although they were answered.
    fn resume(&mut self) -> (usize, usize) {
        let open = self.first_unsettled();
        let from = self
            .cursor
            .unwrap_or(open.saturating_sub(RESENT_TAIL))
            .min(open);
        self.cursor = (from < open).then_some(from);
        (from, open)
    }

    /// The block to send next when they go one at a time.
    fn due(&mut self) -> Option<(Hash32, Entry)> {
        let open = self.first_unsettled();
        self.queue.get(self.cursor.unwrap_or(open)).copied()
    }

    // a receipt has come for the block at `at`, its first or another
    fn receipted(&mut self, at: usize) {
        if self.rewound.is_some_and(|from| at >= from) {
            self.rewound = None;
        }
        if self.cursor.is_some_and(|c| at >= c) {
            let open = self.first_unsettled();
            self.cursor = Some(at + 1).filter(|c| *c < open);
        }
    }

    /// Whether a refusal of `id` calls for earlier blocks again: on an honest chain it means the
    /// notary no longer has them, and it names the one it wants.
    fn rewind(&mut self, id: &Hash32, why: &Refusal) -> bool {
        let own = self.position.get(id).copied();
        let from = why.next.map(|next| next as usize);
        let from = from.filter(|from| why.lost_blocks() && own.is_some_and(|own| *from <= own));
        if self.rewound.is_some() || from.is_none() {
            // going back is over, one way or the other
            self.cursor = None;
            return false;
        }
        (self.rewound, self.cursor) = (from, from);
        true
    }
}

struct Shared {
    pk: Hash32,
    ticks: Mutex<Ticks>,
    // beacon blocks announced with ticks, by id
    announced: Mutex<HashMap<Hash32, Block>>,
    heard: Mutex<Instant>,
    out: Mutex<Outbox>,
    queued: Notify,
    replied: Notify,
}

impl Shared {
    fn tick(&self, mut v: Value) {
        let Ok(t) = serde_json::from_value::<Signed>(v["tick"].take()) else {
            return;
        };
        if t.block.kind != kind::TICK || t.block.author != self.pk || t.check().is_err() {
            return;
        }
        {
            let mut g = self.ticks.lock().unwrap();
            if g.list.last().is_none_or(|l| l.block.seq < t.block.seq) {
                let at = g.list.len();
                g.index.insert(t.id(), at);
                g.list.push(t);
            }
        }
        *self.heard.lock().unwrap() = Instant::now();
        if let Ok(list) = serde_json::from_value::<Vec<Signed>>(v["blocks"].take()) {
            let mut g = self.announced.lock().unwrap();
            g.extend(beacon_blocks(list).map(|b| (b.id(), b)));
        }
    }

    // receipts are matched to blocks by the entry they name, never by arrival order
    fn receipt(&self, r: Signed) {
        let b = &r.block;
        if b.kind != kind::RECEIPT || b.author != self.pk || r.check().is_err() {
            return;
        }
        let Some(entry) = b.link(rel::ENTRY) else {
            return;
        };
        let mut g = self.out.lock().unwrap();
        let Some(&at) = g.position.get(&entry) else {
            return;
        };
        if g.newest.as_ref().is_none_or(|(old, ..)| *old <= at) {
            g.newest = Some((at, g.queue[at].1.hash, r.clone()));
        }
        // the first one says when the block was there, a later one only that it still was
        match g.receipts.get(&entry) {
            Some(first) if first.id() == r.id() => {}
            // the second one can come again too, after another reconnect
            Some(_) if g.repeated.iter().any(|x| x.id() == r.id()) => {}
            Some(_) => g.repeated.push(r),
            None => {
                g.receipts.insert(entry, r);
                g.arrived = Some(Instant::now());
            }
        }
        g.receipted(at);
        drop(g);
        self.replied.notify_waiters();
    }

    fn refuse(&self, id: Hash32, why: String) {
        let mut g = self.out.lock().unwrap();
        if g.position.contains_key(&id) && !g.receipts.contains_key(&id) {
            g.refused.insert(id, why);
        }
        drop(g);
        self.replied.notify_waiters();
    }
}

fn beacon_blocks(list: Vec<Signed>) -> impl Iterator<Item = Block> {
    list.into_iter()
        .map(|s| s.block)
        .filter(|b| b.kind == kind::BEACON && b.check().is_ok())
}

/// One entry over `POST /v2/entry`; a refusal reads `<status> <reason>`.
pub async fn post(c: &reqwest::Client, url: &str, pk: &Hash32, entry: &Entry) -> Result<Signed> {
    let resp = c.post(format!("{url}/v2/entry")).json(entry).send().await?;
    let status = resp.status();
    if !status.is_success() {
        let v: Value = resp.json().await.unwrap_or_default();
        return Err(anyhow!(Refusal {
            status: u64::from(status.as_u16()),
            why: v["error"].as_str().unwrap_or("refused").to_string(),
            next: v["next"].as_u64(),
        }));
    }
    let r: Signed = resp.json().await?;
    let b = &r.block;
    let ours = b.kind == kind::RECEIPT
        && b.author == *pk
        && b.link(rel::ENTRY) == Some(entry.id())
        && r.check().is_ok();
    if !ours {
        bail!("notary returned a receipt that does not verify");
    }
    Ok(r)
}

// One connection carries ticks in and blocks out. Blocks are written as they
// are queued, without waiting for receipts. After a reconnect the last
// answered blocks and everything unanswered go out again, in order; when the
// notary has lost more than those, whatever it wants next and all that follows.
async fn live(shared: Arc<Shared>, url: String) {
    let ws_url = format!("{}/v2/live", url.replacen("http", "ws", 1));
    loop {
        let connecting = tokio_tungstenite::connect_async_with_config(ws_url.as_str(), None, true);
        let Ok(Ok((socket, _))) = tokio::time::timeout(CONNECT_TIMEOUT, connecting).await else {
            tokio::time::sleep(RETRY_AFTER).await;
            continue;
        };
        let (mut sink, mut stream) = socket.split();
        let (mut next, again_until) = shared.out.lock().unwrap().resume();
        let mut waiting: HashSet<Hash32> = HashSet::new();
        loop {
            let due = {
                let g = shared.out.lock().unwrap();
                (next..g.queue.len())
                    .find(|i| *i < again_until || !g.settled(&g.queue[*i].0))
                    .filter(|_| waiting.len() < MAX_IN_FLIGHT)
                    .map(|i| (i, g.queue[i]))
            };
            let msg = if let Some((at, (id, entry))) = due {
                let text = serde_json::to_string(&entry).expect("entries serialise");
                let sent = tokio::time::timeout(STALE_AFTER, sink.send(Message::Text(text.into())));
                if !matches!(sent.await, Ok(Ok(()))) {
                    break;
                }
                next = at + 1;
                waiting.insert(id);
                // answers are read in between, or two sides that only send would block each other
                match stream.next().now_or_never() {
                    Some(msg) => msg,
                    None => continue,
                }
            } else {
                tokio::select! {
                    _ = shared.queued.notified() => continue,
                    // a connection that goes quiet is dropped and reopened rather than trusted
                    msg = tokio::time::timeout(STALE_AFTER, stream.next()) => msg.ok().flatten(),
                }
            };
            let Some(Ok(msg)) = msg else {
                break;
            };
            let Message::Text(text) = msg else {
                continue;
            };
            let Ok(mut v) = serde_json::from_str::<Value>(text.as_str()) else {
                continue;
            };
            if v.get("tick").is_some() {
                shared.tick(v);
            } else if let Ok(r) = serde_json::from_value::<Signed>(v["receipt"].take()) {
                if let Some(entry) = r.block.link(rel::ENTRY) {
                    waiting.remove(&entry);
                }
                shared.receipt(r);
            } else if let Some(id) = v["error"]["id"].as_str().and_then(Hash32::from_hex) {
                waiting.remove(&id);
                let e = &v["error"];
                let refusal = Refusal {
                    status: e["status"].as_u64().unwrap_or(400),
                    why: e["message"].as_str().unwrap_or("refused").to_string(),
                    next: e["next"].as_u64(),
                };
                // a refusal is final; a notary in trouble is asked again
                if refusal.status >= 500 || shared.out.lock().unwrap().rewind(&id, &refusal) {
                    break;
                }
                shared.refuse(id, refusal.to_string());
            }
        }
        tokio::time::sleep(RETRY_AFTER).await;
    }
}

// The plain HTTP path: one block at a time, each waiting for its receipt.
async fn post_in_order(shared: Arc<Shared>, c: reqwest::Client, url: String) {
    loop {
        let due = shared.out.lock().unwrap().due();
        let Some((id, entry)) = due else {
            shared.queued.notified().await;
            continue;
        };
        let posting = post(&c, &url, &shared.pk, &entry);
        match tokio::time::timeout(POST_TIMEOUT, posting).await {
            Ok(Ok(r)) => shared.receipt(r),
            Ok(Err(e)) if e.downcast_ref::<Refusal>().is_some_and(|r| r.status < 500) => {
                let refusal = e.downcast_ref::<Refusal>().expect("just seen");
                if !shared.out.lock().unwrap().rewind(&id, refusal) {
                    // a refusal is final; only transport failures are worth retrying
                    shared.refuse(id, refusal.to_string());
                }
            }
            _ => {
                tokio::time::sleep(RETRY_AFTER).await;
                shared.out.lock().unwrap().resume();
            }
        }
    }
}

async fn follow_stream(shared: Arc<Shared>, c: reqwest::Client, url: String) {
    loop {
        let read = async {
            let resp = c.get(format!("{url}/v2/stream")).send().await.ok()?;
            let mut body = resp.bytes_stream();
            let mut buf = String::new();
            loop {
                let chunk = tokio::time::timeout(STALE_AFTER, body.next())
                    .await
                    .ok()??
                    .ok()?;
                buf.push_str(&String::from_utf8_lossy(&chunk));
                while let Some(end) = buf.find("\n\n") {
                    let event: String = buf.drain(..end + 2).collect();
                    for data in event.lines().filter_map(|l| l.strip_prefix("data:")) {
                        if let Ok(v) = serde_json::from_str::<Value>(data.trim()) {
                            shared.tick(v);
                        }
                    }
                }
            }
            #[allow(unreachable_code)]
            Some(())
        };
        read.await;
        tokio::time::sleep(RETRY_AFTER).await;
    }
}

pub struct Notary {
    pub url: String,
    pub pk: Hash32,
    shared: Arc<Shared>,
    tasks: Vec<tokio::task::JoinHandle<()>>,
}

impl Drop for Notary {
    fn drop(&mut self) {
        for t in &self.tasks {
            t.abort();
        }
    }
}

impl Notary {
    /// `live` uses the notary's WebSocket for ticks and blocks; otherwise
    /// ticks come from its event stream and blocks are posted one at a time.
    pub async fn connect(c: &reqwest::Client, url: &str, live_socket: bool) -> Result<Self> {
        let url = url.trim_end_matches('/').to_string();
        let pk = notary_key(c, &url)
            .await
            .with_context(|| format!("contacting {url}"))?;
        let shared = Arc::new(Shared {
            pk,
            ticks: Mutex::default(),
            announced: Mutex::default(),
            heard: Mutex::new(Instant::now()),
            out: Mutex::default(),
            queued: Notify::new(),
            replied: Notify::new(),
        });
        let recent: Vec<Signed> = c
            .get(format!("{url}/v2/ticks?limit=400"))
            .send()
            .await?
            .json()
            .await?;
        for t in recent {
            shared.tick(serde_json::json!({ "tick": t }));
        }
        let tasks = if live_socket {
            vec![tokio::spawn(live(shared.clone(), url.clone()))]
        } else {
            vec![
                tokio::spawn(follow_stream(shared.clone(), c.clone(), url.clone())),
                tokio::spawn(post_in_order(shared.clone(), c.clone(), url.clone())),
            ]
        };
        Ok(Notary {
            url,
            pk,
            shared,
            tasks,
        })
    }

    /// Newest tick, unless the notary has gone quiet: a stalled notary is
    /// left out of the slot instead of being used with old entropy.
    pub fn fresh(&self) -> Option<Signed> {
        (self.shared.heard.lock().unwrap().elapsed() < STALE_AFTER)
            .then(|| self.newest())
            .flatten()
    }

    pub fn newest(&self) -> Option<Signed> {
        self.shared.ticks.lock().unwrap().list.last().cloned()
    }

    pub(crate) fn newest_before(&self, time_ms: u64) -> Option<Signed> {
        let g = self.shared.ticks.lock().unwrap();
        g.list
            .iter()
            .rev()
            .find(|t| t.block.time_ms <= time_ms)
            .or(g.list.first())
            .cloned()
    }

    pub(crate) fn by_id(&self, id: &Hash32) -> Option<Signed> {
        let g = self.shared.ticks.lock().unwrap();
        g.index.get(id).map(|at| g.list[*at].clone())
    }

    pub(crate) fn announced(&self, id: &Hash32) -> Option<Block> {
        self.shared.announced.lock().unwrap().get(id).cloned()
    }

    /// Any structured block the notary holds; refused unless it hashes to `id`.
    pub async fn block(&self, c: &reqwest::Client, id: &Hash32) -> Result<Signed> {
        let s: Signed = c
            .get(format!("{}/v2/block/{id}", self.url))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        if s.id() != *id || s.check().is_err() {
            bail!("{} returned a block that is not {}", self.url, id.short());
        }
        Ok(s)
    }

    /// Newest beacon block per source, as this notary relays them.
    pub async fn beacons(&self, c: &reqwest::Client) -> Result<Vec<Block>> {
        let list: Vec<Signed> = c
            .get(format!("{}/v2/beacons", self.url))
            .timeout(Duration::from_secs(3))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        Ok(beacon_blocks(list).collect())
    }

    /// Hands over what is said of a session block; it is sent, and re-sent, until the notary answers.
    pub fn send(&self, entry: Entry) {
        let mut g = self.shared.out.lock().unwrap();
        let (id, at) = (entry.id(), g.queue.len());
        g.position.insert(id, at);
        g.queue.push((id, entry));
        drop(g);
        self.shared.queued.notify_one();
    }

    pub fn reply(&self, id: &Hash32) -> Reply {
        let g = self.shared.out.lock().unwrap();
        match (g.receipts.get(id), g.refused.get(id)) {
            (Some(r), _) => Reply::Receipt(r.clone()),
            (None, Some(why)) => Reply::Refused(why.clone()),
            (None, None) => Reply::Pending,
        }
    }

    /// Waits until the notary has answered for `id`, or `deadline` passes.
    pub async fn settled(&self, id: &Hash32, deadline: tokio::time::Instant) -> Reply {
        loop {
            let waiting = self.shared.replied.notified();
            tokio::pin!(waiting);
            waiting.as_mut().enable();
            let reply = self.reply(id);
            if !matches!(reply, Reply::Pending) {
                return reply;
            }
            if tokio::time::timeout_at(deadline, waiting).await.is_err() {
                return self.reply(id);
            }
        }
    }

    /// The receipt for the block furthest along the chain, after that block's place and hash.
    pub fn newest_receipt(&self) -> Option<(usize, Hash32, Signed)> {
        self.shared.out.lock().unwrap().newest.clone()
    }

    /// How long ago this notary last answered with a receipt, if it ever did.
    pub fn receipt_age(&self) -> Option<Duration> {
        let arrived = self.shared.out.lock().unwrap().arrived;
        arrived.map(|at| at.elapsed())
    }

    /// Receipts this notary later replaced with another for the same block.
    pub fn repeated(&self) -> Vec<Signed> {
        self.shared.out.lock().unwrap().repeated.clone()
    }

    pub fn receipts(&self) -> Vec<Signed> {
        let g = self.shared.out.lock().unwrap();
        g.queue
            .iter()
            .filter_map(|(id, _)| g.receipts.get(id).cloned())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn outbox(blocks: usize, answered: usize) -> Outbox {
        let key = Keypair::generate();
        let mut out = Outbox::default();
        for seq in 0..blocks {
            let block = Block::close(
                key.public(),
                seq as u64,
                0,
                Hash32([0; 32]),
                Hash32([0; 32]),
            );
            let signed = Signed::told(block, &key);
            let entry = signed.entry().unwrap();
            out.position.insert(entry.id(), seq);
            if seq < answered {
                out.receipts.insert(entry.id(), signed);
            }
            out.queue.push((entry.id(), entry));
        }
        out
    }

    #[test]
    fn a_reconnect_offers_the_last_answered_blocks_again() {
        assert_eq!(outbox(10, 4).resume(), (0, 4));
        assert_eq!(outbox(300, 200).resume(), (200 - RESENT_TAIL, 200));
        assert_eq!(outbox(300, 300).resume(), (300 - RESENT_TAIL, 300));
    }

    #[test]
    fn a_refusal_sends_the_client_back_to_what_the_notary_wants_once() {
        let mut out = outbox(300, 200);
        let refused = out.queue[200].0;
        let refusal = |status, next| Refusal {
            status,
            why: "no".into(),
            next,
        };
        assert!(!out.rewind(&refused, &refusal(400, Some(0))));
        // it has a different block in this very place: a fork, not a loss
        assert!(!out.rewind(&refused, &refusal(409, Some(201))));
        assert!(out.rewind(&refused, &refusal(409, Some(17))));
        assert_eq!(out.resume(), (17, 200));
        // refused again without a receipt in between: now it is final
        assert!(!out.rewind(&refused, &refusal(409, Some(17))));
        assert_eq!(out.resume(), (200 - RESENT_TAIL, 200));
        // a session the notary has forgotten, and a notary that does not say where to go on
        assert!(outbox(300, 200).rewind(&refused, &refusal(409, None)) == false);
        let mut out = outbox(300, 200);
        let refused = refused_at(&out, 200);
        assert!(out.rewind(&refused, &refusal(404, Some(0))));
        assert_eq!(out.resume(), (0, 200));
    }

    #[test]
    fn going_back_survives_a_connection_that_drops_on_the_way() {
        let mut out = outbox(300, 200);
        let lost = |next| Refusal {
            status: 409,
            why: "no".into(),
            next: Some(next),
        };
        let refused = refused_at(&out, 200);
        assert!(out.rewind(&refused, &lost(0)));
        assert_eq!(out.resume(), (0, 200));
        // twenty are receipted again and the connection goes: on from there, not from the tail
        (0..20).for_each(|at| out.receipted(at));
        assert_eq!(out.resume(), (20, 200));
        assert_eq!(out.due().unwrap().0, out.queue[20].0);
        // that was progress, so it may ask to go back again
        assert!(out.rewind(&refused, &lost(12)));
        assert_eq!(out.resume(), (12, 200));
        (12..200).for_each(|at| out.receipted(at));
        assert_eq!(out.resume(), (200 - RESENT_TAIL, 200));
    }

    fn refused_at(out: &Outbox, at: usize) -> Hash32 {
        out.queue[at].0
    }
}
