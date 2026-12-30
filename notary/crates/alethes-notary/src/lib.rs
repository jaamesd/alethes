use alethes_core::{merkle, *};
use anyhow::Context;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{ConnectInfo, DefaultBodyLimit, Path as AxPath, Query, State};
use axum::http::StatusCode;
use axum::response::Response;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::{SinkExt, Stream, StreamExt, stream};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::convert::Infallible;
use std::io::Write;
use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::{broadcast, mpsc, oneshot};
use tokio_stream::wrappers::BroadcastStream;

mod door;
mod forward;
mod gate;
mod record;
mod sources;
mod store;
use door::Caller;
use gate::Gate;
pub use gate::Limits;
pub use sources::{Endpoints, PeerSource, StaticPeers};
use store::{Accepted, Secret, Seen, Store};

pub use alethes_core::evidence::DRAND_QUICKNET;

const MAX_ENTRY_LINKS: usize = 256;
const MAX_OPEN_TICKS: usize = 16;
const MAX_DEVICE_LEN: usize = 256;
// messages a live client may leave unread before it is dropped
const LIVE_QUEUE: usize = 1024;
const LIVE_SEND_TIMEOUT: Duration = Duration::from_secs(5);
// a session that has sent nothing for this long is taken to be over
const SESSION_IDLE: Duration = Duration::from_secs(30);
// ticks keep their full rate this long after a client arrives or a recorder sends a block: a phone
// that loses its connection for a moment finds them still running, and one that only listens does not keep them going
pub const AWAKE_MS: u64 = 10_000;
// an open costs the sender this many blocks' worth of its rate
const OPEN_COST: f64 = 50.0;
// the largest block a notary takes, with all its links, is well under this
const MAX_MESSAGE: usize = 64 * 1024;
const MAX_RANGE: usize = 1000;
// what a request costs of an address's rate, and how many ticks cost one more
const GET_COST: f64 = 1.0;
const STREAM_COST: f64 = 50.0;
const TICKS_PER_COST: f64 = 50.0;
// answers put together from the log at a time
const LOG_READERS: usize = 4;
// a tick later than this is worth a line in the notary's output: recordings feel it
const SLOW_TICK: Duration = Duration::from_millis(100);

/// Asks the system to run this thread before background work: a recording waits for every tick.
pub fn urgent() {
    #[cfg(target_vendor = "apple")]
    {
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(
                class: std::ffi::c_uint,
                relative: std::ffi::c_int,
            ) -> std::ffi::c_int;
        }
        const USER_INTERACTIVE: std::ffi::c_uint = 0x21;
        // SAFETY: it changes nothing but the calling thread's own class
        unsafe { pthread_set_qos_class_self_np(USER_INTERACTIVE, 0) };
    }
}
const LOCK_TRIES: usize = 100;
// what a tick and a block take in the log
const TICK_BYTES: f64 = 110.0;
const LEAF_BYTES: f64 = 33.0;
// a connection on which nothing goes either way for this long is ended; listeners hear a tick more often
const SILENCE: Duration = Duration::from_secs(60);
const DISK_LOOKED_AT_EVERY: Duration = Duration::from_secs(1);

pub struct Config {
    pub listen: SocketAddr,
    pub tick_ms: u64,
    /// between ticks while nobody is connected: the chain goes on, the log hardly grows
    pub idle_tick_ms: u64,
    pub data_dir: Option<PathBuf>,
    pub peers: Vec<String>,
    pub beacons: bool,
    /// where the beacon sources are read from
    pub sources: Endpoints,
    /// on Apple systems, also wait for the drive to empty its own cache before each tick
    pub full_sync: bool,
    pub seed: Option<[u8; 32]>,
    pub limits: Limits,
    /// how long ticks keep their full rate after somebody arrives or sends a block
    pub awake_ms: u64,
}

pub struct Handle {
    pub addr: SocketAddr,
    pub public: Hash32,
    app: Shared,
    tasks: Vec<tokio::task::JoinHandle<()>>,
    _outside: Outside,
}

// Threads of their own for everything that talks to other servers. macOS checks a certificate on the thread that asks,
// for up to a second, and that must never be one that ticks or signs.
struct Outside(Option<tokio::runtime::Runtime>);

impl Outside {
    fn new() -> std::io::Result<Outside> {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(4)
            .thread_name("outside")
            .enable_all()
            .build()
            .map(|r| Outside(Some(r)))
    }
}

impl Drop for Outside {
    fn drop(&mut self) {
        // a runtime dropped inside another one would wait for its threads, which is not allowed there
        if let Some(r) = self.0.take() {
            r.shutdown_background();
        }
    }
}

impl Handle {
    pub fn url(&self) -> String {
        format!("http://{}", self.addr)
    }
    /// Returns when the notary has stopped by itself, which it does if its log cannot be written.
    pub async fn wait(&mut self) {
        let mut failed = self.app.failed.subscribe();
        let server = self.tasks.last_mut().expect("the server is a task");
        tokio::select! {
            _ = server => {}
            _ = failed.wait_for(|failed| *failed) => {}
        }
    }

    /// Takes no more blocks, then seals a last tick over every receipt handed
    /// out and returns once it is on disk; false if it could not be.
    pub async fn shutdown(&self) -> bool {
        self.app.down.send_replace(true);
        self.app.emit_tick(true).await;
        !*self.app.failed.borrow()
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        // connections already accepted outlive the server task unless told to stop
        self.app.down.send_replace(true);
        for t in &self.tasks {
            t.abort();
        }
    }
}

#[derive(Default)]
struct Inner {
    store: Store,
    // the newest tick as its stream event, for subscribers that join between ticks
    last_event: String,
    fresh_beacons: Vec<Block>,
    // of the beacons held, those that came with a signature
    signatures: BTreeMap<Hash32, HexBytes>,
    peer_heads: BTreeMap<Hash32, Signed>,
    // built and logged, waiting for the log to reach the disk before it is published
    sealing: Option<Signed>,
}

// answered when a receipt's log line has reached the operating system; `None` without a log
type Written = Option<oneshot::Receiver<()>>;

pub(crate) struct App {
    key: Keypair,
    secret: Secret,
    gate: Arc<Gate>,
    readers: Arc<tokio::sync::Semaphore>,
    tick_ms: u64,
    idle_tick_ms: u64,
    awake_ms: u64,
    // ticks come at full rate until then
    awake_until: AtomicU64,
    woken: tokio::sync::Notify,
    peers: Vec<String>,
    forward: forward::Forwarder,
    beacons_on: bool,
    inner: Mutex<Inner>,
    tx: broadcast::Sender<String>,
    down: tokio::sync::watch::Sender<bool>,
    disk: Disk,
    // the log could not be written: nothing more can be promised
    failed: tokio::sync::watch::Sender<bool>,
    // one tick is made at a time
    ticking: tokio::sync::Mutex<()>,
}

type Shared = Arc<App>;

/// How much room the log still has.
struct Disk {
    dir: Option<PathBuf>,
    keep_free: u64,
    free: AtomicU64,
}

impl Disk {
    fn look(&self) {
        let Some(dir) = &self.dir else { return };
        let Ok(s) = rustix::fs::statvfs(dir) else {
            return;
        };
        let free = s.f_bavail.saturating_mul(s.f_frsize);
        let before = self.free.swap(free, Ordering::Relaxed);
        if (before < self.keep_free) != (free < self.keep_free) {
            let what = ["takes recordings again", "takes no new recordings"];
            let now = what[usize::from(free < self.keep_free)];
            eprintln!(
                "{} {} MB free on the disk: the notary {now}",
                now_ms(),
                free / 1_000_000
            );
        }
    }

    /// What has begun may use half of what is kept free, so that it can be finished.
    fn has_room(&self, opening: bool) -> bool {
        let needed = self.keep_free / if opening { 1 } else { 2 };
        self.free.load(Ordering::Relaxed) >= needed
    }
}
type ApiError = (StatusCode, Json<Value>);

// a refusal that says which block of the session, by its place in the chain, the notary wants next
fn go_on_from(code: StatusCode, msg: impl Into<String>, next: u64) -> ApiError {
    (code, Json(json!({ "error": msg.into(), "next": next })))
}

fn err(code: StatusCode, msg: impl Into<String>) -> ApiError {
    (code, Json(json!({ "error": msg.into() })))
}

impl App {
    pub(crate) fn add_beacon(&self, b: Block) {
        let id = b.id();
        let mut g = self.inner.lock().unwrap();
        if b.check().is_err() || g.store.holds(&id) {
            return;
        }
        g.store.hold(Signed::bare(b.clone()));
        g.fresh_beacons.push(b);
    }

    /// A beacon with what its origin signed it with, for recordings to carry.
    pub(crate) fn add_signed_beacon(&self, b: Block, signature: Vec<u8>) {
        let id = b.id();
        self.add_beacon(b);
        let mut g = self.inner.lock().unwrap();
        g.signatures.insert(id, HexBytes(signature));
        let Inner {
            signatures, store, ..
        } = &mut *g;
        signatures.retain(|id, _| store.holds(id));
    }

    pub(crate) fn add_peer_head(&self, head: Signed) {
        let mut g = self.inner.lock().unwrap();
        g.peer_heads.insert(head.block.author, head);
    }

    // full rate while somebody is at work, and until everything receipted is covered by a tick
    fn period(&self) -> Duration {
        let busy = now_ms() < self.awake_until.load(Ordering::Relaxed)
            || !self.inner.lock().unwrap().store.pending.is_empty();
        Duration::from_millis(if busy {
            self.tick_ms
        } else {
            self.idle_tick_ms.max(self.tick_ms)
        })
    }

    // the ticks this makes come at the expense of whoever is the reason for them
    fn stay_awake(&self, who: IpAddr) {
        let (now, until) = (now_ms(), now_ms() + self.awake_ms);
        let before = self.awake_until.fetch_max(until, Ordering::Relaxed);
        let more = until.saturating_sub(before.max(now)) as f64;
        self.gate
            .wrote(who, more / self.tick_ms.max(1) as f64 * TICK_BYTES);
        if before <= now {
            self.woken.notify_one();
        }
    }

    /// Whether what an address sends may still be written down.
    fn takes(&self, who: IpAddr, opening: bool) -> Result<(), ApiError> {
        let why = if !self.disk.has_room(opening) {
            "this notary has no room left"
        } else if !self.gate.may_write(who, opening) {
            "this address has used its share of the log for now"
        } else {
            return Ok(());
        };
        Err(err(StatusCode::SERVICE_UNAVAILABLE, why))
    }

    // the newest tick, unless it is from before the notary was woken
    fn current_event(&self) -> Option<String> {
        let g = self.inner.lock().unwrap();
        let age = now_ms().saturating_sub(g.store.newest()?.block.time_ms);
        (age <= (4 * self.tick_ms).max(50)).then(|| g.last_event.clone())
    }

    // A tick is built and logged, then published only once the log is on disk:
    // nobody may see a root whose entries a crash could still lose.
    async fn emit_tick(&self, last: bool) {
        let _turn = self.ticking.lock().await;
        let began = Instant::now();
        // once shutting down, the only tick still made is the one that seals the log
        if *self.failed.borrow() || *self.down.borrow() && !last {
            return;
        }
        let (signed, leaves, peers, event, synced) = {
            let mut g = self.inner.lock().unwrap();
            let seq = g.store.next_seq();
            // strictly increasing even if the wall clock steps back
            let floor = g.store.newest().map_or(0, |t| t.block.time_ms + 1);
            let leaves = std::mem::take(&mut g.store.pending);
            // what does not fit, after a stall, goes into the next one
            let fits = g.fresh_beacons.len().min(record::MAX_LINKS / 2);
            let beacons: Vec<Signed> = g.fresh_beacons.drain(..fits).map(Signed::bare).collect();
            let mut peers = std::mem::take(&mut g.peer_heads);
            let some: Vec<_> = peers.keys().take(record::MAX_LINKS / 2).cloned().collect();
            let taken = some.iter().filter_map(|k| peers.remove(k));
            let taken: Vec<Signed> = taken.collect();
            g.peer_heads = peers;
            let peers = taken;
            let mut mixed: Vec<Link> = Vec::new();
            mixed.extend(beacons.iter().map(|b| Link::to(rel::BEACON, b.id())));
            mixed.extend(peers.iter().map(|p| Link::to(rel::TICK, p.id())));
            let data = TickData {
                entropy: Hash32(rand::random()),
                root: merkle::root(&leaves),
                count: leaves.len() as u32,
            };
            let tick = Block::tick(
                self.key.public(),
                seq,
                now_ms().max(floor),
                g.store.newest().map(|t| t.id()),
                mixed,
                &data,
            );
            let signed = Signed::sign(tick, &self.key);
            let event = json!({ "tick": signed, "blocks": beacons }).to_string();
            g.store.seal(&signed);
            let synced = g.store.synced();
            // receipts issued from here on link this tick and are covered by the next
            g.sealing = Some(signed.clone());
            (signed, leaves, peers, event, synced)
        };
        let made = began.elapsed();
        let stored = match synced {
            Some(synced) => synced.await.is_ok(),
            None => true,
        };
        let took = began.elapsed();
        if took > SLOW_TICK {
            eprintln!(
                "{} a tick took {} ms: {} to make, the rest on its way to the disk",
                now_ms(),
                took.as_millis(),
                made.as_millis()
            );
        }
        if !stored {
            // stay sealed rather than publish what is not durable, and stop
            self.failed.send_replace(true);
            self.down.send_replace(true);
            return;
        }
        let stored_at = Instant::now();
        let mut g = self.inner.lock().unwrap();
        for p in peers {
            g.store.hold(p);
        }
        g.sealing = None;
        g.store.push_tick(signed, leaves);
        g.store.forget(now_ms());
        g.last_event = event.clone();
        drop(g);
        let away = stored_at.elapsed();
        if away > SLOW_TICK {
            eprintln!(
                "{} putting a tick away took {} ms",
                now_ms(),
                away.as_millis()
            );
        }
        let _ = self.tx.send(event);
    }

    fn submit(&self, entry: Signed, recv: u64, who: IpAddr) -> Result<(Signed, Written), ApiError> {
        let closing = || err(StatusCode::SERVICE_UNAVAILABLE, "shutting down");
        // everything that needs no state is checked before the lock is taken
        if *self.down.borrow() {
            return Err(closing());
        }
        let id = entry.id();
        let b = &entry.block;
        let tag = |id: &Hash32| self.secret.tag(id);
        let (author, own) = (tag(&b.author), tag(&id));
        let session = b.link(rel::SESSION).map_or(own, |sid| tag(&sid));
        if !matches!(b.kind, kind::OPEN | kind::COMMIT | kind::CLOSE) {
            return Err(err(
                StatusCode::BAD_REQUEST,
                "only open, commit and close blocks are receipted",
            ));
        }
        if b.links.len() > MAX_ENTRY_LINKS {
            return Err(err(StatusCode::BAD_REQUEST, "too many links"));
        }
        entry
            .check()
            .map_err(|why| err(StatusCode::BAD_REQUEST, why))?;
        if b.kind == kind::OPEN {
            let o = b.open_data();
            let fits = b.links.len() <= MAX_OPEN_TICKS
                && o.is_some_and(|o| o.version == VERSION && o.device.len() <= MAX_DEVICE_LEN);
            if !fits {
                return Err(err(StatusCode::BAD_REQUEST, "malformed open"));
            }
        }
        // the same block again gets the same receipt, once the first copy's record is written out
        let again = |g: &Inner| {
            let seen = g.store.seen(&session, &own)?;
            Some((self.receipt(&id, &seen), g.store.written()))
        };
        let mut g = self.inner.lock().unwrap();
        if let Some(again) = again(&g) {
            return Ok(again);
        }
        self.takes(who, b.kind == kind::OPEN)?;
        let keys: Vec<gate::Key> = gate::keys(who).collect();
        if b.kind == kind::OPEN {
            if g.store.has_opened(&author) {
                return Err(err(
                    StatusCode::CONFLICT,
                    "this key has already opened a session",
                ));
            }
            if !g.store.make_room(&keys, true, recv) {
                return Err(err(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "too many sessions at once",
                ));
            }
        } else {
            let s = g
                .store
                .session(&session)
                .ok_or_else(|| go_on_from(StatusCode::NOT_FOUND, "unknown session", 0))?;
            if author != s.author {
                return Err(err(
                    StatusCode::BAD_REQUEST,
                    "not authored by the session key",
                ));
            }
            if s.closed {
                return Err(err(StatusCode::CONFLICT, "session is closed"));
            }
            if b.seq != s.next || b.link(rel::PREV).map(|p| tag(&p)) != Some(s.last) {
                let why = format!("expected seq {} extending the block before it", s.next);
                return Err(go_on_from(StatusCode::CONFLICT, why, s.next));
            }
        }
        let head = g
            .sealing
            .as_ref()
            .or(g.store.newest())
            .expect("tick 0 is emitted before serving");
        // a clock set back must not date a block before the one it follows
        let before = g.store.session(&session).map_or(0, |s| s.heard_ms);
        let seen = Seen {
            seq: head.block.seq,
            tick: head.id(),
            time_ms: recv.max(head.block.time_ms).max(before),
        };
        if g.store.pending.len() >= store::MAX_LEAVES {
            return Err(err(
                StatusCode::SERVICE_UNAVAILABLE,
                "the next tick is full",
            ));
        }
        let receipt = self.receipt(&id, &seen);
        // read under the lock, so nothing is recorded after the tick that seals the log
        if *self.down.borrow() {
            return Err(closing());
        }
        let accepted = Accepted {
            kind: b.kind,
            seq: b.seq,
            author,
            session,
            entry: own,
            seen,
            log_end: 0,
            sum: [0; 8],
        };
        g.store.accept(receipt.id(), accepted, keys);
        let written = g.store.written();
        drop(g);
        self.gate.wrote(who, LEAF_BYTES);
        self.stay_awake(who);
        Ok((receipt, written))
    }

    // what a live connection says to an entry, and what has to be written out first
    fn answer(&self, entry: Signed, who: IpAddr) -> (Written, String) {
        let id = entry.id();
        match self.submit(entry, now_ms(), who) {
            Ok((receipt, written)) => (written, json!({ "receipt": receipt }).to_string()),
            Err((code, Json(why))) => {
                let error = json!({
                    "id": id, "status": code.as_u16(), "message": why["error"], "next": why["next"],
                });
                (None, json!({ "error": error }).to_string())
            }
        }
    }

    fn receipt(&self, entry: &Hash32, seen: &Seen) -> Signed {
        let salt = self.secret.salt(entry, seen);
        let tick = (seen.tick, seen.seq);
        let block = Block::receipt(self.key.public(), seen.time_ms, *entry, tick, Some(salt));
        Signed::sign(block, &self.key)
    }

    // timestamp services are only asked while somebody is recording
    pub(crate) fn recording(&self) -> Option<Hash32> {
        let g = self.inner.lock().unwrap();
        let idle = SESSION_IDLE.as_millis() as u64;
        g.store
            .newest()
            .map(|t| t.id())
            .filter(|_| g.store.recording(now_ms(), idle))
    }
}

async fn info(State(app): State<Shared>) -> Json<Value> {
    let g = app.inner.lock().unwrap();
    Json(json!({
        "protocol": "boreal/2",
        "key": app.key.public(),
        "notary": app.key.public(),
        "tick_ms": app.tick_ms,
        "idle_tick_ms": app.idle_tick_ms,
        "head_seq": g.store.newest().map(|t| t.block.seq),
        "time_ms": now_ms(),
        "peers": app.peers,
        "forwards_to": app.forward.keys(),
        "beacons": app.beacons_on,
    }))
}

async fn head(State(app): State<Shared>) -> Json<Signed> {
    Json(app.inner.lock().unwrap().store.newest().unwrap().clone())
}

#[derive(Deserialize)]
struct Asked {
    from: Option<u64>,
    limit: Option<usize>,
}

impl App {
    // the ticks from `from` on, as many as are asked for and fit one answer
    async fn sealed(
        &self,
        q: Asked,
        who: SocketAddr,
    ) -> Result<(u64, Vec<store::Sealed>), ApiError> {
        let limit = q.limit.unwrap_or(100).min(MAX_RANGE);
        self.admit(who, GET_COST + limit as f64 / TICKS_PER_COST)
            .await?;
        let turn = self.readers.clone().acquire_owned().await;
        let (from, range) = {
            let g = self.inner.lock().unwrap();
            let newest = g.store.next_seq().saturating_sub(limit as u64);
            let from = q.from.unwrap_or(newest);
            (from, g.store.range(from, limit))
        };
        let read = tokio::task::spawn_blocking(move || {
            // for as long as it reads, even if nobody waits for the answer any more
            let _turn = turn;
            range.read()
        })
        .await;
        match read {
            Ok(Ok(list)) => Ok((from, list)),
            _ => Err(err(
                StatusCode::INTERNAL_SERVER_ERROR,
                "the log cannot be read",
            )),
        }
    }
}

fn busy() -> ApiError {
    err(
        StatusCode::SERVICE_UNAVAILABLE,
        "too much asked for from this address, try again shortly",
    )
}

impl App {
    // Everything asked of a notary is paid for once, before any work is done for it.
    async fn admit(&self, who: SocketAddr, cost: f64) -> Result<(), ApiError> {
        let ok = self.gate.admit(who.ip(), cost).await;
        ok.then_some(()).ok_or_else(busy)
    }
}

// for the requests that all cost the same
async fn admit(
    State(app): State<Shared>,
    ConnectInfo(Caller(who)): ConnectInfo<Caller>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> Result<Response, ApiError> {
    app.admit(who, GET_COST).await?;
    Ok(next.run(request).await)
}

async fn ticks(
    State(app): State<Shared>,
    ConnectInfo(Caller(who)): ConnectInfo<Caller>,
    Query(q): Query<Asked>,
) -> Result<Json<Vec<Signed>>, ApiError> {
    let (_, list) = app.sealed(q, who).await?;
    Ok(Json(list.into_iter().map(|s| s.tick).collect()))
}

// Everything a notary publishes about what it was sent: for each tick, the leaves under its root.
async fn leaves(
    State(app): State<Shared>,
    ConnectInfo(Caller(who)): ConnectInfo<Caller>,
    Query(q): Query<Asked>,
) -> Result<Json<Value>, ApiError> {
    let (from, list) = app.sealed(q, who).await?;
    let next = list.last().map_or(from, |s| s.tick.block.seq + 1);
    let some = list.iter().filter(|s| !s.leaves.is_empty());
    let out: Vec<Value> = some
        .map(|s| json!({ "seq": s.tick.block.seq, "leaves": s.leaves }))
        .collect();
    Ok(Json(json!({ "next": next, "ticks": out })))
}

async fn tick_stream(
    State(app): State<Shared>,
    ConnectInfo(Caller(who)): ConnectInfo<Caller>,
) -> Result<Sse<impl Stream<Item = Result<Event, Infallible>>>, ApiError> {
    let pass = app.gate.enter(who.ip()).ok_or_else(busy)?;
    app.admit(who, STREAM_COST).await?;
    let live = BroadcastStream::new(app.tx.subscribe()).filter_map(|r| async move { r.ok() });
    let first = app.current_event();
    let mut down = app.down.subscribe();
    let s = stream::iter(first)
        .chain(live)
        .inspect(move |_| {
            let _ = &pass;
        })
        .take_until(async move {
            let _ = down.wait_for(|down| *down).await;
        })
        .map(|line| Ok(Event::default().event("tick").data(line)));
    Ok(Sse::new(s).keep_alive(KeepAlive::default()))
}

fn cost(entry: &Signed) -> f64 {
    match entry.block.kind {
        kind::OPEN => OPEN_COST,
        _ => 1.0,
    }
}

async fn post_entry(
    State(app): State<Shared>,
    ConnectInfo(Caller(who)): ConnectInfo<Caller>,
    Json(entry): Json<Signed>,
) -> Result<Json<Signed>, ApiError> {
    app.admit(who, cost(&entry)).await?;
    let recv = now_ms();
    let (receipt, written) = app.submit(entry, recv, who.ip())?;
    if let Some(written) = written {
        let lost = |_| {
            err(
                StatusCode::SERVICE_UNAVAILABLE,
                "the log is not being written",
            )
        };
        written.await.map_err(lost)?;
    }
    Ok(Json(receipt))
}

async fn live(
    State(app): State<Shared>,
    ConnectInfo(Caller(who)): ConnectInfo<Caller>,
    ws: WebSocketUpgrade,
) -> Result<Response, ApiError> {
    app.takes(who.ip(), false)?;
    let pass = app.gate.enter(who.ip()).ok_or_else(busy)?;
    // not waited for, or a client would take the connection for dead; its first block waits instead
    app.gate.reserve(who.ip(), STREAM_COST).ok_or_else(busy)?;
    Ok(ws
        .max_message_size(MAX_MESSAGE)
        .max_frame_size(MAX_MESSAGE)
        .on_upgrade(move |socket| async move {
            serve_live(app, socket, who).await;
            drop(pass);
        }))
}

// One task reads a client's blocks and one writes to it, joined by a bounded
// queue: a client that stops reading fills its own queue and is dropped.
async fn serve_live(app: Shared, socket: WebSocket, who: SocketAddr) {
    let (mut sink, mut stream) = socket.split();
    let (out, mut queued) = mpsc::channel::<(Written, String)>(LIVE_QUEUE);
    let writer = tokio::spawn(async move {
        while let Some((written, text)) = queued.recv().await {
            // a receipt stays here until its entry has been written out; if it never is, nobody gets it
            if let Some(written) = written
                && written.await.is_err()
            {
                break;
            }
            let sent =
                tokio::time::timeout(LIVE_SEND_TIMEOUT, sink.send(Message::Text(text.into())));
            if !matches!(sent.await, Ok(Ok(()))) {
                break;
            }
        }
    });
    let mut ticks = app.tx.subscribe();
    let mut down = app.down.subscribe();
    // an old tick would date the session too early; the next one is on its way
    let first = app.current_event();
    app.stay_awake(who.ip());
    // a message that has to wait for its sender's rate; nothing more is read until it is dealt with
    let mut held: Option<(tokio::time::Instant, Option<Signed>)> = None;
    let mut open = first.is_none_or(|first| out.try_send((None, first)).is_ok()) && !*down.borrow();
    while open {
        tokio::select! {
            _ = down.changed() => break,
            tick = ticks.recv() => match tick {
                Ok(event) => open = out.try_send((None, event)).is_ok(),
                // this client fell behind the tick stream; it gets the next one
                Err(broadcast::error::RecvError::Lagged(_)) => {}
                Err(broadcast::error::RecvError::Closed) => break,
            },
            _ = tokio::time::sleep_until(held.as_ref().map_or_else(tokio::time::Instant::now, |h| h.0)), if held.is_some() => {
                if let Some(entry) = held.take().and_then(|h| h.1) {
                    open = out.try_send(app.answer(entry, who.ip())).is_ok();
                }
            }
            msg = stream.next(), if held.is_none() => {
                let entry = match msg {
                    Some(Ok(Message::Text(text))) => match serde_json::from_str::<Signed>(text.as_str()) {
                        Ok(entry) => Some(entry),
                        Err(why) => {
                            let reply = json!({ "error": { "status": 400, "message": why.to_string() } });
                            open = out.try_send((None, reply.to_string())).is_ok();
                            None
                        }
                    },
                    Some(Ok(Message::Close(_))) | Some(Err(_)) | None => break,
                    Some(Ok(_)) => None,
                };
                let wait = app.gate.reserve(who.ip(), entry.as_ref().map_or(1.0, cost));
                match (wait, entry) {
                    // the client asks again after a pause
                    (None, _) => break,
                    (Some(wait), entry) if !wait.is_zero() => {
                        held = Some((tokio::time::Instant::now() + wait, entry));
                    }
                    (_, Some(entry)) => open = out.try_send(app.answer(entry, who.ip())).is_ok(),
                    _ => {}
                }
            }
        }
    }
    drop(out);
    // what is already queued still goes out, unless the client has stopped reading
    let _ = tokio::time::timeout(LIVE_SEND_TIMEOUT, writer).await;
}

fn parse_id(s: &str) -> Result<Hash32, ApiError> {
    Hash32::from_hex(s).ok_or_else(|| err(StatusCode::BAD_REQUEST, "id must be 64 hex characters"))
}

async fn get_block(
    State(app): State<Shared>,
    AxPath(id): AxPath<String>,
) -> Result<Json<Signed>, ApiError> {
    let id = parse_id(&id)?;
    let g = app.inner.lock().unwrap();
    g.store
        .block(&id)
        .cloned()
        .map(Json)
        .ok_or_else(|| err(StatusCode::NOT_FOUND, "unknown block"))
}

async fn get_beacons(State(app): State<Shared>) -> Json<Vec<Signed>> {
    let g = app.inner.lock().unwrap();
    Json(
        g.store
            .beacons
            .values()
            .cloned()
            .map(Signed::bare)
            .collect(),
    )
}

async fn get_signatures(State(app): State<Shared>) -> Json<Value> {
    let g = app.inner.lock().unwrap();
    let held = g.signatures.iter();
    let out: serde_json::Map<String, Value> =
        held.map(|(id, sig)| (id.to_hex(), json!(sig))).collect();
    Json(Value::Object(out))
}

async fn get_peers(State(app): State<Shared>) -> Json<Value> {
    Json(json!(app.peers))
}

// One notary at a time may use a data directory. The one before may still be writing its last.
async fn lock(dir: &std::path::Path) -> anyhow::Result<std::fs::File> {
    std::fs::create_dir_all(dir)?;
    let mut open = std::fs::OpenOptions::new();
    let file = open
        .create(true)
        .truncate(false)
        .write(true)
        .open(dir.join("lock"))?;
    for _ in 0..LOCK_TRIES {
        match file.try_lock() {
            Ok(()) => return Ok(file),
            Err(std::fs::TryLockError::WouldBlock) => {
                tokio::time::sleep(Duration::from_millis(50)).await
            }
            Err(std::fs::TryLockError::Error(why)) => return Err(why.into()),
        }
    }
    anyhow::bail!("another notary is using {}", dir.display())
}

pub async fn spawn(cfg: Config) -> anyhow::Result<Handle> {
    let mut inner = Inner::default();
    let mut seed = cfg.seed;
    let lock = match &cfg.data_dir {
        Some(dir) => Some(lock(dir).await?),
        None => None,
    };
    let listener = tokio::net::TcpListener::bind(cfg.listen).await?;
    let addr = listener.local_addr()?;
    if let (Some(dir), Some(lock)) = (&cfg.data_dir, lock) {
        let key_path = dir.join("notary.key");
        if seed.is_none() {
            seed = match std::fs::read_to_string(&key_path) {
                Ok(s) => Some(
                    hex::decode(s.trim())?
                        .try_into()
                        .map_err(|_| anyhow::anyhow!("bad key file"))?,
                ),
                Err(_) => None,
            };
        }
        let s = *seed.get_or_insert_with(rand::random);
        if !key_path.exists() {
            use std::os::unix::fs::OpenOptionsExt;
            let mut f = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&key_path)?;
            f.write_all(hex::encode(s).as_bytes())?;
        }
        let author = Keypair::from_seed(s).public();
        inner
            .store
            .open(dir, author, store::RECENT_TICKS, cfg.full_sync, lock)
            .context("replaying log")?;
    }
    let seed = seed.unwrap_or_else(rand::random);
    let key = Keypair::from_seed(seed);
    let (tx, _) = broadcast::channel(256);
    let outside = Outside::new()?;
    let there = outside.0.as_ref().expect("just made").handle().clone();
    let app = Arc::new(App {
        key,
        secret: Secret::new(&seed),
        forward: forward::Forwarder::new(there),
        gate: Gate::new(cfg.limits, door::most_connections()),
        disk: Disk {
            dir: cfg.data_dir,
            keep_free: cfg.limits.keep_free,
            free: AtomicU64::new(u64::MAX),
        },
        readers: Arc::new(tokio::sync::Semaphore::new(LOG_READERS)),
        tick_ms: cfg.tick_ms,
        idle_tick_ms: cfg.idle_tick_ms,
        awake_ms: cfg.awake_ms,
        awake_until: AtomicU64::new(0),
        woken: tokio::sync::Notify::new(),
        peers: cfg.peers.clone(),
        beacons_on: cfg.beacons,
        inner: Mutex::new(inner),
        tx,
        down: tokio::sync::watch::channel(false).0,
        failed: tokio::sync::watch::channel(false).0,
        ticking: tokio::sync::Mutex::new(()),
    });
    app.disk.look();
    app.emit_tick(false).await;

    let mut tasks = Vec::new();
    let watcher = app.clone();
    tasks.push(tokio::spawn(async move {
        loop {
            tokio::time::sleep(DISK_LOOKED_AT_EVERY).await;
            watcher.disk.look();
        }
    }));
    let ticker = app.clone();
    tasks.push(tokio::spawn(async move {
        let mut last = tokio::time::Instant::now();
        let mut at_work = false;
        loop {
            let due = last + ticker.period();
            tokio::select! {
                _ = tokio::time::sleep_until(due) => {}
                // somebody came: what is due may now be sooner
                _ = ticker.woken.notified() => continue,
            }
            let late = tokio::time::Instant::now().saturating_duration_since(due);
            // the first tick after an idle spell is always late
            if late > SLOW_TICK && at_work {
                eprintln!("{} woken {} ms late for a tick", now_ms(), late.as_millis());
            }
            // a slow disk makes ticks late, never bunched
            let period = ticker.period();
            at_work = period.as_millis() as u64 == ticker.tick_ms;
            last = due.max(tokio::time::Instant::now() - period);
            ticker.emit_tick(false).await;
        }
    }));
    {
        let _there = outside.0.as_ref().expect("just made").enter();
        if cfg.beacons {
            tasks.extend(sources::spawn_beacons(app.clone(), cfg.sources.clone()));
            tasks.extend(sources::spawn_stamps(app.clone(), cfg.sources.clone()));
        }
        let peers: Arc<dyn PeerSource> = Arc::new(StaticPeers(cfg.peers));
        tasks.push(tokio::spawn(sources::follow_peers(app.clone(), peers)));
    }

    let router = Router::new()
        .route("/v2/info", get(info))
        .route("/v2/head", get(head))
        .route("/v2/block/{id}", get(get_block))
        .route("/v2/beacons", get(get_beacons))
        .route("/v2/signatures", get(get_signatures))
        .route("/v2/peers", get(get_peers))
        .route_layer(axum::middleware::from_fn_with_state(app.clone(), admit))
        // these say themselves what they cost
        .route("/v2/ticks", get(ticks))
        .route("/v2/leaves", get(leaves))
        .route("/v2/stream", get(tick_stream))
        .route("/v2/entry", post(post_entry))
        .route("/v2/live", get(live))
        .route("/v2/to/{key}/v2/live", get(forward::record))
        .route("/v2/to/{key}/v2/{*what}", get(forward::read))
        .layer(DefaultBodyLimit::max(MAX_MESSAGE))
        .layer(axum::middleware::from_fn_with_state(
            app.clone(),
            forward::recognise,
        ))
        .with_state(app.clone())
        .into_make_service_with_connect_info::<Caller>();
    let public = app.key.public();
    let listener = door::Door {
        listener,
        gate: app.gate.clone(),
        silence: SILENCE.max(Duration::from_millis(4 * cfg.idle_tick_ms)),
    };
    tasks.push(tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    }));
    Ok(Handle {
        addr,
        public,
        app,
        tasks,
        _outside: outside,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_clock_set_back_does_not_date_a_block_before_the_one_it_follows() {
        let n = spawn(Config {
            listen: "127.0.0.1:0".parse().unwrap(),
            tick_ms: 10,
            idle_tick_ms: 10,
            data_dir: None,
            peers: vec![],
            beacons: false,
            sources: Default::default(),
            full_sync: false,
            seed: None,
            limits: Default::default(),
            awake_ms: 10_000,
        })
        .await
        .unwrap();
        let tick = n.app.inner.lock().unwrap().store.newest().unwrap().id();
        let key = Keypair::generate();
        let data = OpenData {
            version: VERSION,
            mode: MODE_DIRECT,
            emitters: EMIT_SCREEN,
            slot_ms: 33,
            segment_ms: 33,
            nonce: Hash32([1; 32]),
            device: "test".into(),
        };
        let open = Signed::sign(Block::open(key.public(), now_ms(), &[tick], &data), &key);
        let end = Block::close(key.public(), 1, now_ms(), open.id(), open.id());
        let ahead = now_ms() + 60_000;
        let me = n.addr.ip();
        let (first, _) = n.app.submit(open, ahead, me).ok().unwrap();
        let (second, _) = n
            .app
            .submit(Signed::sign(end, &key), now_ms(), me)
            .ok()
            .unwrap();
        assert_eq!(first.block.time_ms, ahead);
        assert!(second.block.time_ms >= ahead);
    }
}
