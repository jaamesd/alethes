//! Outside inputs linked from ticks: public beacons and peer notary heads.
use crate::{App, DRAND_QUICKNET};
use alethes_core::*;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use tokio::task::JoinHandle;

/// Where a notary learns about other notaries. This revision has a static
/// list; a DHT implementation slots in here.
pub trait PeerSource: Send + Sync {
    fn peers(&self) -> Vec<String>;
    fn announce(&self, _own_url: &str) {}
}

pub struct StaticPeers(pub Vec<String>);

impl PeerSource for StaticPeers {
    fn peers(&self) -> Vec<String> {
        self.0.clone()
    }
}

pub const NIST_CHAIN: u64 = 2;

// a source is asked again after its period; after a failure, later and later, up to this
const MAX_BACKOFF: Duration = Duration::from_secs(60);

/// Where each beacon source is read from. Block hashes are public timestamps
/// their producers have some say in: they are linked beside the notary's own
/// entropy and never stand in for it.
#[derive(Clone, Debug)]
pub struct Endpoints {
    /// tried in order
    pub drand: Vec<String>,
    pub nist: String,
    pub bitcoin: String,
    pub solana: String,
    pub arbitrum: String,
    pub base: String,
    pub ethereum: String,
    /// RFC 3161 timestamp authorities, by URL
    pub rfc3161: Vec<String>,
    /// Roughtime servers, as `host:port`
    pub roughtime: Vec<String>,
    /// OpenTimestamps calendars, by URL
    pub ots: Vec<String>,
}

impl Default for Endpoints {
    fn default() -> Self {
        Endpoints {
            drand: vec![
                "https://api.drand.sh".into(),
                "https://drand.cloudflare.com".into(),
            ],
            nist: "https://beacon.nist.gov".into(),
            bitcoin: "https://mempool.space".into(),
            solana: "https://api.mainnet-beta.solana.com".into(),
            arbitrum: "https://arb1.arbitrum.io/rpc".into(),
            base: "https://mainnet.base.org".into(),
            ethereum: "https://ethereum-rpc.publicnode.com".into(),
            rfc3161: vec![
                "http://timestamp.digicert.com".into(),
                "https://freetsa.org/tsr".into(),
                "http://rfc3161timestamp.globalsign.com/advanced".into(),
            ],
            roughtime: vec!["roughtime.cloudflare.com:2003".into()],
            ots: vec![
                "https://a.pool.opentimestamps.org".into(),
                "https://b.pool.opentimestamps.org".into(),
            ],
        }
    }
}

// OpenSSL reads every root certificate for each connector, and several at once wait for each other: 850 ms for eleven
pub(crate) fn tls() -> native_tls::TlsConnector {
    static ONCE: std::sync::OnceLock<native_tls::TlsConnector> = std::sync::OnceLock::new();
    ONCE.get_or_init(|| native_tls::TlsConnector::new().expect("the system's TLS"))
        .clone()
}

// says nothing about who is asking
fn client(timeout: Duration) -> reqwest::Client {
    reqwest::Client::builder()
        .tls_backend_preconfigured(tls())
        .timeout(timeout)
        .user_agent("beacon-client/1")
        .build()
        .expect("http client")
}

// far more than any of these answers takes; the largest is a chain's block with the ids in it
const MAX_ANSWER: usize = 1 << 20;

async fn body(sent: reqwest::RequestBuilder) -> Option<Vec<u8>> {
    let mut answer = sent.send().await.ok()?.error_for_status().ok()?;
    let mut out = Vec::new();
    while let Some(part) = answer.chunk().await.ok()? {
        if out.len() + part.len() > MAX_ANSWER {
            return None;
        }
        out.extend(part);
    }
    Some(out)
}

async fn get_json(c: &reqwest::Client, url: &str) -> Option<Value> {
    serde_json::from_slice(&body(c.get(url)).await?).ok()
}

async fn get_text(c: &reqwest::Client, url: &str) -> Option<String> {
    let text = String::from_utf8(body(c.get(url)).await?).ok()?;
    Some(text.trim().to_string())
}

async fn rpc(c: &reqwest::Client, url: &str, method: &str, params: Value) -> Option<Value> {
    let call = serde_json::json!({ "jsonrpc": "2.0", "id": 1, "method": method, "params": params });
    let mut v: Value = serde_json::from_slice(&body(c.post(url).json(&call)).await?).ok()?;
    Some(v["result"].take())
}

// a block hash is 32 bytes wherever it comes from; anything else is not linked
fn hash32(bytes: Vec<u8>) -> Option<Vec<u8>> {
    (bytes.len() == 32).then_some(bytes)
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

/// A beacon, and what its origin signed it with if that is worth keeping beside it.
pub struct Fetched {
    pub block: Block,
    pub signature: Option<Vec<u8>>,
}

impl From<Block> for Fetched {
    fn from(block: Block) -> Self {
        Fetched {
            block,
            signature: None,
        }
    }
}

pub async fn fetch_drand(c: &reqwest::Client, at: &Endpoints) -> Option<Fetched> {
    for origin in &at.drand {
        let url = format!("{origin}/{DRAND_QUICKNET}/public/latest");
        let Some(v) = get_json(c, &url).await else {
            continue;
        };
        let value = v["randomness"].as_str().and_then(|r| hex::decode(r).ok());
        if let (Some(round), Some(value)) = (v["round"].as_u64(), value.and_then(hash32)) {
            let signature = v["signature"].as_str().and_then(|s| hex::decode(s).ok());
            return Some(Fetched {
                signature: signature.filter(|s| evidence::drand_signed(round, &value, s)),
                block: Block::beacon(&format!("drand/{DRAND_QUICKNET}"), round, &value),
            });
        }
    }
    None
}

pub async fn fetch_nist(c: &reqwest::Client, at: &Endpoints) -> Option<Block> {
    let v = get_json(c, &format!("{}/beacon/2.0/pulse/last", at.nist)).await?;
    let p = &v["pulse"];
    // the source name is fixed, so a pulse from any other chain is not linked under it
    if p["chainIndex"].as_u64()? != NIST_CHAIN {
        return None;
    }
    Some(Block::beacon(
        &format!("nist/{NIST_CHAIN}"),
        p["pulseIndex"].as_u64()?,
        &hex::decode(p["outputValue"].as_str()?)
            .ok()
            .filter(|value| value.len() == 64)?,
    ))
}

pub async fn fetch_bitcoin(c: &reqwest::Client, at: &Endpoints) -> Option<Block> {
    let hash = get_text(c, &format!("{}/api/blocks/tip/hash", at.bitcoin)).await?;
    // height read from the block itself: two notaries must pair the same hash and height
    let v = get_json(c, &format!("{}/api/block/{hash}", at.bitcoin)).await?;
    Some(Block::beacon(
        "bitcoin",
        v["height"].as_u64()?,
        &hash32(hex::decode(hash).ok()?)?,
    ))
}

/// Newest block of an Ethereum-style chain: `seq` is the block number, the value its hash.
pub async fn fetch_evm(c: &reqwest::Client, source: &str, url: &str) -> Option<Block> {
    let params = serde_json::json!(["latest", false]);
    let v = rpc(c, url, "eth_getBlockByNumber", params).await?;
    let number = u64::from_str_radix(v["number"].as_str()?.strip_prefix("0x")?, 16).ok()?;
    let hash = hex::decode(v["hash"].as_str()?.strip_prefix("0x")?).ok()?;
    Some(Block::beacon(source, number, &hash32(hash)?))
}

/// Newest Solana blockhash: `seq` is the slot whose block has that hash.
pub async fn fetch_solana(c: &reqwest::Client, at: &Endpoints) -> Option<Block> {
    let params = serde_json::json!([{ "commitment": "processed" }]);
    let v = rpc(c, &at.solana, "getLatestBlockhash", params).await?;
    let hash = base58(v["value"]["blockhash"].as_str()?)?;
    Some(Block::beacon(
        "solana",
        v["context"]["slot"].as_u64()?,
        &hash32(hash)?,
    ))
}

async fn fetch_arbitrum(c: &reqwest::Client, at: &Endpoints) -> Option<Block> {
    fetch_evm(c, "arbitrum", &at.arbitrum).await
}

async fn fetch_base(c: &reqwest::Client, at: &Endpoints) -> Option<Block> {
    fetch_evm(c, "base", &at.base).await
}

async fn fetch_ethereum(c: &reqwest::Client, at: &Endpoints) -> Option<Block> {
    fetch_evm(c, "ethereum", &at.ethereum).await
}

// Each source has a task of its own, so one that is slow, dead or refusing
// requests holds up neither a tick nor another source.
macro_rules! poll_beacon {
    ($app:expr, $at:expr, $every_ms:expr, $timeout_ms:expr, $fetch:path) => {{
        let (app, at) = ($app.clone(), $at.clone());
        tokio::spawn(async move {
            let c = client(Duration::from_millis($timeout_ms));
            let every = Duration::from_millis($every_ms);
            let (mut last, mut failures) = (None, 0u32);
            loop {
                match $fetch(&c, &at).await {
                    Some(found) => {
                        failures = 0;
                        let Fetched { block, signature } = found.into();
                        if last.is_none_or(|seq| seq < block.seq) {
                            last = Some(block.seq);
                            match signature {
                                Some(signature) => app.add_signed_beacon(block, signature),
                                None => app.add_beacon(block),
                            }
                        }
                    }
                    // errors, timeouts, nonsense and HTTP 429 alike: ask less often
                    None => failures = (failures + 1).min(16),
                }
                tokio::time::sleep((every * (1 << failures)).min(MAX_BACKOFF.max(every))).await;
            }
        })
    }};
}

// the part of a URL or `host:port` that names the service
fn host(endpoint: &str) -> &str {
    let after = endpoint
        .split_once("://")
        .map_or(endpoint, |(_, rest)| rest);
    let name = after.split(['/', ':']).next().unwrap_or(after);
    name
}

async fn post_bytes(
    c: &reqwest::Client,
    url: &str,
    content_type: &str,
    said: Vec<u8>,
) -> Option<Vec<u8>> {
    body(c.post(url).header("content-type", content_type).body(said)).await
}

// a notary passes these on, so they are held to the size they need
const MAX_TOKEN: usize = 16 * 1024;

/// An RFC 3161 token over `tick`, as a beacon block that links it.
pub async fn stamp_rfc3161(c: &reqwest::Client, url: &str, tick: Hash32) -> Option<Block> {
    let query = timestamp::rfc3161_request(&tick);
    let answer = post_bytes(c, url, "application/timestamp-query", query).await?;
    let token = timestamp::rfc3161_token(&answer).filter(|t| t.len() <= MAX_TOKEN)?;
    // a token for some other hash vouches for nothing here
    let stamp = timestamp::rfc3161_read(token).filter(|s| s.covers == tick.0)?;
    let source = format!("{}{}", timestamp::RFC3161, host(url));
    Some(Block::timestamp(&source, stamp.time_ms, token, tick))
}

/// A Roughtime exchange with `tick` as its nonce: the request as sent, then the response.
pub async fn stamp_roughtime(server: &str, tick: Hash32) -> Option<Block> {
    let socket = tokio::net::UdpSocket::bind("0.0.0.0:0").await.ok()?;
    socket.connect(server).await.ok()?;
    let mut exchange = timestamp::roughtime_request(&tick);
    socket.send(&exchange).await.ok()?;
    let mut answer = vec![0u8; 4096];
    let n = socket.recv(&mut answer).await.ok()?;
    exchange.extend(&answer[..n]);
    let stamp = timestamp::roughtime_read(&exchange).filter(|s| s.covers == tick.0)?;
    let source = format!("{}{}", timestamp::ROUGHTIME, host(server));
    Some(Block::timestamp(&source, stamp.time_ms, &exchange, tick))
}

/// An OpenTimestamps calendar's pending attestation for `tick`.
pub async fn stamp_ots(c: &reqwest::Client, url: &str, tick: Hash32) -> Option<Block> {
    let digest = tick.0.to_vec();
    let submitted = now_ms();
    let url = format!("{url}/digest");
    let pending = post_bytes(c, &url, "application/x-www-form-urlencoded", digest).await?;
    // nothing in it can be read here, so only its size is held to anything
    if pending.is_empty() || pending.len() > 4096 {
        return None;
    }
    let source = format!("{}{}", timestamp::OTS, host(&url));
    Some(Block::timestamp(&source, submitted, &pending, tick))
}

// A service is sent the id of the newest tick, and only while somebody is
// recording. Each has its own task and is asked less often after a failure.
macro_rules! poll_stamp {
    ($app:expr, $every_ms:expr, $timeout_ms:expr, |$tick:ident| $stamp:expr) => {{
        let app = $app.clone();
        tokio::spawn(async move {
            let every = Duration::from_millis($every_ms);
            let timeout = Duration::from_millis($timeout_ms);
            let mut failures = 0u32;
            loop {
                let Some($tick) = app.recording() else {
                    tokio::time::sleep(Duration::from_millis(500)).await;
                    continue;
                };
                match tokio::time::timeout(timeout, $stamp).await {
                    Ok(Some(b)) => {
                        failures = 0;
                        app.add_beacon(b);
                    }
                    _ => failures = (failures + 1).min(16),
                }
                tokio::time::sleep((every * (1 << failures)).min(MAX_BACKOFF.max(every))).await;
            }
        })
    }};
}

pub(crate) fn spawn_stamps(app: Arc<App>, at: Endpoints) -> Vec<JoinHandle<()>> {
    let mut tasks = Vec::new();
    for url in at.rfc3161 {
        let c = client(Duration::from_secs(5));
        tasks.push(poll_stamp!(app, 15_000, 5000, |tick| stamp_rfc3161(
            &c, &url, tick
        )));
    }
    for server in at.roughtime {
        tasks.push(poll_stamp!(app, 5000, 2000, |tick| stamp_roughtime(
            &server, tick
        )));
    }
    for url in at.ots {
        let c = client(Duration::from_secs(5));
        tasks.push(poll_stamp!(app, 60_000, 5000, |tick| stamp_ots(
            &c, &url, tick
        )));
    }
    tasks
}

pub(crate) fn spawn_beacons(app: Arc<App>, at: Endpoints) -> Vec<JoinHandle<()>> {
    vec![
        poll_beacon!(app, at, 3000, 4000, fetch_drand),
        poll_beacon!(app, at, 20_000, 5000, fetch_nist),
        poll_beacon!(app, at, 30_000, 5000, fetch_bitcoin),
        poll_beacon!(app, at, 1000, 1500, fetch_solana),
        poll_beacon!(app, at, 1000, 1500, fetch_arbitrum),
        poll_beacon!(app, at, 1000, 1500, fetch_base),
        poll_beacon!(app, at, 4000, 2500, fetch_ethereum),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn an_answer_without_an_end_is_not_read_to_the_end() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/", listener.local_addr().unwrap());
        let sent = tokio::spawn(async move {
            let (mut tcp, _) = listener.accept().await.unwrap();
            let _ = tcp.read(&mut [0; 4096]).await;
            let _ = tcp.write_all(b"HTTP/1.1 200 OK\r\n\r\n").await;
            let (part, mut sent) = ([b' '; 1 << 16], 0);
            while tcp.write_all(&part).await.is_ok() {
                sent += part.len();
            }
            sent
        });
        assert_eq!(get_text(&client(Duration::from_secs(20)), &url).await, None);
        // what is over the limit is what was on its way
        assert!(sent.await.unwrap() < 16 * MAX_ANSWER);
    }

    #[test]
    fn base58_decodes_a_solana_blockhash() {
        let got = base58("8btdNCcV7bA4CzFTaWSnViGtKg7Tsdc86yAbpVcRSPJD").unwrap();
        assert_eq!(got.len(), 32);
        assert_eq!(base58("11").unwrap(), [0, 0]);
        assert_eq!(base58("2g").unwrap(), [0x61]);
        assert_eq!(base58("1StV1DL6CwTryKyV").unwrap(), b"\0hello world");
        assert!(base58("0OIl").is_none());
    }
}

// a tick links the one before it, some beacons and some peers
const MAX_PEER_LINKS: usize = 200;

// requests to one peer under way at a time; each gives up after five seconds
const ASKED_AT_ONCE: usize = 5;

struct Answer {
    url: String,
    key: Option<Hash32>,
    head: Option<Signed>,
}

async fn look(c: reqwest::Client, url: String, known: bool) -> Answer {
    let key = match known {
        true => None,
        false => {
            let info = get_json(&c, &format!("{url}/v2/info")).await;
            info.and_then(|v| Hash32::from_hex(v["key"].as_str()?))
        }
    };
    let head = match known || key.is_some() {
        true => get_json(&c, &format!("{url}/v2/head")).await,
        false => None,
    };
    let head = head.and_then(|v| serde_json::from_value(v).ok());
    Answer { url, key, head }
}

/// Asks every peer once a second, whatever became of the requests before: one that gets no answer must not keep this
/// notary from linking anybody.
pub(crate) async fn follow_peers(app: Arc<App>, source: Arc<dyn PeerSource>) {
    let c = client(Duration::from_secs(5));
    let mut keys: HashMap<String, Hash32> = HashMap::new();
    let mut seen: HashMap<String, u64> = HashMap::new();
    let mut under_way: HashMap<String, usize> = HashMap::new();
    let mut asked: tokio::task::JoinSet<Answer> = tokio::task::JoinSet::new();
    let mut due = tokio::time::interval(Duration::from_millis((app.tick_ms * 4).max(1000)));
    due.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        let Answer { url, key, head } = tokio::select! {
            _ = due.tick() => {
                for url in source.peers() {
                    let n = under_way.entry(url.clone()).or_default();
                    if *n < ASKED_AT_ONCE {
                        *n += 1;
                        let known = keys.contains_key(&url);
                        asked.spawn(look(c.clone(), url, known));
                    }
                }
                continue;
            }
            Some(answer) = asked.join_next() => match answer {
                Ok(answer) => answer,
                Err(_) => continue,
            },
        };
        if let Some(n) = under_way.get_mut(&url) {
            *n -= 1;
        }
        // pin the key learned at first contact
        if let Some(key) = key {
            keys.entry(url.clone()).or_insert(key);
        }
        let (Some(pk), Some(head)) = (keys.get(&url).copied(), head) else {
            continue;
        };
        let b = &head.block;
        let sound = b.kind == kind::TICK && b.author == pk && b.links.len() <= MAX_PEER_LINKS;
        if !sound || head.check().is_err() {
            eprintln!("peer {url}: head does not verify under its pinned key, ignoring");
            continue;
        }
        app.forward.follows(pk, &url);
        // answers may overtake each other
        if seen.get(&url).is_some_and(|s| *s >= b.seq) {
            continue;
        }
        seen.insert(url, b.seq);
        app.add_peer_head(head);
    }
}
