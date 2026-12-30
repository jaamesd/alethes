//! Passing a caller on to another notary that this one follows, which then sees this one's address
//! and not the caller's. Everything that comes back is signed, so nothing can be changed on the way.
use crate::door::Caller;
use crate::*;
use axum::body::Body;
use axum::http::header::CONTENT_TYPE;
use std::collections::HashMap;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::{self, protocol::WebSocketConfig};
use tokio_tungstenite::{Connector, MaybeTlsStream, WebSocketStream};

// by which a notary says who it is to one it passes something on to
const FROM: &str = "x-alethes-notary";
const FROM_TAG: &str = "boreal/2/forward";
const FROM_LASTS_MS: u64 = 30_000;

type Far = WebSocketStream<MaybeTlsStream<tokio::net::TcpStream>>;

// The other notary counts all of this as ours, so no one address may use up more than a quarter of it.
const FORWARDED_COST: f64 = 4.0;
const REACHED_WITHIN: Duration = Duration::from_secs(5);
const ANSWERED_WITHIN: Duration = Duration::from_secs(30);
// a tick comes with the beacon blocks it links for the first time
const MAX_TICK_MESSAGE: usize = 4 << 20;

fn said(to: &Hash32, from: &Hash32, at: u64) -> Hash32 {
    dh(FROM_TAG, &[&to.0[..], &from.0, &at.to_be_bytes()].concat())
}

fn introduce(own: &Keypair, to: &Hash32, at: u64) -> String {
    let from = own.public();
    format!("{from}.{at}.{}", own.sign_id(&said(to, &from, at)))
}

/// The notary that wrote this to `own`, if it is recent and really from it.
fn introduced(own: &Hash32, header: &str, now: u64) -> Option<Hash32> {
    let mut parts = header.split('.');
    let from = Hash32::from_hex(parts.next()?)?;
    let at: u64 = parts.next()?.parse().ok()?;
    let sig = Sig::from_hex(parts.next()?)?;
    let sound = now.abs_diff(at) <= FROM_LASTS_MS && verify_sig(&from, &said(own, &from, at), &sig);
    sound.then_some(from)
}

/// Another notary's callers all come from its address. One that this one follows counts as a network instead.
pub(crate) async fn recognise(
    State(app): State<Shared>,
    mut request: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let header = request.headers().get(FROM).and_then(|v| v.to_str().ok());
    // looked up first, so that a signature is only checked for those few keys
    let followed = header.filter(|h| h.get(..64).is_some_and(|k| app.forward.url_of(k).is_ok()));
    if let Some(from) = followed.and_then(|h| introduced(&app.key.public(), h, now_ms())) {
        let who = SocketAddr::new(gate::network_of(&from), 0);
        request.extensions_mut().insert(ConnectInfo(Caller(who)));
    }
    next.run(request).await
}

pub(crate) struct Forwarder {
    http: reqwest::Client,
    // other servers are only ever talked to from here
    outside: tokio::runtime::Handle,
    followed: Mutex<HashMap<Hash32, String>>,
    // connections to other notaries: together fewer than one of them lets an address have
    recordings: Arc<Semaphore>,
    requests: Arc<Semaphore>,
}

impl Forwarder {
    pub fn new(outside: tokio::runtime::Handle) -> Self {
        let http = reqwest::Client::builder()
            .tls_backend_preconfigured(sources::tls())
            .connect_timeout(REACHED_WITHIN)
            .timeout(ANSWERED_WITHIN)
            // the other notary counts every open connection of ours
            .pool_max_idle_per_host(4)
            // a notary must not be able to send this one on to an address of its choice
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .expect("http client");
        Forwarder {
            http,
            outside,
            followed: Default::default(),
            recordings: Arc::new(Semaphore::new(64)),
            requests: Arc::new(Semaphore::new(32)),
        }
    }

    pub fn follows(&self, key: Hash32, url: &str) {
        // the first one that signs with a key keeps it
        let mut all = self.followed.lock().unwrap();
        all.entry(key).or_insert_with(|| url.to_string());
    }

    pub fn keys(&self) -> Vec<Hash32> {
        self.followed.lock().unwrap().keys().copied().collect()
    }

    // Only notaries this one follows by its own choice: it is not a way to reach anything else.
    fn url_of(&self, key: &str) -> Result<(Hash32, String), ApiError> {
        let known = Hash32::from_hex(key);
        known
            .and_then(|key| Some((key, self.followed.lock().unwrap().get(&key).cloned()?)))
            .ok_or_else(|| {
                err(
                    StatusCode::NOT_FOUND,
                    "this notary does not follow one with that key",
                )
            })
    }
}

// A place for one request, waited for a little; an address has only a few.
async fn queue(
    app: &Shared,
    who: SocketAddr,
    places: &Arc<Semaphore>,
) -> Option<(gate::Pass, OwnedSemaphorePermit)> {
    let place = async {
        loop {
            if let Some(pass) = app.gate.forward(who.ip()) {
                let place = places.clone().acquire_owned().await.ok()?;
                return Some((pass, place));
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    };
    tokio::time::timeout(REACHED_WITHIN, place).await.ok()?
}

fn unreachable() -> ApiError {
    err(StatusCode::BAD_GATEWAY, "that notary cannot be reached")
}

/// `GET /v2/to/{key}/v2/...`: what the other notary answers.
pub(crate) async fn read(
    State(app): State<Shared>,
    ConnectInfo(Caller(who)): ConnectInfo<Caller>,
    AxPath((key, what)): AxPath<(String, String)>,
    Query(q): Query<Asked>,
) -> Result<Response, ApiError> {
    let block = what.strip_prefix("block/").and_then(Hash32::from_hex);
    let ranged = matches!(what.as_str(), "ticks" | "leaves");
    let plain = matches!(
        what.as_str(),
        "info" | "head" | "beacons" | "signatures" | "peers"
    );
    if !(ranged || plain || block.is_some()) {
        return Err(err(StatusCode::NOT_FOUND, "this is not passed on"));
    }
    let (to, base) = app.forward.url_of(&key)?;
    let mut url = format!("{base}/v2/{what}");
    let mut cost = GET_COST;
    if ranged {
        let limit = q.limit.unwrap_or(100).min(MAX_RANGE);
        cost += limit as f64 / TICKS_PER_COST;
        url += &format!("?limit={limit}");
        if let Some(from) = q.from {
            url += &format!("&from={from}");
        }
    }
    if !app
        .gate
        .admit_forwarded(who.ip(), cost * FORWARDED_COST)
        .await
    {
        return Err(busy());
    }
    let held = queue(&app, who, &app.forward.requests)
        .await
        .ok_or_else(busy)?;
    // a request of our own: nothing the caller sent goes along
    let from = introduce(&app.key, &to, now_ms());
    let asking = app.forward.http.get(url).header(FROM, from).send();
    let answer = app.forward.outside.spawn(asking).await;
    let Ok(Ok(answer)) = answer else {
        return Err(unreachable());
    };
    let status = answer.status();
    if !(status.is_success() || status.is_client_error() || status.is_server_error()) {
        return Err(unreachable());
    }
    Ok(Response::builder()
        .status(status)
        .header(CONTENT_TYPE, "application/json")
        .body(Body::from_stream(answer.bytes_stream().inspect(
            move |_| {
                let _ = &held;
            },
        )))
        .expect("a status and one header"))
}

/// `/v2/to/{key}/v2/live`: a recording made with the other notary.
pub(crate) async fn record(
    State(app): State<Shared>,
    ConnectInfo(Caller(who)): ConnectInfo<Caller>,
    AxPath(key): AxPath<String>,
    Query(asked): Query<Live>,
    ws: WebSocketUpgrade,
) -> Result<Response, ApiError> {
    let (to, url) = app.forward.url_of(&key)?;
    let pass = app.gate.forward(who.ip()).ok_or_else(busy)?;
    let places = app.forward.recordings.clone();
    let place = places.try_acquire_owned().map_err(|_| busy())?;
    let cost = STREAM_COST * FORWARDED_COST;
    if !app.gate.pass_on(who.ip(), 0.0) || !app.gate.admit_forwarded(who.ip(), cost).await {
        return Err(busy());
    }
    let far = app
        .forward
        .outside
        .spawn(dial(url, asked.every, introduce(&app.key, &to, now_ms())))
        .await;
    let far = far.ok().flatten().ok_or_else(unreachable)?;
    Ok(ws
        .max_message_size(MAX_MESSAGE)
        .max_frame_size(MAX_MESSAGE)
        .on_upgrade(move |near| async move {
            let outside = app.forward.outside.clone();
            let _ = outside.spawn(carry(app, near, far, who)).await;
            drop((pass, place));
        }))
}

async fn dial(url: String, every: u64, from: String) -> Option<Far> {
    let url = format!("{}/v2/live?every={every}", url.replacen("http", "ws", 1));
    let mut request = url.into_client_request().ok()?;
    request.headers_mut().insert(FROM, from.parse().ok()?);
    let limits = WebSocketConfig::default()
        .max_message_size(Some(MAX_TICK_MESSAGE))
        .max_frame_size(Some(MAX_TICK_MESSAGE));
    let tls = Connector::NativeTls(sources::tls());
    let dialing =
        tokio_tungstenite::connect_async_tls_with_config(request, Some(limits), true, Some(tls));
    let (far, _) = tokio::time::timeout(REACHED_WITHIN, dialing)
        .await
        .ok()?
        .ok()?;
    Some(far)
}

// Each side is read only as fast as the other takes it, so nothing piles up here.
async fn carry(app: Shared, near: WebSocket, far: Far, who: SocketAddr) {
    let (mut to_near, mut from_near) = near.split();
    let (mut to_far, mut from_far) = far.split();
    let there = async {
        while let Some(Ok(message)) = from_near.next().await {
            // charged before anything goes on, whatever it is
            let entry = message.to_text().ok().map(serde_json::from_str::<Entry>);
            let cost = entry.and_then(Result::ok).as_ref().map_or(1.0, cost) * FORWARDED_COST;
            if !app.gate.admit_forwarded(who.ip(), cost).await {
                break;
            }
            let text = match message {
                Message::Text(text) => text,
                Message::Close(_) => break,
                _ => continue,
            };
            // the other notary keeps it, and makes ticks for it
            if !app.gate.pass_on(who.ip(), LEAF_BYTES + TICK_BYTES) {
                break;
            }
            let on = tungstenite::Message::text(text.as_str());
            let sent = tokio::time::timeout(LIVE_SEND_TIMEOUT, to_far.send(on)).await;
            if !matches!(sent, Ok(Ok(()))) {
                break;
            }
        }
    };
    let back = async {
        while let Some(Ok(message)) = from_far.next().await {
            let text = match message {
                tungstenite::Message::Text(text) => text,
                tungstenite::Message::Close(_) => break,
                _ => continue,
            };
            let on = Message::Text(text.as_str().into());
            let sent = tokio::time::timeout(LIVE_SEND_TIMEOUT, to_near.send(on)).await;
            if !matches!(sent, Ok(Ok(()))) {
                break;
            }
        }
    };
    let mut down = app.down.subscribe();
    let stopped = async {
        let _ = down.wait_for(|down| *down).await;
    };
    tokio::select! {
        _ = there => {}
        _ = back => {}
        _ = stopped => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_recent_word_to_this_notary_by_the_key_it_names_counts() {
        let (a, b, c) = (
            Keypair::generate(),
            Keypair::generate(),
            Keypair::generate(),
        );
        let word = introduce(&a, &b.public(), 1_000_000);
        assert_eq!(introduced(&b.public(), &word, 1_020_000), Some(a.public()));
        assert_eq!(introduced(&b.public(), &word, 1_031_000), None);
        assert_eq!(introduced(&b.public(), &word, 960_000), None);
        assert_eq!(introduced(&c.public(), &word, 1_000_000), None);
        let forged = word.replace(&a.public().to_string(), &c.public().to_string());
        assert_eq!(introduced(&b.public(), &forged, 1_000_000), None);
        for junk in ["", ".", "..", &word[..70], &"0".repeat(500)] {
            assert_eq!(introduced(&b.public(), junk, 1_000_000), None);
        }
    }

    #[test]
    fn a_notary_counts_as_one_network_with_sixteen_shares() {
        let who = gate::network_of(&Keypair::generate().public());
        let keys: Vec<_> = gate::keys(who).collect();
        assert_eq!(keys.iter().map(gate::shares).collect::<Vec<_>>(), [16]);
    }
}
