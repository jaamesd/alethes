//! A notary passes recordings on to the ones it follows, and to nothing else.
use alethes_core::*;
use alethes_notary::{Config, Handle, Limits, spawn};
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio_tungstenite::tungstenite::Message;

async fn notary(peers: Vec<String>) -> Handle {
    notary_at("127.0.0.1:0", peers, Limits::default()).await
}

async fn notary_at(listen: &str, peers: Vec<String>, limits: Limits) -> Handle {
    let config = Config {
        listen: listen.parse().unwrap(),
        tick_ms: 10,
        idle_tick_ms: 10,
        data_dir: None,
        peers,
        beacons: false,
        sources: Default::default(),
        full_sync: false,
        seed: None,
        limits,
        awake_ms: 10_000,
    };
    spawn(config).await.unwrap()
}

async fn get(url: String) -> (u16, String) {
    let r = reqwest::get(url).await.unwrap();
    (r.status().as_u16(), r.text().await.unwrap())
}

// the address of `key` through `a`, once `a` knows it
async fn through(a: &Handle, key: Hash32) -> String {
    for _ in 0..200 {
        let info: Value =
            serde_json::from_str(&get(format!("{}/v2/info", a.url())).await.1).unwrap();
        if info["forwards_to"]
            .as_array()
            .unwrap()
            .contains(&json!(key))
        {
            return format!("{}/v2/to/{key}", a.url());
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("never learned the key");
}

fn session(tick: Hash32, commits: u64) -> Vec<Signed> {
    let key = Keypair::generate();
    let data = OpenData {
        version: VERSION,
        mode: MODE_DIRECT,
        emitters: EMIT_SCREEN,
        slot_ms: 33,
        segment_ms: 33,
        nonce: Hash32([7; 32]),
        device: "test".into(),
    };
    let open = Block::open(key.public(), now_ms(), &[tick], &data);
    let mut out = vec![Signed::sign(open, &key)];
    let sid = out[0].id();
    for seq in 1..=commits {
        let raw = [Link::raw(rel::VIDEO, Hash32([seq as u8; 32]), 4)];
        let prev = out.last().unwrap().id();
        let b = Block::commit(
            key.public(),
            seq,
            now_ms(),
            prev,
            sid,
            &[Hash32([9; 32])],
            &raw,
            1,
        );
        out.push(Signed::sign(b, &key));
    }
    out
}

fn ws(url: &str) -> String {
    format!("{}/v2/live", url.replacen("http", "ws", 1))
}

async fn leaves(url: &str) -> usize {
    let (_, text) = get(format!("{url}/v2/leaves?from=0&limit=1000")).await;
    let v: Value = serde_json::from_str(&text).unwrap();
    let ticks = v["ticks"].as_array().unwrap();
    ticks
        .iter()
        .map(|t| t["leaves"].as_array().unwrap().len())
        .sum()
}

#[tokio::test]
async fn a_recording_passed_on_is_signed_by_the_notary_it_was_meant_for() {
    let b = notary(vec![]).await;
    let a = notary(vec![b.url()]).await;
    let to_b = through(&a, b.public).await;

    let (_, head) = get(format!("{to_b}/v2/head")).await;
    let head: Signed = serde_json::from_str(&head).unwrap();
    assert_eq!(head.block.author, b.public);
    assert!(head.check().is_ok());

    let entries = session(head.id(), 20);
    let (mut socket, _) = tokio_tungstenite::connect_async(ws(&to_b)).await.unwrap();
    for e in &entries {
        let text = serde_json::to_string(e).unwrap();
        socket.send(Message::Text(text.into())).await.unwrap();
    }
    let (mut signed, mut ticks) = (vec![], 0);
    while signed.len() < entries.len() {
        let Some(Ok(Message::Text(text))) = socket.next().await else {
            panic!("cut off after {}", signed.len());
        };
        let mut v: Value = serde_json::from_str(text.as_str()).unwrap();
        assert!(v.get("error").is_none(), "{v}");
        ticks += usize::from(v.get("tick").is_some());
        if v.get("receipt").is_some() {
            let r: Signed = serde_json::from_value(v["receipt"].take()).unwrap();
            assert_eq!(r.block.author, b.public);
            assert!(r.check().is_ok());
            signed.push(r.block.link(rel::ENTRY).unwrap());
        }
    }
    let ids: Vec<Hash32> = entries.iter().map(|e| e.id()).collect();
    assert_eq!(signed, ids, "every block once and in order");
    assert!(ticks > 0, "the other notary's ticks come back as well");
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(leaves(&b.url()).await, entries.len());
    assert_eq!(leaves(&to_b).await, entries.len());
    assert_eq!(leaves(&a.url()).await, 0, "the one on the way signed none");
}

#[tokio::test]
async fn nothing_but_a_followed_notary_can_be_reached() {
    let b = notary(vec![]).await;
    let stranger = notary(vec![]).await;
    let a = notary(vec![b.url()]).await;
    let to_b = through(&a, b.public).await;
    let to_stranger = format!("{}/v2/to/{}", a.url(), stranger.public);
    assert_eq!(get(format!("{to_stranger}/v2/head")).await.0, 404);
    assert!(
        tokio_tungstenite::connect_async(ws(&to_stranger))
            .await
            .is_err()
    );
    for what in [
        "entry",
        "stream",
        "block%2F..%2Finfo",
        "block/xyz",
        "to/00/v2/head",
        "info%3Fx=1",
        "info/more",
    ] {
        let status = get(format!("{to_b}/v2/{what}")).await.0;
        assert_eq!(status, 404, "{what}");
    }
    // everything a verifier or a collector asks for is
    for what in [
        "info",
        "head",
        "beacons",
        "signatures",
        "peers",
        "ticks",
        "leaves",
    ] {
        let status = get(format!("{to_b}/v2/{what}")).await.0;
        assert_eq!(status, 200, "{what}");
    }
    // its refusals are passed on as they are
    let nowhere = format!("{to_b}/v2/block/{}", Hash32([1; 32]));
    assert_eq!(
        get(nowhere).await,
        get(format!("{}/v2/block/{}", b.url(), Hash32([1; 32]))).await
    );
}

#[tokio::test]
async fn one_address_can_only_have_a_few_recordings_passed_on() {
    let b = notary(vec![]).await;
    let a = notary(vec![b.url()]).await;
    let to_b = through(&a, b.public).await;
    let mut held = vec![];
    for _ in 0..8 {
        held.push(tokio_tungstenite::connect_async(ws(&to_b)).await.unwrap());
    }
    assert!(tokio_tungstenite::connect_async(ws(&to_b)).await.is_err());
    // recordings of its own are still taken
    assert!(tokio_tungstenite::connect_async(ws(&a.url())).await.is_ok());
    drop(held);
    tokio::time::sleep(Duration::from_millis(1000)).await;
    assert!(tokio_tungstenite::connect_async(ws(&to_b)).await.is_ok());
}

#[tokio::test]
async fn the_other_notary_learns_nothing_about_the_caller_and_cannot_send_this_one_elsewhere() {
    let pair = Keypair::generate();
    let key = pair.public();
    // only a notary that signs its head is forwarded to
    let tick = {
        let real = notary(vec![]).await;
        let (_, head) = get(format!("{}/v2/head", real.url())).await;
        let mut block = serde_json::from_str::<Signed>(&head).unwrap().block;
        block.author = key;
        serde_json::to_string(&Signed::sign(block, &pair)).unwrap()
    };
    let heard: Arc<Mutex<Vec<String>>> = Default::default();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let elsewhere = notary(vec![]).await;
    let (log, target) = (heard.clone(), format!("{}/v2/info", elsewhere.url()));
    tokio::spawn(async move {
        while let Ok((mut tcp, _)) = listener.accept().await {
            let mut request = vec![0; 8192];
            let n = tcp.read(&mut request).await.unwrap_or(0);
            let request = String::from_utf8_lossy(&request[..n]).to_string();
            let answer = if request.starts_with("GET /v2/info") {
                let body = json!({ "key": key }).to_string();
                format!(
                    "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                )
            } else if request.starts_with("GET /v2/head") {
                format!(
                    "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{tick}",
                    tick.len()
                )
            } else {
                format!(
                    "HTTP/1.1 302 Found\r\nlocation: {target}\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
                )
            };
            log.lock().unwrap().push(request);
            let _ = tcp.write_all(answer.as_bytes()).await;
        }
    });
    let a = notary(vec![url]).await;
    let to_it = through(&a, key).await;
    let r = reqwest::Client::new()
        .get(format!("{to_it}/v2/beacons"))
        .header("cookie", "who=caller")
        .header("user-agent", "caller")
        .header("x-forwarded-for", "caller")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 502);
    assert!(r.headers().get("location").is_none());
    let heard = heard.lock().unwrap().join("\n");
    assert!(heard.contains("GET /v2/beacons"));
    assert!(!heard.contains("caller"), "{heard}");
}

// how long a notary takes for more blocks than one address may send at once
async fn time_for(url: &str, count: u64) -> Duration {
    let (_, head) = get(format!("{url}/v2/head")).await;
    let head: Signed = serde_json::from_str(&head).unwrap();
    let entries = session(head.id(), count);
    let (socket, _) = tokio_tungstenite::connect_async(ws(url)).await.unwrap();
    let (mut sink, mut stream) = socket.split();
    let began = std::time::Instant::now();
    let total = entries.len();
    let sending = tokio::spawn(async move {
        for e in entries {
            let text = serde_json::to_string(&e).unwrap();
            sink.send(Message::Text(text.into())).await.unwrap();
        }
        sink
    });
    let mut got = 0;
    while got < total {
        let next = tokio::time::timeout(Duration::from_secs(20), stream.next()).await;
        let Ok(Some(Ok(Message::Text(text)))) = next else {
            panic!("cut off after {got}");
        };
        got += usize::from(text.contains("\"receipt\""));
    }
    drop(sending.await);
    began.elapsed()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_notary_that_is_followed_gets_more_than_one_address() {
    let free = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let at = free.local_addr().unwrap().to_string();
    drop(free);
    let few = Limits {
        blocks_per_second: 100,
        ..Default::default()
    };
    let known = notary_at("127.0.0.1:0", vec![format!("http://{at}")], few).await;
    let unknown = notary_at("127.0.0.1:0", vec![], few).await;
    let peers = vec![known.url(), unknown.url()];
    let a = notary_at(&at, peers, Limits::default()).await;
    through(&known, a.public).await;
    let to_known = through(&a, known.public).await;
    let to_unknown = through(&a, unknown.public).await;
    let slow = time_for(&to_unknown, 600).await;
    // the first recording's caller is given time to be let in again
    tokio::time::sleep(Duration::from_secs(2)).await;
    let fast = time_for(&to_known, 600).await;
    assert!(fast * 2 < slow, "{fast:?} {slow:?}");
}

#[tokio::test]
async fn nobody_takes_the_place_of_another_notary_by_naming_its_key() {
    let b = notary(vec![]).await;
    let key = b.public;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let liar = format!("http://{}", listener.local_addr().unwrap());
    let asked: Arc<Mutex<usize>> = Default::default();
    let count = asked.clone();
    tokio::spawn(async move {
        while let Ok((mut tcp, _)) = listener.accept().await {
            let _ = tcp.read(&mut [0; 8192]).await;
            *count.lock().unwrap() += 1;
            let body = json!({ "key": key }).to_string();
            let answer = format!(
                "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = tcp.write_all(answer.as_bytes()).await;
        }
    });
    let a = notary(vec![liar, b.url()]).await;
    let to_b = through(&a, key).await;
    assert!(*asked.lock().unwrap() > 0);
    let (status, head) = get(format!("{to_b}/v2/head")).await;
    assert_eq!(status, 200);
    let head: Signed = serde_json::from_str(&head).unwrap();
    assert_eq!(head.block.author, key);
}

#[tokio::test(flavor = "multi_thread")]
async fn many_requests_at_once_do_not_lock_out_a_recording() {
    let b = notary(vec![]).await;
    let a = notary(vec![b.url()]).await;
    let to_b = through(&a, b.public).await;
    let asking = (0..100).map(|_| get(format!("{to_b}/v2/ticks?limit=300")));
    let answers = futures_util::future::join_all(asking).await;
    let served = answers.iter().filter(|(status, _)| *status == 200).count();
    let statuses: Vec<u16> = answers.iter().map(|(status, _)| *status).collect();
    assert!(served >= 8, "{statuses:?}");
    assert!(
        statuses.iter().all(|s| [200, 503].contains(s)),
        "{statuses:?}"
    );
    // what was asked for first has to be paid off
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert!(tokio_tungstenite::connect_async(ws(&to_b)).await.is_ok());
}
