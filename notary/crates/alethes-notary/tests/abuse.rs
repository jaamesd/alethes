//! A notary is no place to store things, and one sender cannot take it over.
use alethes_core::*;
use alethes_notary::{Config, Handle, Limits, spawn};
use futures_util::{SinkExt, StreamExt};
use serde_json::Value;
use std::path::PathBuf;
use std::time::{Duration, Instant};
use tokio_tungstenite::tungstenite::Message;

async fn notary(data_dir: Option<PathBuf>, blocks_per_second: u32) -> Handle {
    let config = Config {
        listen: "127.0.0.1:0".parse().unwrap(),
        tick_ms: 10,
        idle_tick_ms: 10,
        data_dir,
        peers: vec![],
        beacons: false,
        sources: Default::default(),
        full_sync: false,
        seed: None,
        limits: Limits {
            blocks_per_second,
            ..Default::default()
        },
        awake_ms: 10_000,
    };
    spawn(config).await.unwrap()
}

async fn get(url: String) -> (u16, String) {
    let r = reqwest::get(url).await.unwrap();
    (r.status().as_u16(), r.text().await.unwrap())
}

// a session whose every hash spells out `text`
fn smuggle(text: &str, commits: u64) -> Vec<Entry> {
    let key = Keypair::generate();
    let word = |n: u64| {
        let mut w = [b'.'; 32];
        let said = format!("{text}{n}");
        w[..said.len()].copy_from_slice(said.as_bytes());
        Hash32(w)
    };
    (0..=commits)
        .map(|seq| Entry::sign(&key, seq, word(seq)))
        .collect()
}

type Socket =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

async fn live(n: &Handle) -> Socket {
    line(n, "").await
}

async fn line(n: &Handle, query: &str) -> Socket {
    let url = format!("{}/v2/live{query}", n.url().replacen("http", "ws", 1));
    tokio_tungstenite::connect_async(url).await.unwrap().0
}

async fn receipts(socket: &mut Socket, count: usize) -> Vec<Signed> {
    let mut out = vec![];
    while out.len() < count {
        let Some(Ok(Message::Text(text))) = socket.next().await else {
            panic!("cut off after {}", out.len());
        };
        let mut v: Value = serde_json::from_str(text.as_str()).unwrap();
        assert!(v.get("error").is_none(), "{v}");
        if v.get("receipt").is_some() {
            out.push(serde_json::from_value(v["receipt"].take()).unwrap());
        }
    }
    out
}

#[tokio::test(flavor = "multi_thread")]
async fn a_second_line_takes_over_and_brings_few_ticks() {
    let n = notary(None, 100_000).await;
    let (mut first, mut second) = (line(&n, "").await, line(&n, "?every=200").await);
    let entries = smuggle("two lines ", 40);
    let send = |e: &Entry| Message::Text(serde_json::to_string(e).unwrap().into());
    for e in &entries[..30] {
        first.send(send(e)).await.unwrap();
    }
    let told = receipts(&mut first, 30).await;
    // it goes on from before what the first line had brought, and gets the same receipts for that
    for e in &entries[20..] {
        second.send(send(e)).await.unwrap();
    }
    let again = receipts(&mut second, 21).await;
    assert_eq!(again[..10], told[20..]);

    let ticks = async |s: &mut Socket| {
        let (until, mut n) = (Instant::now() + Duration::from_secs(1), 0);
        while let Ok(Some(Ok(m))) = tokio::time::timeout_at(until.into(), s.next()).await {
            n += m.to_text().unwrap().starts_with(r#"{"blocks""#) as usize
                + m.to_text().unwrap().starts_with(r#"{"tick""#) as usize;
        }
        n
    };
    let (many, few) = tokio::join!(ticks(&mut first), ticks(&mut second));
    assert!(many > 20 && (2..=8).contains(&few), "{many} and {few}");
}

#[tokio::test(flavor = "multi_thread")]
async fn nothing_a_sender_chose_is_kept_or_published() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("abuse-{}", Hash32(rand::random()).short()));
    let n = notary(Some(dir.clone()), 1000).await;
    let blocks = smuggle("contraband", 20);
    let mut socket = live(&n).await;
    for b in &blocks {
        let line = serde_json::to_string(b).unwrap();
        socket.send(Message::Text(line.into())).await.unwrap();
    }
    let given = receipts(&mut socket, blocks.len()).await;
    tokio::time::sleep(Duration::from_millis(100)).await;

    // the receipts prove what they are for, and only their ids are public
    let (_, page) = get(format!("{}/v2/leaves?from=0&limit=1000", n.url())).await;
    let mut said = page.clone();
    said += &get(format!("{}/v2/ticks?from=0&limit=1000", n.url()))
        .await
        .1;
    for (b, r) in blocks.iter().zip(&given) {
        assert_eq!(r.block.link(rel::ENTRY), Some(b.id()));
        assert_eq!(r.block.data.len(), 32, "no salt");
        assert!(page.contains(&r.id().to_hex()));
        for id in [b.id(), r.id()] {
            for path in ["block", "entry", "session"] {
                let (status, body) = get(format!("{}/v2/{path}/{id}", n.url())).await;
                assert_eq!(status, 404, "{path}: {body}");
            }
        }
    }
    drop(n);
    tokio::time::sleep(Duration::from_millis(100)).await;
    let mut files = said.into_bytes();
    for f in std::fs::read_dir(&dir).unwrap() {
        files.extend(std::fs::read(f.unwrap().path()).unwrap());
    }
    let mut chosen = vec![b"contraband".to_vec()];
    for b in &blocks {
        chosen.extend([b.id().0, b.author.0, b.hash.0].map(|w| w.to_vec()));
        chosen.push(b.sig.0.to_vec());
    }
    for raw in chosen {
        for c in [hex::encode(&raw).into_bytes(), raw] {
            let there = files.windows(c.len()).any(|w| w == c);
            assert!(!there, "{} is still there", String::from_utf8_lossy(&c));
        }
    }

    // after a restart the same blocks still get the same receipts, and the session goes on
    let back = notary(Some(dir.clone()), 1000).await;
    let mut socket = live(&back).await;
    for b in &blocks {
        let line = serde_json::to_string(b).unwrap();
        socket.send(Message::Text(line.into())).await.unwrap();
    }
    assert_eq!(receipts(&mut socket, blocks.len()).await, given);
    drop(back);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_flood_of_blocks_is_slowed_and_nobody_else_notices() {
    let n = notary(None, 100).await;
    // 4 seconds' worth at once, less the open, then 100 a second
    let blocks = smuggle("flood", 600);
    let (mut sink, mut stream) = live(&n).await.split();
    let began = Instant::now();
    let count = blocks.len();
    tokio::spawn(async move {
        for b in blocks {
            let line = serde_json::to_string(&b).unwrap();
            let _ = sink.send(Message::Text(line.into())).await;
        }
        std::future::pending::<()>().await;
    });
    let (mut got, mut last, mut worst) = (0, Instant::now(), Duration::ZERO);
    while got < count {
        let Some(Ok(Message::Text(text))) = stream.next().await else {
            panic!("cut off after {got}");
        };
        got += usize::from(text.contains("\"receipt\""));
        if text.starts_with("{\"blocks\"") {
            worst = worst.max(last.elapsed());
            last = Instant::now();
        }
    }
    let took = began.elapsed().as_secs_f64();
    assert!((2.2..3.6).contains(&took), "took {took:.2} s");
    // a build that is not optimized is slow by itself
    let late = if cfg!(debug_assertions) { 600 } else { 150 };
    assert!(
        worst < Duration::from_millis(late),
        "a tick came {worst:?} late"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn an_oversized_message_ends_the_connection() {
    let n = notary(None, 1000).await;
    let mut socket = live(&n).await;
    let big = "x".repeat(200_000);
    let _ = socket.send(Message::Text(big.clone().into())).await;
    let ended = async {
        while let Some(Ok(m)) = socket.next().await {
            if matches!(m, Message::Close(_)) {
                break;
            }
        }
    };
    tokio::time::timeout(Duration::from_secs(2), ended)
        .await
        .expect("still open");
    let c = reqwest::Client::new();
    let sent = c
        .post(format!("{}/v2/entry", n.url()))
        .header("content-type", "application/json")
        .body(big);
    assert_eq!(sent.send().await.unwrap().status().as_u16(), 413);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_flood_of_requests_is_slowed_and_told_to_come_back() {
    let n = notary(None, 100).await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    // 21 of the address's rate each: four seconds' worth at once and four more of waiting
    let url = format!("{}/v2/ticks?from=0&limit=1000", n.url());
    let began = Instant::now();
    let c = reqwest::Client::new();
    let ask = async || c.get(&url).send().await.unwrap().status().as_u16();
    let all = futures_util::future::join_all((0..100).map(|_| ask())).await;
    let served = all.iter().filter(|status| **status == 200).count();
    let later = all.iter().filter(|status| **status == 503).count();
    assert_eq!(served + later, 100);
    assert!((30..=60).contains(&served), "{served} served");
    assert!(began.elapsed() < Duration::from_secs(6));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_notary_that_stops_takes_nothing_more_over_plain_http() {
    let n = notary(None, 1000).await;
    let blocks = smuggle("late", 1);
    let c = reqwest::Client::new();
    let send = |b: Entry| c.post(format!("{}/v2/entry", n.url())).json(&b).send();
    assert_eq!(send(blocks[0].clone()).await.unwrap().status(), 200);
    n.shutdown().await;
    assert_eq!(send(blocks[1].clone()).await.unwrap().status(), 503);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_known_block_with_a_bad_signature_gets_no_receipt() {
    let n = notary(None, 1000).await;
    let open = smuggle("copy", 0).remove(0);
    let c = reqwest::Client::new();
    let send = |b: Entry| c.post(format!("{}/v2/entry", n.url())).json(&b).send();
    assert_eq!(send(open.clone()).await.unwrap().status(), 200);
    let mut copy = open.clone();
    copy.sig.0[7] ^= 1;
    assert_eq!(send(copy).await.unwrap().status(), 400);
    assert_eq!(send(open).await.unwrap().status(), 200);
}

async fn notary_with(limits: Limits, data_dir: Option<PathBuf>) -> Handle {
    let config = Config {
        listen: "127.0.0.1:0".parse().unwrap(),
        tick_ms: 10,
        idle_tick_ms: 500,
        data_dir,
        peers: vec![],
        beacons: false,
        sources: Default::default(),
        full_sync: false,
        seed: None,
        limits,
        awake_ms: 1000,
    };
    spawn(config).await.unwrap()
}

async fn post(c: &reqwest::Client, n: &Handle, b: &Entry) -> (u16, String) {
    let sent = c.post(format!("{}/v2/entry", n.url()));
    let r = sent.json(b).send().await.unwrap();
    (r.status().as_u16(), r.text().await.unwrap())
}

async fn refused_live(n: &Handle) -> bool {
    let url = format!("{}/v2/live", n.url().replacen("http", "ws", 1));
    tokio_tungstenite::connect_async(url).await.is_err()
}

#[tokio::test(flavor = "multi_thread")]
async fn one_address_cannot_take_all_connections() {
    use tokio::io::AsyncReadExt;
    let n = notary(None, 1000).await;
    let mut held = vec![];
    for _ in 0..200 {
        held.push(tokio::net::TcpStream::connect(n.addr).await.unwrap());
    }
    tokio::time::sleep(Duration::from_millis(200)).await;
    let mut open = 0;
    for c in &mut held {
        let mut one = [0];
        let said = tokio::time::timeout(Duration::from_millis(5), c.read(&mut one)).await;
        open += usize::from(said.is_err());
    }
    assert_eq!(open, 128);
    drop(held);
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(get(format!("{}/v2/head", n.url())).await.0, 200);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_notary_without_room_takes_nothing_new_and_still_answers() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("full-{}", Hash32(rand::random()).short()));
    let limits = Limits {
        keep_free: u64::MAX,
        ..Default::default()
    };
    let c = reqwest::Client::new();
    let n = notary_with(limits, Some(dir.clone())).await;
    let blocks = smuggle("full", 1);
    let (status, why) = post(&c, &n, &blocks[0]).await;
    assert_eq!(status, 503, "{why}");
    assert!(why.contains("no room"), "{why}");
    assert!(refused_live(&n).await);
    let before: Signed =
        serde_json::from_str(&get(format!("{}/v2/head", n.url())).await.1).unwrap();
    tokio::time::sleep(Duration::from_millis(1100)).await;
    let after: Signed = serde_json::from_str(&get(format!("{}/v2/head", n.url())).await.1).unwrap();
    // the chain goes on, and nobody could make it hurry
    let ticks = after.block.seq - before.block.seq;
    assert!((1..=4).contains(&ticks), "{ticks}");
    drop(n);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread")]
async fn who_used_up_its_share_of_the_log_is_turned_away_and_may_still_read() {
    // keeping ticks coming for a second takes 11 kB, and a block 33 bytes
    let limits = Limits {
        bytes_per_day: 40_000,
        ..Default::default()
    };
    let c = reqwest::Client::new();
    let n = notary_with(limits, None).await;
    let blocks = smuggle("a lot", 400);
    let mut taken = 0;
    let mut why = String::new();
    for b in &blocks {
        let (status, said) = post(&c, &n, b).await;
        if status != 200 {
            why = said;
            assert_eq!(status, 503);
            break;
        }
        taken += 1;
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!((20..400).contains(&taken), "{taken} blocks taken");
    assert!(why.contains("share"), "{why}");
    // what it already has a receipt for is still answered
    assert_eq!(post(&c, &n, &blocks[taken - 1]).await.0, 200);
    assert!(refused_live(&n).await);
    let other = smuggle("again", 0);
    assert_eq!(post(&c, &n, &other[0]).await.0, 503);
    assert_eq!(get(format!("{}/v2/leaves", n.url())).await.0, 200);
}
