//! Beacon sources that work, hang, talk nonsense or refuse, side by side.
use alethes_core::*;
use alethes_notary::{Config, DRAND_QUICKNET, Endpoints, spawn};
use axum::Router;
use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::{get, post};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

#[derive(Default)]
struct Origin {
    slot: AtomicU64,
    refused: AtomicU64,
    stamped: AtomicU64,
}

async fn solana(State(o): State<Arc<Origin>>) -> axum::Json<Value> {
    let slot = 484_625_719 + o.slot.fetch_add(6, Ordering::SeqCst);
    // a real blockhash; only the slot moves
    let blockhash = "8btdNCcV7bA4CzFTaWSnViGtKg7Tsdc86yAbpVcRSPJD";
    axum::Json(json!({ "jsonrpc": "2.0", "id": 1, "result": {
        "context": { "slot": slot }, "value": { "blockhash": blockhash, "lastValidBlockHeight": 1 },
    }}))
}

async fn hang() -> &'static str {
    std::future::pending::<()>().await;
    ""
}

async fn refuse(State(o): State<Arc<Origin>>) -> StatusCode {
    o.refused.fetch_add(1, Ordering::SeqCst);
    StatusCode::TOO_MANY_REQUESTS
}

async fn drand() -> axum::Json<Value> {
    axum::Json(
        json!({ "round": 35_048_249u64, "signature": "903015a632dcf26e2ad1d937ed91774a2b9a028b9f7a7325ca76ba7944d89893878189f947f22e2128ccf947cdec6bcd",
        "randomness": "b4e7e49725b57117e5f790840b481cc76ba25856aabf43a6f80d12f82beb9ea5" }),
    )
}

// a block whose hash is too short to be one
async fn short_hash() -> axum::Json<Value> {
    axum::Json(
        json!({ "jsonrpc": "2.0", "id": 1, "result": { "number": "0x10", "hash": "0xabcd" } }),
    )
}

async fn get_json(url: String) -> Value {
    let resp = reqwest::get(url).await.unwrap();
    resp.json().await.unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_source_that_hangs_or_lies_changes_nothing_else() {
    let origin = Arc::new(Origin::default());
    let stub = Router::new()
        .route("/solana", post(solana))
        .route("/hang", post(hang))
        .route("/hang/{*rest}", get(hang))
        .route("/garbage", post(|| async { "<html>not today</html>" }))
        .route("/garbage/{*rest}", get(|| async { "{\"pulse\": 7}" }))
        .route("/short", post(short_hash))
        .route("/busy", post(refuse))
        .route("/drand/{chain}/public/latest", get(drand))
        .with_state(origin.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let at = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, stub).await });

    let conf = |beacons: bool| Config {
        listen: "127.0.0.1:0".parse().unwrap(),
        tick_ms: 25,
        idle_tick_ms: 25,
        data_dir: None,
        peers: vec![],
        beacons,
        sources: Endpoints {
            // the first drand origin is dead, the second answers
            drand: vec![format!("{at}/hang"), format!("{at}/drand")],
            nist: format!("{at}/garbage"),
            bitcoin: format!("{at}/hang"),
            solana: format!("{at}/solana"),
            arbitrum: format!("{at}/hang"),
            base: format!("{at}/short"),
            ethereum: format!("{at}/busy"),
            rfc3161: vec![],
            roughtime: vec![],
            ots: vec![],
        },
        full_sync: false,
        seed: None,
        limits: Default::default(),
        awake_ms: 10_000,
    };
    let quiet = spawn(conf(false)).await.unwrap();
    let n = spawn(conf(true)).await.unwrap();
    tokio::time::sleep(Duration::from_millis(5600)).await;

    let beacons: Vec<Signed> =
        serde_json::from_value(get_json(format!("{}/v2/beacons", n.url())).await).unwrap();
    let mut sources: Vec<String> = beacons
        .iter()
        .map(|b| b.block.beacon_data().unwrap().source)
        .collect();
    sources.sort();
    // only what answered sensibly is there; the dead drand origin did not stop the live one
    assert_eq!(
        sources,
        [format!("drand/{DRAND_QUICKNET}"), "solana".to_string()]
    );
    // what drand signed it with is given out too, for recordings to carry
    let signed = get_json(format!("{}/v2/signatures", n.url())).await;
    let drand = beacons.iter().find(|b| b.block.seq == 35_048_249).unwrap();
    let held = signed.as_object().unwrap();
    assert_eq!(held.keys().collect::<Vec<_>>(), [&drand.id().to_hex()]);

    let newest = beacons.iter().find(|b| b.block.seq > 400_000_000).unwrap();
    assert_eq!(newest.block.beacon_data().unwrap().value.0.len(), 32);

    // every poll of the good source became a beacon block linked by a tick: about one a second
    let ticks = |url: String| async move {
        let v = get_json(format!("{url}/v2/ticks?from=0&limit=1000")).await;
        serde_json::from_value::<Vec<Signed>>(v).unwrap()
    };
    let with = ticks(n.url()).await;
    let linked: Vec<Hash32> = with
        .iter()
        .flat_map(|t| t.block.links_of(rel::BEACON))
        .collect();
    assert!(
        (5..=8).contains(&linked.len()),
        "{} beacons linked",
        linked.len()
    );
    let held = get_json(format!("{}/v2/block/{}", n.url(), linked[1])).await;
    let held: Signed = serde_json::from_value(held).unwrap();
    assert_eq!(held.block.kind, kind::BEACON);
    assert_eq!(held.id(), linked[1]);

    // ticks kept their pace, as they do on a notary with no sources at all
    let pace = |list: &[Signed]| {
        let gaps = list
            .windows(2)
            .map(|w| w[1].block.time_ms - w[0].block.time_ms);
        (list.len(), gaps.max().unwrap())
    };
    let ((count, worst), (plain, _)) = (pace(&with), pace(&ticks(quiet.url()).await));
    assert!(worst < 150, "a tick came {worst} ms after the one before");
    assert!(
        count + 12 >= plain,
        "{count} ticks against {plain} without sources"
    );
    // entropy is the notary's own in every tick, beacon or no beacon
    let entropy: std::collections::HashSet<Hash32> = with
        .iter()
        .map(|t| t.block.tick_data().unwrap().entropy)
        .collect();
    assert_eq!(entropy.len(), with.len());

    // a source that says "too many requests" is asked less and less: at once, then 8 s later, then 16 s after that
    let asked = origin.refused.load(Ordering::SeqCst);
    assert!((1..=2).contains(&asked), "asked {asked} times in 5.6 s");
}

// the digest in a request as `rfc3161_request` writes it
fn asked_for(query: &[u8]) -> Hash32 {
    Hash32(query[24..56].try_into().unwrap())
}

async fn authority(State(o): State<Arc<Origin>>, query: axum::body::Bytes) -> Vec<u8> {
    o.stamped.fetch_add(1, Ordering::SeqCst);
    let token = vectors::unsigned_token(&asked_for(&query), "20231114221320Z");
    vectors::granted(&token)
}

// answers promptly, for a hash nobody asked about
async fn confused(State(o): State<Arc<Origin>>, _query: axum::body::Bytes) -> Vec<u8> {
    o.stamped.fetch_add(1, Ordering::SeqCst);
    let token = vectors::unsigned_token(&h(b"something else"), "20231114221320Z");
    vectors::granted(&token)
}

async fn calendar(State(o): State<Arc<Origin>>, digest: axum::body::Bytes) -> Vec<u8> {
    o.stamped.fetch_add(1, Ordering::SeqCst);
    assert_eq!(
        digest.len(),
        32,
        "a calendar is sent the digest and nothing else"
    );
    b"pending attestation".to_vec()
}

async fn roughtime_server(socket: tokio::net::UdpSocket, o: Arc<Origin>) {
    let mut packet = vec![0u8; 2048];
    loop {
        let Ok((n, from)) = socket.recv_from(&mut packet).await else {
            return;
        };
        o.stamped.fetch_add(1, Ordering::SeqCst);
        assert_eq!(n, 1024);
        let nonce = &packet[40..72];
        let root = timestamp::roughtime_leaf(nonce);
        let signed = timestamp::roughtime_map(&[
            (b"RADI", &1u32.to_le_bytes()),
            (b"MIDP", &1_700_000_000u64.to_le_bytes()),
            (b"ROOT", &root),
        ]);
        let answer = timestamp::roughtime_map(&[
            (b"SIG\0", &[0; 64]),
            (b"PATH", &[]),
            (b"SREP", &signed),
            (b"INDX", &[0; 4]),
        ]);
        let _ = socket
            .send_to(&timestamp::roughtime_frame(&answer), from)
            .await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn timestamp_services_are_asked_about_ticks_only_while_someone_records() {
    let origin = Arc::new(Origin::default());
    let stub = Router::new()
        .route("/tsa", post(authority))
        .route("/confused", post(confused))
        .route("/hang", post(hang))
        .route("/calendar/digest", post(calendar))
        .with_state(origin.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let at = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, stub).await });
    let udp = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let rough = udp.local_addr().unwrap().to_string();
    tokio::spawn(roughtime_server(udp, origin.clone()));

    let nowhere = format!("{at}/nowhere");
    let n = spawn(Config {
        listen: "127.0.0.1:0".parse().unwrap(),
        tick_ms: 25,
        idle_tick_ms: 25,
        data_dir: None,
        peers: vec![],
        beacons: true,
        sources: Endpoints {
            drand: vec![],
            nist: nowhere.clone(),
            bitcoin: nowhere.clone(),
            solana: nowhere.clone(),
            arbitrum: nowhere.clone(),
            base: nowhere.clone(),
            ethereum: nowhere,
            rfc3161: vec![
                format!("{at}/hang"),
                format!("{at}/confused"),
                format!("{at}/tsa"),
            ],
            roughtime: vec![rough],
            ots: vec![format!("{at}/calendar")],
        },
        full_sync: false,
        seed: None,
        limits: Default::default(),
        awake_ms: 10_000,
    })
    .await
    .unwrap();

    // nobody is recording: nothing is sent to anyone
    tokio::time::sleep(Duration::from_millis(1200)).await;
    assert_eq!(origin.stamped.load(Ordering::SeqCst), 0);

    let head: Signed =
        serde_json::from_value(get_json(format!("{}/v2/head", n.url())).await).unwrap();
    let key = Keypair::generate();
    let data = OpenData {
        version: VERSION,
        mode: MODE_DIRECT,
        emitters: EMIT_SCREEN,
        slot_ms: 33,
        segment_ms: 33,
        nonce: h(b"a recording"),
        device: "test".into(),
    };
    let open = Signed::sign(
        Block::open(key.public(), now_ms(), &[head.id()], &data),
        &key,
    );
    let sent = reqwest::Client::new()
        .post(format!("{}/v2/entry", n.url()))
        .json(&open)
        .send()
        .await
        .unwrap();
    assert!(sent.status().is_success());
    tokio::time::sleep(Duration::from_millis(2500)).await;

    let v = get_json(format!("{}/v2/ticks?from=0&limit=1000", n.url())).await;
    let ticks: Vec<Signed> = serde_json::from_value(v).unwrap();
    let mut by_kind: std::collections::BTreeMap<String, usize> = Default::default();
    for (at_tick, id) in ticks
        .iter()
        .flat_map(|t| t.block.links_of(rel::BEACON).map(move |id| (t, id)))
    {
        let held = get_json(format!("{}/v2/block/{id}", n.url())).await;
        let b: Signed = serde_json::from_value(held).unwrap();
        b.check().unwrap();
        let d = b.block.beacon_data().unwrap();
        // it names a tick of this notary, older than the tick that links it
        let covered = b.block.link(rel::TICK).unwrap();
        let tick = ticks.iter().find(|t| t.id() == covered).unwrap();
        assert!(tick.block.seq < at_tick.block.seq);
        assert!(
            tick.block.seq >= head.block.seq,
            "only ticks made while recording"
        );
        if let Some(stamp) = timestamp::read(&d.source, &d.value.0).unwrap() {
            assert_eq!(stamp.covers, covered.0);
            assert_eq!(stamp.time_ms, b.block.seq);
        }
        *by_kind.entry(d.source).or_default() += 1;
    }
    // one answer each in this time; the confused authority's was thrown away, the dead one waited for
    let want = [
        ("ots/127.0.0.1".to_string(), 1),
        ("rfc3161/127.0.0.1".to_string(), 1),
        ("roughtime/127.0.0.1".to_string(), 1),
    ];
    assert_eq!(by_kind.into_iter().collect::<Vec<_>>(), want);
    assert_eq!(origin.stamped.load(Ordering::SeqCst), 4);
}

#[tokio::test(flavor = "multi_thread")]
async fn ticks_slow_down_again_even_while_somebody_only_listens() {
    let n = spawn(Config {
        listen: "127.0.0.1:0".parse().unwrap(),
        tick_ms: 5,
        idle_tick_ms: 1000,
        data_dir: None,
        peers: vec![],
        beacons: false,
        sources: Endpoints::default(),
        full_sync: false,
        seed: None,
        limits: Default::default(),
        awake_ms: 800,
    })
    .await
    .unwrap();
    let url = n.url();
    let head = async || -> u64 {
        get_json(format!("{url}/v2/info")).await["head_seq"]
            .as_u64()
            .unwrap()
    };
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(head().await <= 1, "an idle notary ticks once a second");
    let asked = now_ms();
    let live = format!("{}/v2/live", url.replacen("http", "ws", 1));
    let (mut socket, _) = tokio_tungstenite::connect_async(live.as_str())
        .await
        .unwrap();
    // the first tick a client gets was made for it, not left over from the idle second
    let first = futures_util::StreamExt::next(&mut socket).await;
    let first = first.unwrap().unwrap().into_text().unwrap();
    let event: Value = serde_json::from_str(first.as_str()).unwrap();
    let tick: Signed = serde_json::from_value(event["tick"].clone()).unwrap();
    assert!(tick.block.time_ms + 50 >= asked, "the first tick is old");
    let before = head().await;
    tokio::time::sleep(Duration::from_millis(400)).await;
    let during = head().await - before;
    assert!(during >= 40, "only {during} ticks in 400 ms");
    // still connected, but it has sent nothing
    tokio::time::sleep(Duration::from_millis(700)).await;
    let after = head().await;
    tokio::time::sleep(Duration::from_millis(400)).await;
    assert!(head().await - after <= 1, "it slows down again");
    drop(socket);
    // whoever only reads does not speed it up at all
    let _stream = reqwest::get(format!("{url}/v2/stream")).await.unwrap();
    let before = head().await;
    tokio::time::sleep(Duration::from_millis(400)).await;
    assert!(head().await - before <= 1);
}
