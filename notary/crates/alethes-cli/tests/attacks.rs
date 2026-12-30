use alethes_cli::notary::post;
use alethes_cli::{Attack, RunCfg, online, run};
use alethes_core::verify::{Policy, Report, verify};
use alethes_core::*;
use alethes_notary::{Config, Handle, spawn};
use futures_util::{SinkExt, StreamExt};
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::time::Duration;
use tokio_tungstenite::tungstenite::Message;

mod proxy;

async fn notary(peers: Vec<String>) -> Handle {
    seeded(peers, None).await
}

async fn seeded(peers: Vec<String>, seed: Option<[u8; 32]>) -> Handle {
    spawn(Config {
        listen: "127.0.0.1:0".parse().unwrap(),
        tick_ms: 50,
        idle_tick_ms: 50,
        data_dir: None,
        peers,
        beacons: false,
        sources: Default::default(),
        full_sync: false,
        seed,
        limits: Default::default(),
        awake_ms: 10_000,
    })
    .await
    .unwrap()
}

fn policy(ns: &[&Handle]) -> Policy {
    Policy {
        trusted: ns.iter().map(|n| n.public).collect(),
        min_notaries: ns.len(),
        max_window_ms: 1200,
        max_receipt_age_ms: 1000,
        min_slot_ms: MIN_SLOT_MS,
        min_segment_ms: MIN_SEGMENT_MS,
        max_gap_ms: 0,
        disowned: vec![],
    }
}

fn cfg(ns: &[&Handle], attack: Option<Attack>, name: &str) -> RunCfg {
    let out = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("{name}-{}", Hash32(rand::random()).short()));
    RunCfg {
        notaries: ns.iter().map(|n| n.url()).collect(),
        segments: 6,
        segment_ms: 300,
        slot_ms: 100,
        mode: MODE_REFLECTED,
        emitters: EMIT_SCREEN | EMIT_QR,
        beacons: false,
        attack,
        attack_ms: 2000,
        live: true,
        max_receipt_age_ms: 1000,
        render: None,
        out,
    }
}

fn windows(r: &Report) -> (i64, i64) {
    let w: Vec<i64> = r.slots.iter().filter_map(|s| s.window_ms).collect();
    (*w.iter().min().unwrap(), *w.iter().max().unwrap())
}

fn by(m: &bundle::Manifest, k: u8, author: Hash32) -> usize {
    let of = |s: &&Signed| s.block.kind == k && s.block.author == author;
    m.blocks.iter().filter(of).count()
}

fn count(m: &bundle::Manifest, k: u8) -> usize {
    m.blocks.iter().filter(|s| s.block.kind == k).count()
}

#[tokio::test(flavor = "multi_thread")]
async fn honest_session_verifies_against_two_notaries() {
    let a = notary(vec![]).await;
    let b = notary(vec![a.url()]).await;
    let c = cfg(&[&a, &b], None, "honest");
    let o = run(&c).await.unwrap();
    let report = verify(&o.manifest, Some(&c.out.join("parts")), &policy(&[&a, &b]));
    assert!(report.ok, "{:#?}", report.checks);
    assert_eq!(report.segments.len(), 6);
    // slots run on their own 100 ms timer under 300 ms segments: three a segment, give or take
    let n = report.slots.len() as u64;
    assert!((16..=19).contains(&n), "{n} slots");
    assert!(report.segments.iter().all(|s| s.notaries == 2));
    let order: Vec<u64> = report.slots.iter().map(|s| s.index).collect();
    assert_eq!(order, (0..n).collect::<Vec<u64>>());
    assert!(
        report
            .slots
            .iter()
            .all(|s| s.epoch == s.index - s.index % 2)
    );
    assert_eq!(
        report.segments.iter().map(|g| g.slots as u64).sum::<u64>(),
        n
    );

    // what was written is what was returned, and it survives the strict decoder
    let loaded = bundle::Manifest::load(&c.out).unwrap();
    assert_eq!(loaded.blocks, o.manifest.blocks);
    assert_eq!(loaded.head, o.manifest.head);

    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    let urls = vec![(a.url(), a.public), (b.url(), b.public)];
    let online = online::checks(&alethes_cli::http(), &o.manifest, &urls).await;
    assert!(online.iter().all(|c| c.ok), "{online:#?}");
    // b follows a, and a follows nobody
    let links = online.iter().find(|c| c.name == "online.links").unwrap();
    assert_eq!(links.detail, "1 checked");
    assert_eq!(online.len(), 3);
}

#[tokio::test(flavor = "multi_thread")]
async fn peered_notaries_link_each_other() {
    let a = notary(vec![]).await;
    let b = notary(vec![a.url()]).await;
    tokio::time::sleep(std::time::Duration::from_millis(1500)).await;
    let c = alethes_cli::http();
    let ticks: Vec<Signed> = c
        .get(format!("{}/v2/ticks?from=0&limit=1000", b.url()))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let linked: Vec<Hash32> = ticks
        .iter()
        .flat_map(|t| t.block.links_of(rel::TICK))
        .collect();
    assert!(!linked.is_empty(), "b never linked a's head");
    let held: Signed = c
        .get(format!("{}/v2/block/{}", b.url(), linked[0]))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(held.id(), linked[0]);
    assert_eq!(held.block.author, a.public);
    held.check().unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn untrusted_notary_is_rejected() {
    let a = notary(vec![]).await;
    let c = cfg(&[&a], None, "untrusted");
    let o = run(&c).await.unwrap();
    let mut p = policy(&[&a]);
    p.trusted = vec![Keypair::generate().public()];
    let report = verify(&o.manifest, Some(&c.out.join("parts")), &p);
    assert!(report.failed().contains(&"ticks") && report.failed().contains(&"receipts"));
    assert!(report.failed().contains(&"receipts.coverage"));
}

#[tokio::test(flavor = "multi_thread")]
async fn every_attack_is_caught_by_its_check() {
    let a = notary(vec![]).await;
    let ns = [&a];
    let jobs = Attack::ALL.map(|attack| {
        let c = cfg(&ns, Some(attack), &format!("{attack:?}"));
        let p = policy(&ns);
        async move {
            let o = run(&c).await.unwrap();
            let report = verify(&o.manifest, Some(&c.out.join("parts")), &p);
            (attack, report.failed(), o.notes)
        }
    });
    for (attack, failed, notes) in futures_util::future::join_all(jobs).await {
        assert!(
            failed.contains(&attack.caught_by()),
            "{attack:?} slipped past {}: failed {failed:?}",
            attack.caught_by()
        );
        if attack == Attack::Coast {
            assert_eq!(failed, ["slots.cadence"]);
        }
        if attack == Attack::Fork {
            assert!(
                notes
                    .iter()
                    .any(|n| n.contains("refused the forked commit: 409")),
                "{notes:?}"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn notary_refuses_what_does_not_extend_a_chain() {
    let a = notary(vec![]).await;
    let c = alethes_cli::http();
    let n = alethes_cli::Notary::connect(&c, &a.url(), false)
        .await
        .unwrap();
    let tick = n.newest().unwrap().id();
    let (url, pk) = (a.url(), a.public);
    let send = |entry: Signed| {
        let c = c.clone();
        let url = url.clone();
        async move { post(&c, &url, &pk, &entry).await }
    };
    let key = Keypair::generate();
    let data = OpenData {
        version: VERSION,
        mode: MODE_DIRECT,
        emitters: EMIT_SCREEN,
        slot_ms: 500,
        segment_ms: 1000,
        nonce: Hash32(rand::random()),
        device: "test".into(),
    };
    let open = Signed::sign(Block::open(key.public(), now_ms(), &[tick], &data), &key);
    let sid = open.id();
    let first = send(open.clone()).await.unwrap();
    assert_eq!(
        send(open.clone()).await.unwrap(),
        first,
        "same block, same receipt"
    );

    let refused = |r: anyhow::Result<Signed>| r.unwrap_err().to_string();

    // an open whose two links are out of order never reaches the chain rules
    let mut unsorted = Block::open(Keypair::generate().public(), 0, &[tick, sid], &data);
    unsorted.links.reverse();
    let body = serde_json::json!({ "block": unsorted, "sig": first.sig });
    let resp = c
        .post(format!("{}/v2/entry", a.url()))
        .json(&body)
        .send()
        .await
        .unwrap();
    assert!(resp.status().is_client_error(), "{}", resp.status());
    let other = Block::open(key.public(), now_ms() + 1, &[tick], &data);
    assert!(refused(send(Signed::sign(other, &key)).await).starts_with("409"));

    let slot = Block::slot(
        key.public(),
        0,
        now_ms(),
        sid,
        vec![Link::to(rel::TICK, tick)],
    );
    let commit = |seq: u64, prev: Hash32, t: u64| {
        Block::commit(key.public(), seq, now_ms(), prev, sid, &[slot.id()], &[], t)
    };
    let stranger = Keypair::generate();
    let forged = Signed::sign(commit(1, sid, 0), &stranger);
    assert!(refused(send(forged).await).starts_with("400"));
    assert!(refused(send(Signed::bare(slot.clone())).await).starts_with("400"));
    assert!(refused(send(Signed::sign(commit(2, sid, 0), &key)).await).starts_with("409"));
    let c1 = Signed::sign(commit(1, sid, 0), &key);
    send(c1.clone()).await.unwrap();
    assert!(refused(send(Signed::sign(commit(1, sid, 1), &key)).await).starts_with("409"));
    let elsewhere = Block::commit(key.public(), 1, 0, sid, Hash32([5; 32]), &[], &[], 0);
    assert!(refused(send(Signed::sign(elsewhere, &key)).await).starts_with("404"));
    let close = Signed::sign(Block::close(key.public(), 2, now_ms(), c1.id(), sid), &key);
    send(close).await.unwrap();
    assert!(refused(send(Signed::sign(commit(2, c1.id(), 0), &key)).await).starts_with("409"));
}

#[tokio::test(flavor = "multi_thread")]
async fn notary_log_survives_restart() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("nlog-{}", Hash32(rand::random()).short()));
    let conf = || Config {
        listen: "127.0.0.1:0".parse().unwrap(),
        tick_ms: 50,
        idle_tick_ms: 50,
        data_dir: Some(dir.clone()),
        peers: vec![],
        beacons: false,
        sources: Default::default(),
        full_sync: false,
        seed: None,
        limits: Default::default(),
        awake_ms: 10_000,
    };
    let a = spawn(conf()).await.unwrap();
    let c = cfg(&[&a], None, "restart");
    let o = run(&c).await.unwrap();
    let pk = a.public;
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    drop(a);
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;

    let b = spawn(conf()).await.unwrap();
    assert_eq!(b.public, pk, "key must persist");
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    let online = online::checks(&alethes_cli::http(), &o.manifest, &[(b.url(), pk)]).await;
    assert!(online.iter().all(|c| c.ok), "{online:#?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn session_survives_losing_a_notary() {
    let a = notary(vec![]).await;
    let b = notary(vec![]).await;
    let mut c = cfg(&[&a, &b], None, "degraded");
    c.segments = 14;
    let both = policy(&[&a, &b]);
    let either = Policy {
        min_notaries: 1,
        ..both.clone()
    };
    tokio::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(700)).await;
        drop(b);
    });
    let o = run(&c).await.unwrap();
    assert_eq!(count(&o.manifest, kind::COMMIT), 14);
    let parts = c.out.join("parts");
    let lenient = verify(&o.manifest, Some(&parts), &either);
    assert!(lenient.ok, "{:#?}", lenient.checks);
    assert!(
        !verify(&o.manifest, Some(&parts), &both).ok,
        "two-of-two must not pass with one notary gone"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn commits_do_not_wait_for_slots() {
    let a = notary(vec![]).await;
    // segments shorter than a slot: most commits link no slot at all
    let mut c = cfg(&[&a], None, "decoupled");
    c.slot_ms = 300;
    c.segment_ms = 100;
    c.segments = 12;
    let started = std::time::Instant::now();
    let o = run(&c).await.unwrap();
    assert!(
        started.elapsed() < std::time::Duration::from_millis(2500),
        "commits ran late"
    );
    let report = verify(&o.manifest, Some(&c.out.join("parts")), &policy(&[&a]));
    assert!(report.ok, "{:#?}", report.checks);
    let per_commit: Vec<usize> = report.segments.iter().map(|g| g.slots).collect();
    assert_eq!(per_commit.len(), 12);
    assert_eq!(per_commit.iter().sum::<usize>(), 4, "{per_commit:?}");
    assert!(per_commit.iter().all(|n| *n <= 1), "{per_commit:?}");
    // the window is the slot's tick age plus one segment and a round trip, not a whole slot
    let worst = report
        .slots
        .iter()
        .filter_map(|s| s.window_ms)
        .max()
        .unwrap();
    assert!(worst < 300, "window {worst} ms");
}

#[tokio::test(flavor = "multi_thread")]
async fn recorder_runs_at_the_fastest_cadence_and_refuses_faster() {
    let a = notary(vec![]).await;
    let mut c = cfg(&[&a], None, "fastest");
    c.slot_ms = MIN_SLOT_MS - 1;
    assert!(run(&c).await.is_err());
    c.slot_ms = MIN_SLOT_MS;
    c.segment_ms = MIN_SEGMENT_MS - 1;
    assert!(run(&c).await.is_err());
    c.segment_ms = MIN_SEGMENT_MS;
    c.segments = 60;
    let o = run(&c).await.unwrap();
    let parts = c.out.join("parts");
    let report = verify(&o.manifest, Some(&parts), &policy(&[&a]));
    assert!(report.ok, "{:#?}", report.checks);
    assert_eq!(report.segments.len(), 60);
    let n = report.slots.len() as u64;
    let due = 60 * MIN_SEGMENT_MS as u64 / MIN_SLOT_MS as u64;
    assert!((due - 4..=due + 4).contains(&n), "{n} slots, {due} due");
    // a colour outlasts a flash, the lower one half of that behind
    let whole = 200u64.div_ceil(MIN_SLOT_MS as u64);
    let half = whole / 2;
    assert!(
        report
            .slots
            .iter()
            .all(|s| s.epoch as u64 == s.index as u64 / whole * whole)
    );
    assert!(report.slots.iter().all(|s| s.symbol == (s.index % 2) as u8));
    let late = |s: &verify::SlotReport| {
        let k = s.index as u64;
        k < half || s.epoch2 as u64 == (k - half) / whole * whole + half
    };
    assert!(report.slots.iter().all(|s| late(s)));

    let slower = Policy {
        min_slot_ms: 50,
        ..policy(&[&a])
    };
    assert_eq!(
        verify(&o.manifest, Some(&parts), &slower).failed(),
        ["open"]
    );
    let longer = Policy {
        min_segment_ms: 100,
        ..policy(&[&a])
    };
    assert_eq!(
        verify(&o.manifest, Some(&parts), &longer).failed(),
        ["open"]
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn session_verifies_over_plain_http() {
    let a = notary(vec![]).await;
    let b = notary(vec![]).await;
    let mut c = cfg(&[&a, &b], None, "http");
    c.live = false;
    let o = run(&c).await.unwrap();
    let report = verify(&o.manifest, Some(&c.out.join("parts")), &policy(&[&a, &b]));
    assert!(report.ok, "{:#?}", report.checks);
    assert_eq!(by(&o.manifest, kind::RECEIPT, a.public), 8);
    assert_eq!(by(&o.manifest, kind::RECEIPT, b.public), 8);
}

type Socket =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

async fn live_socket(n: &Handle) -> Socket {
    let url = format!("ws://{}/v2/live", n.addr);
    tokio_tungstenite::connect_async(url).await.unwrap().0
}

// a session of `count` commits, none linking a slot, ready to be sent in order
fn chain(tick: Hash32, count: u64) -> Vec<Signed> {
    let key = Keypair::generate();
    let data = OpenData {
        version: VERSION,
        mode: MODE_DIRECT,
        emitters: EMIT_SCREEN,
        slot_ms: 500,
        segment_ms: 1000,
        nonce: Hash32(rand::random()),
        device: "test".into(),
    };
    let open = Signed::sign(Block::open(key.public(), now_ms(), &[tick], &data), &key);
    let sid = open.id();
    let mut blocks = vec![open];
    for seq in 1..=count {
        let prev = blocks.last().unwrap().id();
        let commit = Block::commit(key.public(), seq, now_ms(), prev, sid, &[], &[], 0);
        blocks.push(Signed::sign(commit, &key));
    }
    blocks
}

async fn text(socket: &mut Socket) -> serde_json::Value {
    loop {
        let msg = tokio::time::timeout(Duration::from_secs(5), socket.next())
            .await
            .expect("the notary went quiet")
            .expect("the notary closed the socket")
            .unwrap();
        if let Message::Text(t) = msg {
            return serde_json::from_str(t.as_str()).unwrap();
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn live_socket_takes_blocks_without_waiting_and_pushes_ticks() {
    let a = notary(vec![]).await;
    let mut socket = live_socket(&a).await;
    let first = text(&mut socket).await;
    let tick: Signed = serde_json::from_value(first["tick"].clone()).unwrap();
    assert_eq!(tick.block.author, a.public);
    assert!(first["blocks"].is_array());

    // everything goes out before anything is read
    let blocks = chain(tick.id(), 40);
    for b in &blocks {
        let line = serde_json::to_string(b).unwrap();
        socket.send(Message::Text(line.into())).await.unwrap();
    }
    let unknown = Signed::sign(
        Block::close(Keypair::generate().public(), 3, 0, h(b"p"), h(b"s")),
        &Keypair::generate(),
    );
    let line = serde_json::to_string(&unknown).unwrap();
    socket.send(Message::Text(line.into())).await.unwrap();
    socket
        .send(Message::Text("not a block".into()))
        .await
        .unwrap();
    // the same block again gets the same receipt
    let line = serde_json::to_string(&blocks[5]).unwrap();
    socket.send(Message::Text(line.into())).await.unwrap();

    let mut receipts: Vec<Signed> = Vec::new();
    let (mut ticks, mut errors) = (vec![tick], Vec::new());
    while receipts.len() < 42 || errors.len() < 2 || ticks.len() < 4 {
        let v = text(&mut socket).await;
        if v.get("receipt").is_some() {
            receipts.push(serde_json::from_value(v["receipt"].clone()).unwrap());
        } else if v.get("tick").is_some() {
            ticks.push(serde_json::from_value(v["tick"].clone()).unwrap());
        } else {
            errors.push(v["error"].clone());
        }
    }
    // one receipt per block, in the order sent, each by the notary and for that block
    for (r, b) in receipts.iter().zip(&blocks) {
        r.check().unwrap();
        assert_eq!(r.block.author, a.public);
        assert_eq!(r.block.link(rel::ENTRY), Some(b.id()));
    }
    assert_eq!(receipts[41], receipts[5]);
    assert_eq!(errors[0]["id"], unknown.id().to_hex());
    assert_eq!(errors[0]["status"], 400);
    assert_eq!(errors[1]["status"], 400);
    assert!(errors[1].get("id").is_none());
    assert!(
        ticks
            .windows(2)
            .all(|w| w[1].block.seq == w[0].block.seq + 1)
    );

    // the same blocks posted one by one over HTTP get the same receipts
    let c = alethes_cli::http();
    let again = post(&c, &a.url(), &a.public, &blocks[7]).await.unwrap();
    assert_eq!(again, receipts[7]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_client_that_stops_reading_is_cut_off_and_delays_nobody() {
    let a = notary(vec![]).await;
    let mut deaf = live_socket(&a).await;
    let first = text(&mut deaf).await;
    let tick: Signed = serde_json::from_value(first["tick"].clone()).unwrap();
    // far more receipts than the socket and the notary's queue for one client can hold
    let flood = chain(tick.id(), 30_000);
    let (mut sink, mut unread) = deaf.split();
    let flooding = tokio::spawn(async move {
        for b in &flood {
            let line = serde_json::to_string(b).unwrap();
            if sink.send(Message::Text(line.into())).await.is_err() {
                return true;
            }
        }
        false
    });

    // meanwhile an ordinary recorder is served as if nothing were happening
    let c = cfg(&[&a], None, "beside-a-flood");
    let o = run(&c).await.unwrap();
    let report = verify(&o.manifest, Some(&c.out.join("parts")), &policy(&[&a]));
    assert!(report.ok, "{:#?}", report.checks);
    let ticks: Vec<Signed> = alethes_cli::http()
        .get(format!("{}/v2/ticks?limit=400", a.url()))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let gaps = ticks
        .windows(2)
        .map(|w| w[1].block.time_ms - w[0].block.time_ms);
    let worst = gaps.max().unwrap();
    assert!(worst < 250, "a tick came {worst} ms after the one before");

    // the flooder finds its connection closed before it could have read everything
    let mut got = 0;
    while let Ok(Some(Ok(msg))) = tokio::time::timeout(Duration::from_secs(10), unread.next()).await
    {
        got += usize::from(matches!(msg, Message::Text(t) if t.as_str().contains("\"receipt\"")));
    }
    let cut_while_sending = flooding.await.unwrap();
    assert!(got < 30_000 || cut_while_sending, "{got} receipts read");
}

#[tokio::test(flavor = "multi_thread")]
async fn session_survives_a_socket_that_stalls() {
    let a = notary(vec![]).await;
    let b = notary(vec![]).await;
    let via = proxy::spawn(b.addr).await;
    let mut c = cfg(&[&a, &b], None, "stalled");
    c.notaries[1] = via.url();
    c.segments = 24;
    let both = policy(&[&a, &b]);
    let either = Policy {
        min_notaries: 1,
        ..both.clone()
    };
    let control = via.control.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(1500)).await;
        control.stalled.store(true, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(3500)).await;
        control.stalled.store(false, Ordering::SeqCst);
    });
    let started = std::time::Instant::now();
    let o = run(&c).await.unwrap();
    // 24 segments of 300 ms: the recording itself never waited for the silent notary
    assert!(started.elapsed() < Duration::from_millis(11_000));
    assert_eq!(count(&o.manifest, kind::COMMIT), 24);
    let parts = c.out.join("parts");
    let lenient = verify(&o.manifest, Some(&parts), &either);
    assert!(lenient.ok, "{:#?}", lenient.checks);
    let strict = verify(&o.manifest, Some(&parts), &both);
    assert!(
        !strict.ok,
        "blocks held up for seconds must not pass two-of-two"
    );
    // nothing was lost: once it could, the notary got every block, in order
    assert_eq!(
        by(&o.manifest, kind::RECEIPT, b.public),
        26,
        "{:?}",
        o.notes
    );
    assert_eq!(by(&o.manifest, kind::RECEIPT, a.public), 26);
}

#[tokio::test(flavor = "multi_thread")]
async fn session_survives_a_socket_that_drops() {
    let a = notary(vec![]).await;
    let b = notary(vec![]).await;
    let via = proxy::spawn(b.addr).await;
    let mut c = cfg(&[&a, &b], None, "dropped");
    c.notaries[1] = via.url();
    c.segments = 16;
    let control = via.control.clone();
    tokio::spawn(async move {
        for _ in 0..3 {
            tokio::time::sleep(Duration::from_millis(1100)).await;
            control.drop_connections();
        }
    });
    let o = run(&c).await.unwrap();
    assert!(o.notes.is_empty(), "{:?}", o.notes);
    assert_eq!(count(&o.manifest, kind::COMMIT), 16);
    // the recorder came back each time and re-sent what had not been answered
    assert!(via.control.accepted.load(Ordering::SeqCst) >= 4);
    assert_eq!(by(&o.manifest, kind::RECEIPT, b.public), 18);
    let report = verify(&o.manifest, Some(&c.out.join("parts")), &policy(&[&a, &b]));
    assert!(report.ok, "{:#?}", report.checks);
}

#[tokio::test(flavor = "multi_thread")]
async fn pipelining_holds_the_window_under_network_delay() {
    let conf = || Config {
        listen: "127.0.0.1:0".parse().unwrap(),
        tick_ms: 25,
        idle_tick_ms: 25,
        data_dir: None,
        peers: vec![],
        beacons: false,
        sources: Default::default(),
        full_sync: false,
        seed: None,
        limits: Default::default(),
        awake_ms: 10_000,
    };
    let a = spawn(conf()).await.unwrap();
    let b = spawn(conf()).await.unwrap();
    let (via_a, via_b) = (proxy::spawn(a.addr).await, proxy::spawn(b.addr).await);
    let mut windows_at = Vec::new();
    for delay in [0u64, 35] {
        via_a.control.delay_ms.store(delay, Ordering::SeqCst);
        via_b.control.delay_ms.store(delay, Ordering::SeqCst);
        let mut c = cfg(&[&a, &b], None, "delayed");
        c.notaries = vec![via_a.url(), via_b.url()];
        (c.slot_ms, c.segment_ms, c.segments) = (33, 33, 150);
        let o = run(&c).await.unwrap();
        let p = Policy {
            // the slots are held to the real limit below; opening may take longer on a busy machine
            max_window_ms: 1000,
            ..policy(&[&a, &b])
        };
        let report = verify(&o.manifest, Some(&c.out.join("parts")), &p);
        assert!(report.ok, "{:#?}", report.checks);
        let (lo, hi) = windows(&report);
        println!(
            "{delay} ms each way: forgery window per slot: {lo}..{hi} ms over {} slots, {} segments",
            report.slots.len(),
            report.segments.len()
        );
        windows_at.push(hi);
    }
    // a slot's window is a tick on its way in, a frame or two, and a commit on its way out
    assert!(windows_at[1] < 2 * 35 + 25 + 2 * 33 + 60, "{windows_at:?}");
}

// Both notaries are unreachable for `outage_ms`, a second and a half into the session.
async fn through_an_outage(
    outage_ms: u64,
    segments: u32,
) -> (RunCfg, alethes_cli::Outcome, Policy) {
    let a = notary(vec![]).await;
    let b = notary(vec![]).await;
    let (via_a, via_b) = (proxy::spawn(a.addr).await, proxy::spawn(b.addr).await);
    let mut c = cfg(&[&a, &b], None, &format!("outage-{outage_ms}"));
    c.notaries = vec![via_a.url(), via_b.url()];
    c.segments = segments;
    let controls = [via_a.control.clone(), via_b.control.clone()];
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(1500)).await;
        controls.iter().for_each(|c| c.vanish(true));
        tokio::time::sleep(Duration::from_millis(outage_ms)).await;
        controls.iter().for_each(|c| c.vanish(false));
    });
    let started = std::time::Instant::now();
    let o = run(&c).await.unwrap();
    // the recording kept its own pace: it never waited for a notary to come back
    let planned = c.segments as u64 * c.segment_ms as u64;
    assert!(started.elapsed() < Duration::from_millis(planned + 4500));
    assert_eq!(count(&o.manifest, kind::COMMIT), c.segments as usize);
    // every block was kept and sent in order once the notaries were back
    for n in [&a, &b] {
        let got = by(&o.manifest, kind::RECEIPT, n.public);
        assert_eq!(got, c.segments as usize + 2, "{:?}", o.notes);
    }
    (c, o, policy(&[&a, &b]))
}

fn judged(c: &RunCfg, o: &alethes_cli::Outcome, p: &Policy, max_gap_ms: u64) -> Report {
    let p = Policy {
        max_gap_ms,
        ..p.clone()
    };
    verify(&o.manifest, Some(&c.out.join("parts")), &p)
}

#[tokio::test(flavor = "multi_thread")]
async fn two_seconds_without_any_notary_is_a_reported_gap() {
    let (c, o, p) = through_an_outage(2000, 22).await;
    let strict = judged(&c, &o, &p, 0);
    assert!(!strict.ok, "a gap is not live unless the policy says so");
    // order, continuity and coverage hold; only the timing of the gap is lost
    for name in [
        "open",
        "ticks",
        "receipts",
        "chain",
        "receipts.coverage",
        "parts",
    ] {
        let check = strict.checks.iter().find(|c| c.name == name).unwrap();
        assert!(check.ok, "{name}: {}", check.detail);
    }
    assert!(
        strict
            .checks
            .iter()
            .any(|c| c.name == "pattern.synthetic" && c.ok)
    );
    assert_eq!(strict.gaps.len(), 1, "{:?}", strict.gaps);
    let gap = &strict.gaps[0];
    let ms = gap.ms.expect("both notaries bound the gap");
    assert!((2000..3600).contains(&ms), "gap of {ms} ms");
    let dark = strict.slots.iter().filter(|s| !s.anchored).count() as u64;
    assert_eq!(dark, gap.to_slot - gap.from_slot + 1);
    assert!((18..=32).contains(&dark), "{dark} unanchored slots");
    println!(
        "2 s outage: slots {} to {} unanchored, {ms} ms",
        gap.from_slot, gap.to_slot
    );

    let lenient = judged(&c, &o, &p, 5000);
    assert!(lenient.ok, "{:#?}", lenient.checks);
    assert_eq!(lenient.gaps, strict.gaps);
    assert!(!judged(&c, &o, &p, 1000).ok);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_long_outage_carries_on_from_its_own_newest_block() {
    let (c, o, p) = through_an_outage(4200, 30).await;
    let slots: Vec<&Block> = o.manifest.blocks.iter().map(|s| &s.block).collect();
    let slots: Vec<&Block> = slots.into_iter().filter(|b| b.kind == kind::SLOT).collect();
    // once the notaries have been silent long enough, slots link no ticks at all
    let dark: Vec<&&Block> = slots
        .iter()
        .filter(|s| s.links_of(rel::TICK).next().is_none())
        .collect();
    assert!(
        (10..=22).contains(&dark.len()),
        "{} slots without ticks",
        dark.len()
    );
    // and they name commits no notary has seen yet, each at least as new as the last
    let receipted: std::collections::HashSet<Hash32> = dark
        .iter()
        .flat_map(|s| s.links_of(rel::RECEIPT))
        .filter_map(|id| o.manifest.blocks.iter().find(|b| b.id() == id))
        .filter_map(|r| r.block.link(rel::ENTRY))
        .collect();
    let free = dark
        .iter()
        .filter(|s| !receipted.contains(&s.link(rel::LATEST).unwrap()))
        .count();
    assert!(
        free >= dark.len() - 2,
        "{free} of {} name an unreceipted block",
        dark.len()
    );

    let strict = judged(&c, &o, &p, 0);
    assert!(!strict.ok);
    assert!(strict.failed().contains(&"slots.ticks"));
    assert!(strict.checks.iter().any(|c| c.name == "chain" && c.ok));
    assert!(
        strict
            .checks
            .iter()
            .any(|c| c.name == "receipts.coverage" && c.ok)
    );
    assert_eq!(strict.gaps.len(), 1, "{:?}", strict.gaps);
    let ms = strict.gaps[0].ms.unwrap();
    assert!((4200..5800).contains(&ms), "gap of {ms} ms");
    let lenient = judged(&c, &o, &p, 6000);
    assert!(lenient.ok, "{:#?}", lenient.checks);
    assert!(!judged(&c, &o, &p, 4000).ok);
}

// Takes the newest `lose` blocks out of what a notary remembers of its sessions, or all of them:
// what it is left with after losing its tail, or after ten minutes without the recorder.
fn forget(dir: &std::path::Path, lose: Option<usize>) {
    const ENTRY: u64 = 122;
    let path = dir.join("sessions.log");
    let len = std::fs::metadata(&path).unwrap().len();
    assert_eq!((len - 8) % ENTRY, 0);
    let held = (len - 8) / ENTRY;
    let keep = lose.map_or(0, |n| held.checked_sub(n as u64).expect("so many held"));
    let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    file.set_len(8 + keep * ENTRY).unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_notary_that_forgot_blocks_is_given_them_again() {
    // a few blocks are covered by what goes out again after any reconnect; for more the notary has to ask
    let cases = [
        (40, 100, 1500, Some(3)),
        (140, 50, 5500, Some(90)),
        (140, 50, 5500, None),
    ];
    for (segments, segment_ms, down_at, lose) in cases {
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("forgot-{}", Hash32(rand::random()).short()));
        let log = dir.clone();
        let conf = move |listen: std::net::SocketAddr| Config {
            listen,
            tick_ms: 50,
            idle_tick_ms: 50,
            data_dir: Some(log.clone()),
            peers: vec![],
            beacons: false,
            sources: Default::default(),
            full_sync: false,
            seed: None,
            limits: Default::default(),
            awake_ms: 10_000,
        };
        let a = notary(vec![]).await;
        let b = spawn(conf("127.0.0.1:0".parse().unwrap())).await.unwrap();
        let (addr, pk) = (b.addr, b.public);
        let mut c = cfg(&[&a, &b], None, "forgot");
        (c.segments, c.segment_ms, c.slot_ms) = (segments, segment_ms, segment_ms);
        let restarted = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(down_at)).await;
            drop(b);
            tokio::time::sleep(Duration::from_millis(150)).await;
            forget(&dir, lose);
            for _ in 0..40 {
                if let Ok(back) = spawn(conf(addr)).await {
                    return back;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            panic!("the notary's address stayed taken");
        });
        let o = run(&c).await.unwrap();
        let b = restarted.await.unwrap();
        assert!(o.notes.is_empty(), "{:?}", o.notes);

        // it holds the whole session again, and every block has its receipt
        let entries = count(&o.manifest, kind::COMMIT) + 2;
        assert_eq!(entries, segments as usize + 2);
        let receipted: std::collections::HashSet<Hash32> = o
            .manifest
            .blocks
            .iter()
            .filter(|s| s.block.kind == kind::RECEIPT && s.block.author == pk)
            .filter_map(|s| s.block.link(rel::ENTRY))
            .collect();
        assert_eq!(receipted.len(), entries, "lost {lose:?}");
        let either = Policy {
            min_notaries: 1,
            ..policy(&[&a, &b])
        };
        let report = verify(&o.manifest, Some(&c.out.join("parts")), &either);
        assert!(report.ok, "lost {lose:?}: {:#?}", report.checks);

        tokio::time::sleep(Duration::from_millis(150)).await;
        let asked = [(a.url(), a.public), (b.url(), pk)];
        let online = online::checks(&alethes_cli::http(), &o.manifest, &asked).await;
        // the receipts it gave before are published all the same
        assert!(online.iter().all(|c| c.ok), "lost {lose:?}: {online:#?}");
    }
}

// Passes connections on to a notary, but the first `stalls` answers stop halfway and stay open.
async fn stalling(n: &Handle, stalls: usize) -> String {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let to = n.url().trim_start_matches("http://").to_string();
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    tokio::spawn(async move {
        for k in 0.. {
            let (mut from, _) = l.accept().await.unwrap();
            let mut on = tokio::net::TcpStream::connect(&to).await.unwrap();
            tokio::spawn(async move {
                if k >= stalls {
                    let _ = tokio::io::copy_bidirectional(&mut from, &mut on).await;
                    return;
                }
                let mut buf = [0u8; 4096];
                let n = from.read(&mut buf).await.unwrap();
                on.write_all(&buf[..n]).await.unwrap();
                let n = on.read(&mut buf).await.unwrap();
                from.write_all(&buf[..n / 2]).await.unwrap();
                tokio::time::sleep(Duration::from_secs(600)).await;
            });
        }
    });
    url
}

#[tokio::test(flavor = "multi_thread")]
async fn online_checks_get_past_answers_that_stop_halfway() {
    let (a, b) = (notary(vec![]).await, notary(vec![]).await);
    let c = cfg(&[&a, &b], None, "online-stall");
    let o = run(&c).await.unwrap();
    let urls = [(stalling(&a, 2).await, a.public), (b.url(), b.public)];
    let http = alethes_cli::http();
    let checks = online::checks(&http, &o.manifest, &urls);
    let checks = tokio::time::timeout(Duration::from_secs(45), checks)
        .await
        .expect("a stalled answer held up the checks");
    assert!(checks.iter().all(|c| c.ok), "{checks:#?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_silent_notary_is_not_evidence_against_a_recording() {
    let (a, b) = (notary(vec![]).await, notary(vec![]).await);
    let o = run(&cfg(&[&a, &b], None, "online-silent")).await.unwrap();
    let http = alethes_cli::http();
    let gone = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let nowhere = format!("http://{}", gone.local_addr().unwrap());
    drop(gone);
    let checks = online::checks(
        &http,
        &o.manifest,
        &[(nowhere, a.public), (b.url(), b.public)],
    )
    .await;
    let failed: Vec<_> = checks.iter().filter(|c| !c.ok).map(|c| c.name).collect();
    assert_eq!(failed, ["online.reached"], "{checks:#?}");

    // one that answers and does not have the entries is evidence
    let other = notary(vec![]).await;
    let checks = online::checks(&http, &o.manifest, &[(other.url(), a.public)]).await;
    let failed: Vec<_> = checks.iter().filter(|c| !c.ok).map(|c| c.name).collect();
    for name in ["online.ticks", "online.inclusion"] {
        assert!(failed.contains(&name), "{checks:#?}");
    }
    assert!(!failed.contains(&"online.reached"), "{checks:#?}");
}

// Passes requests on to a notary that no longer holds the blocks it linked.
async fn forgetful(n: &Handle) -> String {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let to = n.url().trim_start_matches("http://").to_string();
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    tokio::spawn(async move {
        loop {
            let (mut from, _) = l.accept().await.unwrap();
            let to = to.clone();
            tokio::spawn(async move {
                let mut buf = [0u8; 8192];
                let n = from.read(&mut buf).await.unwrap();
                let asked = String::from_utf8_lossy(&buf[..n]).to_string();
                if asked.starts_with("GET /v2/block/") {
                    let gone = "HTTP/1.1 404 Not Found\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}";
                    return from.write_all(gone.as_bytes()).await.unwrap();
                }
                let once = asked.replacen("\r\n", "\r\nconnection: close\r\n", 1);
                let mut on = tokio::net::TcpStream::connect(&to).await.unwrap();
                on.write_all(once.as_bytes()).await.unwrap();
                let _ = tokio::io::copy(&mut on, &mut from).await;
            });
        }
    });
    url
}

#[tokio::test(flavor = "multi_thread")]
async fn a_notary_that_shows_somebody_another_chain_is_caught() {
    // one key, two chains: the recorder and the verifier see one, the other notary sees the other
    let key = Some(rand::random());
    let (shown, real) = (seeded(vec![], key).await, seeded(vec![], key).await);
    let b = notary(vec![real.url()]).await;
    let o = run(&cfg(&[&shown, &b], None, "two-faced")).await.unwrap();
    let http = alethes_cli::http();
    let failed = async |b_url: String| {
        let urls = [(shown.url(), shown.public), (b_url, b.public)];
        let checks = online::checks(&http, &o.manifest, &urls).await;
        let failed = checks.iter().filter(|c| !c.ok).map(|c| c.name);
        (failed.collect::<Vec<_>>(), format!("{checks:#?}"))
    };
    // nobody has to be asked: the recording brings the tick it was shown and the one the other notary was
    let r = verify(&o.manifest, None, &policy(&[&shown, &b]));
    let wrong: Vec<_> = r.checks.iter().filter(|c| !c.ok).map(|c| c.name).collect();
    assert_eq!(wrong, ["evidence.links"], "{:#?}", r.checks);

    let (names, all) = failed(b.url()).await;
    assert_eq!(names, ["online.links", "online.reached"], "{all}");
    assert!(all.contains("signed two ticks"), "{all}");

    // once the other version is gone nothing proves the lie, but nothing confirms it either
    let (names, all) = failed(forgetful(&b).await).await;
    assert_eq!(names, ["online.reached"], "{all}");
    assert!(all.contains("has not linked what"), "{all}");
}

#[tokio::test(flavor = "multi_thread")]
async fn notaries_that_follow_each_other_vouch_for_a_recording() {
    // the first one learns of the second only by its address, so that both exist
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let at = l.local_addr().unwrap();
    drop(l);
    let a = notary(vec![format!("http://{at}")]).await;
    let proxied = notary(vec![a.url()]).await;
    let to = proxied.url().trim_start_matches("http://").to_string();
    let l = tokio::net::TcpListener::bind(at).await.unwrap();
    tokio::spawn(async move {
        loop {
            let (mut from, _) = l.accept().await.unwrap();
            let mut on = tokio::net::TcpStream::connect(&to).await.unwrap();
            tokio::spawn(async move { tokio::io::copy_bidirectional(&mut from, &mut on).await });
        }
    });
    let c = cfg(&[&a, &proxied], None, "vouched");
    let o = run(&c).await.unwrap();
    let urls = [(a.url(), a.public), (proxied.url(), proxied.public)];
    let checks = online::checks(&alethes_cli::http(), &o.manifest, &urls).await;
    assert!(checks.iter().all(|c| c.ok), "{checks:#?}");
    let links = checks.iter().find(|c| c.name == "online.links").unwrap();
    assert_eq!(links.detail, "2 checked");

    // with both notaries gone, what the recording carries says the same
    let p = policy(&[&a, &proxied]);
    let mut all = o.manifest.clone();
    alethes_cli::collect::collect(&alethes_cli::http(), &mut all, &urls, true).await;
    let carried = bundle::Manifest::load(&c.out).unwrap();
    // one that stopped receiving long before the other is linked by it all the same
    let mut left = o.manifest.clone();
    left.evidence = None;
    let of = |k: u8| {
        let mine = move |s: &&Signed| s.block.kind == k && s.block.author == a.public;
        left.blocks.iter().filter(mine).map(|s| s.block.seq)
    };
    let last = of(kind::RECEIPT).min().unwrap() + 4;
    left.blocks.retain(|s| {
        let logged = matches!(s.block.kind, kind::RECEIPT | kind::TICK);
        !logged || s.block.author != a.public || s.block.seq < last
    });
    alethes_cli::collect::collect(&alethes_cli::http(), &mut left, &urls, false).await;
    let r = verify(&left, None, &p);
    assert_eq!(r.evidence.missing, Vec::<String>::new());
    // one notary alone can bring what is missing of its own, though both decided what is shown
    let mut torn = carried.clone();
    let e = torn.evidence.as_mut().unwrap();
    e.received.retain(|r| r.notary != proxied.public);
    let gone = ("http://127.0.0.1:9".to_string(), a.public);
    let one = [gone, urls[1].clone()];
    alethes_cli::collect::collect(&alethes_cli::http(), &mut torn, &one, false).await;
    let r = verify(&torn, None, &p);
    assert_eq!(r.evidence.missing, Vec::<String>::new());
    assert_eq!(r.evidence.every, carried.evidence.as_ref().map(|e| e.every));
    // its link to the other as well
    let e = torn.evidence.as_mut().unwrap();
    let links = |s: &Signed| s.block.author == proxied.public && s.block.link(rel::TICK).is_some();
    e.ticks.retain(|t| !links(t));
    assert!(!verify(&torn, None, &p).evidence.complete);
    alethes_cli::collect::collect(&alethes_cli::http(), &mut torn, &one, false).await;
    let r = verify(&torn, None, &p);
    assert_eq!(r.evidence.missing, Vec::<String>::new());
    drop((a, proxied));
    // asking for everything in vain costs nothing
    let mut vain = carried.clone();
    alethes_cli::collect::collect(&alethes_cli::http(), &mut vain, &urls, true).await;
    let r = verify(&vain, None, &p);
    assert!(
        r.evidence.complete && r.evidence.every > Some(1),
        "{:?}",
        r.evidence
    );
    // what is there stays when nobody answers any more, and what is wrong goes
    let mut again = carried.clone();
    let e = again.evidence.as_mut().unwrap();
    let gone = e.received.remove(3);
    e.received[0].index ^= 1;
    let held = e.received[1..].to_vec();
    let ticks = e.ticks.len();
    alethes_cli::collect::collect(&alethes_cli::http(), &mut again, &urls, false).await;
    let e = again.evidence.as_ref().unwrap();
    assert!(!e.received.contains(&gone));
    assert_eq!((&e.received, e.ticks.len()), (&held, ticks));
    let r = verify(&carried, None, &p);
    assert!(r.ok && r.evidence.complete, "{:#?}", (r.checks, r.evidence));
    let receipts = count(&carried, kind::RECEIPT);
    let shown = carried.evidence.as_ref().unwrap().received.len();
    assert!(shown < receipts && r.evidence.every > Some(1));
    let r = verify(&all, None, &p);
    assert!(r.ok && r.evidence.complete, "{:#?}", (r.checks, r.evidence));
    let detail = |name: &str| {
        r.checks
            .iter()
            .find(|c| c.name == name)
            .unwrap()
            .detail
            .clone()
    };
    assert_eq!(detail("evidence.links"), "2 checked");
    assert_eq!(detail("evidence.inclusion"), format!("{receipts} checked"));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_recording_of_few_blocks_shows_all_receipts() {
    let a = notary(vec![]).await;
    let mut c = cfg(&[&a], None, "few");
    (c.segments, c.segment_ms) = (2, 2000);
    let o = run(&c).await.unwrap();
    let r = verify(&o.manifest, None, &policy(&[&a]));
    assert_eq!(r.evidence.every, Some(1));
    let mut shown = r.checks.iter().filter(|c| c.name.starts_with("evidence."));
    assert!(shown.all(|c| c.ok) && r.evidence.complete, "{r:#?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_recording_without_its_end_is_told_from_a_whole_one() {
    let a = notary(vec![]).await;
    let o = run(&cfg(&[&a], None, "cut")).await.unwrap();
    let p = policy(&[&a]);
    let whole = verify(&o.manifest, None, &p);
    assert!(whole.ok && whole.closed);
    // everything after the fourth commit thrown away, as if it had never been recorded
    let mut cut = o.manifest.clone();
    let fourth = |s: &&Signed| s.block.kind == kind::COMMIT && s.block.seq == 4;
    cut.head = cut.blocks.iter().find(fourth).unwrap().id();
    let kept = verify(&cut, None, &p);
    assert!(!kept.closed);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_close_made_long_after_the_last_commit_does_not_make_it_whole() {
    let a = notary(vec![]).await;
    let mut c = cfg(&[&a], Some(Attack::LateClose), "late-close");
    c.attack_ms = 5000;
    let o = run(&c).await.unwrap();
    let r = verify(&o.manifest, None, &policy(&[&a]));
    let close = |b: &Signed| b.block.kind == kind::CLOSE;
    assert!(o.manifest.blocks.iter().any(close) && !r.closed);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_first_receipt_counts_whatever_order_a_bundle_lists_them_in() {
    let a = notary(vec![]).await;
    let o = run(&cfg(&[&a], None, "order")).await.unwrap();
    let p = policy(&[&a]);
    let window = |m: &bundle::Manifest| -> Vec<Option<i64>> {
        verify(m, None, &p)
            .slots
            .iter()
            .map(|s| s.window_ms)
            .collect()
    };
    let mut backwards = o.manifest.clone();
    backwards.blocks.reverse();
    assert_eq!(window(&o.manifest), window(&backwards));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_notary_that_takes_back_what_it_signed_loses_its_say_and_not_the_recording() {
    use alethes_core::proof::Proof;
    use online::Stands;
    let key = Some(rand::random());
    let (liar, honest) = (seeded(vec![], key).await, notary(vec![]).await);
    let c = cfg(&[&liar, &honest], None, "recant");
    let o = run(&c).await.unwrap();
    let http = alethes_cli::http();
    let parts = c.out.join("parts");
    let urls = |n: &Handle| [(n.url(), n.public), (honest.url(), honest.public)];
    let mut m = o.manifest.clone();
    alethes_cli::collect::collect(&http, &mut m, &urls(&liar), false).await;
    let proof = Proof::of(&m).unwrap();
    assert!(
        proof.kept.iter().all(|k| k.logged.is_some()),
        "both show what they logged"
    );
    let word = online::stands(&http, &proof, &liar.url(), liar.public).await;
    assert_eq!(word, Stands::ByAll);
    let whole = online::judge(
        &http,
        &o.manifest,
        &parts,
        &policy(&[&liar, &honest]),
        &urls(&liar),
    )
    .await;
    assert!(whole.ok, "{whole:#?}");

    // the same key, and a log in which none of it ever happened
    let denies = seeded(vec![], key).await;
    let reached = o
        .manifest
        .blocks
        .iter()
        .filter(|b| b.block.author == liar.public);
    let reached = reached.map(|b| b.block.seq).max().unwrap() + 2;
    let mut live = alethes_cli::Notary::connect(&http, &denies.url(), true)
        .await
        .unwrap();
    while live.newest().is_none_or(|t| t.block.seq < reached) {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let word = online::stands(&http, &proof, &denies.url(), liar.public).await;
    assert!(
        matches!(&word, Stands::Denies(how) if how.contains("two different ticks")),
        "{word:?}"
    );
    let word = online::stands(&http, &proof, &honest.url(), honest.public).await;
    assert_eq!(word, Stands::ByAll);
    let gone = "http://127.0.0.1:9";
    assert_eq!(
        online::stands(&http, &proof, gone, liar.public).await,
        Stands::Silent
    );

    let one = Policy {
        min_notaries: 1,
        ..policy(&[&liar, &honest])
    };
    let r = online::judge(&http, &o.manifest, &parts, &one, &urls(&denies)).await;
    assert!(r.ok, "{r:#?}");
    let said = r.checks.iter().find(|c| c.name == "online.word").unwrap();
    assert!(said.detail.contains(&denies.url()), "{said:?}");
    assert_eq!(r.notaries, [honest.public]);
    // where two are asked for, one is not enough
    let two = policy(&[&liar, &honest]);
    let r = online::judge(&http, &o.manifest, &parts, &two, &urls(&denies)).await;
    assert!(!r.ok);
    let failed: Vec<&str> = r.checks.iter().filter(|c| !c.ok).map(|c| c.name).collect();
    assert!(failed.contains(&"online.inclusion"), "{failed:?}");
    // once both versions are in the recording, nobody has to be asked
    let mine = m.blocks.iter().chain(&m.evidence.as_ref().unwrap().ticks);
    let mine = mine.filter(|t| t.block.kind == kind::TICK && t.block.author == liar.public);
    let seq = mine.map(|t| t.block.seq).max().unwrap();
    let other: Vec<Signed> = alethes_cli::http()
        .get(format!("{}/v2/ticks?from={seq}&limit=1", denies.url()))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(other.len(), 1);
    m.evidence.as_mut().unwrap().ticks.extend(other);
    let r = online::judge(&http, &m, &parts, &one, &[]).await;
    assert!(r.ok, "{r:#?}");
    assert!(r.checks.iter().any(|c| c.name == "online.word"));
    assert!(!online::judge(&http, &m, &parts, &two, &[]).await.ok);
    let _ = &mut live;
}
