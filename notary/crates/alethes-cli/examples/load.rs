//! Load generator: many recorders streaming commits to one notary over /v2/live.
//! `load URL RECORDERS SECONDS [COMMIT_MS]` prints how late the receipts came.
use alethes_core::*;
use futures_util::{SinkExt, StreamExt};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio_tungstenite::tungstenite::Message;

#[derive(Default)]
struct Tally {
    sent: u64,
    late_ms: Vec<f64>,
    failed: u64,
}

async fn recorder(
    url: String,
    every: Duration,
    until: Instant,
    warm: Instant,
    tally: Arc<Mutex<Tally>>,
) {
    let connecting = tokio_tungstenite::connect_async_with_config(url.as_str(), None, true);
    let Ok((socket, _)) = connecting.await else {
        tally.lock().unwrap().failed += 1;
        return;
    };
    let (mut sink, mut stream) = socket.split();
    let Some(Ok(Message::Text(first))) = stream.next().await else {
        tally.lock().unwrap().failed += 1;
        return;
    };
    let v: serde_json::Value = serde_json::from_str(first.as_str()).unwrap();
    let tick: Signed = serde_json::from_value(v["tick"].clone()).unwrap();
    let key = Keypair::generate();
    let data = OpenData {
        version: SESSION_VERSION,
        mode: MODE_UNDECLARED,
        emitters: EMIT_SCREEN | EMIT_QR,
        slot_ms: 33,
        segment_ms: every.as_millis() as u32,
        nonce: Hash32(rand::random()),
        device: "load".into(),
    };
    let open = Signed::told(
        Block::open(key.public(), now_ms(), &[tick.id()], &data),
        &key,
    );
    let sid = open.id();
    let sent_at: Arc<Mutex<HashMap<String, Instant>>> = Arc::default();
    let (pending, counted) = (sent_at.clone(), tally.clone());
    let reader = tokio::spawn(async move {
        while let Some(Ok(msg)) = stream.next().await {
            let Message::Text(text) = msg else {
                continue;
            };
            let text = text.as_str();
            // ticks are the bulk of the traffic and are not what is being timed
            if !text.starts_with("{\"receipt\"") {
                counted.lock().unwrap().failed += u64::from(text.starts_with("{\"error\""));
                continue;
            }
            let at = Instant::now();
            let v: serde_json::Value = serde_json::from_str(text).unwrap();
            let links = v["receipt"]["block"]["links"].as_array().unwrap();
            let entry = links.iter().find(|l| l["rel"] == "entry").unwrap();
            let sent = pending
                .lock()
                .unwrap()
                .remove(entry["id"].as_str().unwrap());
            if let Some(sent) = sent.filter(|s| *s >= warm) {
                let late = at.duration_since(sent).as_secs_f64() * 1000.0;
                counted.lock().unwrap().late_ms.push(late);
            }
        }
    });
    let mut prev = sid;
    let mut out = open;
    let start = tokio::time::Instant::now() + every.mul_f64(rand::random::<f64>());
    let mut timer = tokio::time::interval_at(start, every);
    for seq in 1u64.. {
        let entry = out.entry().unwrap();
        let line = serde_json::to_string(&entry).unwrap();
        let now = Instant::now();
        sent_at.lock().unwrap().insert(entry.id().to_hex(), now);
        if sink.send(Message::Text(line.into())).await.is_err() {
            tally.lock().unwrap().failed += 1;
            break;
        }
        tally.lock().unwrap().sent += u64::from(now >= warm);
        timer.tick().await;
        if Instant::now() >= until {
            break;
        }
        // shaped like a real commit: one slot and two parts
        let slot = Hash32(rand::random());
        let raw = [
            Link::raw(rel::VIDEO, Hash32(rand::random()), 40_000),
            Link::raw(rel::IMU, Hash32(rand::random()), 600),
        ];
        let t = now_ms();
        let commit = Block::commit(key.public(), seq, t, prev, sid, &[slot], &raw, t - 33);
        out = Signed::told(commit, &key);
        prev = out.id();
    }
    // receipts still on their way count; ones that never come show up as missing
    tokio::time::sleep(Duration::from_secs(2)).await;
    reader.abort();
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().collect();
    let url = format!("{}/v2/live", args[1].replacen("http", "ws", 1));
    let recorders: usize = args[2].parse().unwrap();
    let seconds: u64 = args[3].parse().unwrap();
    let every = Duration::from_millis(args.get(4).map_or(33, |a| a.parse().unwrap()));
    let tally = Arc::new(Mutex::new(Tally::default()));
    // connections are opened over the first second and not timed until all are up
    let warm = Instant::now() + Duration::from_secs(2);
    let until = warm + Duration::from_secs(seconds);
    let mut tasks = Vec::new();
    for i in 0..recorders {
        let (url, tally) = (url.clone(), tally.clone());
        tasks.push(tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(1000 * i as u64 / recorders as u64)).await;
            recorder(url, every, until, warm, tally).await;
        }));
    }
    for t in tasks {
        let _ = t.await;
    }
    let mut g = tally.lock().unwrap();
    g.late_ms.sort_by(|a, b| a.total_cmp(b));
    let at = |q: f64| {
        let i = ((g.late_ms.len() as f64 - 1.0) * q).round() as usize;
        g.late_ms.get(i).copied().unwrap_or(f64::NAN)
    };
    let over = g.late_ms.iter().filter(|l| **l > 50.0).count();
    println!(
        "recorders {recorders:>5}  {:>7.0} commits/s  receipts {}/{}  late ms p50 {:.1} p99 {:.1} max {:.1}  over 50 ms: {over}  failed {}",
        g.sent as f64 / seconds as f64,
        g.late_ms.len(),
        g.sent,
        at(0.5),
        at(0.99),
        at(1.0),
        g.failed
    );
}
