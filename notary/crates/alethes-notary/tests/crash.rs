//! A notary that is killed, or told to stop, has handed out nothing its log does not hold.
use alethes_core::*;
use futures_util::{SinkExt, StreamExt};
use serde_json::Value;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::time::Duration;
use tokio_tungstenite::tungstenite::Message;

const RECORDERS: usize = 24;

struct Notary {
    child: Child,
    url: String,
    // held open: the notary writes a line when it stops
    _out: BufReader<ChildStdout>,
}

impl Drop for Notary {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn start(dir: &Path) -> Notary {
    let mut child = Command::new(env!("CARGO_BIN_EXE_alethes-notary"))
        .args(["--listen", "127.0.0.1:0", "--tick-ms", "25", "--no-beacons"])
        .arg("--data-dir")
        .arg(dir)
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut out = BufReader::new(child.stdout.take().unwrap());
    let mut line = String::new();
    out.read_line(&mut line).unwrap();
    let addr = line.trim().rsplit(' ').next().unwrap();
    Notary {
        child,
        url: format!("http://{addr}"),
        _out: out,
    }
}

fn data_dir(name: &str) -> PathBuf {
    let tag = Hash32(rand::random()).short();
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}-{tag}"))
}

// One session at 33 ms a commit, pipelined, until the connection ends; returns the receipts it got.
async fn record(url: String) -> Vec<Signed> {
    let ws = format!("{}/v2/live", url.replacen("http", "ws", 1));
    let (socket, _) = tokio_tungstenite::connect_async(ws.as_str()).await.unwrap();
    let (mut sink, mut stream) = socket.split();
    let Some(Ok(Message::Text(first))) = stream.next().await else {
        return vec![];
    };
    let v: Value = serde_json::from_str(first.as_str()).unwrap();
    let tick: Signed = serde_json::from_value(v["tick"].clone()).unwrap();
    let key = Keypair::generate();
    let data = OpenData {
        version: VERSION,
        mode: MODE_UNDECLARED,
        emitters: EMIT_SCREEN | EMIT_QR,
        slot_ms: 33,
        segment_ms: 33,
        nonce: Hash32(rand::random()),
        device: "crash".into(),
    };
    let open = Block::open(key.public(), now_ms(), &[tick.id()], &data);
    let mut out = Signed::sign(open, &key);
    let sid = out.id();
    let writer = tokio::spawn(async move {
        let mut prev = sid;
        let offset = Duration::from_millis(33).mul_f64(rand::random::<f64>());
        let start = tokio::time::Instant::now() + offset;
        let mut timer = tokio::time::interval_at(start, Duration::from_millis(33));
        for seq in 1u64.. {
            let line = serde_json::to_string(&out).unwrap();
            if sink.send(Message::Text(line.into())).await.is_err() {
                break;
            }
            timer.tick().await;
            let slot = Hash32(rand::random());
            let raw = [Link::raw(rel::VIDEO, Hash32(rand::random()), 40_000)];
            let t = now_ms();
            let commit = Block::commit(key.public(), seq, t, prev, sid, &[slot], &raw, t - 33);
            out = Signed::sign(commit, &key);
            prev = out.id();
        }
    });
    let mut held = Vec::new();
    while let Some(Ok(msg)) = stream.next().await {
        let Message::Text(text) = msg else {
            continue;
        };
        let mut v: Value = serde_json::from_str(text.as_str()).unwrap();
        // a block that arrives while the notary is stopping is turned away, to be sent again
        if v["error"]["status"] == 503 {
            continue;
        }
        assert!(v.get("error").is_none(), "{v}");
        if let Ok(r) = serde_json::from_value::<Signed>(v["receipt"].take()) {
            held.push(r);
        }
    }
    writer.abort();
    held
}

async fn record_until<F: FnOnce(&mut Notary)>(notary: &mut Notary, stop: F) -> Vec<Signed> {
    let recorders: Vec<_> = (0..RECORDERS)
        .map(|_| tokio::spawn(record(notary.url.clone())))
        .collect();
    let spread = Duration::from_millis(u64::from(rand::random::<u8>() % 25));
    tokio::time::sleep(Duration::from_millis(1200) + spread).await;
    stop(notary);
    let mut held = Vec::new();
    for r in recorders {
        held.extend(r.await.unwrap());
    }
    assert!(held.len() > RECORDERS * 15, "only {} receipts", held.len());
    held
}

async fn get(c: &reqwest::Client, url: String) -> Value {
    let resp = c.get(url).send().await.unwrap();
    assert!(resp.status().is_success(), "{}", resp.status());
    resp.json().await.unwrap()
}

/// Every receipt is a published leaf under a tick's root.
/// Returns the newest tick that includes one of them.
async fn provable(url: &str, held: &[Signed]) -> u64 {
    let c = &reqwest::Client::new();
    let info = get(c, format!("{url}/v2/info")).await;
    let pk = Hash32::from_hex(info["key"].as_str().unwrap()).unwrap();
    let mut ticks: std::collections::HashMap<u64, Vec<Hash32>> = Default::default();
    for r in held {
        assert!(r.check().is_ok() && r.block.author == pk);
        let seq = r.block.seq + 1;
        if !ticks.contains_key(&seq) {
            let page = get(c, format!("{url}/v2/ticks?from={seq}&limit=1")).await;
            let tick: Signed = serde_json::from_value(page[0].clone()).expect("not under any tick");
            assert!(tick.check().is_ok() && tick.block.author == pk && tick.block.seq == seq);
            let page = get(c, format!("{url}/v2/leaves?from={seq}&limit=1")).await;
            let leaves: Vec<Hash32> =
                serde_json::from_value(page["ticks"][0]["leaves"].clone()).unwrap();
            let data = tick.block.tick_data().unwrap();
            assert_eq!(leaves.len(), data.count as usize);
            assert_eq!(merkle::root(&leaves), data.root);
            ticks.insert(seq, leaves);
        }
        assert!(ticks[&seq].contains(&r.id()), "not under tick {seq}");
    }
    held.iter().map(|r| r.block.seq + 1).max().unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_killed_notary_still_holds_every_receipt_it_gave() {
    let dir = data_dir("killed");
    let mut held = Vec::new();
    for _ in 0..3 {
        let mut notary = start(&dir);
        let kill = |n: &mut Notary| n.child.kill().unwrap();
        held.extend(record_until(&mut notary, kill).await);
        notary.child.wait().unwrap();
        drop(notary);

        let again = start(&dir);
        // what the killed notary had not sealed is under the first tick of the next
        tokio::time::sleep(Duration::from_millis(100)).await;
        provable(&again.url, &held).await;
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_notary_told_to_stop_seals_a_last_tick() {
    for signal in ["-TERM", "-INT"] {
        let dir = data_dir("stopped");
        let mut notary = start(&dir);
        let stop = |n: &mut Notary| {
            let pid = n.child.id().to_string();
            assert!(
                Command::new("kill")
                    .args([signal, &pid])
                    .status()
                    .unwrap()
                    .success()
            );
        };
        let held = record_until(&mut notary, stop).await;
        assert!(notary.child.wait().unwrap().success());
        drop(notary);

        let stopped = now_ms();
        tokio::time::sleep(Duration::from_millis(50)).await;
        let again = start(&dir);
        let newest = provable(&again.url, &held).await;
        let at = format!("{}/v2/ticks?from={newest}&limit=1", again.url);
        let page = get(&reqwest::Client::new(), at).await;
        let made = page[0]["block"]["time_ms"].as_u64().unwrap();
        assert!(
            made <= stopped,
            "{signal}: a receipt was left for tick {newest}, made after the restart"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_second_notary_on_the_same_data_gives_up_and_harms_nothing() {
    let dir = data_dir("twice");
    let first = start(&dir);
    let addr = first.url.trim_start_matches("http://").to_string();
    for listen in ["127.0.0.1:0", &addr] {
        let second = Command::new(env!("CARGO_BIN_EXE_alethes-notary"))
            .args(["--listen", listen, "--tick-ms", "25", "--no-beacons"])
            .arg("--data-dir")
            .arg(&dir)
            .output()
            .unwrap();
        assert!(!second.status.success());
        assert!(String::from_utf8_lossy(&second.stderr).contains("another notary is using"));
    }
    drop(first);
    start(&dir);
    let _ = std::fs::remove_dir_all(&dir);
}

// A file size limit stands in for a full disk: from some point on every write fails.
#[tokio::test(flavor = "multi_thread")]
async fn a_notary_that_cannot_write_its_log_stops_and_leaves_it_readable() {
    let dir = data_dir("full");
    let run = "trap '' XFSZ; ulimit -f 100; exec \"$0\" \"$@\"";
    let mut child = Command::new("sh")
        .args(["-c", run, env!("CARGO_BIN_EXE_alethes-notary")])
        .args(["--listen", "127.0.0.1:0", "--tick-ms", "5", "--no-beacons"])
        .arg("--data-dir")
        .arg(&dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut out = BufReader::new(child.stdout.take().unwrap());
    let mut line = String::new();
    out.read_line(&mut line).unwrap();
    let url = format!("http://{}", line.trim().rsplit(' ').next().unwrap());
    let held: Vec<Signed> = {
        let all = (0..RECORDERS).map(|_| tokio::spawn(record(url.clone())));
        let all = futures_util::future::join_all(all);
        let all = tokio::time::timeout(Duration::from_secs(40), all).await;
        let all = all.expect("it stops by itself");
        all.into_iter().flat_map(|r| r.unwrap()).collect()
    };
    assert!(!child.wait().unwrap().success());
    assert!(!held.is_empty());
    let again = start(&dir);
    provable(&again.url, &held).await;
    let _ = std::fs::remove_dir_all(&dir);
}
