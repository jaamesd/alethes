//! A request to another notary that never gets an answer.
use alethes_core::*;
use alethes_notary::{Config, Handle, spawn};
use axum::Router;
use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::get;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

async fn notary(peers: Vec<String>) -> Handle {
    let conf = Config {
        listen: "127.0.0.1:0".parse().unwrap(),
        tick_ms: 25,
        idle_tick_ms: 25,
        data_dir: None,
        peers,
        beacons: false,
        sources: Default::default(),
        full_sync: false,
        seed: None,
        limits: Default::default(),
        awake_ms: 10_000,
    };
    spawn(conf).await.unwrap()
}

struct Way {
    to: String,
    asked: AtomicU64,
    // how many answers go out before one that never does
    stuck_after: u64,
    stuck: u64,
}

async fn pass(to: String) -> Result<String, StatusCode> {
    let got = reqwest::get(to)
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    got.text().await.map_err(|_| StatusCode::BAD_GATEWAY)
}

async fn head(State(w): State<Arc<Way>>) -> Result<String, StatusCode> {
    let n = w.asked.fetch_add(1, Ordering::SeqCst);
    if (w.stuck_after..w.stuck_after.saturating_add(w.stuck)).contains(&n) {
        std::future::pending::<()>().await;
    }
    pass(format!("{}/v2/head", w.to)).await
}

async fn way(to: &Handle, stuck_after: u64, stuck: u64) -> (String, Arc<Way>) {
    let w = Arc::new(Way {
        to: to.url(),
        asked: AtomicU64::new(0),
        stuck_after,
        stuck,
    });
    let routes = Router::new()
        .route(
            "/v2/info",
            get(|State(w): State<Arc<Way>>| pass(format!("{}/v2/info", w.to))),
        )
        .route("/v2/head", get(head))
        .with_state(w.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let at = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, routes).await });
    (at, w)
}

#[tokio::test(flavor = "multi_thread")]
async fn one_stuck_request_does_not_stop_a_notary_from_linking_others() {
    let (often, silent) = (notary(vec![]).await, notary(vec![]).await);
    // two requests in a row get stuck at the first; the second gives its key and then nothing, ever
    let (a, _) = way(&often, 2, 2).await;
    let (b, never) = way(&silent, 0, u64::MAX).await;
    let follower = notary(vec![b, a]).await;
    tokio::time::sleep(Duration::from_secs(9)).await;

    let mut ticks: Vec<Signed> = vec![];
    loop {
        let from = ticks.last().map_or(0, |t| t.block.seq + 1);
        let at = format!("{}/v2/ticks?from={from}&limit=1000", follower.url());
        let page: Vec<Signed> = reqwest::get(at).await.unwrap().json().await.unwrap();
        if page.is_empty() {
            break;
        }
        ticks.extend(page);
    }
    let linked = ticks
        .iter()
        .filter(|t| t.block.links_of(rel::TICK).next().is_some());
    let ends = [&ticks[0], ticks.last().unwrap()].map(|t| t.block.time_ms);
    let mut at: Vec<u64> = linked.map(|t| t.block.time_ms).chain(ends).collect();
    at.sort();
    let longest = at.windows(2).map(|w| w[1] - w[0]).max().unwrap();
    assert!(longest < 4000, "linked nobody for {longest} ms: {at:?}");
    // one that never answers is asked again, and no more than once a second
    let asked = never.asked.load(Ordering::SeqCst);
    assert!((2..=10).contains(&asked), "asked {asked} times");
}
