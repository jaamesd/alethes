use alethes_notary::{AWAKE_MS, Config, Limits, spawn};
use clap::Parser;
use std::net::SocketAddr;
use std::path::PathBuf;

/// Alethes notary: publishes entropy ticks and timestamps session blocks.
#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "0.0.0.0:8787")]
    listen: SocketAddr,
    /// Between ticks while a recorder is at work, and for ten seconds after anyone connects
    #[arg(long, default_value_t = 5)]
    tick_ms: u64,
    /// Between ticks while nobody is
    #[arg(long, default_value_t = 1000)]
    idle_tick_ms: u64,
    /// Keeps the key and the log here; without it the notary is ephemeral
    #[arg(long)]
    data_dir: Option<PathBuf>,
    /// Base URL of another notary whose heads this one links (repeatable)
    #[arg(long = "peer")]
    peers: Vec<String>,
    /// Do not fetch public beacons (drand, NIST, block hashes from five chains) or ask timestamp services
    #[arg(long)]
    no_beacons: bool,
    /// macOS only: also flush the drive's own cache before every tick. Without it
    /// the log survives a crash, but a power cut can lose its last moments, after
    /// which ticks already published are gone; with it ticks can stall for hundreds
    /// of milliseconds. On Linux every tick is flushed to the drive either way.
    #[arg(long)]
    full_sync: bool,
    /// Blocks one address may send in a second; a recording sends about 150
    #[arg(long, default_value_t = 1000)]
    max_blocks_per_second: u32,
    /// Megabytes of the log one address may cause in a day; an hour's recording takes about 100
    #[arg(long, default_value_t = 1000)]
    max_mb_per_day: u64,
    /// The same for everybody together
    #[arg(long, default_value_t = 20_000)]
    max_mb_per_day_in_all: u64,
    /// Megabytes of the disk to leave free: with less, no new recording is taken
    #[arg(long, default_value_t = 2000)]
    keep_free_mb: u64,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .on_thread_start(alethes_notary::urgent)
        .build()?
        .block_on(run(args))
}

async fn run(a: Args) -> anyhow::Result<()> {
    let handle = spawn(Config {
        listen: a.listen,
        tick_ms: a.tick_ms,
        idle_tick_ms: a.idle_tick_ms,
        data_dir: a.data_dir,
        peers: a
            .peers
            .iter()
            .map(|p| p.trim_end_matches('/').to_string())
            .collect(),
        beacons: !a.no_beacons,
        sources: Default::default(),
        full_sync: a.full_sync,
        seed: None,
        limits: Limits {
            blocks_per_second: a.max_blocks_per_second,
            bytes_per_day: a.max_mb_per_day * 1_000_000,
            bytes_per_day_in_all: a.max_mb_per_day_in_all * 1_000_000,
            keep_free: a.keep_free_mb * 1_000_000,
        },
        awake_ms: AWAKE_MS,
    })
    .await?;
    println!("notary {} listening on {}", handle.public, handle.addr);
    let asked_to_stop = async {
        #[cfg(unix)]
        {
            use tokio::signal::unix::{SignalKind, signal};
            let mut term = signal(SignalKind::terminate()).expect("signal handler");
            tokio::select! {
                _ = term.recv() => {}
                _ = tokio::signal::ctrl_c() => {}
            }
        }
        #[cfg(not(unix))]
        let _ = tokio::signal::ctrl_c().await;
    };
    let mut handle = handle;
    tokio::select! {
        _ = asked_to_stop => {}
        _ = handle.wait() => anyhow::bail!("stopped: the log cannot be written"),
    }
    // nothing more is taken; a last tick covers every receipt and the log is synced
    let sealed = tokio::time::timeout(std::time::Duration::from_secs(10), handle.shutdown());
    if !sealed.await.unwrap_or(false) {
        anyhow::bail!("the log could not be sealed");
    }
    // receipts already written out get a moment to reach their clients
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    println!("notary stopped");
    Ok(())
}
