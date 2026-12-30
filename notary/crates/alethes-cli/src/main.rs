use alethes_cli::{Attack, RunCfg, collect::collect, http, notary_key, online, run};
use alethes_core::bundle::Manifest;
use alethes_core::verify::{Policy, Report, verify};
use alethes_core::*;
use anyhow::Result;
use clap::{Args, Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(about = "Alethes reference recorder and verifier")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Args, Clone)]
struct PolicyArgs {
    /// Notary key to trust, hex (repeatable)
    #[arg(long = "trust")]
    trust: Vec<String>,
    /// KEY@URL: trust this key, and ask at this address where asking is needed. A URL alone is
    /// asked for its key first, and whatever it reports is trusted
    #[arg(long = "notary")]
    notaries: Vec<String>,
    #[arg(long, default_value_t = 1)]
    min_notaries: usize,
    #[arg(long, default_value_t = 5000)]
    max_window_ms: u64,
    /// How old a receipt mixed into a slot may be, on its notary's clock
    #[arg(long, default_value_t = 1000)]
    max_receipt_age_ms: u64,
    #[arg(long, default_value_t = 16)]
    min_slot_ms: u32,
    #[arg(long, default_value_t = 16)]
    min_segment_ms: u32,
    /// Longest stretch with no notary in reach that still passes; 0 accepts none
    #[arg(long, default_value_t = 0)]
    max_gap_ms: u64,
}

#[derive(Args, Clone)]
struct RunArgs {
    /// Six seconds at the default segment length
    #[arg(long, default_value_t = 180)]
    segments: u32,
    #[arg(long, default_value_t = 33)]
    segment_ms: u32,
    #[arg(long, default_value_t = 33)]
    slot_ms: u32,
    /// auto (0, not declared), direct (1) or reflected (2)
    #[arg(long, default_value = "auto", value_parser = parse_mode)]
    mode: u8,
    /// Leave the QR emitter off
    #[arg(long)]
    no_qr: bool,
    /// Also link the newest beacon block per source, as the notaries relay them
    #[arg(long)]
    beacons: bool,
    /// Stale tick age, commit delay or coasting time; defaults to just past the policy's bounds
    #[arg(long)]
    attack_ms: Option<u64>,
    /// Post blocks one at a time over HTTP instead of streaming them on /v2/live
    #[arg(long)]
    no_live: bool,
    /// Render real media per segment: `CMD request.json video_out imu_out`
    #[arg(long)]
    render: Option<String>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run one session and write a bundle
    Run {
        #[command(flatten)]
        policy: PolicyArgs,
        #[command(flatten)]
        run: RunArgs,
        #[arg(long)]
        attack: Option<Attack>,
        #[arg(long)]
        out: PathBuf,
    },
    /// Have a bundle carry what its notaries would be asked for, so that it can be checked without
    /// them. Does nothing to one that has it all
    Collect {
        dir: PathBuf,
        #[arg(long = "notary", required = true)]
        notaries: Vec<String>,
        /// Every receipt's place and every tick, not about one receipt a second
        #[arg(long)]
        all: bool,
    },
    /// Say which notaries received which hash and when, for the whole bundle or for one hash or file.
    /// Asks nobody; `verify` says whether it is true
    Received {
        dir: PathBuf,
        /// A hash in hex, or the name of a file under parts/
        what: Option<String>,
    },
    /// Join a recording's film into one file that plays anywhere, with its proof inside
    Seal {
        dir: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// 1 for the first camera, 2 for the second
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u8).range(1..=2))]
        camera: u8,
        /// Asked only if the bundle does not carry its evidence yet (repeatable)
        #[arg(long = "notary")]
        notaries: Vec<String>,
    },
    /// Verify a bundle, or a film that was sealed. Without --online nobody is asked
    Verify {
        dir: PathBuf,
        #[command(flatten)]
        policy: PolicyArgs,
        /// Also ask the notaries for their logs and the beacons for their values, as they are now
        #[arg(long)]
        online: bool,
        #[arg(long)]
        json: bool,
    },
    /// Run an honest session and every attack, and show what catches each
    Attacks {
        #[command(flatten)]
        policy: PolicyArgs,
        #[command(flatten)]
        run: RunArgs,
        #[arg(long)]
        out: PathBuf,
    },
    /// Print the conformance vectors
    Vectors,
    /// Follow a notary's tick stream
    Watch { url: String },
}

fn parse_mode(s: &str) -> Result<u8, String> {
    match s {
        "0" | "auto" => Ok(MODE_UNDECLARED),
        "1" | "direct" => Ok(MODE_DIRECT),
        "2" | "reflected" => Ok(MODE_REFLECTED),
        "3" | "projected" => Ok(MODE_PROJECTED),
        _ => Err("expected auto, direct, reflected, 0, 1 or 2".into()),
    }
}

fn received(m: &Manifest, what: Option<&str>) -> Result<()> {
    let named = |id: &Hash32| m.files.get(&id.to_hex()).cloned().unwrap_or_default();
    let wanted = |id: &Hash32| {
        what.is_none_or(|w| id.to_hex().starts_with(&w.to_lowercase()) || named(id) == w)
    };
    let receipts: Vec<&Block> = (m.blocks.iter().map(|s| &s.block))
        .filter(|b| b.kind == kind::RECEIPT)
        .collect();
    let mut entries: Vec<&Signed> = (m.blocks.iter())
        .filter(|s| matches!(s.block.kind, kind::OPEN | kind::COMMIT | kind::CLOSE))
        .collect();
    entries.sort_by_key(|s| s.block.seq);
    let mut found = false;
    let version = evidence::session_version(entries.iter().map(|s| &s.block));
    for s in entries {
        let id = s.id();
        let files: Vec<&Link> = s.block.raw_links().filter(|l| wanted(&l.id)).collect();
        if !wanted(&id) && files.is_empty() {
            continue;
        }
        found = true;
        println!("{} {}  {id}", s.block.kind_name(), s.block.seq);
        for l in files {
            println!("  holds {}  {}", l.id, named(&l.id));
        }
        for r in receipts
            .iter()
            .filter(|r| r.link(rel::ENTRY) == Some(s.block.told(version)))
        {
            println!("  received by {}  at {}", r.author, r.time_ms);
        }
    }
    anyhow::ensure!(found, "nothing in this bundle has that hash or name");
    Ok(())
}

async fn named(notaries: &[String]) -> Result<Vec<(String, Hash32)>> {
    let c = http();
    let mut urls = Vec::new();
    for u in notaries {
        let (pinned, u) = match u.split_once('@') {
            Some((key, u)) => (Some(key), u),
            None => (None, u.as_str()),
        };
        let u = u.trim_end_matches('/').to_string();
        let pk = match pinned {
            Some(key) => Hash32::from_hex(key)
                .ok_or_else(|| anyhow::anyhow!("a notary is KEY@URL, the key 64 hex characters"))?,
            None => notary_key(&c, &u).await?,
        };
        urls.push((u, pk));
    }
    Ok(urls)
}

async fn policy(a: &PolicyArgs) -> Result<(Policy, Vec<(String, Hash32)>)> {
    let mut trusted = Vec::new();
    for t in &a.trust {
        trusted.push(
            Hash32::from_hex(t)
                .ok_or_else(|| anyhow::anyhow!("--trust takes 64 hex characters"))?,
        );
    }
    let urls = named(&a.notaries).await?;
    trusted.extend(urls.iter().map(|(_, pk)| *pk));
    Ok((
        Policy {
            trusted,
            min_notaries: a.min_notaries,
            max_window_ms: a.max_window_ms,
            max_receipt_age_ms: a.max_receipt_age_ms,
            min_slot_ms: a.min_slot_ms,
            min_segment_ms: a.min_segment_ms,
            max_gap_ms: a.max_gap_ms,
            disowned: vec![],
        },
        urls,
    ))
}

fn print_report(r: &Report) {
    println!(
        "session {}  mode {}  emitters {:#05b}",
        r.session, r.mode, r.emitters
    );
    for c in &r.checks {
        println!(
            "  {} {:<18} {}",
            if c.ok { "ok  " } else { "FAIL" },
            c.name,
            c.detail
        );
    }
    let windows: Vec<i64> = r.slots.iter().filter_map(|s| s.window_ms).collect();
    if let (Some(lo), Some(hi)) = (windows.iter().min(), windows.iter().max()) {
        println!(
            "  forgery window per slot: {lo}..{hi} ms over {} slots, {} segments",
            r.slots.len(),
            r.segments.len()
        );
    }
    for g in &r.gaps {
        let ms =
            g.ms.map_or("an unbounded time".to_string(), |ms| format!("{ms} ms"));
        println!("  unanchored: slots {} to {}, {ms}", g.from_slot, g.to_slot);
    }
    if !r.evidence.complete {
        println!("  not in the recording, so not checked without asking (--online):");
        for m in &r.evidence.missing {
            println!("    {m}");
        }
    }
    if !r.closed {
        println!("  the session was never closed: more may have followed what is here");
    }
    println!("{}", if r.ok { "VERIFIED" } else { "REJECTED" });
}

fn print_film(r: &proof::FilmReport, stands: &[(String, online::Stands)]) {
    println!("session {}", r.session);
    println!("  {} of {} recorded parts are here", r.parts, r.recorded);
    for n in &r.notaries {
        let time = |t: Option<u64>| t.map_or("?".into(), |t| t.to_string());
        println!(
            "  notary {}  {} signatures, {} shown in its log  {}..{} ms",
            n.notary.short(),
            n.signed,
            n.logged,
            time(n.from_ms),
            time(n.to_ms)
        );
    }
    if let Some([half, worst]) = r.within_ms {
        println!("  hashed within {half} ms for half of the parts, {worst} ms at most");
    }
    match &r.drawn {
        Some(d) => println!(
            "  at {} of {} moments the notaries' ticks drew: within {}",
            d.held,
            d.moments,
            d.within_ms.map_or("?".into(), |[half, worst]| format!(
                "{half} ms for half, {worst} ms at most"
            ))
        ),
        None => println!("  the notaries did not draw which signatures were kept"),
    }
    for (url, s) in stands {
        match s {
            online::Stands::ByAll => println!("  {url} stands by its signatures"),
            online::Stands::Silent => println!("  {url} did not answer; its signatures count"),
            online::Stands::Denies(how) => {
                println!("  {url} went back on its word and does not count: {how}")
            }
        }
    }
    if !r.closed {
        println!("  the recording was never closed: more may have followed");
    } else {
        println!("  how soon after its last picture it was ended, only the whole recording shows");
    }
    for p in &r.problems {
        println!("  FAIL {p}");
    }
    println!("{}", if r.ok { "VERIFIED" } else { "REJECTED" });
}

fn run_cfg(p: &PolicyArgs, r: &RunArgs, attack: Option<Attack>, out: PathBuf) -> RunCfg {
    RunCfg {
        notaries: (p.notaries.iter())
            .map(|n| {
                n.split_once('@')
                    .map_or(n.as_str(), |(_, url)| url)
                    .to_string()
            })
            .collect(),
        segments: r.segments,
        segment_ms: r.segment_ms,
        slot_ms: r.slot_ms,
        mode: r.mode,
        emitters: if r.no_qr {
            EMIT_SCREEN
        } else {
            EMIT_SCREEN | EMIT_QR
        },
        beacons: r.beacons,
        attack,
        attack_ms: r
            .attack_ms
            .unwrap_or(p.max_window_ms.max(p.max_receipt_age_ms) + 1500),
        live: !r.no_live,
        max_receipt_age_ms: p.max_receipt_age_ms,
        render: r.render.clone(),
        out,
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Run {
            policy: p,
            run: r,
            attack,
            out,
        } => {
            let o = run(&run_cfg(&p, &r, attack, out.clone())).await?;
            for n in &o.notes {
                println!("note: {n}");
            }
            let count = |k: u8| {
                o.manifest
                    .blocks
                    .iter()
                    .filter(|s| s.block.kind == k)
                    .count()
            };
            println!(
                "wrote {} ({} commits, {} receipts)",
                out.display(),
                count(kind::COMMIT),
                count(kind::RECEIPT)
            );
        }
        Cmd::Collect { dir, notaries, all } => {
            let mut m = Manifest::load(&dir)?;
            let urls = named(&notaries).await?;
            let keys: Vec<Hash32> = urls.iter().map(|(_, key)| *key).collect();
            let had = m.evidence.clone();
            let (checks, before) = alethes_core::evidence::check(&m, &keys);
            let right = checks.iter().all(|c| c.ok);
            if !(right && before.complete && (!all || before.every == Some(1))) {
                collect(&http(), &mut m, &urls, all).await;
                if m.evidence != had {
                    m.save(&dir)?;
                }
                if all && m.evidence.as_ref().is_some_and(|e| e.every > 1) {
                    println!("not every receipt and tick could be had: what was there stays");
                }
                for what in alethes_core::evidence::check(&m, &keys).1.missing {
                    println!("not found: {what}");
                }
            }
        }
        Cmd::Received { dir, what } => received(&Manifest::load(&dir)?, what.as_deref())?,
        Cmd::Seal {
            dir,
            out,
            camera,
            notaries,
        } => {
            let mut m = Manifest::load(&dir)?;
            if m.evidence.is_none() {
                collect(&http(), &mut m, &named(&notaries).await?, false).await;
            }
            let (bytes, proof) = alethes_cli::seal(&m, &dir, camera)?;
            let bare = proof.kept.iter().filter(|k| k.logged.is_none()).count();
            let size = proof::boxed(&proof).len();
            std::fs::write(&out, &bytes)?;
            println!(
                "wrote {} ({:.1} MB, {:.1}% of it proof) with {} signatures, {} of them shown in the notary's log",
                out.display(),
                bytes.len() as f64 / 1e6,
                100.0 * size as f64 / bytes.len() as f64,
                proof.kept.len(),
                proof.kept.len() - bare
            );
        }
        Cmd::Verify {
            dir,
            policy: p,
            online: on,
            json,
        } if dir.is_file() => {
            let (pol, urls) = policy(&p).await?;
            let bytes = std::fs::read(&dir)?;
            let asked = if on { &urls[..] } else { &[] };
            let (report, stands) = alethes_cli::check_film(&http(), &bytes, &pol, asked).await?;
            if json {
                let all = serde_json::json!({ "film": report, "notaries_now": stands });
                println!("{}", serde_json::to_string_pretty(&all)?);
            } else {
                print_film(&report, &stands);
            }
            if !report.ok {
                std::process::exit(1);
            }
        }
        Cmd::Verify {
            dir,
            policy: p,
            online: on,
            json,
        } => {
            let (pol, urls) = policy(&p).await?;
            let m = Manifest::load(&dir)?;
            let parts = dir.join("parts");
            let report = match on {
                true => online::judge(&http(), &m, &parts, &pol, &urls).await,
                false => online::judge(&http(), &m, &parts, &pol, &[]).await,
            };
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print_report(&report);
            }
            if !report.ok {
                std::process::exit(1);
            }
        }
        Cmd::Attacks {
            policy: p,
            run: r,
            out,
        } => {
            let (pol, urls) = policy(&p).await?;
            let mut bad = 0;
            println!(
                "{:<16} {:<10} {:<20} {}",
                "run", "result", "expected to fail", "failed checks"
            );
            for attack in std::iter::once(None).chain(Attack::ALL.into_iter().map(Some)) {
                let name = attack.map_or("honest".to_string(), |a| format!("{a:?}"));
                let dir = out.join(name.to_lowercase());
                let o = run(&run_cfg(&p, &r, attack, dir.clone())).await?;
                let mut report = verify(&o.manifest, Some(&dir.join("parts")), &pol);
                report
                    .checks
                    .extend(online::checks(&http(), &o.manifest, &urls).await);
                let failed: Vec<&str> = report
                    .checks
                    .iter()
                    .filter(|c| !c.ok)
                    .map(|c| c.name)
                    .collect();
                let (good, want) = match attack {
                    None => (failed.is_empty(), "nothing"),
                    Some(a) => (failed.contains(&a.caught_by()), a.caught_by()),
                };
                bad += usize::from(!good);
                let verdict = match (attack.is_some(), good) {
                    (false, true) => "verified",
                    (true, true) => "caught",
                    (false, false) => "BROKEN",
                    (true, false) => "MISSED",
                };
                println!("{name:<16} {verdict:<10} {want:<20} {}", failed.join(", "));
                // a run that went wrong says why, so it need not be repeated to find out
                for c in report.checks.iter().filter(|c| !good && !c.ok) {
                    println!("{:<16} {}: {}", "", c.name, c.detail);
                }
                for n in &o.notes {
                    println!("{:<16} note: {n}", "");
                }
            }
            if bad > 0 {
                anyhow::bail!("{bad} runs did not behave as expected");
            }
        }
        Cmd::Vectors => println!("{}", serde_json::to_string_pretty(&vectors::generate())?),
        Cmd::Watch { url } => {
            let c = http();
            let n = alethes_cli::Notary::connect(&c, &url, false).await?;
            println!("notary {}", n.pk);
            let mut last = None;
            loop {
                if let Some(t) = n.newest() {
                    if last != Some(t.block.seq) {
                        last = Some(t.block.seq);
                        let links: Vec<String> = t
                            .block
                            .links
                            .iter()
                            .filter(|l| l.rel != rel::PREV)
                            .map(|l| {
                                format!("{}:{}", rel::name(l.rel).unwrap_or("?"), l.id.short())
                            })
                            .collect();
                        println!(
                            "tick {:>7}  {}  entries {}  links [{}]",
                            t.block.seq,
                            t.id().short(),
                            t.block.tick_data().map_or(0, |d| d.count),
                            links.join(" ")
                        );
                    }
                }
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
        }
    }
    Ok(())
}
