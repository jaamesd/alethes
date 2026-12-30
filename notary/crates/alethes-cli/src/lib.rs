//! Reference recorder: runs a session against live notaries, honestly or as
//! one of several attackers, and writes a bundle.
use alethes_core::bundle::Manifest;
use alethes_core::pattern::{
    Pattern, derive, shown, slot_seed, steady_symbols, symbols, synthetic_media,
};
use alethes_core::*;
use anyhow::{Context, Result, anyhow, bail};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub mod collect;
pub mod notary;
pub mod online;
pub use notary::{Notary, Reply, http, notary_key};

/// A notary that has not ticked for this long is treated as stalled.
pub const STALE_AFTER: Duration = Duration::from_millis(2500);

// a slot up for less than this before a cut has no frame in that segment
const FRAME_GUARD: Duration = Duration::from_millis(5);
// how long the end of a run waits for receipts still on their way
const DRAIN: Duration = Duration::from_secs(3);

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Attack {
    /// Show a pattern derived from old ticks, as pre-rendered footage would
    StaleEntropy,
    /// Hold each commit back to buy rendering time
    DelayedCommit,
    /// Display something other than the derived pattern
    WrongPattern,
    /// Present committed segments in a different order
    Reorder,
    /// Replace a committed segment with an alternative history
    Fork,
    /// Change media bytes after committing
    TamperMedia,
    /// Back-date commits with receipts the notary never signed
    ForgedReceipt,
    /// Derive the pattern from a tick the notary never published
    ForgedTick,
    /// Ignore commit receipts so later challenges do not depend on content
    Precomputed,
    /// Show one challenge at the start, then keep committing without any
    Coast,
    /// Close long after the last commit, as after throwing the real end away. What there is stays
    /// proven, so no check fails; the report does not call the recording closed
    LateClose,
}

impl Attack {
    pub const ALL: [Attack; 10] = [
        Attack::StaleEntropy,
        Attack::DelayedCommit,
        Attack::WrongPattern,
        Attack::Reorder,
        Attack::Fork,
        Attack::TamperMedia,
        Attack::ForgedReceipt,
        Attack::ForgedTick,
        Attack::Precomputed,
        Attack::Coast,
    ];

    /// The verifier check that must fail for this attack to count as caught.
    pub fn caught_by(self) -> &'static str {
        match self {
            Attack::StaleEntropy | Attack::DelayedCommit => "timing.window",
            Attack::WrongPattern => "pattern.synthetic",
            Attack::Reorder => "chain",
            Attack::Fork => "receipts.coverage",
            Attack::TamperMedia => "parts",
            Attack::ForgedReceipt => "receipts",
            Attack::ForgedTick => "ticks",
            Attack::Precomputed => "slots.receipts",
            Attack::Coast => "slots.cadence",
            Attack::LateClose => "closed",
        }
    }
}

#[derive(Clone)]
pub struct RunCfg {
    pub notaries: Vec<String>,
    pub segments: u32,
    pub segment_ms: u32,
    pub slot_ms: u32,
    pub mode: u8,
    pub emitters: u8,
    /// Link the newest beacon block per source, as the notaries relay them
    pub beacons: bool,
    pub attack: Option<Attack>,
    /// Stale tick age, commit delay, or how far past the bound a coasting or precomputed run goes
    pub attack_ms: u64,
    /// Stream blocks over the notary's WebSocket instead of posting them one by one
    pub live: bool,
    /// With no notary in reach and no receipt newer than this, slots name the
    /// newest block as it is; the examiner's policy has to allow as much
    pub max_receipt_age_ms: u64,
    /// Command that renders real media for a segment: `cmd request.json video_out imu_out`
    pub render: Option<String>,
    pub out: PathBuf,
}

pub struct Outcome {
    pub manifest: Manifest,
    pub notes: Vec<String>,
}

struct AbortOnDrop(tokio::task::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

struct Session<'a> {
    ns: &'a [Notary],
    key: Keypair,
}

impl Session<'_> {
    // nothing here waits: each notary's connection sends, and re-sends, on its own
    fn send(&self, block: &Signed) {
        let entry = block.entry().expect("session blocks are signed");
        for n in self.ns {
            n.send(entry);
        }
    }

    async fn settle(&self, block: &Signed, wait: Duration) -> Vec<Reply> {
        let (deadline, id) = (
            tokio::time::Instant::now() + wait,
            block.block.told(SESSION_VERSION),
        );
        futures_util::future::join_all(self.ns.iter().map(|n| n.settled(&id, deadline))).await
    }

    /// What a slot mixes in from the session's own chain: each notary's
    /// newest receipt, and the newest block any of them is for. Cut off from
    /// every notary, `unreceipted` is the newest block there is instead.
    fn held(&self, unreceipted: Option<Hash32>) -> Vec<Link> {
        let newest: Vec<(usize, Hash32, Signed)> =
            self.ns.iter().filter_map(|n| n.newest_receipt()).collect();
        let mut links: Vec<Link> = newest
            .iter()
            .map(|(_, _, r)| Link::to(rel::RECEIPT, r.id()))
            .collect();
        let latest = newest.iter().max_by_key(|(at, ..)| *at);
        let receipted = latest.map(|(_, block, _)| *block);
        links.extend(
            unreceipted
                .or(receipted)
                .map(|id| Link::to(rel::LATEST, id)),
        );
        links
    }
}

struct Part {
    name: String,
    rel: u8,
    data: Vec<u8>,
    on_disk: bool,
}

impl Part {
    fn link(&self) -> Link {
        Link::raw(self.rel, h(&self.data), self.data.len() as u64)
    }
}

enum Media {
    Ready(Vec<Part>),
    Rendering(tokio::task::JoinHandle<Result<Vec<Part>>>),
}

// a segment whose cut has been taken, waiting for its media to be hashed
struct Job {
    index: u32,
    t_start_ms: u64,
    t_end_ms: u64,
    cut: tokio::time::Instant,
    slots: Vec<Hash32>,
    media: Media,
}

/// One segment as the `--render` command is told about it.
pub struct RenderSegment {
    pub index: u32,
    pub mode: u8,
    pub t0_ms: u64,
    pub t_start_ms: u64,
    pub t_end_ms: u64,
    pub wrong: bool,
}

/// A slot as it appears on screen: held colours, its own text, and both symbols' texts.
pub struct OnScreen {
    pub index: u64,
    pub t_ms: u64,
    pub shown: Pattern,
    pub symbols: [Option<String>; 2],
}

/// `slots` and `own` hold every slot from slot 0; `visible` picks the ones to describe.
pub fn on_screen(
    sid: &Hash32,
    slots: &[Block],
    own: &[Pattern],
    visible: std::ops::Range<usize>,
    slot_ms: u32,
    steady: bool,
) -> Vec<OnScreen> {
    visible
        .map(|k| {
            let mut shown = shown(own, k, slot_ms);
            let mut texts = symbols(own, k);
            if steady {
                (shown.symbol, texts) = (0, steady_symbols(sid, own, k, slot_ms));
            }
            OnScreen {
                index: slots[k].seq,
                t_ms: slots[k].time_ms,
                shown,
                symbols: texts,
            }
        })
        .collect()
}

/// The `--render` request for one segment and the slots on screen during it.
pub fn render_request(sid: &Hash32, seg: &RenderSegment, visible: &[OnScreen]) -> Value {
    let described: Vec<Value> = visible
        .iter()
        .map(|v| {
            let p = &v.shown;
            serde_json::json!({
                "index": v.index, "t_ms": v.t_ms, "rgb": p.rgb, "rgb2": p.rgb2, "qr": p.qr,
                "symbol": p.symbol, "torch_level": p.torch_level, "shown": v.symbols,
            })
        })
        .collect();
    serde_json::json!({
        "session": sid, "index": seg.index, "mode": seg.mode, "t0_ms": seg.t0_ms, "t_start_ms": seg.t_start_ms,
        "t_end_ms": seg.t_end_ms, "wrong": seg.wrong, "slots": described,
    })
}

// runs the render command for one segment; its two output files are the segment's parts
async fn render(cmd: String, out: PathBuf, index: u32, request: Value) -> Result<Vec<Part>> {
    let dir = out.join("parts");
    let req = out.join(format!("render_{index:05}.json"));
    let (video, imu) = (format!("seg_{index:05}.mp4"), format!("imu_{index:05}.bin"));
    tokio::fs::write(&req, serde_json::to_vec(&request)?).await?;
    let status = tokio::process::Command::new("sh")
        .arg("-c")
        .arg(format!("{cmd} \"$1\" \"$2\" \"$3\""))
        .arg("render")
        .arg(&req)
        .arg(dir.join(&video))
        .arg(dir.join(&imu))
        .status()
        .await
        .context("running the render command")?;
    if !status.success() {
        bail!("render command failed for segment {index}");
    }
    let mut parts = Vec::new();
    for (name, rel) in [(video, rel::VIDEO), (imu, rel::IMU)] {
        let data = tokio::fs::read(dir.join(&name)).await?;
        parts.push(Part {
            name,
            rel,
            data,
            on_disk: true,
        });
    }
    Ok(parts)
}

// what the slot timer and the commit timer share
struct Live {
    slots: Vec<Block>,
    // each slot's own pattern, the seeds being one running mix
    own: Vec<Pattern>,
    began: Vec<tokio::time::Instant>,
    // slots before this index are linked by a commit
    cut: usize,
    // the newest session block signed, receipted or not
    head: Hash32,
    extra_ticks: Vec<Signed>,
    used_beacons: HashMap<Hash32, Block>,
}

fn tick_links(ticks: impl Iterator<Item = Signed>) -> Vec<Link> {
    ticks.map(|t| Link::to(rel::TICK, t.id())).collect()
}

pub async fn run(cfg: &RunCfg) -> Result<Outcome> {
    let c = http();
    if cfg.notaries.is_empty() {
        bail!("at least one notary is required");
    }
    if cfg.slot_ms < MIN_SLOT_MS || cfg.segment_ms < MIN_SEGMENT_MS {
        bail!("slot_ms must be at least {MIN_SLOT_MS} and segment_ms at least {MIN_SEGMENT_MS}");
    }
    let mut ns = Vec::new();
    for url in &cfg.notaries {
        ns.push(Notary::connect(&c, url, cfg.live).await?);
    }
    for n in &ns {
        for _ in 0..100 {
            if n.newest().is_some() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        n.newest()
            .ok_or_else(|| anyhow!("no tick from {}", n.url))?;
    }
    let ns = Arc::new(ns);

    // newest beacon block per source across the notaries, and every one that was offered
    let newest_beacons: Arc<Mutex<BTreeMap<String, Block>>> = Arc::default();
    let _beacon_task = cfg.beacons.then(|| {
        let (newest, ns, c) = (newest_beacons.clone(), ns.clone(), c.clone());
        AbortOnDrop(tokio::spawn(async move {
            loop {
                for n in ns.iter() {
                    for b in n.beacons(&c).await.unwrap_or_default() {
                        let Some(d) = b.beacon_data() else {
                            continue;
                        };
                        let mut g = newest.lock().unwrap();
                        if g.get(&d.source).is_none_or(|old| old.seq < b.seq) {
                            g.insert(d.source, b);
                        }
                    }
                }
                tokio::time::sleep(Duration::from_millis(1000)).await;
            }
        }))
    });
    if cfg.beacons {
        for _ in 0..40 {
            if !newest_beacons.lock().unwrap().is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    std::fs::create_dir_all(cfg.out.join("parts"))?;
    let key = Keypair::generate();
    let pk = key.public();
    let open_ticks: Vec<Hash32> = ns
        .iter()
        .filter_map(|n| n.newest())
        .map(|t| t.id())
        .collect();
    let open = Signed::told(
        Block::open(
            pk,
            now_ms(),
            &open_ticks,
            &OpenData {
                version: SESSION_VERSION,
                mode: cfg.mode,
                emitters: cfg.emitters,
                slot_ms: cfg.slot_ms,
                segment_ms: cfg.segment_ms,
                nonce: Hash32(rand::random()),
                device: format!("alethes-cli/{}", env!("CARGO_PKG_VERSION")),
            },
        ),
        &key,
    );
    let sid = open.id();
    let s = Session { ns: &ns, key };
    let mut notes = Vec::new();
    s.send(&open);
    let opened = s.settle(&open, DRAIN + DRAIN).await;
    if !opened.iter().any(|r| matches!(r, Reply::Receipt(_))) {
        let why = opened.iter().find_map(|r| match r {
            Reply::Refused(why) => Some(why.clone()),
            _ => None,
        });
        bail!(
            "no notary accepted the block: {}",
            why.unwrap_or("no answer".into())
        );
    }
    let open_held = s.held(None);

    let attack = cfg.attack;
    let mut files = BTreeMap::new();
    let mut commits: Vec<Signed> = Vec::new();
    let mut prev = sid;
    let mut writes = Vec::new();
    let impostor = Keypair::generate();
    let slot_every = Duration::from_millis(cfg.slot_ms as u64);
    let segment = Duration::from_millis(cfg.segment_ms as u64);
    // some attacks only show once the session has outlasted a bound, whatever length was asked for
    let outlast = |ms: u64| cfg.segments.max(2 + (ms / cfg.segment_ms as u64) as u32);
    let segments = match attack {
        Some(Attack::Coast) => {
            outlast(cfg.slot_ms as u64 + 2 * cfg.segment_ms as u64 + cfg.attack_ms)
        }
        Some(Attack::Precomputed) => outlast(cfg.attack_ms),
        _ => cfg.segments,
    };
    let live = Mutex::new(Live {
        slots: vec![],
        own: vec![],
        began: vec![],
        cut: 0,
        head: sid,
        extra_ticks: vec![],
        used_beacons: HashMap::new(),
    });
    let t0 = now_ms();
    let start = tokio::time::Instant::now();

    // the mix runs on its own clock: nothing in it waits for a segment or a commit
    let slot_loop = async {
        let mut timer = tokio::time::interval_at(start, slot_every);
        timer.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            timer.tick().await;
            let mut forged: Vec<Signed> = Vec::new();
            let mut mixed: Vec<Link> = match attack {
                Some(Attack::StaleEntropy) => {
                    let cutoff = now_ms().saturating_sub(cfg.attack_ms);
                    tick_links(ns.iter().filter_map(|n| n.newest_before(cutoff)))
                }
                Some(Attack::ForgedTick) => {
                    forged.extend(ns.iter().filter_map(|n| n.newest()).map(|real| {
                        // entropy of the forger's choosing, so the pattern is known in advance
                        let mut block = real.block.clone();
                        let data = TickData {
                            entropy: h(b"chosen in advance"),
                            ..block.tick_data().expect("accepted ticks are well formed")
                        };
                        block.data = data.canon();
                        Signed::sign(block, &impostor)
                    }));
                    tick_links(forged.iter().cloned())
                }
                // with no notary in reach the patterns carry on, unanchored
                _ => tick_links(ns.iter().filter_map(|n| n.fresh())),
            };
            // a margin, so that no examiner's clock reading can call the last receipt fresh
            let stale = Duration::from_millis(cfg.max_receipt_age_ms + 50);
            let cut_off = mixed.is_empty()
                && ns
                    .iter()
                    .all(|n| n.receipt_age().is_none_or(|age| age > stale));
            mixed.extend(if attack == Some(Attack::Precomputed) {
                open_held.clone()
            } else {
                s.held(cut_off.then(|| live.lock().unwrap().head))
            });
            {
                let mut g = live.lock().unwrap();
                g.extra_ticks.append(&mut forged);
                for b in newest_beacons.lock().unwrap().values() {
                    mixed.push(Link::to(rel::BEACON, b.id()));
                    g.used_beacons.insert(b.id(), b.clone());
                }
                let seq = g.slots.len() as u64;
                let after = g.slots.last().map_or(sid, |sl| sl.id());
                let slot = Block::slot(pk, seq, now_ms(), after, mixed);
                let before = g.own.last().map_or(sid, |p| p.seed);
                let seed = slot_seed(&slot, &before);
                g.own.push(derive(&sid, seq, seed));
                g.slots.push(slot);
                g.began.push(tokio::time::Instant::now());
            }
            if attack == Some(Attack::Coast) {
                std::future::pending::<()>().await;
            }
        }
    };

    // Segments are cut on their own clock. A cut only notes which slots began
    // and starts the media on its way; nothing in it waits for a hash or a notary.
    let (jobs, mut cut_jobs) = tokio::sync::mpsc::unbounded_channel::<Job>();
    let cutter = async {
        let jobs = jobs;
        let mut timer = tokio::time::interval_at(start + segment, segment);
        let mut t_start = t0;
        for index in 0..segments {
            timer.tick().await;
            let (t_end, cut) = (now_ms(), tokio::time::Instant::now());
            let wrong = attack == Some(Attack::WrongPattern);
            let (slots, media) = {
                let mut g = live.lock().unwrap();
                let first = g.cut;
                while g.cut < g.slots.len() && g.began[g.cut] + FRAME_GUARD <= cut {
                    g.cut += 1;
                }
                let linked = first..g.cut;
                let media = match &cfg.render {
                    Some(cmd) => {
                        let seg = RenderSegment {
                            index,
                            mode: cfg.mode,
                            t0_ms: t0,
                            t_start_ms: t_start,
                            t_end_ms: t_end,
                            wrong,
                        };
                        // the slot still showing when the segment began is on screen too
                        let visible = first.saturating_sub(1)..g.cut;
                        let seen = on_screen(
                            &sid,
                            &g.slots,
                            &g.own,
                            visible,
                            cfg.slot_ms,
                            cfg.emitters & EMIT_STEADY != 0,
                        );
                        let request = render_request(&sid, &seg, &seen);
                        Media::Rendering(tokio::spawn(render(
                            cmd.clone(),
                            cfg.out.clone(),
                            index,
                            request,
                        )))
                    }
                    None => {
                        let displayed: Vec<(u32, Hash32)> = linked
                            .clone()
                            .map(|k| {
                                let seed = if wrong {
                                    Hash32(rand::random())
                                } else {
                                    g.own[k].seed
                                };
                                (k as u32, seed)
                            })
                            .collect();
                        let padding: Vec<u8> = (0..4096).map(|_| rand::random::<u8>()).collect();
                        let mut imu = b"IMU1".to_vec();
                        imu.extend((0..600).map(|_| rand::random::<u8>()));
                        Media::Ready(vec![
                            Part {
                                name: format!("seg_{index:05}.bsyn"),
                                rel: rel::SYNTHETIC,
                                data: synthetic_media(&displayed, &padding),
                                on_disk: false,
                            },
                            Part {
                                name: format!("imu_{index:05}.bin"),
                                rel: rel::IMU,
                                data: imu,
                                on_disk: false,
                            },
                        ])
                    }
                };
                let slots: Vec<Hash32> = g.slots[linked].iter().map(|sl| sl.id()).collect();
                (slots, media)
            };
            let job = Job {
                index,
                t_start_ms: t_start,
                t_end_ms: t_end,
                cut,
                slots,
                media,
            };
            jobs.send(job).ok().context("the commit worker stopped")?;
            t_start = t_end;
        }
        anyhow::Ok(())
    };

    // Commits leave in chain order as soon as their media is hashed, without
    // waiting for the receipt of the one before; files are written afterwards.
    let committer = async {
        while let Some(job) = cut_jobs.recv().await {
            let parts = match job.media {
                Media::Ready(parts) => parts,
                Media::Rendering(task) => task.await.context("render task")??,
            };
            let raw: Vec<Link> = parts.iter().map(|p| p.link()).collect();
            let commit = Signed::told(
                Block::commit(
                    pk,
                    job.index as u64 + 1,
                    job.t_end_ms,
                    prev,
                    sid,
                    &job.slots,
                    &raw,
                    job.t_start_ms,
                ),
                &s.key,
            );
            if attack == Some(Attack::DelayedCommit) {
                tokio::time::sleep_until(job.cut + Duration::from_millis(cfg.attack_ms)).await;
            }
            s.send(&commit);
            prev = commit.id();
            live.lock().unwrap().head = prev;
            commits.push(commit);
            for p in parts {
                files.insert(h(&p.data).to_hex(), p.name.clone());
                if !p.on_disk {
                    let path = cfg.out.join("parts").join(&p.name);
                    writes.push(tokio::task::spawn_blocking(move || {
                        std::fs::write(path, p.data)
                    }));
                }
            }
        }
        anyhow::Ok(())
    };
    tokio::select! {
        biased;
        done = async { tokio::try_join!(cutter, committer) } => { done?; }
        _ = slot_loop => unreachable!("the slot timer never ends"),
    }
    for w in writes {
        w.await.context("writing a part")??;
    }
    let Live {
        mut slots,
        cut,
        extra_ticks,
        mut used_beacons,
        ..
    } = live.into_inner().unwrap();
    // slots that went up after the last cut were never committed
    slots.truncate(cut);
    let all_slots = slots;

    if attack == Some(Attack::Fork) && commits.len() >= 2 {
        // rewrite history from the second commit onward; the notary has already seen the original
        // the forger presents the fork, so the close and the head follow it too
        prev = commits[0].id();
        for i in 1..commits.len() {
            let old = &commits[i].block;
            let data: Vec<u8> = (0..2048).map(|_| rand::random::<u8>()).collect();
            let name = format!("alt_{i:05}.bsyn");
            std::fs::write(cfg.out.join("parts").join(&name), &data)?;
            let alt = Link::raw(rel::SYNTHETIC, h(&data), data.len() as u64);
            files.insert(alt.id.to_hex(), name);
            let mut links: Vec<Link> = old
                .links
                .iter()
                .filter(|l| l.rel != rel::PREV && l.rel != rel::SYNTHETIC)
                .copied()
                .collect();
            links.extend([Link::to(rel::PREV, prev), alt]);
            let block = Block::new(
                old.kind,
                old.author,
                old.seq,
                old.time_ms,
                links,
                old.data.clone(),
            );
            let alt = Signed::told(block, &s.key);
            if i == 1 {
                s.send(&alt);
                notes.push(match s.settle(&alt, DRAIN).await.swap_remove(0) {
                    Reply::Receipt(_) => "notary ACCEPTED the forked commit".into(),
                    Reply::Refused(e) => format!("notary refused the forked commit: {e}"),
                    Reply::Pending => "no notary answered for the forked commit".into(),
                });
            }
            prev = alt.id();
            commits[i] = alt;
        }
    }

    if attack == Some(Attack::LateClose) {
        tokio::time::sleep(Duration::from_millis(cfg.attack_ms)).await;
    }
    let close = Signed::told(
        Block::close(pk, commits.len() as u64 + 1, now_ms(), prev, sid),
        &s.key,
    );
    // the close is last in every queue, so its answer means everything before it was answered
    s.send(&close);
    let closed = s.settle(&close, DRAIN).await;
    for (n, reply) in ns.iter().zip(&closed) {
        match reply {
            Reply::Receipt(_) => {}
            Reply::Refused(why) => notes.push(format!("{}: {why}", n.url)),
            Reply::Pending => notes.push(format!("{}: did not answer in time", n.url)),
        }
    }
    let close = if closed.iter().any(|r| matches!(r, Reply::Receipt(_))) {
        Some(close)
    } else {
        notes.insert(0, "no notary accepted the close".into());
        None
    };
    let head = close.as_ref().map_or(prev, |cl| cl.id());
    let mut receipts: Vec<Signed> = ns.iter().flat_map(|n| n.receipts()).collect();
    // A receipt its notary later replaced is kept only where a slot mixed it in,
    // and only with its tick: nothing else still depends on it.
    let mixed: HashSet<Hash32> = all_slots
        .iter()
        .flat_map(|sl| sl.links_of(rel::RECEIPT))
        .collect();
    let with_tick = |r: &Signed| {
        let tick = r.block.link(rel::TICK);
        tick.is_some_and(|t| ns.iter().any(|n| n.by_id(&t).is_some()))
    };
    let replaced = ns.iter().flat_map(|n| n.repeated());
    receipts.extend(replaced.filter(|r| mixed.contains(&r.id()) && with_tick(r)));

    // every tick the open, a slot or a receipt links has to travel with the bundle
    let mut wanted: Vec<Hash32> = open.block.links_of(rel::TICK).collect();
    wanted.extend(all_slots.iter().flat_map(|sl| sl.links_of(rel::TICK)));
    wanted.extend(receipts.iter().filter_map(|r| r.block.link(rel::TICK)));
    let forged: HashSet<Hash32> = extra_ticks.iter().map(|t| t.id()).collect();
    let mut ticks: BTreeMap<(Hash32, u64), Signed> = BTreeMap::new();
    let mut have: HashSet<Hash32> = HashSet::new();
    for id in wanted {
        if forged.contains(&id) || !have.insert(id) {
            continue;
        }
        let mut found = None;
        // a receipt can name the tick being sealed, which is published a moment later
        for attempt in 0..20 {
            found = ns.iter().find_map(|n| n.by_id(&id));
            for n in ns.iter().filter(|_| attempt % 5 == 4) {
                found = found.or(n.block(&c, &id).await.ok());
            }
            if found.is_some() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        let t = found.ok_or_else(|| anyhow!("no notary holds tick {}", id.short()))?;
        ticks.insert((t.block.author, t.block.seq), t);
    }
    // recommended by the bundle rules: the beacons the included ticks link, where a notary still serves them
    for id in ticks.values().flat_map(|t| t.block.links_of(rel::BEACON)) {
        if used_beacons.contains_key(&id) {
            continue;
        }
        let mut found = ns.iter().find_map(|n| n.announced(&id));
        if found.is_none() {
            for n in ns.iter() {
                found = n.block(&c, &id).await.ok().map(|b| b.block);
                if found.is_some() {
                    break;
                }
            }
        }
        if let Some(b) = found.filter(|b| b.kind == kind::BEACON) {
            used_beacons.insert(id, b);
        }
    }
    // a timestamp service's answer is read against the tick it covers, so that tick comes too
    for covered in used_beacons.values().filter_map(|b| b.link(rel::TICK)) {
        if let Some(t) = ns.iter().find_map(|n| n.by_id(&covered)) {
            ticks.insert((t.block.author, t.block.seq), t);
        }
    }
    let mut ticks: Vec<Signed> = ticks.into_values().collect();
    ticks.extend(extra_ticks);

    match attack {
        Some(Attack::Reorder) if commits.len() >= 3 => {
            // the block list has no order to shuffle, so trade places on the chain itself
            let (a, b) = (commits[1].block.seq, commits[2].block.seq);
            for (i, seq) in [(1, b), (2, a)] {
                let mut block = commits[i].block.clone();
                block.seq = seq;
                commits[i] = Signed::told(block, &s.key);
            }
        }
        Some(Attack::TamperMedia) => {
            let name = files
                .values()
                .find(|n| n.starts_with("seg_"))
                .expect("a segment exists");
            let path = cfg.out.join("parts").join(name);
            let mut data = std::fs::read(&path)?;
            let last = data.len() - 1;
            data[last] ^= 0xff;
            std::fs::write(&path, data)?;
        }
        Some(Attack::ForgedReceipt) => {
            let told = |cm: &Signed| cm.block.told(SESSION_VERSION);
            let commit_ids: Vec<Hash32> = commits.iter().map(told).collect();
            for r in receipts.iter_mut().filter(|r| {
                r.block
                    .link(rel::ENTRY)
                    .is_some_and(|e| commit_ids.contains(&e))
            }) {
                let mut block = r.block.clone();
                block.time_ms = block.time_ms.saturating_sub(cfg.attack_ms);
                *r = Signed::sign(block, &impostor);
            }
        }
        _ => {}
    }

    let mut beacons: Vec<Block> = used_beacons.into_values().collect();
    beacons.sort_by_key(|b| (b.data.clone(), b.seq));
    let mut blocks = vec![open];
    blocks.extend(commits);
    blocks.extend(close);
    blocks.extend(all_slots.into_iter().map(Signed::bare));
    blocks.extend(receipts);
    blocks.extend(ticks);
    blocks.extend(beacons.into_iter().map(Signed::bare));
    let mut manifest = Manifest {
        version: VERSION,
        head,
        blocks,
        files,
        evidence: None,
    };
    // kept before anybody is asked, so that nothing is lost if this ends here
    manifest.save(&cfg.out)?;
    let known: Vec<(String, Hash32)> = ns.iter().map(|n| (n.url.clone(), n.pk)).collect();
    collect::collect(&c, &mut manifest, &known, false).await;
    manifest.save(&cfg.out)?;
    Ok(Outcome { manifest, notes })
}

/// One camera's film with its proof behind it, and the proof. Nobody is asked: it is taken from the evidence.
pub fn seal(m: &Manifest, dir: &std::path::Path, camera: u8) -> Result<(Vec<u8>, proof::Proof)> {
    let made = proof::Proof::of(m)
        .context("the recording is not whole, or has no evidence from its notaries yet")?;
    let rels = [[rel::INIT, rel::VIDEO], [rel::INIT2, rel::VIDEO2]][usize::from(camera != 1)];
    let mut film = vec![];
    let ids = made.chain.iter();
    for id in ids.flat_map(|b| rels.iter().filter_map(|rel| b.link(*rel))) {
        let name = m.files.get(&id.to_hex());
        let name = name.filter(|n| !n.contains('/') && !n.contains(".."));
        let part = name.and_then(|n| std::fs::read(dir.join("parts").join(n)).ok());
        film.extend(part.context("part of the film is missing")?);
    }
    let read = proof::Film::read(&film).map_err(anyhow::Error::msg)?;
    let signed = made.kept.iter().map(|k| k.receipt.block.author);
    let trusted: std::collections::BTreeSet<Hash32> = signed.collect();
    let trusted: Vec<Hash32> = trusted.into_iter().collect();
    let own = proof::check(&read, &made, &trusted, &Default::default(), 1);
    // a proof nobody could verify is worse than none
    if !own.ok || own.parts != own.recorded {
        bail!(
            "the film does not fit its recording: {}",
            own.problems.join("; ")
        );
    }
    film.extend(proof::boxed(&made));
    Ok((film, made))
}

/// Checks a film by the proof in it, and asks the notaries whether they stand by it. One that denies what it
/// signed is left out, and the others have to be enough.
pub async fn check_film(
    c: &reqwest::Client,
    file: &[u8],
    policy: &verify::Policy,
    notaries: &[(String, Hash32)],
) -> Result<(proof::FilmReport, Vec<(String, online::Stands)>)> {
    let film = proof::Film::read(file).map_err(anyhow::Error::msg)?;
    let held = film.proof.context("this film carries no proof")?;
    let held = proof::Proof::decode(held).map_err(anyhow::Error::msg)?;
    let said = notaries.iter().map(|(url, key)| {
        let held = &held;
        async move { (url.clone(), online::stands(c, held, url, *key).await) }
    });
    let said = futures_util::future::join_all(said).await;
    let mut disowned: std::collections::HashSet<Hash32> = policy.disowned.iter().copied().collect();
    for ((_, key), (_, stands)) in notaries.iter().zip(&said) {
        if matches!(stands, online::Stands::Denies(_)) {
            disowned.insert(*key);
        }
    }
    let report = proof::check(
        &film,
        &held,
        &policy.trusted,
        &disowned,
        policy.min_notaries,
    );
    Ok((report, said))
}

#[cfg(test)]
mod tests {
    use super::*;
    use alethes_core::pattern::patterns;
    use alethes_core::vectors::Sim;

    fn segment(index: u32, mode: u8) -> RenderSegment {
        RenderSegment {
            index,
            mode,
            t0_ms: 1000,
            t_start_ms: 2000,
            t_end_ms: 3000,
            wrong: false,
        }
    }

    // a Python renderer parses this file: keys, value formats and compact output are a contract
    #[test]
    fn render_request_bytes_are_pinned() {
        let sim = Sim::standard(&|_, _, _| {});
        let own = patterns(&sim.sid, &sim.slots);
        let seen = on_screen(&sim.sid, &sim.slots, &own, 0..2, 500, false);
        let body = render_request(&sim.sid, &segment(0, MODE_REFLECTED), &seen);
        let text = String::from_utf8(serde_json::to_vec(&body).unwrap()).unwrap();
        let want = concat!(
            r#"{"index":0,"mode":2,"#,
            r#""session":"3ad20d693d95e79fcea827bba63f1813ef2c41f16604e2d55d73f63f8216d63e","#,
            r#""slots":[{"index":0,"qr":"HLJA22IAAAADAYM5QLV7OEMO","rgb":[184,210,248],"#,
            r#""rgb2":[248,198,72],"shown":["HLJA22IAAAADAYM5QLV7OEMO",null],"symbol":0,"#,
            r#""t_ms":1700000000700,"torch_level":0.0},"#,
            r#"{"index":1,"qr":"HLJA22IAAAAXLLCY6M67TZ4H","rgb":[0,228,248],"#,
            r#""rgb2":[216,207,184],"#,
            r#""shown":["HLJA22IAAAADAYM5QLV7OEMO","HLJA22IAAAAXLLCY6M67TZ4H"],"symbol":1,"#,
            r#""t_ms":1700000001200,"torch_level":0.2}],"#,
            r#""t0_ms":1000,"t_end_ms":3000,"t_start_ms":2000,"wrong":false}"#
        );
        assert_eq!(text, want);
    }

    #[test]
    fn render_request_lists_what_is_on_screen() {
        let sim = Sim::fast();
        let own = patterns(&sim.sid, &sim.slots);
        // a commit that links slots 4 and 5 while slot 3 was still showing
        let seen = on_screen(&sim.sid, &sim.slots, &own, 3..6, 50, false);
        let body = render_request(&sim.sid, &segment(4, MODE_UNDECLARED), &seen);
        let listed = body["slots"].as_array().unwrap();
        assert_eq!(listed.len(), 3);
        for (entry, (k, upper, lower)) in listed.iter().zip([(3, 0, 2), (4, 4, 2), (5, 4, 2)]) {
            assert_eq!(entry["index"], k);
            assert_eq!(entry["qr"], own[k].qr);
            assert_eq!(entry["symbol"], k % 2);
            assert_eq!(entry["rgb"], serde_json::json!(own[upper].rgb));
            assert_eq!(entry["rgb2"], serde_json::json!(own[lower].rgb2));
            assert_eq!(entry["torch_level"], own[upper].torch_level);
            // both symbols as displayed: this slot's text on its own, the one before on the other
            assert_eq!(entry["shown"][k % 2], own[k].qr);
            assert_eq!(entry["shown"][1 - k % 2], own[k - 1].qr);
            let keys: Vec<&String> = entry.as_object().unwrap().keys().collect();
            let want = [
                "index",
                "qr",
                "rgb",
                "rgb2",
                "shown",
                "symbol",
                "t_ms",
                "torch_level",
            ];
            assert_eq!(keys, want);
        }
        assert_eq!(body["mode"], 0);
        // held: the lower symbol has the text of the slot that set its colour
        let held = on_screen(&sim.sid, &sim.slots, &own, 3..8, 50, true);
        for (v, below) in held.iter().zip([2, 2, 2, 6, 6]) {
            assert_eq!(v.shown.symbol, 0);
            let lower =
                alethes_core::pattern::held_payload(&sim.sid, below, &own[below as usize].seed);
            let texts = [Some(own[v.index as usize].qr.clone()), Some(lower)];
            assert_eq!(v.symbols, texts);
        }
        // before the lower symbol is first drawn there is nothing on it
        let first = on_screen(&sim.sid, &sim.slots, &own, 0..1, 50, false);
        let body = render_request(&sim.sid, &segment(0, MODE_UNDECLARED), &first);
        assert_eq!(body["slots"][0]["shown"][1], Value::Null);
    }
}
