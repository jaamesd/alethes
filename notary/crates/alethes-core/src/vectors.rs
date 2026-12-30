//! Deterministic conformance vectors. Other implementations must reproduce
//! `canonical`, `id` and `seed` byte for byte and must verify every `sig`
//! against the block's `author`.
use crate::block::*;
use crate::bundle::Manifest;
use crate::enc::{Canon, Enc, h};
use crate::evidence::{self, Log};
use crate::merkle;
use crate::pattern::{
    FLASH_MS, epoch, epoch_len, epoch2, mixed_links, patterns, seeds, shown, steady_symbols,
    symbols, synthetic_media,
};
use crate::types::*;
use crate::verify::{Policy, verify_with};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};

pub const T0: u64 = 1_700_000_000_000;
pub const DRAND_SOURCE: &str =
    "drand/52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971";

/// A notary with a fixed key and a clock the caller drives.
pub struct SimNotary {
    pub key: Keypair,
    pub ticks: Vec<Signed>,
    leaves: HashMap<u64, Vec<Hash32>>,
    seq: u64,
    prev: Option<Hash32>,
    pending: Vec<Hash32>,
    mixed: Vec<Link>,
}

impl SimNotary {
    fn new(seed: u8, first_seq: u64) -> Self {
        SimNotary {
            key: Keypair::from_seed([seed; 32]),
            ticks: vec![],
            leaves: HashMap::new(),
            seq: first_seq,
            prev: (first_seq > 0)
                .then(|| h(format!("notary {seed} before the vectors").as_bytes())),
            pending: vec![],
            mixed: vec![],
        }
    }

    pub fn pk(&self) -> Hash32 {
        self.key.public()
    }

    /// Links `link` from the next tick.
    pub fn mix(&mut self, link: Link) {
        self.mixed.push(link);
    }

    pub fn tick(&mut self, time_ms: u64) -> Signed {
        let leaves = std::mem::take(&mut self.pending);
        let data = TickData {
            entropy: h(format!("entropy {} {}", self.pk(), self.seq).as_bytes()),
            root: merkle::root(&leaves),
            count: leaves.len() as u32,
        };
        let mixed = std::mem::take(&mut self.mixed);
        let block = Block::tick(self.pk(), self.seq, time_ms, self.prev, mixed, &data);
        let tick = Signed::sign(block, &self.key);
        self.prev = Some(tick.id());
        self.seq += 1;
        self.leaves.insert(tick.block.seq, leaves);
        self.ticks.push(tick.clone());
        tick
    }

    pub fn log(&self) -> Log {
        Log {
            notary: self.pk(),
            ticks: (self.ticks.iter().map(|t| (t.block.seq, t.clone()))).collect(),
            leaves: self.leaves.clone(),
        }
    }

    pub fn receipt(&mut self, entry: Hash32, time_ms: u64) -> Signed {
        let head = &self.ticks.last().expect("a tick exists").block;
        let salt = h(&[b"vector salt".as_slice(), &entry.0].concat());
        let block = Block::receipt(self.pk(), time_ms, entry, (head.id(), head.seq), Some(salt));
        let r = Signed::sign(block, &self.key);
        self.pending.push(r.id());
        r
    }
}

/// A two-notary session built step by step with fixed keys and times.
pub struct Sim {
    pub notaries: Vec<SimNotary>,
    pub session: Keypair,
    /// what the open block will declare; set before `open`
    pub declared: OpenData,
    pub beacon: Block,
    pub sid: Hash32,
    pub head: Hash32,
    pub blocks: Vec<Signed>,
    /// file name to bytes
    pub parts: BTreeMap<String, Vec<u8>>,
    pub files: BTreeMap<String, String>,
    /// every slot so far, in slot order
    pub slots: Vec<Block>,
    seq: u64,
    slot_seq: u64,
    held: Vec<Option<Hash32>>,
    pending: Vec<Block>,
}

impl Default for Sim {
    fn default() -> Self {
        Sim::new()
    }
}

impl Sim {
    pub fn new() -> Sim {
        let beacon = Block::beacon(DRAND_SOURCE, 35_044_071, &h(b"drand").0);
        Sim {
            notaries: vec![SimNotary::new(1, 0), SimNotary::new(3, 40)],
            session: Keypair::from_seed([2; 32]),
            declared: OpenData {
                version: SESSION_VERSION,
                mode: MODE_REFLECTED,
                emitters: EMIT_SCREEN | EMIT_QR | EMIT_ACTIONS,
                slot_ms: 500,
                segment_ms: 1000,
                nonce: h(b"nonce"),
                device: "vector-device/2 (ünïcode)".into(),
            },
            blocks: vec![Signed::bare(beacon.clone())],
            beacon,
            sid: Hash32::ZERO,
            head: Hash32::ZERO,
            parts: BTreeMap::new(),
            files: BTreeMap::new(),
            slots: vec![],
            seq: 0,
            slot_seq: 0,
            held: vec![None, None],
            pending: vec![],
        }
    }

    pub fn tick(&mut self, n: usize, time_ms: u64) -> Hash32 {
        let t = self.notaries[n].tick(time_ms);
        let id = t.id();
        self.blocks.push(t);
        id
    }

    /// What the notaries are told of a session block, by the version this session declares.
    pub fn told(&self, block: &Hash32) -> Hash32 {
        let s = self.blocks.iter().find(|s| s.id() == *block);
        s.expect("a block of this session")
            .block
            .told(self.declared.version)
    }

    pub fn sign(&self, block: Block) -> Signed {
        let sig = self.session.sign_id(&block.told(self.declared.version));
        Signed {
            block,
            sig: Some(sig),
        }
    }

    fn post(&mut self, block: Block, recv: [u64; 2]) {
        let (id, told) = (block.id(), block.told(self.declared.version));
        self.blocks.push(self.sign(block));
        for (n, time_ms) in recv.into_iter().enumerate() {
            let r = self.notaries[n].receipt(told, time_ms);
            self.held[n] = Some(r.id());
            self.blocks.push(r);
        }
        self.head = id;
        self.seq += 1;
    }

    pub fn open(&mut self, time_ms: u64, recv: [u64; 2]) {
        let ticks: Vec<Hash32> = self
            .notaries
            .iter()
            .map(|n| n.ticks.last().expect("a tick exists").id())
            .collect();
        let open = Block::open(self.session.public(), time_ms, &ticks, &self.declared);
        self.sid = open.id();
        self.post(open, recv);
    }

    /// What an honest recorder mixes into a slot right now.
    pub fn mix(&self) -> Vec<Link> {
        let mut links = vec![Link::to(rel::BEACON, self.beacon.id())];
        for n in &self.notaries {
            links.extend(n.ticks.last().map(|t| Link::to(rel::TICK, t.id())));
        }
        links.extend(
            self.held
                .iter()
                .flatten()
                .map(|id| Link::to(rel::RECEIPT, *id)),
        );
        // both notaries have receipted the newest session block
        links.push(Link::to(rel::LATEST, self.head));
        links
    }

    pub fn slot(&mut self, time_ms: u64, mixed: Vec<Link>) -> Block {
        let prev = self.slots.last().map_or(self.sid, |s| s.id());
        self.slot_after(prev, time_ms, mixed)
    }

    /// A slot whose `prev` link is the caller's choice, right or wrong.
    pub fn slot_after(&mut self, prev: Hash32, time_ms: u64, mixed: Vec<Link>) -> Block {
        let slot = Block::slot(self.session.public(), self.slot_seq, time_ms, prev, mixed);
        self.slot_seq += 1;
        self.blocks.push(Signed::bare(slot.clone()));
        self.slots.push(slot.clone());
        self.pending.push(slot.clone());
        slot
    }

    fn part(&mut self, name: String, rel: u8, data: Vec<u8>) -> Link {
        let link = Link::raw(rel, h(&data), data.len() as u64);
        self.files.insert(link.id.to_hex(), name.clone());
        self.parts.insert(name, data);
        link
    }

    pub fn commit(&mut self, t_start_ms: u64, time_ms: u64, recv: [u64; 2]) -> Hash32 {
        let slots = std::mem::take(&mut self.pending);
        let index = self.seq - 1;
        let seeds = seeds(&self.sid, &self.slots);
        let shown: Vec<(u32, Hash32)> = slots
            .iter()
            .map(|s| (s.seq as u32, seeds[s.seq as usize]))
            .collect();
        let media = synthetic_media(&shown, format!("padding {index}").as_bytes());
        let mut imu = b"IMU1".to_vec();
        imu.extend((0..60u8).map(|i| i.wrapping_mul(7).wrapping_add(index as u8)));
        let raw = [
            self.part(format!("seg_{index:05}.bsyn"), rel::SYNTHETIC, media),
            self.part(format!("imu_{index:05}.bin"), rel::IMU, imu),
        ];
        let ids: Vec<Hash32> = slots.iter().map(|s| s.id()).collect();
        let commit = Block::commit(
            self.session.public(),
            self.seq,
            time_ms,
            self.head,
            self.sid,
            &ids,
            &raw,
            t_start_ms,
        );
        let id = commit.id();
        self.post(commit, recv);
        id
    }

    pub fn close(&mut self, time_ms: u64, recv: [u64; 2]) {
        let close = Block::close(
            self.session.public(),
            self.seq,
            time_ms,
            self.head,
            self.sid,
        );
        self.post(close, recv);
    }

    pub fn manifest(&self) -> Manifest {
        Manifest {
            version: VERSION,
            head: self.head,
            blocks: self.blocks.clone(),
            files: self.files.clone(),
            evidence: None,
        }
    }

    /// The manifest with what the notaries' logs say about it, once each has linked the other's last tick.
    pub fn whole(&mut self) -> Manifest {
        self.shown(1)
    }

    /// The same with one receipt shown for so many blocks.
    pub fn shown(&mut self, every: u32) -> Manifest {
        let m = self.manifest();
        self.shown_of(m, every)
    }

    fn shown_of(&mut self, mut m: Manifest, every: u32) -> Manifest {
        let t = self.notaries[0].ticks.last().expect("a tick").block.time_ms;
        let a = self.notaries[0].tick(t + 500).id();
        self.notaries[1].mix(Link::to(rel::TICK, a));
        let b = self.notaries[1].tick(t + 630).id();
        self.notaries[0].mix(Link::to(rel::TICK, b));
        self.notaries[0].tick(t + 1000);
        let logs: Vec<Log> = self.notaries.iter().map(|n| n.log()).collect();
        m.evidence = Some(evidence::gather(
            &m,
            &self.policy().trusted,
            &logs,
            &[],
            BTreeMap::new(),
            every,
        ));
        m
    }

    pub fn policy(&self) -> Policy {
        Policy {
            trusted: self.notaries.iter().map(|n| n.pk()).collect(),
            min_notaries: 2,
            max_window_ms: 2000,
            max_receipt_age_ms: 1000,
            min_slot_ms: MIN_SLOT_MS,
            min_segment_ms: MIN_SEGMENT_MS,
            max_gap_ms: 0,
            disowned: vec![],
        }
    }

    pub fn find(&self, kind: u8, author: Hash32, seq: u64) -> &Signed {
        self.blocks
            .iter()
            .find(|s| s.block.kind == kind && s.block.author == author && s.block.seq == seq)
            .expect("block exists")
    }

    /// Two segments of two slots. `tweak` may change what a slot mixes in.
    pub fn standard(tweak: &dyn Fn(&Sim, u64, &mut Vec<Link>)) -> Sim {
        let mut s = Sim::new();
        let t = T0;
        let slot = |s: &mut Sim, time_ms: u64| {
            let mut links = s.mix();
            tweak(s, s.slot_seq, &mut links);
            s.slot(time_ms, links);
        };
        let beacon = Link::to(rel::BEACON, s.beacon.id());
        s.tick(0, t);
        s.tick(1, t + 130);
        s.open(t + 200, [t + 220, t + 225]);
        // both notaries see the same pulse and each links the other's head
        s.notaries[0].mix(beacon);
        let a1 = s.tick(0, t + 500);
        s.notaries[1].mix(beacon);
        s.notaries[1].mix(Link::to(rel::TICK, a1));
        let b41 = s.tick(1, t + 630);
        slot(&mut s, t + 700);
        s.notaries[0].mix(Link::to(rel::TICK, b41));
        s.tick(0, t + 1000);
        s.tick(1, t + 1130);
        slot(&mut s, t + 1200);
        s.tick(0, t + 1500);
        s.tick(1, t + 1630);
        s.commit(t + 700, t + 1700, [t + 1720, t + 1725]);
        slot(&mut s, t + 1750);
        s.tick(0, t + 2000);
        s.tick(1, t + 2130);
        slot(&mut s, t + 2250);
        s.tick(0, t + 2500);
        s.tick(1, t + 2630);
        s.commit(t + 1750, t + 2750, [t + 2770, t + 2775]);
        s.close(t + 2780, [t + 2800, t + 2805]);
        s
    }
}

impl Sim {
    /// Sixteen 50 ms slots under 100 ms segments, so eight slots to a colour
    /// epoch; one segment is cut early and links one slot, the next links three.
    pub fn fast() -> Sim {
        Sim::fast_with(EMIT_SCREEN | EMIT_QR | EMIT_ACTIONS)
    }

    pub fn fast_with(emitters: u8) -> Sim {
        enum At {
            Tick(usize),
            Slot,
            Cut,
        }
        let mut s = Sim::new();
        s.declared.slot_ms = 50;
        s.declared.segment_ms = 100;
        s.declared.emitters = emitters;
        let t = T0;
        s.tick(0, t);
        s.tick(1, t + 25);
        s.open(t + 40, [t + 45, t + 47]);
        let mut events: Vec<(u64, At)> = Vec::new();
        events.extend((1..=18).map(|j| (50 * j, At::Tick(0))));
        events.extend((1..=17).map(|j| (50 * j + 25, At::Tick(1))));
        events.extend((0..16).map(|k| (120 + 50 * k, At::Slot)));
        events.extend([200, 300, 350, 500, 600, 700, 800, 900].map(|c| (c, At::Cut)));
        events.sort_by_key(|(at, _)| *at);
        let mut began = t + 100;
        for (at, what) in events {
            let at = t + at;
            match what {
                At::Tick(n) => {
                    s.tick(n, at);
                }
                At::Slot => {
                    let links = s.mix();
                    s.slot(at, links);
                }
                At::Cut => {
                    s.commit(began, at, [at + 8, at + 10]);
                    began = at;
                }
            }
        }
        s.close(t + 910, [t + 915, t + 917]);
        s
    }
}

impl Sim {
    /// Both notaries are out of reach from 1200 ms. `during` builds the slot
    /// made in the dark from what the recorder held before the outage and the
    /// commit cut during it; at `back` that commit and the next reach the notaries.
    pub fn outage(back: u64, during: &dyn Fn(&mut Sim, Vec<Link>, Hash32)) -> Sim {
        let mut s = Sim::new();
        let t = T0;
        s.tick(0, t);
        s.tick(1, t + 30);
        s.open(t + 40, [t + 45, t + 47]);
        let links = s.mix();
        s.slot(t + 100, links);
        s.commit(t + 100, t + 600, [t + 610, t + 612]);
        s.tick(0, t + 620);
        s.tick(1, t + 625);
        let links = s.mix();
        s.slot(t + 650, links);
        s.commit(t + 600, t + 1100, [t + 1110, t + 1112]);
        // the notaries have just gone: their last ticks are still thought live
        let held = s.mix();
        s.slot(t + 1300, held.clone());
        let cut = s.commit(t + 1100, t + 1600, [t + back, t + back + 2]);
        during(&mut s, held, cut);
        s.commit(t + 1600, t + 4100, [t + back + 5, t + back + 7]);
        s.tick(0, t + back + 10);
        s.tick(1, t + back + 12);
        let links = s.mix();
        s.slot(t + back + 50, links);
        s.commit(t + 4100, t + back + 500, [t + back + 510, t + back + 512]);
        s.close(t + back + 520, [t + back + 530, t + back + 532]);
        s
    }
}

/// One slot, one made during a short outage, then so many commits a second apart that link none.
pub fn after_a_gap(coast: u64) -> Sim {
    let mut s = Sim::new();
    let t = T0;
    s.tick(0, t);
    s.tick(1, t + 30);
    s.open(t + 40, [t + 45, t + 47]);
    let links = s.mix();
    s.slot(t + 100, links);
    s.commit(t + 100, t + 600, [t + 610, t + 612]);
    let cut = cut_off(s.mix(), s.head);
    s.slot(t + 1800, cut);
    s.commit(t + 600, t + 1900, [t + 1910, t + 1912]);
    for at in (1..=coast).map(|i| t + 1900 + 1000 * i) {
        s.tick(0, at - 100);
        s.tick(1, at - 70);
        s.commit(at - 1000, at, [at + 10, at + 12]);
    }
    s
}

/// So many commits a quarter of a second apart, each with a slot, and the close.
pub fn quick(commits: u64) -> Sim {
    let mut s = Sim::new();
    let t = T0;
    s.tick(0, t);
    s.tick(1, t + 30);
    s.open(t + 40, [t + 45, t + 47]);
    for at in (0..commits).map(|i| t + 250 * i) {
        s.tick(0, at + 60);
        s.tick(1, at + 65);
        let links = s.mix();
        s.slot(at + 70, links);
        s.commit(at + 50, at + 200, [at + 210, at + 212]);
    }
    let end = t + 250 * commits;
    s.close(end, [end + 10, end + 12]);
    s
}

/// What a slot mixes in when cut off from every notary: no ticks, and the
/// newest block named as it is.
pub fn cut_off(held: Vec<Link>, newest: Hash32) -> Vec<Link> {
    let mut links = held;
    links.retain(|l| l.rel != rel::TICK && l.rel != rel::LATEST);
    links.push(Link::to(rel::LATEST, newest));
    links
}

/// The shape of an RFC 3161 token with nothing signed in it, and of the
/// response that carries it: for tests and vectors, never a real timestamp.
pub fn unsigned_token(digest: &Hash32, generalized_time: &str) -> Vec<u8> {
    use crate::timestamp::{SHA256, SIGNED_DATA, TST_INFO, der};
    let algorithm = der(0x30, &[der(0x06, &SHA256), der(0x05, &[])].concat());
    let imprint = der(0x30, &[algorithm.clone(), der(0x04, &digest.0)].concat());
    let info = [
        der(0x02, &[1]),
        der(0x06, &[0x2a, 0x03, 0x04]),
        imprint,
        der(0x02, &[7]),
        der(0x18, generalized_time.as_bytes()),
    ];
    let info = der(0x30, &info.concat());
    let encap = [der(0x06, &TST_INFO), der(0xa0, &der(0x04, &info))];
    let signed = [
        der(0x02, &[3]),
        der(0x31, &algorithm),
        der(0x30, &encap.concat()),
    ];
    let wrapped = der(0xa0, &der(0x30, &signed.concat()));
    der(0x30, &[der(0x06, &SIGNED_DATA), wrapped].concat())
}

pub fn granted(token: &[u8]) -> Vec<u8> {
    use crate::timestamp::der;
    der(
        0x30,
        &[der(0x30, &der(0x02, &[0])), token.to_vec()].concat(),
    )
}

fn timestamp_case() -> Value {
    let mut notary = SimNotary::new(1, 0);
    let tick = notary.tick(T0);
    let token = unsigned_token(&tick.id(), "20231114221320.250Z");
    let source = format!("{}tsa.example", crate::timestamp::RFC3161);
    let beacon = Block::timestamp(&source, T0 + 250, &token, tick.id());
    notary.mix(Link::to(rel::BEACON, beacon.id()));
    let next = notary.tick(T0 + 300);
    json!({
        "rule": "A notary sends a timestamp service the id of its newest tick. The answer becomes a beacon block: source rfc3161/<host>, roughtime/<host> or ots/<host>; seq = the service's time in ms (for ots, the notary's time at submission); value = the DER timestamp token, the Roughtime request followed by the response (two ROUGHTIM frames), or the calendar's answer; and exactly one link, tick, to the tick covered. The notary's next tick links the block as a beacon. A verifier reads the imprint (or nonce) and the time and requires imprint = the linked tick's id and time = seq. The token here has the structure of one and no signature",
        "tick": entry(&tick),
        "rfc3161_request": hex::encode(crate::timestamp::rfc3161_request(&tick.id())),
        "roughtime_request": hex::encode(crate::timestamp::roughtime_request(&tick.id())),
        "token": hex::encode(&token),
        "read": { "imprint": tick.id(), "time_ms": T0 + 250 },
        "beacon": entry(&Signed::bare(beacon)),
        "next_tick": entry(&next),
    })
}

fn drawn_case() -> Value {
    let mut sim = quick(20);
    let policy = sim.policy();
    let m = sim.shown(4);
    let said = |m: &Manifest| {
        let r = verify_with(m, &|_| None, &policy);
        let checks = r.checks.iter().filter(|c| c.name.starts_with("evidence."));
        json!({ "checks": checks.collect::<Vec<_>>(), "evidence": r.evidence })
    };
    let mut fewer = m.clone();
    fewer.evidence.as_mut().expect("carried").every = 5;
    let mut short = m.clone();
    short.evidence.as_mut().expect("carried").received.remove(2);
    // the second notary signs from the second block to two before the last
    let mut part = quick(20);
    let mut late = part.manifest();
    let second = part.notaries[1].pk();
    let mine = |s: &&Signed| s.block.kind == kind::RECEIPT && s.block.author == second;
    let mut times: Vec<u64> = late
        .blocks
        .iter()
        .filter(mine)
        .map(|s| s.block.time_ms)
        .collect();
    times.sort();
    let there = times[1]..=times[times.len() - 3];
    late.blocks
        .retain(|s| !mine(&s) || there.contains(&s.block.time_ms));
    let late = part.shown_of(late, 4);
    json!({
        "second_notary_late_and_early_gone": { "manifest": late, "report": said(&late) },
        "rule": "With `every` n a receipt of each notary is shown for its first and last block and for one commit with a slot of every n blocks: the one at u64_be(SHA-256(seed || u64_be(k))[0..8]) mod their number in stretch k, seed = SHA-256(\"alethes/moments\" || 0 || ids of the ticks over the last block's receipts, sorted, one per trusted notary)",
        "manifest": m,
        "report": said(&m),
        "one_in_five": said(&fewer),
        "one_place_missing": said(&short),
    })
}

fn outage_case() -> Value {
    let sim = Sim::outage(5000, &|s, held, cut| {
        s.slot(T0 + 4000, cut_off(held, cut));
    });
    let judged = |max_gap_ms: u64| {
        let policy = Policy {
            max_gap_ms,
            ..sim.policy()
        };
        let read = |name: &str| sim.parts.get(name).cloned();
        (verify_with(&sim.manifest(), &read, &policy), policy)
    };
    let (report, policy) = judged(5000);
    json!({
        "rule": "The notaries are out of reach from 1200 ms to 5000 ms after the first tick. Slot 2 still links their last ticks; slot 3 links no tick and its latest is commit 3, which no receipt it links is for. Commits 3 and 4 are receipted when the notaries return. A slot is anchored when it passes slots.ticks, slots.receipts and timing.window for min_notaries notaries; a run of slots that are not is a gap. Per notary, a gap runs from the newest tick linked by the open block or any slot up to the gap's first, to the receipt for the commit linking the gap's last slot; ms is the min_notaries-th smallest of those. With max_gap_ms = 0 the slots in a gap fail as they always did; with ms <= max_gap_ms those failures are not counted",
        "session": sim.sid,
        "bundle": {
            "manifest": sim.manifest(),
            "parts": hex_parts(&sim),
            "policy": policy,
            "report": report,
        },
        "checks_with_max_gap_ms_0": judged(0).0.checks,
        "checks_with_max_gap_ms_4000": judged(4000).0.checks,
        "after_a_gap": after_a_gap_case(),
    })
}

fn after_a_gap_case() -> Value {
    let sim = after_a_gap(30);
    let policy = Policy {
        max_gap_ms: 5000,
        ..sim.policy()
    };
    json!({
        "rule": "An accepted gap covers what is no longer than it was: the 30 s without a slot after slot 1 still fail slots.cadence",
        "manifest": sim.manifest(),
        "policy": policy,
        "checks": verify_with(&sim.manifest(), &|_| None, &policy).checks,
    })
}

fn cadence_case() -> Value {
    let sim = Sim::fast();
    let slot_ms = sim.declared.slot_ms;
    let pk = sim.session.public();
    let own = patterns(&sim.sid, &sim.slots);
    let slots: Vec<Value> = (0..16usize)
        .map(|k| {
            json!({
                "slot": entry(&Signed::bare(sim.slots[k].clone())),
                "epoch": epoch(k as u64, slot_ms),
                "epoch2": epoch2(k as u64, slot_ms),
                "symbol": own[k].symbol,
                "own": own[k],
                "shown": shown(&own, k, slot_ms),
                "symbols": symbols(&own, k),
            })
        })
        .collect();
    let report = verify_with(
        &sim.manifest(),
        &|name| sim.parts.get(name).cloned(),
        &sim.policy(),
    );
    json!({
        "rule": "n = ceil(FLASH_MS / slot_ms), m = floor(n / 2); epoch(k) = k - (k mod n); epoch2(k) = 0 for k < m, else epoch(k - m) + m. shown = upper colour and torch of slot epoch(k), lower colour of slot epoch2(k), seed and QR text of slot k. The text is drawn on symbol k mod 2 (0 upper, 1 lower); symbols = [upper, lower] as displayed, null before a symbol is first drawn",
        "flash_ms": FLASH_MS,
        "slot_ms": slot_ms,
        "epoch_len": epoch_len(slot_ms),
        "half_epoch": epoch_len(slot_ms) / 2,
        "session": sim.sid,
        "open": entry(sim.find(kind::OPEN, pk, 0)),
        "slots": slots,
        "bundle": {
            "manifest": sim.manifest(),
            "parts": hex_parts(&sim),
            "policy": sim.policy(),
            "report": report,
        },
    })
}

/// The cadence case again with the lower symbol held.
fn steady_case() -> Value {
    let sim = Sim::fast_with(EMIT_SCREEN | EMIT_QR | EMIT_ACTIONS | EMIT_STEADY);
    let slot_ms = sim.declared.slot_ms;
    let own = patterns(&sim.sid, &sim.slots);
    let report = verify_with(
        &sim.manifest(),
        &|name| sim.parts.get(name).cloned(),
        &sim.policy(),
    );
    json!({
        "rule": "with bit 5 of emitters set the upper symbol shows slot k's own text and the lower one the text of slot epoch2(k), the slot that set the lower colour, made with seed[10..18] in place of seed[2..10]; a report then gives every slot symbol 0, and the slots that change the lower symbol its text as qr2",
        "slot_ms": slot_ms,
        "symbols": (0..own.len()).map(|k| steady_symbols(&sim.sid, &own, k, slot_ms)).collect::<Vec<_>>(),
        "bundle": {
            "manifest": sim.manifest(),
            "parts": hex_parts(&sim),
            "policy": sim.policy(),
            "report": report,
        },
    })
}

fn hex_parts(sim: &Sim) -> BTreeMap<&String, String> {
    sim.parts.iter().map(|(k, v)| (k, hex::encode(v))).collect()
}

fn told(s: &Signed) -> Value {
    let entry = s.entry().expect("signed");
    json!({ "json": entry, "id": entry.id() })
}

fn entry(s: &Signed) -> Value {
    json!({
        "json": s,
        "canonical": hex::encode(s.block.canon()),
        "id": s.id(),
    })
}

/// The slots with slot 1 changed and every `prev` link after it made to follow.
pub fn rechain(sid: &Hash32, slots: &[Block], change: &dyn Fn(&mut Block)) -> Vec<Block> {
    let mut out: Vec<Block> = Vec::new();
    for (k, slot) in slots.iter().enumerate() {
        let mut b = slot.clone();
        if k == 1 {
            change(&mut b);
        }
        let prev = out.last().map_or(*sid, |p| p.id());
        b.links.retain(|l| l.rel != rel::PREV);
        out.push(Block::slot(b.author, b.seq, b.time_ms, prev, b.links));
    }
    out
}

// every slot of a session with what goes into its seed
fn seed_chain(sid: &Hash32, slots: &[Block]) -> Vec<Value> {
    let own = patterns(sid, slots);
    slots
        .iter()
        .enumerate()
        .map(|(k, slot)| {
            let prev = k.checked_sub(1).map_or(*sid, |p| own[p].seed);
            let mut list = Enc::default();
            list.list(&mixed_links(slot));
            let mut input = Enc::default();
            input.b32(&prev).u64(slot.seq);
            input.0.extend_from_slice(&list.0);
            json!({
                "slot": entry(&Signed::bare(slot.clone())),
                "prev_seed": prev,
                "mixed_links": hex::encode(&list.0),
                "seed_input": hex::encode(&input.0),
                "pattern": own[k],
            })
        })
        .collect()
}

// A bundle that carries its notaries' logs, and what a verifier says of it and of two that were changed.
fn evidence_case() -> Value {
    let mut sim = Sim::standard(&|_, _, _| {});
    let policy = sim.policy();
    let whole = sim.whole();
    let said = |m: &Manifest| {
        let r = verify_with(m, &|_| None, &policy);
        let checks = r.checks.iter().filter(|c| c.name.starts_with("evidence."));
        json!({ "checks": checks.collect::<Vec<_>>(), "evidence": r.evidence })
    };
    let mut moved = whole.clone();
    let e = moved.evidence.as_mut().expect("carried");
    e.received[1].entry = e.received[0].entry;
    let mut short = whole.clone();
    let e = short.evidence.as_mut().expect("carried");
    e.received.pop();
    let mut twice = whole.clone();
    let e = twice.evidence.as_mut().expect("carried");
    let mut other = e.received[0].clone();
    other.index ^= 1;
    e.received.insert(0, other);
    let mut alone = whole.clone();
    let e = alone.evidence.as_mut().expect("carried");
    let b = sim.notaries[1].pk();
    e.ticks
        .retain(|t| t.block.author != b || t.block.links_of(rel::TICK).next().is_none());
    json!({
        "rule": "received[i] names a receipt of the bundle, its entry and notary, and the path from it to the root of the notary's tick `tick`; blocks and evidence.ticks together hold each notary's ticks in one run",
        "manifest": whole,
        "report": said(&whole),
        "another_entry": said(&moved),
        "one_place_missing": said(&short),
        "first_place_said_twice": said(&twice),
        "second_notary_links_nothing": said(&alone),
        "drawn": drawn_case(),
    })
}

pub fn generate() -> Value {
    let sim = Sim::standard(&|_, _, _| {});
    let (a, b, pk) = (
        sim.notaries[0].pk(),
        sim.notaries[1].pk(),
        sim.session.public(),
    );
    let m = sim.manifest();
    let policy = sim.policy();

    let slot0 = sim.find(kind::SLOT, pk, 0).block.clone();
    let later = rechain(&sim.sid, &sim.slots, &|s| s.time_ms += 250);
    let relinked = rechain(&sim.sid, &sim.slots, &|s| {
        s.links.retain(|l| l.rel != rel::BEACON)
    });
    let mut unsorted = slot0.clone();
    unsorted.links.reverse();

    let raw = b"any bytes at all: a raw block is never parsed".to_vec();
    let leaves: Vec<Hash32> = (0u8..5).map(|i| h(&[i])).collect();

    let with_parts = verify_with(&m, &|name| sim.parts.get(name).cloned(), &policy);
    let without_parts = verify_with(&m, &|_| None, &policy);
    let parts = hex_parts(&sim);

    json!({
        "version": SESSION_VERSION,
        "hash": "SHA-256",
        "id": "structured: SHA-256(\"boreal/2/block\" || 0x00 || canonical); raw: SHA-256(bytes)",
        "signature": "Ed25519 over a 32-byte id by the block's author, the block's own or, for open, commit and close, that of the entry about it; verify, never compare bytes",
        "entries": {
            "rule": "all a notary is sent: the hash of session block number seq. id = SHA-256(\"boreal/3/entry\" || 0x00 || author || u64_be(seq) || hash), and sig signs it. A receipt links it, and the recording keeps the block with this same signature",
            "open": told(sim.find(kind::OPEN, pk, 0)),
            "commit": told(sim.find(kind::COMMIT, pk, 1)),
            "close": told(sim.find(kind::CLOSE, pk, 3)),
        },
        "keys": {
            "notary_a_seed": hex::encode(sim.notaries[0].key.seed()),
            "notary_a_pk": a,
            "notary_b_seed": hex::encode(sim.notaries[1].key.seed()),
            "notary_b_pk": b,
            "session_seed": hex::encode(sim.session.seed()),
            "session_pk": pk,
        },
        "blocks": {
            "beacon": entry(&Signed::bare(sim.beacon.clone())),
            "tick_first": entry(sim.find(kind::TICK, a, 0)),
            "tick": entry(sim.find(kind::TICK, a, 1)),
            "tick_with_peer": entry(sim.find(kind::TICK, b, 41)),
            "receipt": entry(sim.find(kind::RECEIPT, a, 0)),
            "open": entry(sim.find(kind::OPEN, pk, 0)),
            "slot": entry(sim.find(kind::SLOT, pk, 0)),
            "commit": entry(sim.find(kind::COMMIT, pk, 1)),
            "close": entry(sim.find(kind::CLOSE, pk, 3)),
        },
        "seed": {
            "tag": crate::pattern::SEED_TAG,
            "rule": "seed = DH(tag, prev_seed || u64(slot.seq) || mixed_links); prev_seed = seed of slot seq - 1, the session id for slot 0; mixed_links = u32 count, then each tick, receipt, beacon and latest link of the slot as rel u8, id b32, len u64, in block order; the slot's prev link is not in the list. Changing slot 1's time_ms changes its id, and so every later slot's prev link and id, and no seed; removing one link from slot 1 changes its seed and every later one",
            "session": sim.sid,
            "chain": seed_chain(&sim.sid, &sim.slots),
            "slot_1_later_time_ms": seed_chain(&sim.sid, &later),
            "slot_1_without_its_beacon_link": seed_chain(&sim.sid, &relinked),
        },
        "link_order": {
            "rule": "links ascend by (rel, id) with no duplicates; anything else is rejected, never re-sorted",
            "sorted": entry(&Signed::bare(slot0.clone())),
            "unsorted": {
                "valid": false,
                "json": Signed::bare(unsorted.clone()),
                "canonical": hex::encode(unsorted.canon()),
            },
        },
        "actions": {
            "rule": "with bit 4 of emitters set, every slot whose seq is a multiple of ceil(ACTION_MS / slot_ms) asks for ACTIONS[DH(tag, slot seed)[0] & 15]",
            "action_ms": crate::pattern::ACTION_MS,
            "names": crate::pattern::ACTIONS,
            "of_seeds": (0..32u8).map(|i| {
                let seed = h(&[i]);
                json!({ "seed": seed, "index": crate::pattern::action(&seed) })
            }).collect::<Vec<_>>(),
        },
        "cadence": cadence_case(),
        "steady": steady_case(),
        "outage": outage_case(),
        "timestamps": timestamp_case(),
        "evidence": evidence_case(),
        "raw": {
            "bytes": hex::encode(&raw),
            "id": h(&raw),
            "link": Link::raw(rel::VIDEO, h(&raw), raw.len() as u64),
        },
        "merkle": {
            "leaves": leaves,
            "root": merkle::root(&leaves),
            "proof_index": 3,
            "proof": merkle::proof(&leaves, 3),
            "single_leaf_root": merkle::root(&leaves[..1]),
        },
        "bundle": {
            "manifest": m,
            "parts": parts,
            "policy": policy,
            "report": with_parts,
            "checks_without_parts": without_parts.checks,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stored() -> Value {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../vectors/v3.json");
        serde_json::from_slice(&std::fs::read(path).expect("vectors/v3.json")).unwrap()
    }

    // what the generator made before notaries were sent hashes only
    fn before() -> Value {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../vectors/v2.json");
        serde_json::from_slice(&std::fs::read(path).expect("vectors/v2.json")).unwrap()
    }

    #[test]
    fn recordings_whose_blocks_went_to_the_notaries_whole_still_verify_the_same() {
        let v = before();
        for case in [
            &v["bundle"],
            &v["cadence"]["bundle"],
            &v["steady"]["bundle"],
            &v["outage"]["bundle"],
        ] {
            let (report, _) = replay(case);
            assert!(report.ok, "{:#?}", report.checks);
            assert_eq!(serde_json::to_value(&report).unwrap(), case["report"]);
        }
        let m: Manifest = serde_json::from_value(v["evidence"]["manifest"].clone()).unwrap();
        let policy = Sim::standard(&|_, _, _| {}).policy();
        let r = verify_with(&m, &|_| None, &policy);
        let checks = r.checks.iter().filter(|c| c.name.starts_with("evidence."));
        let checks = serde_json::to_value(checks.collect::<Vec<_>>()).unwrap();
        assert_eq!(checks, v["evidence"]["report"]["checks"]);
    }

    #[test]
    fn stored_entries_are_what_the_blocks_were_signed_as() {
        let v = stored();
        for name in ["open", "commit", "close"] {
            let e: Entry = serde_json::from_value(v["entries"][name]["json"].clone()).unwrap();
            let s: Signed = serde_json::from_value(v["blocks"][name]["json"].clone()).unwrap();
            e.check().unwrap();
            assert_eq!(s.entry(), Some(e));
            assert_eq!(e.id().to_hex(), v["entries"][name]["id"].as_str().unwrap());
            assert_eq!(s.block.told(SESSION_VERSION), e.id());
            assert_eq!(s.block.told(OLDEST_SESSION), s.id());
            s.check_told(SESSION_VERSION).unwrap();
            assert!(s.check_told(OLDEST_SESSION).is_err());
        }
    }

    fn signed_blocks(v: &Value) -> Vec<Signed> {
        let named = v["blocks"]
            .as_object()
            .unwrap()
            .values()
            .map(|e| &e["json"]);
        let bundled = v["bundle"]["manifest"]["blocks"].as_array().unwrap().iter();
        named
            .chain(bundled)
            .map(|j| serde_json::from_value(j.clone()).unwrap())
            .collect()
    }

    #[test]
    fn a_recording_from_before_receipts_were_salted_still_verifies() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../vectors/v2-unsalted.json"
        );
        let v: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let m: Manifest = serde_json::from_value(v["bundle"]["manifest"].clone()).unwrap();
        let mut receipts = m.blocks.iter().filter(|s| s.block.kind == kind::RECEIPT);
        assert!(receipts.all(|r| r.block.data.is_empty()));
        let (report, _) = replay(&v["bundle"]);
        assert!(report.ok, "{:#?}", report.checks);
    }

    #[test]
    fn checked_in_vectors_match() {
        assert_eq!(
            stored(),
            generate(),
            "protocol encoding changed: bump the version, do not edit vectors"
        );
    }

    #[test]
    fn blocks_in_vectors_decode_and_verify() {
        let v = stored();
        let mut kinds = std::collections::BTreeSet::new();
        for e in v["blocks"].as_object().unwrap().values() {
            let s: Signed = serde_json::from_value(e["json"].clone()).unwrap();
            let canonical = hex::decode(e["canonical"].as_str().unwrap()).unwrap();
            assert_eq!(s.block.canon(), canonical);
            assert_eq!(Block::decode(&canonical).unwrap(), s.block);
            assert_eq!(s.id().to_hex(), e["id"].as_str().unwrap());
            kinds.insert(s.block.kind);
        }
        assert_eq!(kinds.len(), kind::NAMES.len(), "one block of every kind");
        for s in signed_blocks(&v) {
            s.check_told(SESSION_VERSION).unwrap();
            assert_eq!(s.sig.is_some(), s.block.is_signed_kind());
        }
    }

    #[test]
    fn stored_link_order_and_seed_cases_hold() {
        let v = stored();
        let lo = &v["link_order"];
        let bad = hex::decode(lo["unsorted"]["canonical"].as_str().unwrap()).unwrap();
        assert!(Block::decode(&bad).is_err());
        let json = &lo["unsorted"]["json"];
        assert!(serde_json::from_value::<Signed>(json.clone()).is_err());
        // it is the order alone that is wrong: the same links sorted are the valid block
        let mut resorted = json["block"].clone();
        let links = resorted["links"].as_array_mut().unwrap();
        links.reverse();
        assert_eq!(resorted, lo["sorted"]["json"]["block"]);
        let good = hex::decode(lo["sorted"]["canonical"].as_str().unwrap()).unwrap();
        let sorted: Signed = serde_json::from_value(lo["sorted"]["json"].clone()).unwrap();
        assert_eq!(Block::decode(&good).unwrap(), sorted.block);

        let sid = Hash32::from_hex(v["seed"]["session"].as_str().unwrap()).unwrap();
        let case = |name: &str| -> (Vec<Hash32>, Vec<Value>) {
            let chain = v["seed"][name].as_array().unwrap();
            let slots: Vec<Block> = chain
                .iter()
                .map(|c| serde_json::from_value::<Signed>(c["slot"]["json"].clone()).unwrap())
                .map(|s| s.block)
                .collect();
            let own = patterns(&sid, &slots);
            let mut prev = sid;
            for (c, p) in chain.iter().zip(&own) {
                assert_eq!(serde_json::to_value(p).unwrap(), c["pattern"]);
                assert_eq!(serde_json::to_value(prev).unwrap(), c["prev_seed"]);
                let input = hex::decode(c["seed_input"].as_str().unwrap()).unwrap();
                assert_eq!(crate::enc::dh(crate::pattern::SEED_TAG, &input), p.seed);
                prev = p.seed;
            }
            let seeds = chain.iter().map(|c| c["pattern"]["seed"].clone()).collect();
            (slots.iter().map(|s| s.id()).collect(), seeds)
        };
        let (ids, seeds) = case("chain");
        assert_eq!(seeds.len(), 4);
        let (later_ids, later_seeds) = case("slot_1_later_time_ms");
        assert_eq!(ids[0], later_ids[0]);
        assert!((1..4).all(|k| ids[k] != later_ids[k]));
        assert_eq!(seeds, later_seeds);
        let (_, relinked) = case("slot_1_without_its_beacon_link");
        assert_eq!(seeds[0], relinked[0]);
        assert!((1..4).all(|k| seeds[k] != relinked[k]));

        let raw = hex::decode(v["raw"]["bytes"].as_str().unwrap()).unwrap();
        assert_eq!(h(&raw).to_hex(), v["raw"]["id"].as_str().unwrap());
    }

    // verifies a stored bundle under its stored policy and returns the report with its expectation
    fn replay(b: &Value) -> (crate::verify::Report, Value) {
        let m: Manifest = serde_json::from_value(b["manifest"].clone()).unwrap();
        let p = &b["policy"];
        let trusted: Vec<String> = serde_json::from_value(p["trusted"].clone()).unwrap();
        let policy = Policy {
            trusted: trusted
                .iter()
                .map(|t| Hash32::from_hex(t).unwrap())
                .collect(),
            min_notaries: p["min_notaries"].as_u64().unwrap() as usize,
            max_window_ms: p["max_window_ms"].as_u64().unwrap(),
            max_receipt_age_ms: p["max_receipt_age_ms"].as_u64().unwrap(),
            min_segment_ms: p["min_segment_ms"].as_u64().unwrap() as u32,
            max_gap_ms: p["max_gap_ms"].as_u64().unwrap(),
            disowned: vec![],
            min_slot_ms: p["min_slot_ms"].as_u64().unwrap() as u32,
        };
        let read = |name: &str| hex::decode(b["parts"][name].as_str()?).ok();
        let report = verify_with(&m, &read, &policy);
        let bare = verify_with(&m, &|_| None, &policy);
        assert!(bare.ok, "{:#?}", bare.checks);
        (report, serde_json::to_value(&bare.checks).unwrap())
    }

    #[test]
    fn stored_bundle_verifies_offline() {
        let v = stored();
        let b = &v["bundle"];
        let (report, bare) = replay(b);
        assert!(report.ok, "{:#?}", report.checks);
        assert_eq!(serde_json::to_value(&report).unwrap(), b["report"]);
        assert_eq!(report.parts_verified, 4);
        assert_eq!(bare, b["checks_without_parts"]);
        let names: Vec<&str> = report.checks.iter().map(|c| c.name).collect();
        assert!(names.contains(&"slots.cadence") && names.contains(&"pattern.synthetic"));
    }

    #[test]
    fn stored_cadence_case_holds() {
        let v = stored();
        let c = &v["cadence"];
        let sid = Hash32::from_hex(c["session"].as_str().unwrap()).unwrap();
        let slot_ms = c["slot_ms"].as_u64().unwrap() as u32;
        let cases = c["slots"].as_array().unwrap();
        let slots: Vec<Signed> = cases
            .iter()
            .map(|e| serde_json::from_value(e["slot"]["json"].clone()).unwrap())
            .collect();
        let blocks: Vec<&Block> = slots.iter().map(|s| &s.block).collect();
        let own = patterns(&sid, blocks.iter().copied());
        let column =
            |key: &str| -> Vec<u64> { cases.iter().map(|e| e[key].as_u64().unwrap()).collect() };
        assert_eq!(
            column("epoch"),
            [0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12]
        );
        assert_eq!(
            column("epoch2"),
            [0, 0, 2, 2, 2, 2, 6, 6, 6, 6, 10, 10, 10, 10, 14, 14]
        );
        assert_eq!(
            column("symbol"),
            [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
        );
        for (k, e) in cases.iter().enumerate() {
            assert_eq!(slots[k].block.seq, k as u64);
            assert_eq!(serde_json::to_value(&own[k]).unwrap(), e["own"]);
            assert_eq!(
                serde_json::to_value(shown(&own, k, slot_ms)).unwrap(),
                e["shown"]
            );
            assert_eq!(
                serde_json::to_value(symbols(&own, k)).unwrap(),
                e["symbols"]
            );
            assert_eq!(e["shown"]["qr"], e["own"]["qr"]);
            assert_eq!(e["symbols"][k % 2], e["own"]["qr"]);
            let (up, low) = (column("epoch")[k], column("epoch2")[k]);
            assert_eq!(
                e["shown"]["color_index"],
                cases[up as usize]["own"]["color_index"]
            );
            assert_eq!(
                e["shown"]["torch_level"],
                cases[up as usize]["own"]["torch_level"]
            );
            assert_eq!(
                e["shown"]["color2_index"],
                cases[low as usize]["own"]["color2_index"]
            );
        }
        assert_eq!(cases[0]["symbols"][1], Value::Null);
        assert_eq!(cases[1]["symbols"][0], cases[0]["own"]["qr"]);
        let (report, _) = replay(&c["bundle"]);
        assert!(report.ok, "{:#?}", report.checks);
        assert_eq!(
            serde_json::to_value(&report).unwrap(),
            c["bundle"]["report"]
        );
    }

    #[test]
    fn stored_steady_case_holds() {
        let v = stored();
        let c = &v["steady"];
        let (report, _) = replay(&c["bundle"]);
        assert!(report.ok, "{:#?}", report.checks);
        assert_eq!(
            serde_json::to_value(&report).unwrap(),
            c["bundle"]["report"]
        );
        let mut below = None;
        for (k, s) in report.slots.iter().enumerate() {
            assert_eq!((s.symbol, s.qr2.is_some()), (0, s.epoch2 == s.index));
            below = s.qr2.clone().or(below);
            assert_ne!(below.as_ref(), Some(&s.qr));
            assert_eq!(c["symbols"][k], json!([s.qr, below]));
        }
    }

    #[test]
    fn stored_timestamp_case_holds() {
        let v = stored();
        let c = &v["timestamps"];
        let block =
            |key: &str| -> Signed { serde_json::from_value(c[key]["json"].clone()).unwrap() };
        let (tick, beacon, next) = (block("tick"), block("beacon"), block("next_tick"));
        beacon.check().unwrap();
        assert_eq!(beacon.block.link(rel::TICK), Some(tick.id()));
        assert!(next.block.links_of(rel::BEACON).any(|id| id == beacon.id()));
        let d = beacon.block.beacon_data().unwrap();
        let stamp = crate::timestamp::read(&d.source, &d.value.0)
            .unwrap()
            .unwrap();
        assert_eq!(stamp.covers, tick.id().0);
        assert_eq!(stamp.time_ms, beacon.block.seq);
        assert_eq!(c["read"]["time_ms"], beacon.block.seq);
        assert_eq!(hex::encode(&d.value.0), c["token"].as_str().unwrap());
        // a timestamp block that links nothing, or an ordinary beacon that links a tick, is malformed
        let mut bare = beacon.block.clone();
        bare.links.clear();
        assert!(bare.check().is_err());
        let mut linked = Block::beacon("bitcoin", 1, &[0; 32]);
        linked.links = vec![Link::to(rel::TICK, tick.id())];
        assert!(linked.check().is_err());
    }

    #[test]
    fn stored_outage_case_holds() {
        let v = stored();
        let c = &v["outage"];
        let (report, _) = replay(&c["bundle"]);
        assert!(report.ok, "{:#?}", report.checks);
        assert_eq!(
            serde_json::to_value(&report).unwrap(),
            c["bundle"]["report"]
        );
        assert_eq!(c["bundle"]["policy"]["max_gap_ms"], 5000);
        let gaps = json!([{ "from_slot": 2, "to_slot": 3, "ms": 4385 }]);
        assert_eq!(c["bundle"]["report"]["gaps"], gaps);
        let anchored: Vec<&Value> = c["bundle"]["report"]["slots"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| &s["anchored"])
            .collect();
        assert_eq!(anchored, [true, true, false, false, true]);
        let failed = |key: &str| -> Vec<&str> {
            let checks = c[key].as_array().unwrap().iter();
            checks
                .filter(|c| c["ok"] == false)
                .map(|c| c["name"].as_str().unwrap())
                .collect()
        };
        let lost = ["slots.ticks", "slots.receipts", "timing.window"];
        assert_eq!(failed("checks_with_max_gap_ms_0"), lost);
        assert_eq!(failed("checks_with_max_gap_ms_4000"), lost);
    }
}
