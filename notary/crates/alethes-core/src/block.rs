//! The one object of revision 2: a block, its links and its typed data.
use crate::enc::{Canon, Dec, Enc, dh};
use crate::types::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error as _, ser::Error as _};
use serde_json::Value;

pub mod kind {
    pub const BEACON: u8 = 1;
    pub const TICK: u8 = 2;
    pub const RECEIPT: u8 = 3;
    pub const OPEN: u8 = 4;
    pub const COMMIT: u8 = 5;
    pub const CLOSE: u8 = 6;
    pub const SLOT: u8 = 7;

    pub const NAMES: [(u8, &str); 7] = [
        (BEACON, "beacon"),
        (TICK, "tick"),
        (RECEIPT, "receipt"),
        (OPEN, "open"),
        (COMMIT, "commit"),
        (CLOSE, "close"),
        (SLOT, "slot"),
    ];
    pub fn name(k: u8) -> Option<&'static str> {
        NAMES.iter().find(|(n, _)| *n == k).map(|(_, s)| *s)
    }
    pub fn from_name(s: &str) -> Option<u8> {
        NAMES.iter().find(|(_, n)| *n == s).map(|(k, _)| *k)
    }
}

pub mod rel {
    pub const PREV: u8 = 1;
    pub const SESSION: u8 = 2;
    pub const TICK: u8 = 3;
    pub const RECEIPT: u8 = 4;
    pub const BEACON: u8 = 5;
    pub const ENTRY: u8 = 6;
    pub const SLOT: u8 = 7;
    pub const LATEST: u8 = 8;
    pub const INIT: u8 = 16;
    pub const VIDEO: u8 = 17;
    pub const VIDEO2: u8 = 18;
    pub const IMU: u8 = 19;
    pub const SYNTHETIC: u8 = 20;
    pub const INFO: u8 = 21;
    pub const DEPTH: u8 = 22;
    pub const INIT2: u8 = 23;
    /// Relations at or above this value point at raw blocks.
    pub const RAW: u8 = 16;

    pub const NAMES: [(u8, &str); 16] = [
        (PREV, "prev"),
        (SESSION, "session"),
        (TICK, "tick"),
        (RECEIPT, "receipt"),
        (BEACON, "beacon"),
        (ENTRY, "entry"),
        (SLOT, "slot"),
        (LATEST, "latest"),
        (INIT, "init"),
        (VIDEO, "video"),
        (VIDEO2, "video2"),
        (IMU, "imu"),
        (SYNTHETIC, "synthetic"),
        (INFO, "info"),
        (DEPTH, "depth"),
        (INIT2, "init2"),
    ];
    pub fn name(r: u8) -> Option<&'static str> {
        NAMES.iter().find(|(n, _)| *n == r).map(|(_, s)| *s)
    }
    pub fn from_name(s: &str) -> Option<u8> {
        NAMES.iter().find(|(_, n)| *n == s).map(|(r, _)| *r)
    }
}

pub const BLOCK_TAG: &str = "boreal/2/block";
pub const ENTRY_TAG: &str = "boreal/3/entry";

// field order is the sort order: (rel, id), then len
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Link {
    pub rel: u8,
    pub id: Hash32,
    pub len: u64,
}

impl Link {
    pub fn to(rel: u8, id: Hash32) -> Link {
        Link { rel, id, len: 0 }
    }
    pub fn raw(rel: u8, id: Hash32, len: u64) -> Link {
        Link { rel, id, len }
    }
}

impl Canon for Link {
    fn enc(&self, e: &mut Enc) {
        e.u8(self.rel).b32(&self.id).u64(self.len);
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LinkWire {
    rel: String,
    id: Hash32,
    len: u64,
}

impl Serialize for Link {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let rel = rel::name(self.rel).ok_or_else(|| S::Error::custom("unknown link relation"))?;
        LinkWire {
            rel: rel.into(),
            id: self.id,
            len: self.len,
        }
        .serialize(s)
    }
}

impl<'de> Deserialize<'de> for Link {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let w = LinkWire::deserialize(d)?;
        let rel = rel::from_name(&w.rel)
            .ok_or_else(|| D::Error::custom(format!("unknown link relation {:?}", w.rel)))?;
        Ok(Link {
            rel,
            id: w.id,
            len: w.len,
        })
    }
}

/// The fields a kind keeps in `Block.data`.
pub trait Fields: Canon + Sized {
    fn dec(d: &mut Dec) -> Option<Self>;
    fn from_bytes(b: &[u8]) -> Option<Self> {
        let mut d = Dec(b);
        let v = Self::dec(&mut d)?;
        d.done().then_some(v)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BeaconData {
    pub source: String,
    pub value: HexBytes,
}

impl Canon for BeaconData {
    fn enc(&self, e: &mut Enc) {
        e.str(&self.source).bytes(&self.value.0);
    }
}
impl Fields for BeaconData {
    fn dec(d: &mut Dec) -> Option<Self> {
        Some(BeaconData {
            source: d.str()?,
            value: HexBytes(d.bytes()?.to_vec()),
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TickData {
    pub entropy: Hash32,
    pub root: Hash32,
    pub count: u32,
}

impl Canon for TickData {
    fn enc(&self, e: &mut Enc) {
        e.b32(&self.entropy).b32(&self.root).u32(self.count);
    }
}
impl Fields for TickData {
    fn dec(d: &mut Dec) -> Option<Self> {
        Some(TickData {
            entropy: d.b32()?,
            root: d.b32()?,
            count: d.u32()?,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenData {
    pub version: u8,
    pub mode: u8,
    pub emitters: u8,
    pub slot_ms: u32,
    pub segment_ms: u32,
    pub nonce: Hash32,
    pub device: String,
}

impl Canon for OpenData {
    fn enc(&self, e: &mut Enc) {
        e.u8(self.version)
            .u8(self.mode)
            .u8(self.emitters)
            .u32(self.slot_ms)
            .u32(self.segment_ms)
            .b32(&self.nonce)
            .str(&self.device);
    }
}
impl Fields for OpenData {
    fn dec(d: &mut Dec) -> Option<Self> {
        Some(OpenData {
            version: d.u8()?,
            mode: d.u8()?,
            emitters: d.u8()?,
            slot_ms: d.u32()?,
            segment_ms: d.u32()?,
            nonce: d.b32()?,
            device: d.str()?,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CommitData {
    pub t_start_ms: u64,
}

impl Canon for CommitData {
    fn enc(&self, e: &mut Enc) {
        e.u64(self.t_start_ms);
    }
}
impl Fields for CommitData {
    fn dec(d: &mut Dec) -> Option<Self> {
        Some(CommitData {
            t_start_ms: d.u64()?,
        })
    }
}

/// Chosen by the notary once it has the entry, so nobody can steer a receipt's id: the one thing
/// about an entry that a notary publishes. Receipts from before 2026-12-26 carry none.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReceiptData {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub salt: Option<Hash32>,
}

impl ReceiptData {
    fn to_bytes(&self) -> Vec<u8> {
        self.salt.map_or(vec![], |s| s.0.to_vec())
    }

    fn from_bytes(data: &[u8]) -> Option<Self> {
        let salt = match data.len() {
            0 => None,
            _ => Some(Hash32(data.try_into().ok()?)),
        };
        Some(ReceiptData { salt })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct NoData {}

fn data_to_json(kind: u8, data: &[u8]) -> Option<Value> {
    match kind {
        kind::BEACON => serde_json::to_value(BeaconData::from_bytes(data)?).ok(),
        kind::TICK => serde_json::to_value(TickData::from_bytes(data)?).ok(),
        kind::OPEN => serde_json::to_value(OpenData::from_bytes(data)?).ok(),
        kind::COMMIT => serde_json::to_value(CommitData::from_bytes(data)?).ok(),
        kind::RECEIPT => serde_json::to_value(ReceiptData::from_bytes(data)?).ok(),
        kind::SLOT | kind::CLOSE => data.is_empty().then(|| Value::Object(Default::default())),
        _ => None,
    }
}

fn data_from_json(kind: u8, v: Value) -> Result<Vec<u8>, serde_json::Error> {
    Ok(match kind {
        kind::BEACON => serde_json::from_value::<BeaconData>(v)?.canon(),
        kind::TICK => serde_json::from_value::<TickData>(v)?.canon(),
        kind::OPEN => serde_json::from_value::<OpenData>(v)?.canon(),
        kind::COMMIT => serde_json::from_value::<CommitData>(v)?.canon(),
        kind::RECEIPT => serde_json::from_value::<ReceiptData>(v)?.to_bytes(),
        _ => {
            serde_json::from_value::<NoData>(v)?;
            vec![]
        }
    })
}

/// `data` holds the canonical bytes; the typed accessors are views over it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    pub kind: u8,
    pub author: Hash32,
    pub seq: u64,
    pub time_ms: u64,
    pub links: Vec<Link>,
    pub data: Vec<u8>,
}

impl Canon for Block {
    fn enc(&self, e: &mut Enc) {
        e.u8(self.kind)
            .b32(&self.author)
            .u64(self.seq)
            .u64(self.time_ms)
            .list(&self.links)
            .bytes(&self.data);
    }
}

fn count(links: &[Link], rel: u8) -> usize {
    links.iter().filter(|l| l.rel == rel).count()
}

fn only(links: &[Link], allowed: &[u8]) -> bool {
    links.iter().all(|l| allowed.contains(&l.rel))
}

impl Block {
    /// Sorts the links, so nothing a caller does about ordering reaches the id.
    pub fn new(
        kind: u8,
        author: Hash32,
        seq: u64,
        time_ms: u64,
        mut links: Vec<Link>,
        data: Vec<u8>,
    ) -> Block {
        links.sort();
        links.dedup_by_key(|l| (l.rel, l.id));
        Block {
            kind,
            author,
            seq,
            time_ms,
            links,
            data,
        }
    }

    pub fn beacon(source: &str, seq: u64, value: &[u8]) -> Block {
        let data = BeaconData {
            source: source.into(),
            value: HexBytes(value.to_vec()),
        };
        Block::new(kind::BEACON, Hash32::ZERO, seq, 0, vec![], data.canon())
    }

    /// A timestamp service's answer about one tick; `seq` is the service's time in ms.
    pub fn timestamp(source: &str, time_ms: u64, value: &[u8], tick: Hash32) -> Block {
        let mut b = Block::beacon(source, time_ms, value);
        b.links = vec![Link::to(rel::TICK, tick)];
        b
    }

    pub fn tick(
        author: Hash32,
        seq: u64,
        time_ms: u64,
        prev: Option<Hash32>,
        mixed: Vec<Link>,
        data: &TickData,
    ) -> Block {
        let mut links = mixed;
        links.extend(prev.map(|id| Link::to(rel::PREV, id)));
        Block::new(kind::TICK, author, seq, time_ms, links, data.canon())
    }

    /// `tick` is the id and number of the newest tick when the entry arrived.
    pub fn receipt(
        author: Hash32,
        time_ms: u64,
        entry: Hash32,
        tick: (Hash32, u64),
        salt: Option<Hash32>,
    ) -> Block {
        let links = vec![Link::to(rel::ENTRY, entry), Link::to(rel::TICK, tick.0)];
        let data = ReceiptData { salt }.to_bytes();
        Block::new(kind::RECEIPT, author, tick.1, time_ms, links, data)
    }

    pub fn open(author: Hash32, time_ms: u64, ticks: &[Hash32], data: &OpenData) -> Block {
        let links = ticks.iter().map(|id| Link::to(rel::TICK, *id)).collect();
        Block::new(kind::OPEN, author, 0, time_ms, links, data.canon())
    }

    /// `mixed` is the tick, receipt and beacon links the pattern is made from.
    /// `prev` is the slot before, or the session's open block for slot 0.
    pub fn slot(author: Hash32, seq: u64, time_ms: u64, prev: Hash32, mixed: Vec<Link>) -> Block {
        let mut links = mixed;
        links.push(Link::to(rel::PREV, prev));
        Block::new(kind::SLOT, author, seq, time_ms, links, vec![])
    }

    pub fn commit(
        author: Hash32,
        seq: u64,
        time_ms: u64,
        prev: Hash32,
        session: Hash32,
        slots: &[Hash32],
        raw: &[Link],
        t_start_ms: u64,
    ) -> Block {
        let mut links = vec![Link::to(rel::PREV, prev), Link::to(rel::SESSION, session)];
        links.extend(slots.iter().map(|id| Link::to(rel::SLOT, *id)));
        links.extend_from_slice(raw);
        let data = CommitData { t_start_ms };
        Block::new(kind::COMMIT, author, seq, time_ms, links, data.canon())
    }

    pub fn close(author: Hash32, seq: u64, time_ms: u64, prev: Hash32, session: Hash32) -> Block {
        let links = vec![Link::to(rel::PREV, prev), Link::to(rel::SESSION, session)];
        Block::new(kind::CLOSE, author, seq, time_ms, links, vec![])
    }

    pub fn id(&self) -> Hash32 {
        dh(BLOCK_TAG, &self.canon())
    }

    /// What the session key signs and a receipt is for: the entry a notary was sent about this block, in a session
    /// from before there were entries the block itself.
    pub fn told(&self, session_version: u8) -> Hash32 {
        match session_version {
            0..SESSION_VERSION => self.id(),
            _ => entry_id(&self.author, self.seq, &self.id()),
        }
    }

    pub fn kind_name(&self) -> &'static str {
        kind::name(self.kind).unwrap_or("unknown")
    }

    pub fn link(&self, rel: u8) -> Option<Hash32> {
        self.links.iter().find(|l| l.rel == rel).map(|l| l.id)
    }

    pub fn links_of(&self, rel: u8) -> impl Iterator<Item = Hash32> + '_ {
        self.links
            .iter()
            .filter(move |l| l.rel == rel)
            .map(|l| l.id)
    }

    pub fn raw_links(&self) -> impl Iterator<Item = &Link> + '_ {
        self.links.iter().filter(|l| l.rel >= rel::RAW)
    }

    fn fields<T: Fields>(&self, kind: u8) -> Option<T> {
        (self.kind == kind).then(|| T::from_bytes(&self.data))?
    }
    pub fn beacon_data(&self) -> Option<BeaconData> {
        self.fields(kind::BEACON)
    }
    pub fn tick_data(&self) -> Option<TickData> {
        self.fields(kind::TICK)
    }
    pub fn open_data(&self) -> Option<OpenData> {
        self.fields(kind::OPEN)
    }
    pub fn commit_data(&self) -> Option<CommitData> {
        self.fields(kind::COMMIT)
    }

    pub fn is_signed_kind(&self) -> bool {
        !matches!(self.kind, kind::BEACON | kind::SLOT)
    }

    /// Well-formedness of one block on its own: link order and the shape its
    /// kind allows. Says nothing about signatures or what the links point at.
    pub fn check(&self) -> Result<(), String> {
        let l = &self.links;
        for w in l.windows(2) {
            if (w[0].rel, w[0].id) >= (w[1].rel, w[1].id) {
                return Err("links are not sorted by (rel, id) without duplicates".into());
            }
        }
        for link in l {
            if rel::name(link.rel).is_none() {
                return Err(format!("unknown link relation {}", link.rel));
            }
            if link.rel < rel::RAW && link.len != 0 {
                return Err("a link to a structured block has a length".into());
            }
        }
        if data_to_json(self.kind, &self.data).is_none() {
            return Err(match kind::name(self.kind) {
                Some(k) => format!("data is not a canonical {k}"),
                None => format!("unknown kind {}", self.kind),
            });
        }
        let shape = match self.kind {
            kind::BEACON => {
                // a timestamp service's answer names the one tick it covers; nothing else links
                let service = self
                    .beacon_data()
                    .is_some_and(|d| crate::timestamp::is_service(&d.source));
                let covers = usize::from(service);
                self.author == Hash32::ZERO
                    && self.time_ms == 0
                    && l.len() == covers
                    && count(l, rel::TICK) == covers
            }
            kind::TICK => {
                only(l, &[rel::PREV, rel::BEACON, rel::TICK])
                    && count(l, rel::PREV) == usize::from(self.seq > 0)
            }
            kind::RECEIPT => l.len() == 2 && count(l, rel::ENTRY) == 1 && count(l, rel::TICK) == 1,
            kind::OPEN => self.seq == 0 && !l.is_empty() && only(l, &[rel::TICK]),
            kind::SLOT => {
                const MIXED: [u8; 5] =
                    [rel::PREV, rel::TICK, rel::RECEIPT, rel::BEACON, rel::LATEST];
                only(l, &MIXED) && count(l, rel::PREV) == 1
            }
            kind::COMMIT => {
                const ALLOWED: [u8; 11] = [
                    rel::PREV,
                    rel::SESSION,
                    rel::SLOT,
                    rel::INIT,
                    rel::VIDEO,
                    rel::VIDEO2,
                    rel::IMU,
                    rel::SYNTHETIC,
                    rel::INFO,
                    rel::DEPTH,
                    rel::INIT2,
                ];
                self.seq >= 1
                    && only(l, &ALLOWED)
                    && count(l, rel::PREV) == 1
                    && count(l, rel::SESSION) == 1
            }
            kind::CLOSE => {
                self.seq >= 1
                    && l.len() == 2
                    && count(l, rel::PREV) == 1
                    && count(l, rel::SESSION) == 1
            }
            _ => false,
        };
        if !shape {
            return Err(format!(
                "header or links are not those of a {}",
                self.kind_name()
            ));
        }
        if self.kind != kind::BEACON && self.author == Hash32::ZERO {
            return Err(format!("a {} needs an author", self.kind_name()));
        }
        Ok(())
    }

    pub fn decode(bytes: &[u8]) -> Result<Block, String> {
        let parse = |d: &mut Dec| -> Option<Block> {
            let (kind, author, seq, time_ms) = (d.u8()?, d.b32()?, d.u64()?, d.u64()?);
            let n = d.u32()? as usize;
            // 41 bytes per link: refuse a count the input cannot hold
            if n > d.0.len() / 41 {
                return None;
            }
            let mut links = Vec::with_capacity(n);
            for _ in 0..n {
                links.push(Link {
                    rel: d.u8()?,
                    id: d.b32()?,
                    len: d.u64()?,
                });
            }
            let data = d.bytes()?.to_vec();
            d.done().then_some(Block {
                kind,
                author,
                seq,
                time_ms,
                links,
                data,
            })
        };
        let b = parse(&mut Dec(bytes)).ok_or("not a canonical block encoding")?;
        b.check()?;
        Ok(b)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BlockWire {
    kind: String,
    author: Hash32,
    seq: u64,
    time_ms: u64,
    links: Vec<Link>,
    data: Value,
}

// Serialising does not validate: the conformance vectors must be able to show an invalid block.
impl Serialize for Block {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let kind = kind::name(self.kind).ok_or_else(|| S::Error::custom("unknown kind"))?;
        let data = data_to_json(self.kind, &self.data)
            .ok_or_else(|| S::Error::custom("data is not canonical for its kind"))?;
        BlockWire {
            kind: kind.into(),
            author: self.author,
            seq: self.seq,
            time_ms: self.time_ms,
            links: self.links.clone(),
            data,
        }
        .serialize(s)
    }
}

impl<'de> Deserialize<'de> for Block {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let w = BlockWire::deserialize(d)?;
        let kind = kind::from_name(&w.kind)
            .ok_or_else(|| D::Error::custom(format!("unknown kind {:?}", w.kind)))?;
        let b = Block {
            kind,
            author: w.author,
            seq: w.seq,
            time_ms: w.time_ms,
            links: w.links,
            data: data_from_json(kind, w.data).map_err(D::Error::custom)?,
        };
        b.check().map_err(D::Error::custom)?;
        Ok(b)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Signed {
    pub block: Block,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sig: Option<Sig>,
}

impl Signed {
    pub fn sign(block: Block, key: &Keypair) -> Self {
        let sig = Some(key.sign_id(&block.id()));
        Signed { block, sig }
    }
    pub fn bare(block: Block) -> Self {
        Signed { block, sig: None }
    }
    pub fn id(&self) -> Hash32 {
        self.block.id()
    }

    /// A session block with the signature that goes to the notaries.
    pub fn told(block: Block, key: &Keypair) -> Self {
        let sig = Some(key.sign_id(&block.told(SESSION_VERSION)));
        Signed { block, sig }
    }
    /// What the notaries are sent about it; None without a signature.
    pub fn entry(&self) -> Option<Entry> {
        let b = &self.block;
        Some(Entry {
            author: b.author,
            seq: b.seq,
            hash: b.id(),
            sig: self.sig?,
        })
    }

    /// Well formed, and signed by its author if its kind is signed. A
    /// signature on an unsigned kind is not ignored: it has to verify too.
    pub fn check(&self) -> Result<(), String> {
        self.check_as(self.block.id())
    }

    /// The same for a block of a session.
    pub fn check_told(&self, session_version: u8) -> Result<(), String> {
        match self.block.kind {
            kind::OPEN | kind::COMMIT | kind::CLOSE => {
                self.check_as(self.block.told(session_version))
            }
            _ => self.check(),
        }
    }

    fn check_as(&self, signed: Hash32) -> Result<(), String> {
        self.block.check()?;
        match &self.sig {
            Some(sig) if verify_sig(&self.block.author, &signed, sig) => Ok(()),
            Some(_) => Err("signature does not verify against the author".into()),
            None if self.block.is_signed_kind() => Err("signature is missing".into()),
            None => Ok(()),
        }
    }
}

/// All a recorder sends a notary, over and over: this is the hash of the `seq`-th block I made. What kind of block it
/// is and what is in it stays in the recording. The number is there so that a notary takes only one for each.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    /// the session's key
    pub author: Hash32,
    pub seq: u64,
    pub hash: Hash32,
    pub sig: Sig,
}

fn entry_id(author: &Hash32, seq: u64, hash: &Hash32) -> Hash32 {
    let mut e = Enc(vec![]);
    e.b32(author).u64(seq).b32(hash);
    dh(ENTRY_TAG, &e.0)
}

impl Entry {
    pub fn sign(key: &Keypair, seq: u64, hash: Hash32) -> Self {
        let author = key.public();
        let sig = key.sign_id(&entry_id(&author, seq, &hash));
        Entry {
            author,
            seq,
            hash,
            sig,
        }
    }

    pub fn id(&self) -> Hash32 {
        entry_id(&self.author, self.seq, &self.hash)
    }

    pub fn check(&self) -> Result<(), String> {
        match verify_sig(&self.author, &self.id(), &self.sig) {
            true => Ok(()),
            false => Err("signature does not verify against the author".into()),
        }
    }
}
