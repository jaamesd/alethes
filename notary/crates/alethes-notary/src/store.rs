//! What a notary remembers.
//!
//! Of an entry it keeps nothing its sender could have chosen, so a notary is no place to store
//! things. The public log has a receipt's id for it, which hashes in a salt that depends on the
//! notary's secret. A journal, apart from the log, has what it takes to go on with a session after
//! a restart: tags made with the same secret, dropped once the session is over for good.
use crate::gate::{Key, shares};
use crate::record::{self, Record};
use alethes_core::*;
use anyhow::Context;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::io::{BufRead, Read, Seek, Write};
use std::path::{Path, PathBuf};
use tokio::sync::oneshot;

// after this long without an entry a session is forgotten
pub(crate) const SESSION_KEEP_MS: u64 = 10 * 60 * 1000;
// the newest blocks of a session that can be sent again for the same receipt; clients have at most
// 512 in flight and repeat 64
const SESSION_BLOCKS: usize = 2048;
// as many are kept of a session when room is short
const FEWEST_BLOCKS: usize = 600;
// what is remembered at a time, some 250 MB with that many blocks; and how much of it may be one address's
const MAX_HELD: Most = Most {
    sessions: 20_000,
    blocks: 1_000_000,
};
const MAX_HELD_FOR_ONE: Most = Most {
    sessions: 256,
    blocks: 125_000,
};
// a session that was heard from more recently is never given up to make room
const QUIET_MS: u64 = 30_000;
// how often sessions that are over are looked for
const FORGET_EVERY_MS: u64 = 1000;
// the journal is written anew, without what is forgotten, this often or at this size
const JOURNAL_MS: u64 = SESSION_KEEP_MS;
const JOURNAL_BYTES: u64 = 64 << 20;
// ticks kept in memory when there is a log to read the older ones from
pub(crate) const RECENT_TICKS: usize = 20_000;
// every so many ticks the place in the log is noted
const MARK_EVERY: u64 = 256;
// the most a tick can have, and an answer unless its last tick takes it over
pub(crate) const MAX_LEAVES: usize = 20_000;
// log records written out together before their receipts are let go
const LOG_BATCH: usize = 4096;
// signatures checked together when a log is read back
const CHECK_BATCH: usize = 1 << 14;

pub(crate) type Tag = [u8; 16];

pub(crate) struct Secret(Hash32);

impl Secret {
    pub fn new(seed: &[u8; 32]) -> Self {
        Secret(h(&[b"boreal notary secret".as_slice(), seed].concat()))
    }

    // the inner hash fixes the length, so an output cannot be extended into another
    fn keyed(&self, label: &[u8], parts: &[&[u8]]) -> Hash32 {
        let inner = h(&[&[label], parts].concat().concat());
        h(&[self.0.0, inner.0].concat())
    }

    pub fn tag(&self, id: &Hash32) -> Tag {
        self.keyed(b"tag", &[&id.0]).0[..16].try_into().unwrap()
    }

    /// The same entry under the same tick and time always gets the same salt, so a receipt can be
    /// made again without having been kept.
    pub fn salt(&self, entry: &Hash32, seen: &Seen) -> Hash32 {
        let at = seen.time_ms.to_be_bytes();
        self.keyed(b"salt", &[&entry.0, &seen.tick.0, &at])
    }
}

/// When an entry arrived: all that is needed, with the entry itself, to make its receipt again.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct Seen {
    pub seq: u64,
    pub tick: Hash32,
    pub time_ms: u64,
}

/// One accepted entry, as tags.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct Accepted {
    pub seq: u64,
    pub author: Tag,
    pub entry: Tag,
    pub seen: Seen,
    // how long the log is with its leaf in it; the store fills it in
    pub log_end: u64,
    // over all of the above and the leaf
    pub sum: [u8; 8],
}

struct Most {
    sessions: usize,
    blocks: usize,
}

/// What is remembered for somebody: how many blocks, and the sessions, those heard from longest ago first.
#[derive(Default)]
struct Held {
    blocks: usize,
    sessions: BTreeSet<(u64, Tag)>,
}

pub(crate) struct Session {
    // whom it counts for; not written down, so nobody after a restart
    keys: Vec<Key>,
    pub next: u64,
    pub heard_ms: u64,
    entries: HashMap<Tag, Seen>,
    order: VecDeque<Accepted>,
}

pub(crate) enum LogMsg {
    Log(Vec<u8>),
    // a tick, over everything queued before it
    Tick(Vec<u8>),
    Journal(Vec<u8>),
    // the journal from here on, starting with this
    Renew(Vec<u8>),
    // answered once everything queued before it has been written out
    Written(oneshot::Sender<()>),
    // answered once everything queued before it, which makes the log this long, is on disk
    Sync(u64, oneshot::Sender<()>),
}

// What "on disk" means for the log. Apple's full flush also empties the drive's
// own cache and can take hundreds of milliseconds; without it a power cut,
// though not a crash, may lose the last moments of the log.
fn sync(file: &std::fs::File, full: bool) -> std::io::Result<()> {
    #[cfg(target_vendor = "apple")]
    if !full {
        use std::os::fd::AsRawFd;
        unsafe extern "C" {
            fn fsync(fd: std::ffi::c_int) -> std::ffi::c_int;
        }
        // SAFETY: fsync takes a descriptor that `file` keeps open for the call
        return match unsafe { fsync(file.as_raw_fd()) } {
            0 => Ok(()),
            _ => Err(std::io::Error::last_os_error()),
        };
    }
    let _ = full;
    file.sync_data()
}

type File = std::io::BufWriter<std::fs::File>;

fn append(path: &Path) -> std::io::Result<File> {
    let mut open = std::fs::OpenOptions::new();
    let file = open.create(true).append(true).open(path)?;
    let mut out = File::with_capacity(1 << 16, file);
    if out.get_ref().metadata()?.len() == 0 {
        out.write_all(record::MAGIC)?;
        out.flush()?;
    }
    Ok(out)
}

struct Writer {
    // held for as long as anything is written: two notaries on one log would fork its chain
    _lock: std::fs::File,
    log: File,
    // how much of the log is certain to be on disk, as of the last tick: none of that may ever be cut off
    safe: std::fs::File,
    journal: File,
    journal_path: PathBuf,
    // whether the journal has anything the disk may not
    unsynced: bool,
    full_sync: bool,
}

impl Writer {
    // The leaf before the journal: a leaf nobody has a receipt for is harmless, a session that
    // counts on a leaf that is not there is not.
    fn flush(&mut self) -> std::io::Result<()> {
        self.log.flush()?;
        self.journal.flush()
    }

    fn take(&mut self, msg: LogMsg, waiting: &mut Vec<oneshot::Sender<()>>) -> std::io::Result<()> {
        match msg {
            LogMsg::Log(bytes) => self.log.write_all(&bytes),
            // The numbers under a tick are on disk before any of the tick can be. Without its leaf a
            // number is left out at the next start, but one missing under a tick could be given away again.
            LogMsg::Tick(bytes) => {
                self.flush()?;
                if std::mem::take(&mut self.unsynced) {
                    sync(self.journal.get_ref(), self.full_sync)?;
                }
                self.log.write_all(&bytes)
            }
            LogMsg::Journal(bytes) => {
                // it writes out by itself when its buffer is full, and must not get ahead of the log
                if self.journal.buffer().len() + bytes.len() > self.journal.capacity() {
                    self.log.flush()?;
                }
                self.unsynced = true;
                self.journal.write_all(&bytes)
            }
            LogMsg::Renew(bytes) => {
                // nothing in the new journal may outlive the leaf it counts on
                self.flush()?;
                sync(self.log.get_ref(), self.full_sync)?;
                let part = self.journal_path.with_extension("part");
                let _ = std::fs::remove_file(&part);
                let mut fresh = append(&part)?;
                fresh.write_all(&bytes)?;
                fresh.flush()?;
                sync(fresh.get_ref(), self.full_sync)?;
                std::fs::rename(&part, &self.journal_path)?;
                let dir = self.journal_path.parent().expect("it is in a directory");
                sync(&std::fs::File::open(dir)?, self.full_sync)?;
                self.journal = fresh;
                self.unsynced = false;
                Ok(())
            }
            LogMsg::Written(done) => {
                waiting.push(done);
                Ok(())
            }
            LogMsg::Sync(end, done) => {
                self.flush()?;
                sync(self.log.get_ref(), self.full_sync)?;
                use std::os::unix::fs::FileExt;
                self.safe.write_all_at(&end.to_be_bytes(), 0)?;
                let _ = done.send(());
                Ok(())
            }
        }
    }

    // One thread owns the files. Whatever is queued when it looks is written out in
    // one go, and only then are those receipts let go: a notary that is killed has
    // handed out nothing its log does not hold. The disk is synced once per tick.
    fn run(mut self, rx: std::sync::mpsc::Receiver<LogMsg>) {
        let mut waiting = Vec::new();
        while let Ok(first) = rx.recv() {
            let mut next = Some(first);
            let mut taken = 0;
            let mut done = Ok(());
            while let (Some(msg), Ok(())) = (next.take(), &done) {
                done = self.take(msg, &mut waiting);
                taken += 1;
                next = (taken < LOG_BATCH).then(|| rx.try_recv().ok()).flatten();
            }
            if let Err(why) = done.and_then(|_| self.flush()) {
                eprintln!(
                    "log write failed, no further receipts or ticks will be given out: {why}"
                );
                return;
            }
            for written in waiting.drain(..) {
                let _ = written.send(());
            }
        }
    }
}

struct Log {
    path: PathBuf,
    author: Hash32,
    // ticks kept in memory; older ones are read from the file
    recent: usize,
    to: std::sync::mpsc::Sender<LogMsg>,
    end: u64,
    journal: u64,
    renewed_ms: u64,
}

// where in the log a tick starts, its leaves included, and the id of the one before it
#[derive(Clone, Copy, PartialEq, Debug)]
struct Mark {
    at: u64,
    prev: Option<Hash32>,
}

#[derive(Default)]
pub(crate) struct Store {
    recent: VecDeque<Sealed>,
    // number of the next tick to be published
    next_seq: u64,
    tick_ids: HashMap<Hash32, u64>,
    // of every MARK_EVERY-th tick
    marks: Vec<Mark>,
    pub pending: Vec<Hash32>,
    // by their key, of which a session has one of its own
    sessions: HashMap<Tag, Session>,
    held: Held,
    held_for: HashMap<Key, Held>,
    // blocks held that are not this notary's own: beacons and peer heads
    others: HashMap<Hash32, Signed>,
    pub beacons: BTreeMap<String, Block>,
    forgot_ms: u64,
    log: Option<Log>,
}

/// A published tick and the leaves under its root.
#[derive(Clone)]
pub(crate) struct Sealed {
    pub tick: Signed,
    pub leaves: Vec<Hash32>,
}

// Builds ticks back from their records, one after the other.
struct Rebuild {
    author: Hash32,
    seq: u64,
    prev: Option<Hash32>,
    leaves: Vec<Hash32>,
}

impl Rebuild {
    fn tick(&mut self, time_ms: u64, entropy: Hash32, links: Vec<Link>, sig: Sig) -> Sealed {
        let leaves = std::mem::take(&mut self.leaves);
        let data = TickData {
            entropy,
            root: merkle::root(&leaves),
            count: leaves.len() as u32,
        };
        let block = Block::tick(self.author, self.seq, time_ms, self.prev, links, &data);
        let tick = Signed {
            block,
            sig: Some(sig),
        };
        self.prev = Some(tick.id());
        self.seq += 1;
        Sealed { tick, leaves }
    }
}

/// Where a range of ticks is to be had.
pub(crate) enum Range {
    Here(Vec<Sealed>),
    Logged(Logged),
}

pub(crate) struct Logged {
    path: PathBuf,
    author: Hash32,
    mark: Mark,
    first: u64,
    from: u64,
    count: usize,
}

impl Range {
    /// Reads the disk if it has to: not for an async thread.
    pub fn read(self) -> std::io::Result<Vec<Sealed>> {
        let l = match self {
            Range::Here(list) => return Ok(list),
            Range::Logged(l) => l,
        };
        let mut file = std::io::BufReader::new(std::fs::File::open(l.path)?);
        file.seek(std::io::SeekFrom::Start(l.mark.at))?;
        let mut build = Rebuild {
            author: l.author,
            seq: l.first,
            prev: l.mark.prev,
            leaves: vec![],
        };
        let (mut out, mut given) = (vec![], 0);
        while out.len() < l.count {
            match record::read(&mut file)? {
                None => break,
                Some((Record::Leaf(id), _)) => build.leaves.push(id),
                Some((Record::Tick(time_ms, entropy, links, sig), _)) => {
                    let sealed = build.tick(time_ms, entropy, links, sig);
                    if sealed.tick.block.seq < l.from {
                        continue;
                    }
                    given += sealed.leaves.len();
                    if given > MAX_LEAVES && !out.is_empty() {
                        break;
                    }
                    out.push(sealed);
                }
                Some(_) => {}
            }
        }
        Ok(out)
    }
}

impl Store {
    pub fn newest(&self) -> Option<&Signed> {
        self.recent.back().map(|s| &s.tick)
    }

    pub fn next_seq(&self) -> u64 {
        self.next_seq
    }

    fn oldest_here(&self) -> u64 {
        self.next_seq - self.recent.len() as u64
    }

    // the order of the calls is the order in the file
    fn write(&mut self, bytes: Vec<u8>, msg: fn(Vec<u8>) -> LogMsg) {
        if let Some(log) = &mut self.log {
            log.end += bytes.len() as u64;
            let _ = log.to.send(msg(bytes));
        }
    }

    /// Writes down a tick. Leaves accepted from here on are the next one's.
    /// The beacons and peer heads it links are not kept: a recording brings those it rests on.
    pub fn seal(&mut self, tick: &Signed) {
        self.write(record::tick(tick), LogMsg::Tick);
        self.mark(tick.block.seq + 1, Some(tick.id()));
    }

    /// Answered when everything written so far has reached the operating system; `None` without a log.
    pub fn written(&self) -> Option<oneshot::Receiver<()>> {
        self.ask(|_, done| LogMsg::Written(done))
    }

    /// Answered when everything written so far is on disk; `None` without a log.
    pub fn synced(&self) -> Option<oneshot::Receiver<()>> {
        self.ask(LogMsg::Sync)
    }

    fn ask(&self, msg: fn(u64, oneshot::Sender<()>) -> LogMsg) -> Option<oneshot::Receiver<()>> {
        let log = self.log.as_ref()?;
        let (done, answer) = oneshot::channel();
        let _ = log.to.send(msg(log.end, done));
        Some(answer)
    }

    pub fn hold(&mut self, b: Signed) {
        if let Some(d) = b.block.beacon_data()
            && self
                .beacons
                .get(&d.source)
                .is_none_or(|old| old.seq < b.block.seq)
        {
            self.beacons.insert(d.source, b.block.clone());
        }
        self.others.insert(b.id(), b);
    }

    pub fn holds(&self, id: &Hash32) -> bool {
        self.others.contains_key(id)
    }

    pub fn push_tick(&mut self, tick: Signed, leaves: Vec<Hash32>) {
        self.tick_ids.insert(tick.id(), tick.block.seq);
        self.next_seq = tick.block.seq + 1;
        self.recent.push_back(Sealed { tick, leaves });
        let keep = self.log.as_ref().map_or(usize::MAX, |log| log.recent);
        while self.recent.len() > keep {
            let old = self.recent.pop_front().expect("more than none").tick;
            self.tick_ids.remove(&old.id());
            for l in &old.block.links {
                if l.rel != rel::PREV {
                    self.others.remove(&l.id);
                }
            }
        }
    }

    fn mark(&mut self, seq: u64, prev: Option<Hash32>) {
        if let Some(log) = &self.log
            && seq.is_multiple_of(MARK_EVERY)
            && self.marks.len() as u64 == seq / MARK_EVERY
        {
            self.marks.push(Mark { at: log.end, prev });
        }
    }

    pub fn range(&self, from: u64, limit: usize) -> Range {
        let first = self.oldest_here();
        let nth = from / MARK_EVERY;
        match (&self.log, self.marks.get(nth as usize)) {
            (Some(log), Some(mark)) if from < first => Range::Logged(Logged {
                path: log.path.clone(),
                author: log.author,
                mark: *mark,
                first: nth * MARK_EVERY,
                from,
                count: limit.min((first - from) as usize),
            }),
            _ => {
                let skip = from.saturating_sub(first) as usize;
                let mut given = 0;
                let within = |s: &&Sealed| {
                    let empty = given == 0;
                    given += s.leaves.len();
                    empty || given <= MAX_LEAVES
                };
                let list = self.recent.iter().skip(skip).take(limit);
                Range::Here(list.take_while(within).cloned().collect())
            }
        }
    }

    /// Ticks, beacons and peer heads from the last minutes; never anything a recorder sent.
    pub fn block(&self, id: &Hash32) -> Option<&Signed> {
        if let Some(seq) = self.tick_ids.get(id) {
            let at = seq.checked_sub(self.oldest_here())?;
            return self.recent.get(at as usize).map(|s| &s.tick);
        }
        self.others.get(id)
    }

    pub fn session(&self, tag: &Tag) -> Option<&Session> {
        self.sessions.get(tag)
    }

    // every tally a session counts in: everybody's, and those of whoever sent it
    fn tally(&mut self, keys: &[Key], count: impl Fn(&mut Held)) {
        count(&mut self.held);
        for key in keys {
            let held = self.held_for.entry(*key).or_default();
            count(held);
            if held.sessions.is_empty() {
                self.held_for.remove(key);
            }
        }
    }

    fn drop_session(&mut self, tag: &Tag) {
        let Some(s) = self.sessions.remove(tag) else {
            return;
        };
        self.tally(&s.keys, |held| {
            held.blocks -= s.order.len();
            held.sessions.remove(&(s.heard_ms, *tag));
        });
    }

    /// Room for one more session, or only block, of whoever this counts for. Quiet sessions are given up for
    /// it, the sender's own before anybody's; false if there are none. A recorder whose session was given
    /// up is told so and sends it again.
    pub fn make_room(&mut self, keys: &[Key], opening: bool, now_ms: u64) -> bool {
        for whose in keys.iter().map(Some).chain([None]) {
            loop {
                let (held, most, times) = match whose {
                    None => (Some(&self.held), &MAX_HELD, 1),
                    Some(k) => (self.held_for.get(k), &MAX_HELD_FOR_ONE, shares(k)),
                };
                let Some(held) = held else { break };
                if held.blocks < most.blocks * times
                    && (!opening || held.sessions.len() < most.sessions * times)
                {
                    break;
                }
                match held.sessions.first().copied() {
                    Some((heard, tag)) if now_ms.saturating_sub(heard) >= QUIET_MS => {
                        self.drop_session(&tag)
                    }
                    _ => return false,
                }
            }
        }
        true
    }

    pub fn seen(&self, author: &Tag, entry: &Tag) -> Option<Seen> {
        self.sessions.get(author)?.entries.get(entry).copied()
    }

    pub fn recording(&self, now_ms: u64, idle_ms: u64) -> bool {
        self.sessions
            .values()
            .any(|s| now_ms.saturating_sub(s.heard_ms) < idle_ms)
    }

    // the caller has checked that its number is the next one
    pub fn accept(&mut self, leaf: Hash32, mut a: Accepted, keys: Vec<Key>) {
        self.pending.push(leaf);
        self.write(record::leaf(&leaf), LogMsg::Log);
        if let Some(log) = &mut self.log {
            a.log_end = log.end;
            a.sum = record::sum(&a, &leaf);
            let bytes = record::kept(&a);
            log.journal += bytes.len() as u64;
            let _ = log.to.send(LogMsg::Journal(bytes));
        }
        self.remember(a, keys);
    }

    fn remember(&mut self, a: Accepted, keys: Vec<Key>) {
        // the journal can still have a session that was forgotten and then sent again from its start
        if a.seq == 0 {
            self.drop_session(&a.author);
        }
        let s = self.sessions.entry(a.author).or_insert_with(|| Session {
            keys,
            next: 0,
            heard_ms: 0,
            entries: HashMap::new(),
            order: VecDeque::new(),
        });
        s.next = a.seq + 1;
        let before = std::mem::replace(&mut s.heard_ms, a.seen.time_ms);
        s.entries.insert(a.entry, a.seen);
        s.order.push_back(a);
        let keys = s.keys.clone();
        self.tally(&keys, |held| {
            held.blocks += 1;
            held.sessions.remove(&(before, a.author));
            held.sessions.insert((a.seen.time_ms, a.author));
        });
        let keep = match self.make_room(&keys, false, a.seen.time_ms) {
            true => SESSION_BLOCKS,
            false => FEWEST_BLOCKS,
        };
        let s = self.sessions.get_mut(&a.author).expect("just heard from");
        let over = s.order.len().saturating_sub(keep);
        for old in s.order.drain(..over) {
            s.entries.remove(&old.entry);
        }
        self.tally(&keys, |held| held.blocks -= over);
    }

    /// Drops the sessions that are over, from the journal too when it is due.
    pub fn forget(&mut self, now_ms: u64) {
        if now_ms.saturating_sub(self.forgot_ms) < FORGET_EVERY_MS {
            return;
        }
        self.forgot_ms = now_ms;
        while let Some((heard, tag)) = self.held.sessions.first().copied()
            && now_ms.saturating_sub(heard) >= SESSION_KEEP_MS
        {
            self.drop_session(&tag);
        }
        let Some(log) = &mut self.log else {
            return;
        };
        let old = now_ms.saturating_sub(log.renewed_ms) >= JOURNAL_MS;
        if log.journal > 0 && (old || log.journal > JOURNAL_BYTES) {
            let left = self.sessions.values().flat_map(|s| &s.order);
            let bytes: Vec<u8> = left.flat_map(record::kept).collect();
            // what is left does not count towards the next time, or a busy notary would do nothing else
            log.journal = u64::from(!bytes.is_empty());
            log.renewed_ms = now_ms;
            let _ = log.to.send(LogMsg::Renew(bytes));
        }
    }

    /// Reads the log in `dir` back and goes on writing it.
    pub fn open(
        &mut self,
        dir: &Path,
        author: Hash32,
        recent: usize,
        full_sync: bool,
        lock: std::fs::File,
    ) -> anyhow::Result<()> {
        let path = dir.join("ticks.log");
        let journal_path = dir.join("sessions.log");
        for old in ["ticks.jsonl", "log.jsonl"].map(|name| dir.join(name)) {
            if !path.exists() && old.exists() {
                convert(&old, &path).with_context(|| format!("converting {}", old.display()))?;
            }
        }
        let (to, queue) = std::sync::mpsc::channel();
        self.log = Some(Log {
            path: path.clone(),
            author,
            recent,
            to,
            end: record::MAGIC.len() as u64,
            journal: 0,
            renewed_ms: 0,
        });
        self.mark(0, None);
        // absent before the first tick, and in a log from before this was kept
        let safe_path = dir.join("ticks.safe");
        let safe = std::fs::read(&safe_path).unwrap_or_default();
        let safe = safe.try_into().map_or(0, u64::from_be_bytes);
        if path.exists() {
            self.replay(&path, safe)?;
        }
        if journal_path.exists() {
            let mut kept = vec![];
            let tail = read_all(&journal_path, |r, _| {
                if let Record::Entry(a) = r {
                    kept.push(a);
                }
                Ok(())
            })?;
            // without the rest, sessions go on from further back: clients are told from where
            if let Some(why) = tail.damage() {
                eprintln!("{}: {why}; the rest is left out", journal_path.display());
            }
            // an entry whose leaf did not make it to the disk was never receipted for good
            let end = self.log.as_ref().expect("just set").end;
            let log = std::fs::File::open(&path)?;
            let held = kept
                .into_iter()
                .take_while(|a| a.log_end <= end && record::vouches(a, &log));
            held.for_each(|a| self.remember(a, vec![]));
        }
        let writer = Writer {
            _lock: lock,
            log: append(&path)?,
            safe: std::fs::OpenOptions::new()
                .create(true)
                .truncate(false)
                .write(true)
                .open(safe_path)?,
            journal: append(&journal_path)?,
            journal_path,
            // what an earlier run left there may not have been
            unsynced: true,
            full_sync,
        };
        std::thread::spawn(move || {
            crate::urgent();
            writer.run(queue)
        });
        // written anew at once: what was left out above must not come back when the log has grown past it
        let log = self.log.as_mut().expect("just set");
        (log.journal, log.renewed_ms) = (1, 0);
        self.forget(now_ms());
        Ok(())
    }

    fn replay(&mut self, path: &Path, safe: u64) -> anyhow::Result<()> {
        let author = self.log.as_ref().expect("set by open").author;
        let mut build = Rebuild {
            author,
            seq: 0,
            prev: None,
            leaves: vec![],
        };
        let mut unchecked: Vec<(Signed, u64)> = vec![];
        // where the first tick with a bad signature starts, and whether it is the last tick there is
        let (mut bad, mut starts): (Option<(u64, bool)>, _) = (None, record::MAGIC.len() as u64);
        let mut tail = read_all(path, |r, end| {
            let at = std::mem::replace(&mut starts, end);
            self.log.as_mut().expect("set by open").end = end;
            match r {
                Record::Leaf(id) => build.leaves.push(id),
                Record::Entry(_) => anyhow::bail!("a session record in the public log"),
                Record::Tick(time_ms, entropy, links, sig) => {
                    if unchecked.len() == CHECK_BATCH {
                        bad = bad.or(first_bad(&unchecked).map(|at| (at, false)));
                        unchecked.clear();
                    }
                    let sealed = build.tick(time_ms, entropy, links, sig);
                    unchecked.push((sealed.tick.clone(), at));
                    self.push_tick(sealed.tick, sealed.leaves);
                    self.mark(build.seq, build.prev);
                }
            }
            Ok(())
        })?;
        if bad.is_none() {
            let last = unchecked.last().map(|(_, at)| *at);
            bad = first_bad(&unchecked).map(|at| (at, Some(at) == last));
        }
        self.pending = build.leaves;
        let named = |why: String| anyhow::anyhow!("{}: {why}", path.display());
        match bad {
            None => {}
            // a tick is published once it is on disk, and the next is only made then: this one was not
            Some((at, true)) if tail.nothing_more() && self.next_seq > 1 && at >= safe => {
                let newest = self.recent.pop_back().expect("it was just read");
                self.tick_ids.remove(&newest.tick.id());
                self.next_seq -= 1;
                self.marks.retain(|m| m.at <= at);
                self.pending = newest.leaves;
                tail.at = at;
                self.log.as_mut().expect("set by open").end = at;
            }
            Some((at, _)) => {
                return Err(named(format!(
                    "the tick at byte {at} is not signed by this notary's key"
                )));
            }
        }
        if let Some(why) = tail.damage() {
            return Err(named(why));
        }
        if tail.at < safe {
            return Err(named(format!(
                "whole only up to byte {}, though it once was up to {safe}",
                tail.at
            )));
        }
        // only now is it certain that what goes is what a crash or a power cut left half written
        if tail.at < tail.len {
            let file = std::fs::OpenOptions::new().write(true).open(path)?;
            file.set_len(tail.at)?;
            file.sync_data()?;
        }
        Ok(())
    }
}

// The place of the first tick whose signature does not hold; on all cores, as a log has millions.
fn first_bad(ticks: &[(Signed, u64)]) -> Option<u64> {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let share = ticks.len().div_ceil(cores).max(1);
    let bad = |part: &[(Signed, u64)]| part.iter().find(|(t, _)| t.check().is_err()).map(|b| b.1);
    std::thread::scope(|s| {
        let parts: Vec<_> = ticks
            .chunks(share)
            .map(|p| s.spawn(move || bad(p)))
            .collect();
        let found = parts.into_iter().map(|p| p.join().expect("no panics"));
        found.flatten().min()
    })
}

// How a file ends: where its last whole record does, and what follows that.
struct Tail {
    at: u64,
    len: u64,
    // of an unreadable record; none if one was only cut short
    why: Option<String>,
    zeros: bool,
}

impl Tail {
    // zeros are what a power cut leaves where a file had grown and its data had not arrived
    fn nothing_more(&self) -> bool {
        self.at == self.len || self.zeros
    }

    /// Why what follows the last whole record is not just the end of an interrupted write.
    fn damage(&self) -> Option<String> {
        let left = self.len - self.at;
        let cut_short = self.why.is_none() && left <= record::MAX_RECORD;
        (!self.nothing_more() && !cut_short).then(|| {
            let why = self.why.as_deref().unwrap_or("a record without an end");
            format!("{why} at byte {}, with {left} bytes to go", self.at)
        })
    }
}

// Every whole record of a file with the place it ends at. The file is not touched.
fn read_all(
    path: &Path,
    mut each: impl FnMut(Record, u64) -> anyhow::Result<()>,
) -> anyhow::Result<Tail> {
    let file = std::fs::File::open(path)?;
    let len = file.metadata()?.len();
    let mut from = std::io::BufReader::with_capacity(1 << 20, file);
    let mut tail = Tail {
        at: 0,
        len,
        why: None,
        zeros: false,
    };
    let magic = record::MAGIC.len() as u64;
    if len >= magic {
        let mut start = [0; 8];
        from.read_exact(&mut start)?;
        if &start == record::MAGIC {
            tail.at = magic;
        } else {
            tail.why = Some("not a log".into());
        }
    }
    while tail.at > 0 {
        match record::read(&mut from) {
            Ok(Some((r, n))) => {
                tail.at += n;
                each(r, tail.at)?;
            }
            Ok(None) => break,
            Err(why) if why.kind() == std::io::ErrorKind::InvalidData => {
                tail.why = Some(why.to_string());
                break;
            }
            Err(why) => return Err(why.into()),
        }
    }
    if tail.at < len {
        from.seek(std::io::SeekFrom::Start(tail.at))?;
        tail.zeros = true;
        let mut some = [0; 1 << 16];
        while tail.zeros {
            match from.read(&mut some)? {
                0 => break,
                n => tail.zeros = some[..n].iter().all(|b| *b == 0),
            }
        }
    }
    Ok(tail)
}

// Logs used to be JSON, and before that held every entry in full. Ticks are carried over and, of
// each entry, its receipt's id. The old file is left alone.
fn convert(old: &Path, new: &Path) -> anyhow::Result<()> {
    let part = new.with_extension("part");
    let _ = std::fs::remove_file(&part);
    let mut from = std::io::BufReader::with_capacity(1 << 20, std::fs::File::open(old)?);
    let mut to = append(&part)?;
    let mut line = String::new();
    loop {
        line.clear();
        if from.read_line(&mut line)? == 0 || !line.ends_with('\n') {
            break;
        }
        let mut v: Value = serde_json::from_str(&line)?;
        if v.get("tick").is_some() {
            to.write_all(&record::tick(&serde_json::from_value(v["tick"].take())?))?;
        } else if let Some(leaf) = v.get_mut("leaf") {
            to.write_all(&record::leaf(&serde_json::from_value(leaf.take())?))?;
        } else {
            let receipt: Signed = serde_json::from_value(v["receipt"].take())?;
            to.write_all(&record::leaf(&receipt.id()))?;
        }
    }
    to.flush()?;
    to.get_ref().sync_all()?;
    std::fs::rename(&part, new)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("{name}-{}", Hash32(rand::random())));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn tick(key: &Keypair, s: &Store, leaves: &[Hash32], links: Vec<Link>) -> Signed {
        let data = TickData {
            entropy: Hash32(rand::random()),
            root: merkle::root(leaves),
            count: leaves.len() as u32,
        };
        let prev = s.newest().map(|t| t.id());
        let seq = s.next_seq();
        Signed::sign(
            Block::tick(key.public(), seq, 1000 + seq, prev, links, &data),
            key,
        )
    }

    fn entry(session: u8, seq: u64, time_ms: u64) -> Accepted {
        let mut entry = [session; 16];
        entry[..8].copy_from_slice(&seq.to_be_bytes());
        let seen = Seen {
            seq: 3,
            tick: h(b"tick"),
            time_ms,
        };
        Accepted {
            seq,
            author: [session; 16],
            entry,
            seen,
            log_end: 0,
            sum: [0; 8],
        }
    }

    fn lock(dir: &Path) -> std::fs::File {
        let file = std::fs::File::create(dir.join("lock")).unwrap();
        // the store before may still be writing its last
        for _ in 0..1000 {
            if file.try_lock().is_ok() {
                return file;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("the store before was never closed");
    }

    fn settle(s: &Store) {
        s.synced().unwrap().blocking_recv().unwrap();
    }

    #[test]
    fn the_numbers_under_a_tick_are_out_before_any_of_the_tick() {
        let dir = dir("order");
        let (log, journal) = (dir.join("log"), dir.join("journal"));
        let mut w = Writer {
            _lock: lock(&dir),
            log: append(&log).unwrap(),
            safe: std::fs::File::create(dir.join("safe")).unwrap(),
            journal: append(&journal).unwrap(),
            journal_path: journal.clone(),
            unsynced: false,
            full_sync: false,
        };
        let mut take = |msg| {
            w.take(msg, &mut vec![]).unwrap();
            let len = |p: &Path| std::fs::metadata(p).unwrap().len() as usize;
            (len(&log), len(&journal), w.unsynced)
        };
        let m = record::MAGIC.len();
        assert_eq!(take(LogMsg::Log(vec![1; 10])), (m, m, false));
        assert_eq!(take(LogMsg::Journal(vec![2; 20])), (m, m, true));
        // everything before the tick is out, and nothing of the tick
        assert_eq!(take(LogMsg::Tick(vec![3; 30])), (m + 10, m + 20, false));
    }

    #[test]
    fn older_ticks_and_leaves_are_read_from_the_log_before_and_after_a_restart() {
        let dir = dir("store");
        let key = Keypair::generate();
        let mut s = Store::default();
        s.open(&dir, key.public(), 50, false, lock(&dir)).unwrap();
        let mut all = vec![];
        for n in 0..900u64 {
            let leaves: Vec<Hash32> = (0..n % 4).map(|_| Hash32(rand::random())).collect();
            leaves
                .iter()
                .for_each(|l| s.accept(*l, entry(7, all.len() as u64, 1), vec![]));
            s.pending.clear();
            let beacon = Block::beacon("drand/x".into(), n, &[1; 32]);
            let links = match n % 5 {
                0 => vec![Link::to(rel::BEACON, beacon.id())],
                _ => vec![],
            };
            let t = tick(&key, &s, &leaves, links);
            s.seal(&t);
            s.push_tick(t.clone(), leaves.clone());
            all.push((t, leaves));
        }
        settle(&s);
        let whole = |s: &Store| {
            let mut got = vec![];
            while (got.len() as u64) < s.next_seq() {
                let page = s.range(got.len() as u64, 170).read().unwrap();
                assert!(!page.is_empty() && page.len() <= 170);
                got.extend(page.into_iter().map(|p| (p.tick, p.leaves)));
            }
            got
        };
        assert!(whole(&s) == all);
        assert!(all.iter().all(|(t, _)| t.check().is_ok()));
        assert_eq!(s.recent.len(), 50);
        for from in [0, 255, 256, 257, 511, 849, 850, 899] {
            let page = s.range(from, 1).read().unwrap();
            assert_eq!(page[0].tick.block.seq, from);
        }
        assert!(s.range(900, 10).read().unwrap().is_empty());
        let size = std::fs::metadata(dir.join("ticks.log")).unwrap().len();
        assert!(size < 900 * 170, "{size} bytes for 900 ticks");

        let marks = s.marks.clone();
        drop(s);
        // half a record at the end, and a page of zeros, are what a crash and a power cut leave
        for rubbish in [vec![1, 2, 3], vec![0; 4096]] {
            let path = dir.join("ticks.log");
            let whole_file = std::fs::read(&path).unwrap();
            std::fs::write(&path, [whole_file.clone(), rubbish].concat()).unwrap();
            let mut again = Store::default();
            again
                .open(&dir, key.public(), 50, false, lock(&dir))
                .unwrap();
            assert!(whole(&again) == all);
            assert_eq!(again.marks, marks);
            settle(&again);
            assert_eq!(std::fs::read(&path).unwrap(), whole_file);
        }
        // but not a changed byte in the middle, or another notary's key
        assert!(
            Store::default()
                .open(&dir, h(b"another key"), 50, false, lock(&dir))
                .is_err()
        );
        let good = std::fs::read(dir.join("ticks.log")).unwrap();
        let end = good.len();
        for at in [
            3,
            5000,
            5001,
            5033,
            5071,
            5104,
            end / 2,
            end - 700,
            end - 300,
            end - 65,
            end - 1,
        ] {
            let mut bytes = good.clone();
            bytes[at] ^= 1;
            std::fs::write(dir.join("ticks.log"), &bytes).unwrap();
            let opened = Store::default().open(&dir, key.public(), 50, false, lock(&dir));
            assert!(opened.is_err(), "a changed byte at {at}");
            let left = std::fs::read(dir.join("ticks.log")).unwrap();
            assert!(left == bytes, "refused, and yet the file was touched");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_forgotten_session_is_gone_from_the_disk_and_one_that_goes_on_is_not() {
        let dir = dir("journal");
        let key = Keypair::generate();
        let start = now_ms();
        let mut s = Store::default();
        s.open(&dir, key.public(), 50, false, lock(&dir)).unwrap();
        for seq in 0..3000 {
            s.accept(h(&[1]), entry(40, seq, start), vec![]);
        }
        s.accept(h(&[2]), entry(80, 0, start), vec![]);
        settle(&s);
        let journal = || std::fs::read(dir.join("sessions.log")).unwrap();
        let has = |bytes: &[u8], tag: [u8; 16]| bytes.windows(16).any(|w| w == tag);
        assert!(has(&journal(), [40; 16]) && has(&journal(), [80; 16]));

        // the first goes on, the second is not heard from again
        let later = start + SESSION_KEEP_MS + 5000;
        s.accept(h(&[3]), entry(40, 3000, later - 1000), vec![]);
        s.forget(later);
        settle(&s);
        assert!(has(&journal(), [40; 16]) && !has(&journal(), [80; 16]));
        assert!(s.session(&[80; 16]).is_none() && s.session(&[40; 16]).is_some());
        assert_eq!(journal().len(), 8 + 105 * SESSION_BLOCKS);

        drop(s);
        // what is left is enough to go on with after a restart, and to repeat a receipt
        let mut again = Store::default();
        again
            .open(&dir, key.public(), 50, false, lock(&dir))
            .unwrap();
        // its clock says the first is over too: read it back as the journal has it
        let mut kept = vec![];
        read_all(&dir.join("sessions.log"), |r, _| {
            if let Record::Entry(a) = r {
                kept.push(a);
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(kept.last().unwrap().seq, 3000);
        assert_eq!(kept.len(), SESSION_BLOCKS);
        let left = again.session(&[40; 16]).expect("it goes on");
        assert_eq!(left.next, 3001);
        assert!(again.seen(&[40; 16], &kept[5].entry).is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_receipt_can_be_made_again_and_not_guessed() {
        let (a, b) = (Secret::new(&[1; 32]), Secret::new(&[2; 32]));
        let entry = h(b"an entry");
        let seen = Seen {
            seq: 7,
            tick: h(b"a tick"),
            time_ms: 99,
        };
        let later = Seen {
            time_ms: 100,
            ..seen
        };
        assert_eq!(a.salt(&entry, &seen), a.salt(&entry, &seen));
        assert_ne!(a.salt(&entry, &seen), b.salt(&entry, &seen));
        assert_ne!(a.salt(&entry, &seen), a.salt(&entry, &later));
        assert_ne!(a.tag(&entry), b.tag(&entry));
    }

    // Power goes while a tick is on its way to the disk: any part of it may be zeros.
    #[test]
    fn a_tick_that_only_half_arrived_is_dropped_with_nothing_else() {
        let dir = dir("torn");
        let key = Keypair::generate();
        let mut s = Store::default();
        s.open(&dir, key.public(), 50, false, lock(&dir)).unwrap();
        let mut sizes = vec![];
        for n in 0..5u64 {
            let leaf = h(&[n as u8]);
            s.accept(leaf, entry(7, n, now_ms()), vec![]);
            s.pending.clear();
            let t = tick(&key, &s, &[leaf], vec![]);
            s.seal(&t);
            s.push_tick(t, vec![leaf]);
            settle(&s);
            sizes.push(s.log.as_ref().unwrap().end as usize);
        }
        drop(s);
        let path = dir.join("ticks.log");
        let good = std::fs::read(&path).unwrap();
        let start = sizes[3] + 33;
        for arrived in [start, start + 1, start + 20, sizes[4] - 64, sizes[4] - 1] {
            for zeros in [0, sizes[4] - arrived, 5000] {
                let torn = [&good[..arrived], &vec![0; zeros][..]].concat();
                // a signature can end in a zero, and then nothing is missing
                if torn.starts_with(&good) {
                    continue;
                }
                std::fs::write(&path, &torn).unwrap();
                // once it was certain to be there, the same is damage
                std::fs::write(dir.join("ticks.safe"), (sizes[4] as u64).to_be_bytes()).unwrap();
                let opened = Store::default().open(&dir, key.public(), 50, false, lock(&dir));
                assert!(opened.is_err() && std::fs::read(&path).unwrap() == torn);
                std::fs::write(dir.join("ticks.safe"), (sizes[3] as u64).to_be_bytes()).unwrap();
                let mut again = Store::default();
                again
                    .open(&dir, key.public(), 50, false, lock(&dir))
                    .unwrap();
                assert_eq!(again.next_seq(), 4, "{arrived} and {zeros} zeros");
                assert_eq!(again.pending, [h(&[4])]);
                settle(&again);
                assert_eq!(std::fs::read(&path).unwrap(), good[..start]);
                // and the chain goes on from there
                let t = tick(&key, &again, &again.pending.clone(), vec![]);
                again.seal(&t);
                settle(&again);
                drop(again);
                let mut more = Store::default();
                more.open(&dir, key.public(), 50, false, lock(&dir))
                    .unwrap();
                assert_eq!(more.next_seq(), 5);
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn what_the_journal_has_beyond_the_log_never_comes_back() {
        let dir = dir("ahead");
        let key = Keypair::generate();
        let mut s = Store::default();
        s.open(&dir, key.public(), 50, false, lock(&dir)).unwrap();
        for n in 0..4 {
            s.accept(h(&[n as u8]), entry(7, n, now_ms()), vec![]);
        }
        settle(&s);
        drop(s);
        // the last two leaves did not arrive, their journal entries did
        let path = dir.join("ticks.log");
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() - 60]).unwrap();
        std::fs::remove_file(dir.join("ticks.safe")).unwrap();
        // and of the first two's, the second is only zeros where the end should be
        let journal = dir.join("sessions.log");
        let mut bytes = std::fs::read(&journal).unwrap();
        bytes[8 + 2 * 105 - 30..8 + 2 * 105].fill(0);
        std::fs::write(&journal, bytes).unwrap();
        for _ in 0..2 {
            let mut s = Store::default();
            s.open(&dir, key.public(), 50, false, lock(&dir)).unwrap();
            let left = s.session(&[7; 16]).unwrap();
            assert_eq!((left.next, left.entries.len()), (1, 1));
            // the log grows past where they were
            for n in 0..5 {
                s.accept(h(&[90 + n]), entry(60 + n, 0, now_ms()), vec![]);
            }
            settle(&s);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_session_sent_again_from_its_start_goes_on_after_a_restart() {
        let dir = dir("again");
        let key = Keypair::generate();
        let mut s = Store::default();
        s.open(&dir, key.public(), 50, false, lock(&dir)).unwrap();
        for n in 0..4 {
            s.accept(h(&[n as u8]), entry(7, n, now_ms()), vec![]);
        }
        // forgotten, but not yet gone from the journal, when its first block comes again
        s.sessions.clear();
        s.accept(h(b"again"), entry(7, 0, now_ms()), vec![]);
        settle(&s);
        drop(s);
        let mut s = Store::default();
        s.open(&dir, key.public(), 50, false, lock(&dir)).unwrap();
        let left = s.session(&[7; 16]).unwrap();
        assert_eq!((left.next, left.entries.len()), (1, 1));
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn at(n: u32) -> Vec<Key> {
        crate::gate::keys(std::net::IpAddr::V4(n.into())).collect()
    }

    // what `forget` and `make_room` go by must add up to what is there
    fn tallied(s: &Store) -> bool {
        let blocks = |of: &dyn Fn(&&Session) -> bool| -> usize {
            s.sessions.values().filter(of).map(|x| x.order.len()).sum()
        };
        s.held.sessions.len() == s.sessions.len()
            && s.held.blocks == blocks(&|_| true)
            && s.held_for
                .iter()
                .all(|(k, held)| held.blocks == blocks(&|x| x.keys.contains(k)))
    }

    fn opened(n: u64, time_ms: u64) -> Accepted {
        let tag: Tag = h(&n.to_be_bytes()).0[..16].try_into().unwrap();
        let mut a = entry(0, 0, time_ms);
        (a.author, a.entry) = (tag, tag);
        a
    }

    #[test]
    fn one_address_that_opens_sessions_only_pushes_out_its_own_quiet_ones() {
        let mut s = Store::default();
        s.accept(h(b"other"), opened(9, 0), at(9));
        let mut refused = 0;
        for n in 100..1000 {
            let now = (n - 100) * 50;
            if s.make_room(&at(1), true, now) {
                s.accept(h(&[1]), opened(n, now), at(1));
            } else {
                refused += 1;
            }
            assert!(s.held_for[&at(1)[0]].sessions.len() <= MAX_HELD_FOR_ONE.sessions);
        }
        assert!(refused > 0, "sessions still in use were given up");
        assert!(s.session(&opened(9, 0).author).is_some());
        assert!(tallied(&s));
    }

    #[test]
    fn a_full_notary_makes_room_for_a_newcomer_and_keeps_who_is_recording() {
        let mut s = Store::default();
        for n in 0..MAX_HELD.sessions as u64 {
            s.accept(h(&[1]), opened(n, n / 100), at(n as u32 / 50));
        }
        let (now, newcomer) = (QUIET_MS + 100, u32::MAX);
        assert!(!s.make_room(&at(newcomer), true, 1000), "all are in use");
        // the first one goes on, so the next ones are given up
        let mut more = opened(0, now);
        (more.seq, more.entry) = (1, [1; 16]);
        s.accept(h(&[2]), more, at(0));
        assert!(s.make_room(&at(newcomer), true, now));
        assert!(s.session(&more.author).is_some());
        assert_eq!(s.sessions.len(), MAX_HELD.sessions - 1);
        assert!(tallied(&s));
        s.forget(now + SESSION_KEEP_MS);
        assert!(s.sessions.is_empty() && s.held_for.is_empty() && tallied(&s));
    }

    #[test]
    fn one_address_cannot_make_a_notary_remember_ever_more_blocks() {
        let mut s = Store::default();
        for n in 0..200 {
            s.accept(h(&[1]), opened(n, 1000), at(1));
            for seq in 1..1500u64 {
                let mut a = opened(n, 1000);
                a.seq = seq;
                a.entry = h(&(n * 10_000 + seq).to_be_bytes()).0[..16]
                    .try_into()
                    .unwrap();
                s.accept(h(&[1]), a, at(1));
            }
        }
        // sessions that were already long stay so; past the limit each has what resending needs
        assert!(s.held.blocks < MAX_HELD_FOR_ONE.blocks + 200 * FEWEST_BLOCKS);
        assert!(s.sessions.values().all(|x| x.order.len() >= FEWEST_BLOCKS));
        assert!(tallied(&s));
    }
}
