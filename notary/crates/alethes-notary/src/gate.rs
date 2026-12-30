//! How much one address may ask for. Whoever asks for more is served more slowly, or later, and never
//! at the expense of the others.
use alethes_core::Hash32;
use std::collections::HashMap;
use std::net::{IpAddr, Ipv6Addr};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::time::Instant;

/// What a notary lets strangers use.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// blocks one address may send in a second; beyond that its connection is read more slowly
    pub blocks_per_second: u32,
    /// bytes of the log one address may cause in a day, by its blocks and by the ticks it keeps coming
    pub bytes_per_day: u64,
    /// the same for everybody together; as it runs out, what one address may use shrinks with it
    pub bytes_per_day_in_all: u64,
    /// free space on the disk below which no new recording is taken
    pub keep_free: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            blocks_per_second: 1000,
            bytes_per_day: 1_000_000_000,
            bytes_per_day_in_all: 20_000_000_000,
            keep_free: 2_000_000_000,
        }
    }
}

// recordings and streams one address may hold open at a time, and connections of any kind
const LIVE_PER_ADDRESS: usize = 64;
const OPEN_PER_ADDRESS: usize = 128;
// recordings and requests of one address, or one whole network, being passed on at a time, and the part of
// a day's log it may cause at other notaries. They may count it all as ours
const FORWARDED_PER_ADDRESS: usize = 8;
const FORWARDED_PART: f64 = 0.25;
// a recorder that was cut off sends what it kept in one go
const BURST_SECONDS: f64 = 4.0;
// a request that would have to wait longer is turned away for now
const LONGEST_WAIT: Duration = Duration::from_secs(4);
const PRUNE_ABOVE: usize = 1024;
const DAY: f64 = 86_400.0;
// a new recording is only taken while this much of an address's day is left, so that it can be finished
const LEFT_TO_OPEN: f64 = 0.1;

/// Whom something counts for: an address, or the network it is in.
pub(crate) type Key = (IpAddr, u8);

/// An IPv6 household or server has a whole /64 to itself, and some customers have a /48 of 65,536 of
/// those. So each /48 is counted too, and gets as much as this many households.
const HOUSEHOLDS: usize = 16;

pub(crate) fn keys(who: IpAddr) -> impl Iterator<Item = Key> + Clone {
    let part = |v6: Ipv6Addr, bits: u8| {
        let all = v6.to_bits() & (u128::MAX << (128 - bits));
        (IpAddr::V6(Ipv6Addr::from_bits(all)), bits)
    };
    let both = match who.to_canonical() {
        IpAddr::V6(v6) if v6.octets()[0] == NOTARIES => [Some(part(v6, 48)), None],
        IpAddr::V6(v6) => [Some(part(v6, 64)), Some(part(v6, 48))],
        v4 => [Some((v4, 32)), None],
    };
    both.into_iter().flatten()
}

// no caller has an address there: the block is reserved and nobody is given one from it
const NOTARIES: u8 = 0x01;

/// What another notary counts as, whatever address it calls from: a network, for all its callers together.
pub(crate) fn network_of(notary: &Hash32) -> IpAddr {
    let mut a = [0; 16];
    a[0] = NOTARIES;
    a[1..6].copy_from_slice(&notary.0[..5]);
    IpAddr::V6(Ipv6Addr::from(a))
}

/// How many times one household's share a key has.
pub(crate) fn shares(key: &Key) -> usize {
    if key.1 == 48 { HOUSEHOLDS } else { 1 }
}

struct Client {
    tokens: f64,
    // of the log, today
    used: f64,
    at: Instant,
    live: usize,
    open: usize,
    forwarded: usize,
    // of other notaries' logs, today
    passed: f64,
}

struct Clients {
    limits: Limits,
    by_key: HashMap<Key, Client>,
    prune_above: usize,
    open: usize,
    used: f64,
    used_at: Instant,
}

// what is left of `used` after a while, if `allowed` of it is forgiven in a day
fn left_of(used: f64, since: Duration, allowed: u64) -> f64 {
    (used - since.as_secs_f64() * allowed as f64 / DAY).max(0.0)
}

impl Clients {
    fn full(&self, key: &Key) -> f64 {
        f64::from(self.limits.blocks_per_second.max(1)) * BURST_SECONDS * shares(key) as f64
    }

    // brought up to date
    fn of(&mut self, key: Key) -> &mut Client {
        let (now, full) = (Instant::now(), self.full(&key));
        let allowed = self.limits.bytes_per_day * shares(&key) as u64;
        let c = self.by_key.entry(key).or_insert(Client {
            tokens: full,
            used: 0.0,
            at: now,
            live: 0,
            open: 0,
            forwarded: 0,
            passed: 0.0,
        });
        let since = now - c.at;
        c.tokens = (c.tokens + since.as_secs_f64() * full / BURST_SECONDS).min(full);
        c.used = left_of(c.used, since, allowed);
        c.passed = left_of(c.passed, since, allowed);
        c.at = now;
        c
    }

    fn prune(&mut self) {
        if self.by_key.len() <= self.prune_above.max(PRUNE_ABOVE) {
            return;
        }
        let known: Vec<Key> = self.by_key.keys().copied().collect();
        for key in known {
            let full = self.full(&key);
            let c = self.of(key);
            if c.live + c.open + c.forwarded == 0 && c.used + c.passed == 0.0 && c.tokens >= full {
                self.by_key.remove(&key);
            }
        }
        // looking through them all again has to be earned by as many new ones
        self.prune_above = 2 * self.by_key.len();
    }

    fn used_in_all(&mut self) -> f64 {
        let now = Instant::now();
        let allowed = self.limits.bytes_per_day_in_all;
        self.used = left_of(self.used, now - self.used_at, allowed);
        self.used_at = now;
        self.used
    }
}

pub(crate) struct Gate {
    // connections of everybody together
    most_open: usize,
    clients: Mutex<Clients>,
}

#[derive(Clone, Copy)]
enum Held {
    Live,
    Open,
    Forwarded,
}

/// Something an address holds, for as long as it does.
pub(crate) struct Pass(Arc<Gate>, IpAddr, Held);

impl Drop for Pass {
    fn drop(&mut self) {
        let mut all = self.0.clients.lock().unwrap();
        for key in keys(self.1) {
            let c = all.of(key);
            match self.2 {
                Held::Live => c.live -= 1,
                Held::Open => c.open -= 1,
                Held::Forwarded => c.forwarded -= 1,
            }
        }
        all.open -= usize::from(matches!(self.2, Held::Open));
    }
}

impl Gate {
    pub fn new(limits: Limits, most_open: usize) -> Arc<Self> {
        Arc::new(Gate {
            most_open,
            clients: Mutex::new(Clients {
                limits,
                by_key: HashMap::new(),
                prune_above: 0,
                open: 0,
                used: 0.0,
                used_at: Instant::now(),
            }),
        })
    }

    fn hold(self: &Arc<Self>, who: IpAddr, what: Held) -> Option<Pass> {
        let mut all = self.clients.lock().unwrap();
        all.prune();
        let ok = keys(who).all(|key| {
            let c = all.of(key);
            match what {
                Held::Live => c.live < LIVE_PER_ADDRESS * shares(&key),
                Held::Open => c.open < OPEN_PER_ADDRESS * shares(&key),
                Held::Forwarded => c.forwarded < FORWARDED_PER_ADDRESS,
            }
        });
        if !ok || matches!(what, Held::Open) && all.open >= self.most_open {
            return None;
        }
        for key in keys(who) {
            let c = all.of(key);
            match what {
                Held::Live => c.live += 1,
                Held::Open => c.open += 1,
                Held::Forwarded => c.forwarded += 1,
            }
        }
        all.open += usize::from(matches!(what, Held::Open));
        Some(Pass(self.clone(), who, what))
    }

    /// A recording or a stream.
    pub fn enter(self: &Arc<Self>, who: IpAddr) -> Option<Pass> {
        self.hold(who, Held::Live)
    }

    /// A recording made with another notary through this one.
    pub fn forward(self: &Arc<Self>, who: IpAddr) -> Option<Pass> {
        self.hold(who, Held::Forwarded)
    }

    /// A connection, before anything is read from it.
    pub fn connect(self: &Arc<Self>, who: IpAddr) -> Option<Pass> {
        self.hold(who, Held::Open)
    }

    /// Takes `cost` and says how long to wait before going on; `None`, and nothing taken, if that
    /// would be too long.
    pub fn reserve(&self, who: IpAddr, cost: f64) -> Option<Duration> {
        self.reserve_each(who, |_| cost)
    }

    fn reserve_each(&self, who: IpAddr, cost: impl Fn(&Key) -> f64) -> Option<Duration> {
        let mut all = self.clients.lock().unwrap();
        all.prune();
        let mut wait = Duration::ZERO;
        for key in keys(who) {
            let rate = all.full(&key) / BURST_SECONDS;
            let missing = (cost(&key) - all.of(key).tokens).max(0.0);
            wait = wait.max(Duration::from_secs_f64(missing / rate));
        }
        (wait <= LONGEST_WAIT).then(|| {
            keys(who).for_each(|key| all.of(key).tokens -= cost(&key));
            wait
        })
    }

    /// For something passed on: a whole network gets no more of that than one address.
    pub async fn admit_forwarded(&self, who: IpAddr, cost: f64) -> bool {
        let wait = self.reserve_each(who, |key| cost * shares(key) as f64);
        if let Some(wait) = wait {
            tokio::time::sleep(wait).await;
        }
        wait.is_some()
    }

    /// The same, waited for; false if it would take too long.
    pub async fn admit(&self, who: IpAddr, cost: f64) -> bool {
        let wait = self.reserve(who, cost);
        if let Some(wait) = wait {
            tokio::time::sleep(wait).await;
        }
        wait.is_some()
    }

    /// Whether an address may still make the log grow today.
    pub fn may_write(&self, who: IpAddr, opening: bool) -> bool {
        let mut all = self.clients.lock().unwrap();
        let rest = 1.0 - all.used_in_all() / all.limits.bytes_per_day_in_all.max(1) as f64;
        let part = if opening { 1.0 - LEFT_TO_OPEN } else { 1.0 };
        let share = all.limits.bytes_per_day as f64 * rest * part;
        keys(who).all(|key| all.of(key).used < share * shares(&key) as f64)
    }

    /// Counts what an address makes another notary's log grow by; false, and not counted, if that is too much.
    pub fn pass_on(&self, who: IpAddr, bytes: f64) -> bool {
        let mut all = self.clients.lock().unwrap();
        let most = all.limits.bytes_per_day as f64 * FORWARDED_PART;
        let ok = keys(who).all(|key| all.of(key).passed + bytes <= most);
        if ok {
            keys(who).for_each(|key| all.of(key).passed += bytes);
        }
        ok
    }

    /// Counts what an address made the log grow by.
    pub fn wrote(&self, who: IpAddr, bytes: f64) {
        let mut all = self.clients.lock().unwrap();
        all.used_in_all();
        all.used += bytes;
        keys(who).for_each(|key| all.of(key).used += bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: &str = "10.0.0.1";
    const B: &str = "10.0.0.2";

    fn gate(blocks_per_second: u32) -> Arc<Gate> {
        let limits = Limits {
            blocks_per_second,
            ..Default::default()
        };
        Gate::new(limits, 1000)
    }

    #[test]
    fn an_address_that_asks_too_much_waits_and_others_do_not() {
        let gate = gate(100);
        let (a, b) = (A.parse().unwrap(), B.parse().unwrap());
        let at_once = Some(Duration::ZERO);
        assert!((0..400).all(|_| gate.reserve(a, 1.0) == at_once));
        let wait = (0..100).filter_map(|_| gate.reserve(a, 1.0)).last();
        let wait = wait.unwrap().as_secs_f64();
        assert!((0.9..=1.0).contains(&wait), "{wait:?}");
        assert_eq!(gate.reserve(b, 1.0), at_once);
        // more than four seconds of waiting is refused, and costs nothing
        assert!((0..10).all(|_| gate.reserve(a, 400.0).is_none()));
        assert!(gate.reserve(a, 100.0).is_some());
    }

    #[test]
    fn one_caller_or_network_cannot_use_up_what_all_may_send_on() {
        let gate = gate(100);
        let part = Limits::default().bytes_per_day as f64 / 4.0;
        let a = A.parse().unwrap();
        assert!(gate.pass_on(a, part * 0.9));
        assert!(!gate.pass_on(a, part * 0.2));
        assert!(gate.may_write(a, false), "its own log is another matter");
        assert!(gate.pass_on(B.parse().unwrap(), part * 0.9));
        // two homes of one IPv6 network share it
        assert!(gate.pass_on("2001:db8:1:1::1".parse().unwrap(), part * 0.9));
        assert!(!gate.pass_on("2001:db8:1:2::1".parse().unwrap(), part * 0.9));
    }

    #[tokio::test(start_paused = true)]
    async fn requests_queue_up_to_a_point_and_then_are_turned_away() {
        let gate = gate(100);
        let a = A.parse().unwrap();
        // what is over at once, then as much again as four seconds of waiting covers
        let mut served = 0;
        while gate.admit(a, 50.0).await {
            served += 1;
            if served == 100 {
                break;
            }
        }
        assert_eq!(served, 100, "one after the other they all wait their turn");
        let at_once = futures_util::future::join_all((0..100).map(|_| gate.admit(a, 50.0))).await;
        let let_in = at_once.iter().filter(|ok| **ok).count();
        assert!((7..=9).contains(&let_in), "{let_in} waited at once");
    }

    #[test]
    fn connections_are_counted_while_they_last() {
        let gate = gate(100);
        let who: IpAddr = A.parse().unwrap();
        let held: Vec<_> = (0..LIVE_PER_ADDRESS).map(|_| gate.enter(who)).collect();
        assert!(held.iter().all(|p| p.is_some()));
        assert!(gate.enter(who).is_none());
        drop(held);
        assert!(gate.enter(who).is_some());
    }

    #[test]
    fn one_subscriber_is_one_address_and_many_do_not_slow_the_rest() {
        let gate = gate(1);
        for n in 0..4u32 {
            let who = format!("2001:db8:1:2::{n:x}").parse().unwrap();
            assert_eq!(gate.reserve(who, 1.0), Some(Duration::ZERO));
        }
        assert!(gate.reserve("2001:db8:1:2:ffff::1".parse().unwrap(), 1.0) > Some(Duration::ZERO));
        let next_door = gate.reserve("2001:db8:1:3::1".parse().unwrap(), 1.0);
        assert_eq!(next_door, Some(Duration::ZERO));
        let began = Instant::now();
        for n in 0..200_000u32 {
            gate.reserve(IpAddr::V4(n.into()), 1.0);
        }
        assert!(
            began.elapsed() < Duration::from_secs(1),
            "{:?}",
            began.elapsed()
        );
    }

    #[test]
    fn a_whole_network_of_addresses_gets_no_more_than_a_few() {
        let gate = gate(100);
        let served = (0..1000u32)
            .map(|n| format!("2001:db8:7:{n:x}::1").parse().unwrap())
            .filter(|who| gate.reserve(*who, 400.0) == Some(Duration::ZERO));
        assert_eq!(served.count(), HOUSEHOLDS);
        let elsewhere = "2001:db8:8::1".parse().unwrap();
        assert_eq!(gate.reserve(elsewhere, 400.0), Some(Duration::ZERO));
    }

    #[test]
    fn connections_have_an_end_for_one_and_for_all() {
        let gate = gate(100);
        let from = |n: u32| IpAddr::V4(n.into());
        let one: Vec<_> = (0..200).filter_map(|_| gate.connect(from(1))).collect();
        assert_eq!(one.len(), OPEN_PER_ADDRESS);
        let rest: Vec<_> = (2..2000).filter_map(|n| gate.connect(from(n))).collect();
        assert_eq!(one.len() + rest.len(), 1000);
        drop(one);
        assert!(gate.connect(from(1)).is_some());
    }

    #[tokio::test(start_paused = true)]
    async fn who_fills_the_log_is_stopped_for_the_day_and_nobody_else() {
        let gate = gate(100);
        let (a, b) = (A.parse().unwrap(), B.parse().unwrap());
        let mut wrote = 0;
        while gate.may_write(a, false) {
            gate.wrote(a, 1e6);
            wrote += 1;
        }
        // no more than its day, and less by what is gone of everybody's
        assert!((900..=1000).contains(&wrote), "{wrote} MB");
        assert!(gate.may_write(b, true));
        tokio::time::advance(Duration::from_secs(6 * 3600)).await;
        assert!(gate.may_write(a, true), "a quarter of a day later");
    }

    #[test]
    fn five_hundred_that_write_all_they_may_leave_a_newcomer_enough_to_record() {
        let gate = gate(100);
        let write = |who: IpAddr| {
            let ok = gate.may_write(who, false);
            gate.wrote(who, if ok { 1e6 } else { 0.0 });
            ok
        };
        while (0..500u32)
            .filter(|n| write(IpAddr::V4((*n).into())))
            .count()
            > 0
        {}
        let newcomer = B.parse().unwrap();
        assert!(gate.may_write(newcomer, true));
        let megabytes = (0..1000).take_while(|_| write(newcomer)).count();
        assert!((25..60).contains(&megabytes), "{megabytes} MB");
    }
}
