use crate::block::{Block, Link, rel};
use crate::enc::{Enc, dh};
use crate::types::Hash32;
use serde::Serialize;

// equal relative luminance, so a change of colour is not a flash of brightness
pub const PALETTE: [(&str, [u8; 3]); 8] = [
    ("sky", [0, 228, 248]),
    ("green", [0, 240, 48]),
    ("mint", [120, 225, 184]),
    ("lavender", [184, 210, 248]),
    ("lime", [184, 222, 0]),
    ("sand", [216, 207, 184]),
    ("pink", [248, 186, 240]),
    ("amber", [248, 198, 72]),
];
pub const TORCH_LEVELS: [f64; 4] = [0.0, 0.1, 0.2, 0.4];
/// What the person can be asked to do; left and right are their own.
pub const ACTIONS: [&str; 16] = [
    "wink left",
    "wink right",
    "touch nose",
    "touch left cheek",
    "touch right cheek",
    "touch chin",
    "touch forehead",
    "touch left ear",
    "touch right ear",
    "cover left eye",
    "cover right eye",
    "turn left",
    "turn right",
    "look up",
    "look down",
    "open mouth",
];
/// An action stays for at least this long: time to take it in, do it and stop.
pub const ACTION_MS: u32 = 3000;
const ACTION_TAG: &str = "boreal/2/action";

/// `color*` and `rgb` are the upper half of the screen, `color2*` and `rgb2` the lower.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Pattern {
    pub seed: Hash32,
    pub color_index: u8,
    pub color_name: &'static str,
    pub rgb: [u8; 3],
    pub color2_index: u8,
    pub color2_name: &'static str,
    pub rgb2: [u8; 3],
    pub torch_index: u8,
    pub torch_level: f64,
    pub qr: String,
    /// which symbol the text is drawn on: 0 upper, 1 lower
    pub symbol: u8,
}

pub const SEED_TAG: &str = "boreal/2/seed";
/// Colour and torch hold for at least this long, however fast the slots run.
pub const FLASH_MS: u32 = 200;

/// Slots per colour epoch.
pub fn epoch_len(slot_ms: u32) -> u64 {
    FLASH_MS.div_ceil(slot_ms.max(1)).max(1) as u64
}

/// The slot whose seed sets the upper colour and torch level shown during slot `seq`.
pub fn epoch(seq: u64, slot_ms: u32) -> u64 {
    seq - seq % epoch_len(slot_ms)
}

/// The slot whose seed sets the lower colour: half an epoch out of step with the upper.
pub fn epoch2(seq: u64, slot_ms: u32) -> u64 {
    let m = epoch_len(slot_ms) / 2;
    if seq < m {
        0
    } else {
        epoch(seq - m, slot_ms) + m
    }
}

/// Whether slot `seq` asks for an action; it is asked for until the next such slot.
pub fn asks(seq: u64, slot_ms: u32) -> bool {
    seq.is_multiple_of(u64::from(ACTION_MS.div_ceil(slot_ms.max(1))))
}

/// The action a slot with this seed asks for, as a place in `ACTIONS`.
pub fn action(seed: &Hash32) -> u8 {
    dh(ACTION_TAG, &seed.0).0[0] & 15
}

/// Which symbol slot `seq` redraws: 0 upper, 1 lower.
pub fn symbol(seq: u64) -> u8 {
    (seq & 1) as u8
}

/// The slot's tick, receipt, beacon and latest links, in block order.
pub fn mixed_links(slot: &Block) -> Vec<Link> {
    slot.links
        .iter()
        .filter(|l| matches!(l.rel, rel::TICK | rel::RECEIPT | rel::BEACON | rel::LATEST))
        .copied()
        .collect()
}

// time_ms, and the prev link whose id contains it, are excluded: a freely
// chosen field would let the recorder grind the seed.
/// `prev` is the seed of slot `seq - 1`, and the session id for slot 0.
pub fn slot_seed(slot: &Block, prev: &Hash32) -> Hash32 {
    let mut e = Enc::default();
    e.b32(prev).u64(slot.seq).list(&mixed_links(slot));
    dh(SEED_TAG, &e.0)
}

/// The running mix over `slots`, which must be in slot order from slot 0.
pub fn seeds<'a>(session: &Hash32, slots: impl IntoIterator<Item = &'a Block>) -> Vec<Hash32> {
    let mut prev = *session;
    slots
        .into_iter()
        .map(|slot| {
            prev = slot_seed(slot, &prev);
            prev
        })
        .collect()
}

/// 15 bytes as 24 base32 characters, plain text to every decoder.
pub fn qr_payload(session: &Hash32, seq: u64, seed: &Hash32) -> String {
    payload(session, seq, &seed.0[2..10])
}

/// The text a slot puts on the lower symbol under `EMIT_STEADY`, where the upper has its other one.
pub fn held_payload(session: &Hash32, seq: u64, seed: &Hash32) -> String {
    payload(session, seq, &seed.0[10..18])
}

fn payload(session: &Hash32, seq: u64, eight: &[u8]) -> String {
    let mut raw = [0u8; 15];
    raw[..4].copy_from_slice(&session.0[..4]);
    // u24: the low three bytes of the slot number
    raw[4..7].copy_from_slice(&seq.to_be_bytes()[5..]);
    raw[7..].copy_from_slice(eight);
    const ALPHABET: &[u8; 32] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";
    raw.chunks_exact(5)
        .flat_map(|c| {
            let v = c.iter().fold(0u64, |acc, b| (acc << 8) | *b as u64);
            (0..8)
                .rev()
                .map(move |i| ALPHABET[((v >> (i * 5)) & 31) as usize] as char)
        })
        .collect()
}

/// What a slot's own seed derives, before any epoch holds a colour.
pub fn derive(session: &Hash32, seq: u64, seed: Hash32) -> Pattern {
    let color_index = seed.0[0] & 7;
    let color2_index = (seed.0[0] >> 3) & 7;
    let (color_name, rgb) = PALETTE[color_index as usize];
    let (color2_name, rgb2) = PALETTE[color2_index as usize];
    Pattern {
        seed,
        color_index,
        color_name,
        rgb,
        color2_index,
        color2_name,
        rgb2,
        torch_index: seed.0[1] & 3,
        torch_level: TORCH_LEVELS[(seed.0[1] & 3) as usize],
        qr: qr_payload(session, seq, &seed),
        symbol: symbol(seq),
    }
}

/// Each slot's own pattern; `slots` must be in slot order from slot 0.
pub fn patterns<'a>(session: &Hash32, slots: impl IntoIterator<Item = &'a Block>) -> Vec<Pattern> {
    let slots: Vec<&Block> = slots.into_iter().collect();
    let seeds = seeds(session, slots.iter().copied());
    slots
        .iter()
        .zip(seeds)
        .map(|(slot, seed)| derive(session, slot.seq, seed))
        .collect()
}

/// What is on screen: upper colour and torch held from `upper`, lower colour
/// from `lower`, seed and QR text the slot's own.
pub fn shown_from(own: &Pattern, upper: &Pattern, lower: &Pattern) -> Pattern {
    Pattern {
        color_index: upper.color_index,
        color_name: upper.color_name,
        rgb: upper.rgb,
        color2_index: lower.color2_index,
        color2_name: lower.color2_name,
        rgb2: lower.rgb2,
        torch_index: upper.torch_index,
        torch_level: upper.torch_level,
        ..own.clone()
    }
}

/// What is on screen during slot `k`, given every slot's own pattern from slot 0.
pub fn shown(own: &[Pattern], k: usize, slot_ms: u32) -> Pattern {
    let (upper, lower) = (epoch(k as u64, slot_ms), epoch2(k as u64, slot_ms));
    shown_from(&own[k], &own[upper as usize], &own[lower as usize])
}

/// The texts on the upper and lower symbol during slot `k`: its own on one, the
/// previous slot's on the other, which is undrawn during slot 0.
pub fn symbols(own: &[Pattern], k: usize) -> [Option<String>; 2] {
    let mine = Some(own[k].qr.clone());
    let kept = k.checked_sub(1).map(|p| own[p].qr.clone());
    if own[k].symbol == 0 {
        [mine, kept]
    } else {
        [kept, mine]
    }
}

/// The same under `EMIT_STEADY`: the slot's own text above, and below the held one of the slot that set the lower colour.
pub fn steady_symbols(
    session: &Hash32,
    own: &[Pattern],
    k: usize,
    slot_ms: u32,
) -> [Option<String>; 2] {
    let below = epoch2(k as u64, slot_ms);
    [
        Some(own[k].qr.clone()),
        Some(held_payload(session, below, &own[below as usize].seed)),
    ]
}

pub const FIELD_TAG: &str = "boreal/2/field";
/// The projected field: cells of 8 x 8 pixels on a 1920 x 1080 picture.
pub const FIELD_CELL: usize = 8;
pub const FIELD_COLS: usize = 240;
pub const FIELD_ROWS: usize = 135;
/// Pairs of cells to a colour patch across, and rows of cells down.
pub const PATCH_PAIRS: usize = 8;
pub const PATCH_ROWS: usize = 15;
const PAIRS: usize = FIELD_COLS / 2;
const PATCHES_ACROSS: usize = PAIRS / PATCH_PAIRS;
const PATCHES: usize = PATCHES_ACROSS * (FIELD_ROWS / PATCH_ROWS);

/// What a projector throws for one slot's seed (section 5, "Projected field").
#[derive(Clone, Debug, PartialEq)]
pub struct Field {
    /// one per pair of cells, row by row: true lights the left cell, false the right
    pub left: Vec<bool>,
    /// palette index of each patch, row by row
    pub colours: Vec<u8>,
}

impl Field {
    pub fn derive(seed: &Hash32) -> Field {
        let pairs = PAIRS * FIELD_ROWS;
        let mut e = Vec::with_capacity(36);
        let bits: Vec<bool> = (0..((pairs + 3 * PATCHES).div_ceil(256)) as u32)
            .flat_map(|i| {
                e.clear();
                e.extend_from_slice(&seed.0);
                e.extend_from_slice(&i.to_be_bytes());
                dh(FIELD_TAG, &e).0
            })
            .flat_map(|b| (0..8).rev().map(move |k| b >> k & 1 == 1))
            .collect();
        Field {
            left: bits[..pairs].to_vec(),
            colours: bits[pairs..pairs + 3 * PATCHES]
                .chunks_exact(3)
                .map(|c| c.iter().fold(0, |v, b| v << 1 | *b as u8))
                .collect(),
        }
    }

    pub fn lit(&self, col: usize, row: usize) -> bool {
        self.left[row * PAIRS + col / 2] == (col % 2 == 0)
    }

    pub fn colour(&self, col: usize, row: usize) -> u8 {
        self.colours[row / PATCH_ROWS * PATCHES_ACROSS + col / 2 / PATCH_PAIRS]
    }
}

/// Stand-in for video in the reference client: the seeds it "displayed".
pub fn synthetic_media(seeds: &[(u32, Hash32)], padding: &[u8]) -> Vec<u8> {
    let mut out = b"BSYN".to_vec();
    out.extend_from_slice(&(seeds.len() as u32).to_be_bytes());
    for (index, seed) in seeds {
        out.extend_from_slice(&index.to_be_bytes());
        out.extend_from_slice(&seed.0);
    }
    out.extend_from_slice(padding);
    out
}

pub fn parse_synthetic(data: &[u8]) -> Option<Vec<(u32, Hash32)>> {
    if data.len() < 8 || &data[..4] != b"BSYN" {
        return None;
    }
    let n = u32::from_be_bytes(data[4..8].try_into().ok()?) as usize;
    let body = data.get(8..8 + n * 36)?;
    Some(
        body.chunks_exact(36)
            .map(|c| {
                let index = u32::from_be_bytes(c[..4].try_into().unwrap());
                (index, Hash32(c[4..].try_into().unwrap()))
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::h;

    fn case(name: &[u8]) -> serde_json::Value {
        let seed = h(name);
        let f = Field::derive(&seed);
        let mut packed = vec![0u8; f.left.len().div_ceil(8)];
        for (i, b) in f.left.iter().enumerate() {
            packed[i / 8] |= (*b as u8) << (7 - i % 8);
        }
        serde_json::json!({
            "seed": seed, "left_sha256": h(&packed), "left_first": f.left[..64].iter().map(|b| *b as u8).collect::<Vec<_>>(),
            "colours": f.colours,
        })
    }

    // the Swift recorder and the Python examiner are held to the same file
    #[test]
    fn field_vectors() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../vectors/field.json");
        let now = serde_json::json!({"cases": [case(b"field 0"), case(b"field 1")]});
        if std::env::var_os("BLESS").is_some() {
            std::fs::write(path, serde_json::to_string_pretty(&now).unwrap()).unwrap();
        }
        let kept: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(kept, now);
    }

    #[test]
    fn every_pair_has_one_lit_cell() {
        let f = Field::derive(&h(b"x"));
        for row in 0..FIELD_ROWS {
            for col in (0..FIELD_COLS).step_by(2) {
                assert_ne!(f.lit(col, row), f.lit(col + 1, row));
            }
        }
        assert_eq!(f.colours.len(), 135);
        assert_eq!(f.colour(FIELD_COLS - 1, FIELD_ROWS - 1), f.colours[134]);
    }
}
