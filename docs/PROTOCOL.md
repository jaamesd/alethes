# The Alethes protocol

Status: draft, and what the notaries and both apps speak. It is the second revision, so its addresses start with
`/v2/` and its files say `"version": 2`.

Alethes bounds *when* a recording was made, from both sides, and binds the
recording to public randomness that could not have been known beforehand. It
adapts Deng & Spangler, "Blockchain-based Notarization for Detection of Forged
Multimedia Content" (TD Commons 3213, 2020) to a phone in front of a mirror, and to a
projector with two cameras.

There is one kind of object, the **block**, and everything else is a block that links to other blocks.

The project was first called Boreal. The tags inside hashes (`boreal/2/...`) keep that
name, because changing them would change every id and signature made so far.

## 1. Model

- A **block** is a byte string named by its hash. It is either **raw** (media,
  sensor data: any bytes) or **structured** (a small header, links to other
  blocks, and typed data).
- A **link** is the hash of another block plus what that block is to this one.
- A **source** is anything that emits blocks: a camera, an IMU, a notary, a
  public randomness beacon. A media source and an entropy source are the same
  thing to the protocol: each contributes a hash with some metadata.
- A **mix** is a block that links to the newest block from several sources.
  Recorders and notaries both mix, periodically.

The links form a directed acyclic graph. An edge `A → B` means *A was made
after B existed*, because A contains B's hash. That is the whole causal claim;
two refinements make it useful:

- **Who** made a block is proved by a signature, not by the hash.
- **When** is only ever taken from a notary-signed block, on that notary's
  clock. Times a recorder writes are informational.

### Parties

| Party | What it does | What it sees |
|---|---|---|
| **Recorder** | The phone. Records, shows the challenge pattern, mixes and signs its session chain. | Everything |
| **Notary** | Publishes a signed tick every `tick_ms` while a client is connected and every `idle_tick_ms` otherwise, timestamps and signs every hash it is sent, keeps an append-only chain. | A key made for this one recording, numbers, hashes and when they come |
| **Beacon** | Public values nobody in the system controls: drand and NIST randomness, and block hashes from Solana, Arbitrum, Base, Ethereum and Bitcoin. | Nothing |
| **Verifier** | Anyone holding a bundle: checks signatures, links and timing. Runs in the CLI and in the app. | Blocks; media only to check hashes |
| **Examiner** | A verifier that also looks at the pixels: pattern, motion, rigid body, forgery detectors. | The media, if the recorder chooses to send it |

Notaries and beacons are the session's **entropy sources**; cameras and the IMU
are its **media sources**.

Names are not part of any hash. Kinds and link relations are numbers on the
wire, so renaming a role costs code, not recordings.

## 2. The guarantee

Each challenge slot is a time sandwich measured on one notary's clock:

- **Not before.** The pattern shown during a slot is derived from the blocks
  the slot links to, including a notary tick. Pixels showing that pattern did
  not exist before the tick's `time_ms`.
- **Not after.** The hash of the commit that links to the segment holding those
  pixels reached the notary at the receipt's `time_ms`.
- **Chained.** The slot also links to the receipt for an earlier block of the
  same session, so the challenge depends on content already committed and
  cannot be precomputed for a session that has not happened.

`window = receipt.time_ms − tick.time_ms` is how long a forger could take to synthesise a segment that shows the right pattern, on the right scene, with
consistent motion. The examiner then spends unbounded offline time looking for
the errors that a forger working inside that window would leave.

Entropy links and media links are the same shape but sit on opposite sides of
the sandwich: entropy goes *into* the challenge and must be unpredictable and
dated by someone else; media comes *out* of the recorder and is only
self-reported until a notary receipts it.

Not claimed: that a human is present, that the face belongs to anyone in
particular, or that a real-time renderer with latency below the window is
impossible. The window is reported so a relying party can judge.

## 3. Encoding

- `H` is SHA-256. `DH(tag, body) = H(tag_utf8 || 0x00 || body)`.
- Signatures are Ed25519 over the 32-byte block id, a recorder's over the entry id
  (section 4, Entry). Signature bytes are not
  canonical (CryptoKit randomises them); compare by verifying, never by bytes.
- Times are Unix milliseconds, `u64`.

Canonical encoding: fields concatenated in declared order, no padding.

| Type | Encoding |
|---|---|
| `u8` | 1 byte |
| `u32`, `u64` | big-endian |
| `b32` | 32 raw bytes |
| `bytes`, `str` | `u32` length, then the bytes (UTF-8 for `str`) |
| `list<T>` | `u32` count, then each item |

### Block

```
Link  { rel: u8, id: b32, len: u64 }
Block { kind: u8, author: b32, seq: u64, time_ms: u64, links: list<Link>, data: bytes }

id(structured) = DH("boreal/2/block", enc(Block))
id(raw)        = H(bytes)
```

- `author` is an Ed25519 public key, or zero for a block nobody signs.
- `data` is the canonical encoding of the kind's own fields (section 4).
- `len` is the byte length of a raw target and 0 for a structured one.
- **Links are sorted ascending by `(rel, id)` with no duplicates.** A block
  whose links are out of order is invalid. Nothing an author chooses about
  ordering can change an id or a seed.
- A raw block's id is the plain SHA-256 of the file, so a phone can hash a
  segment as it is written and `shasum -a 256` agrees. The link's `rel` says a
  target is raw; a raw block is never parsed.

Link relations:

| rel | Name | Target |
|---|---|---|
| 1 | `prev` | the previous block on the author's own chain |
| 2 | `session` | the session's open block |
| 3 | `tick` | a notary tick |
| 4 | `receipt` | a notary receipt |
| 5 | `beacon` | a beacon block |
| 6 | `entry` | the entry a receipt is for |
| 7 | `slot` | a slot block |
| 8 | `latest` | the newest session block that a linked receipt is for |
| 16 | `init` | raw: container init segment |
| 17 | `video` | raw: primary video segment |
| 18 | `video2` | raw: secondary video segment |
| 19 | `imu` | raw: IMU samples |
| 20 | `synthetic` | raw: reference-client stand-in for video |
| 21 | `info` | raw: sound, place and air pressure (section "Sound and place") |
| 22 | `depth` | raw: depth maps from the front depth camera |
| 23 | `init2` | raw: container init for the secondary video |

`rel >= 16` means the target is raw.

JSON transport uses the same field names, lowercase hex for `b32` and `bytes`,
numbers for integers, the *names* above for `kind` and `rel`, and the decoded
object for `data`. A signed block is `{"block": {...}, "sig": hex}`. JSON is
never hashed: implementations re-encode canonically and hash that.

## 4. Block kinds

| kind | Name | Author | Signed | `seq` | `time_ms` |
|---|---|---|---|---|---|
| 1 | `beacon` | zero | no | the source's own index | 0 |
| 2 | `tick` | notary | yes | tick number | notary clock |
| 3 | `receipt` | notary | yes | `seq` of the linked tick | notary clock at arrival |
| 4 | `open` | session key | yes | 0 | recorder clock |
| 5 | `commit` | session key | yes | segment index + 1 | recorder clock when the hash was made |
| 6 | `close` | session key | yes | previous `seq` + 1 | recorder clock |
| 7 | `slot` | session key | no | slot index | recorder clock when the pattern went up |

A **chain** is the blocks of one author in which each links `prev` to the block
with `seq − 1`. A notary's ticks are one chain; a session's open, commits and
close are another.

Open, commit, close and slot are the recorder's own notes. They are in the recording and
are never sent to a notary. What it gets of an open, a commit or a close is an entry.

### Entry

The one thing a recorder sends a notary:

```
Entry { author: b32, seq: u64, hash: b32 }
id  = DH("boreal/3/entry", author || seq || hash)
sig = the session key's signature over id
```

`hash` is the id of the session's block number `seq`, and `author` the session key. An entry isn't
stored anywhere: whoever has the block can write it down again. In a recording the
`sig` beside an open, a commit or a close is this one, and the `entry` link of a receipt is this id.
The block names the one before it, so its hash covers everything up to it, and the notary
needs neither that link nor the kind.

(In a session of version 2, from before 2026-12-30, the recorder sent the signed block itself: its
signatures are over the block's id, and its receipts link that. A verifier goes by the `version` in the open
block and holds the session to that form throughout.)

### beacon
An unpredictable public value. Two parties that observe the same pulse build
byte-identical blocks, so they meet at one node of the graph.

```
data { source: str, value: bytes }
```

| source | `seq` | value |
|---|---|---|
| `drand/<chain hash hex>` | round | randomness |
| `nist/2` | `pulseIndex` | `outputValue` |
| `bitcoin`, `ethereum`, `arbitrum`, `base` | height | block hash |
| `solana` | slot | blockhash, 32 bytes |

A **timestamp service** is a beacon that also vouches for us. A notary sends it
the id of its newest tick; the signed answer becomes a beacon block with one
`tick` link to the tick it covers, and the notary's next tick links that block.
So a third party bounds the tick, and everything under it, from above, and the
signature it could not have predicted feeds the next patterns.

| source | `seq` | value |
|---|---|---|
| `rfc3161/<host>` | service time in ms | the DER timestamp token, imprint = tick id |
| `roughtime/<host>` | service time in ms | request and response, nonce = tick id |
| `ots/<host>` | time submitted in ms | pending attestation; later provable in Bitcoin |

Services only ever see a hash. They are asked every few seconds, never per
frame, and nothing waits for them.

### tick
The notary's mix.

```
links: prev (absent at seq 0)
       beacon × n   beacons first seen since prev
       tick × n     other notaries' newest ticks first seen since prev
data { entropy: b32, root: b32, count: u32 }
```

`entropy` is fresh CSPRNG output. `root` is the RFC 6962 Merkle root (leaf
`H(0x00 || receipt_id)`, node `H(0x01 || l || r)`) of the `count` receipt ids
issued since `prev`, zero if none. The root stands in for `count` links so a
tick stays small however many recorders a notary serves; an inclusion proof is
the link.

### receipt
```
links: entry, tick
data { salt: b32 }
```
`tick` is the newest tick the notary had made when the entry arrived; it may still
be on its way to the disk, and is published before the receipt can be checked. The
receipt's `time_ms` is when the entry arrived, or that tick's time if later, and its
`seq` equals that tick's `seq`. The receipt id is a leaf of tick `seq + 1`.

`salt` is the notary's, made after the entry arrived and unknown to anyone before.
The receipt id is the only thing about an entry a notary publishes, and it hashes in
the entry, the tick, the time and the salt, so nobody can choose what it will be or
find out from it whether a hash they know was ever sent. (Receipts from before
2026-12-26 have no salt, `data {}`, and stay valid.)

### open
```
links: tick × n     newest tick from each notary in use, n >= 1
data { version: u8,      // 3; 2 in older recordings
       mode: u8,         // 0 not declared, 1 direct, 2 reflected, 3 projected
       emitters: u8,     // bit 0 screen colour, bit 1 QR, bit 2 LED torch, bit 3 projected field,
                         // bit 4 the person is asked for actions, bit 5 the lower QR holds (EMIT_STEADY)
       slot_ms: u32,     // >= 16
       segment_ms: u32,  // >= 16; how often a commit is sent
       nonce: b32,
       device: str }
```
`session_id` is the id of the open block, and so the hash in entry 0. That hash is all the notary sees of this.

### slot
The recorder's mix: what the pattern for one challenge interval is made from.

```
links: prev          the previous slot, or the open block for slot 0
       tick × n      newest tick from each notary whose stream is live
       receipt × n   newest receipt held for this session, per notary
       latest        the newest block among those the linked receipts are for
       beacon × n    beacons the recorder fetched itself (optional)
data {}
```

### commit
```
links: prev (the open block at seq 1), session,
       slot × n      slots that began in this segment, possibly none
       init | video | init2 | video2 | imu | synthetic | depth | info   with len
data { t_start_ms: u64 }
```
`t_start_ms` is when the segment's film (or motion) begins; the film ends where the
same camera's next segment starts. `time_ms` is when the hash was made, so the
distance to its receipts is the time it took to be signed. Both are the recorder's
word and no check rests on them. (Recorders before 2026-12-22 put the end of the
film in `time_ms`.)

A raw link's `id` is `H` of the exact bytes the examiner will be given; hashing
frames and uploading a re-encode would make the commitment unverifiable.

### close
```
links: prev, session
data {}
```

## 5. Challenge pattern

```
seed = DH("boreal/2/seed",
          prev_seed || u64(slot.seq) || enc(list of the slot's tick, receipt, beacon and latest links))
```

`prev_seed` is the seed of slot `seq − 1`, and the session id for slot 0. The
seeds are one running mix that starts from the session: each pattern depends on
every pattern, tick, receipt and recording before it, not only on its own links.

The links close the loop. A tick contains the previous tick's hash, the receipts
issued since, and the other notaries' heads; a receipt covers a commit's hash;
a commit contains the hash of what the cameras filmed while earlier patterns lit
the scene. So the next pattern depends on what was filmed. The
`latest` link names that commit directly, so a pattern visibly depends on the
session's own chain and on what the cameras saw. It must be a block one of the
slot's receipts is for: a commit no notary has signed for yet could be reworked
until the next colour came out as wanted.

The seed is not the slot's id. A slot's `time_ms` is the recorder's to choose,
so it is deliberately left out; the seed depends only on the previous seed, the
slot number and the blocks mixed in, in the one order the encoding allows.

| Emitter | Derivation |
|---|---|
| Screen colour, upper half | `PALETTE[seed[0] & 7]`, cross-faded over at most 100 ms |
| Screen colour, lower half | `PALETTE[(seed[0] >> 3) & 7]`, the same way |
| LED torch | level `[0, 0.1, 0.2, 0.4][seed[1] & 3]` |
| QR | text: RFC 4648 base32 (no padding, 24 characters) of the 15 bytes `session_id[0..4] || u24(slot.seq) || seed[2..10]`, on the upper symbol when `slot.seq` is even and the lower when it is odd |

```
PALETTE (sRGB) = sky 0,228,248      | green 0,240,48     | mint 120,225,184  | lavender 184,210,248
                 lime 184,222,0     | sand 216,207,184   | pink 248,186,240  | amber 248,198,72
```

### Cadence: mix fast, flash slowly

The mix and the light are on separate clocks. A slot is a mix and may be as
short as 16 ms, one refresh of a 60 Hz screen; what the eye sees changes more slowly:

```
FLASH_MS = 200
n        = ceil(FLASH_MS / slot_ms)
epoch(k) = k − (k mod n)
```

The upper colour and the torch level for slot `k` come from the seed of slot
`epoch(k)`. The lower colour comes from the seed of slot
`epoch(k − m) + m`, where `m = floor(n / 2)`; for the first `m` slots it comes
from slot 0. Each therefore holds for at least 200 ms, and the two halves change
in turn, so the light on the scene changes about every 100 ms. With
`slot_ms >= 200`, `n = 1`, `m = 0` and every slot has its own two colours.

Two halves lit differently also light the scene from two directions, which the
examiner uses to check that a face has a real shape.

The two QR symbols take turns. Each slot redraws one of them from its own seed
and leaves the other alone, so a symbol holds for two slots while something new
appears every slot, and the camera always has one symbol that is not changing.
In simulation (30 and 60 fps, exposures of 8 to 33 ms, rolling readout) every
slot was read at 25 ms; at 16.7 ms the longest exposure missed a third.
Changing faster than the notary ticks adds no new randomness, and a slot should
last a whole number of display refreshes.

With `EMIT_STEADY` (32) in `emitters` the symbols have a job each instead. The
upper is redrawn every slot with the slot's own text, so the newest pattern is
always in the part of the screen that is lit first. The lower changes with the
lower colour, in the slots where `epoch2(k) = k`, and holds for as long: its text
is made like the other with `seed[10..18]` in place of `seed[2..10]`, so no text
is ever on both. The held one is what an ordinary reader can always read and what
says where the screen is; the fast one need not be whole in any frame, because
the examiner knows every code it could be. A report gives every slot `symbol` 0
and the slots that change the lower symbol its text as `qr2`.

`time_ms` of a slot is when its pattern was settled, and a recorder may settle it
as late as the display allows: a picture handed over early can still be written
into until the screen reads it. The pattern is then lit within a millisecond or
two of its slot's time, and a frame that had already started may hold it, so a
pattern a few milliseconds younger than the start of its frame is no
contradiction.

A screen lights from the top down and takes a whole refresh for it, so a recorder
may also begin a new upper code partway down, just ahead of the scan: the lines
above show the code before until the next refresh. No part of a recording says
where. An examiner therefore looks for the newest code in a few lines of squares
as well as in all of them, and sets its bar for both by codes that cannot be there.

Safety: the eight colours have the same relative luminance (0.62, within 0.03),
so changing between them is not a flash in brightness, and none is a saturated
red. The torch does change brightness; at 200 ms it makes at most 2.5 flashes a
second, under the usual limit of three. A QR that changes many times a second keeps its average
brightness but flips many small areas, and at close range that can exceed the
usual photosensitive-epilepsy limits. An app must say so before the first
recording, offer a slow setting (`slot_ms = 400`), and leave the QR undrawn
while the screen faces the user, where nothing reads it. It should take a face near
the camera for proof of that, never just a code that was not read: once the codes are
gone, no mirror can be recognised by them. The torch is off
unless its bit is set, and its levels are kept low because in a reflected
recording it points at the user's face.

### Actions

With bit 4 of `emitters` set the person is asked to do something new about every three
seconds. Slot `k` asks if `k mod ceil(3000 / slot_ms) = 0`, for

```
ACTIONS[DH("boreal/2/action", seed of slot k)[0] & 15]
 0 wink left           1 wink right          2 touch nose          3 touch left cheek
 4 touch right cheek   5 touch chin          6 touch forehead      7 touch left ear
 8 touch right ear     9 cover left eye     10 cover right eye    11 turn left
12 turn right         13 look up            14 look down          15 open mouth
```

Left and right are the person's own. Nobody can know an action before the ticks its
slot links, so somebody who does what is asked in time was there, or a forger had a
convincing person do it within a second or two. Each is worth at most 4 bits, and the
bound on time comes from the patterns, not from these. Nothing on the live path waits for
the person: the examiner looks for the actions in the finished recording. The app says them
aloud, and shows them only while the screen faces the person.

What sets the forgery window is the commit interval, not the tick rate: the
window is the tick's age when the slot starts, plus the time until the commit
that links the slot is receipted. Measured with the reference recorder, which
runs slots and commits on separate timers, against two notaries on the same
machine:

| tick_ms | slot_ms | segment_ms | window per slot | run |
|---|---|---|---|---|
| 25 | 33 | 33 | 32..109 ms | 5 min, 9100 slots |
| 50 | 50 | 100 | 51..154 ms | 60 s, 1200 slots |
| 50 | 500 | 1000 | 540..1043 ms | 20 s, 40 slots |
| 25 | 500 | 1000 | 504..1007 ms | 8 s, 16 slots |

With 35 ms of network delay added each way at 25 / 33 / 33 the window was
106..134 ms over 5 s, against 35..65 ms without the delay in the same test.

Defaults: `tick_ms = 5`, `idle_tick_ms = 1000`, `slot_ms = 33`, `segment_ms = 33`:
fresh randomness for every slot, a new QR every second refresh of a 60 Hz screen,
and one commit per camera frame at 30 fps. `slot_ms` is nominal; slots start on
display refreshes. A notary ticks fast only for as long as a client is connected
and until every receipt is covered by a tick; a client that connects to an idle one
gets a tick made for it, never the old one.

What one frame's uncertainty consists of, median ms, with the reference recorder on
one Mac against a notary on the same machine (two synthetic cameras, 8 s each):

| | to show | to film | to hash | to sign | total |
|---|---|---|---|---|---|
| ticks every 25 ms, pattern picked a refresh ahead, 4K | 27 | 11 | 17 | 1 | 64 |
| ticks every 5 ms | 18 | 15 | 18 | 1 | 52 |
| and pattern picked 6 ms before its refresh | 7 | 15 | 18 | 1 | 42 |
| and 1080p | 8 | 15 | 11 | 1 | 34 |
| ticks every 2 ms as well | 5 | 16 | 10 | 0 | 32 |

A phone adds what this cannot show: the time from screen to picture and from the sensor
to the app. On an iPhone 16 with both cameras recording, median ms as the examiner bounds
them in recordings made in front of a mirror, to the first receipt:

| | from a slot's time to its first light in the picture | whole bound |
|---|---|---|
| 4K at 30 fps, a slot every 33 ms | 70 | 206 |
| 1080p at 60 fps, a slot every 16 ms, layers handed over 4 ms before the refresh | 53 | 128 |
| the same, handed over 6.5 ms before | 36 | 106 |

The examiner measures the second column in the picture: once a recording is in, every code
is known, so a frame's light can be split into the codes in it, half drawn ones included,
and codes shown much later say how large a coincidence gets. Each mirror frame is bounded
by the newest code found in it, the other frames by the delay measured there.

About 20 ms of the second column is the display and the camera. Timed on the phone with the
app's own layers: handed over 5 ms or more before a refresh they make it, and a frame that
starts 18 ms after that refresh holds a tenth of the new pattern, one that starts 24 ms after
it half. Handed over 4 ms before, they show a whole refresh late, which the second row above
paid for. The app now hands them over 6.5 ms before. Drawing with Metal instead was slower on
this phone, 47 to 72 ms from handing over to half lit against 30, and could not keep up with
every refresh. Test takes that are not in front of a mirror
cannot show any of this.

### Projected field

A projector can put a different part of the challenge on every spot of the scene.
With emitter bit 3 a slot is shown as a picture of 1920 × 1080 made of 240 × 135
cells of 8 × 8 pixels:

```
bits(seed) = DH("boreal/2/field", seed || u32(0)) || DH("boreal/2/field", seed || u32(1)) || ...   most significant bit first
```

- **Cells** come in pairs side by side, 120 pairs in each of 135 rows, and take the
  first 16,200 bits of the slot's own seed, row by row. A 1 lights the left cell of
  the pair, a 0 the right one. The other is black.
- **Colour** comes in 15 × 9 patches of 8 pairs by 15 rows and takes the next 405
  bits, three to a patch, row by row, as an index into the palette. It comes from
  the seed of slot `epoch(k)`, so it holds for at least 200 ms.

One cell of every pair is always lit and the palette has one luminance, so the
light on any patch of skin stays level however fast slots change. The pairs lie
side by side because the cameras stand left and right of the projector: that is the
direction in which depth moves the pattern.

The field is drawn pixel for pixel. How bright the projector is, and how much later
than asked it shows a picture, are the recorder's word and go in `capture.json`.

### When notaries drop out

Losing every notary must not stop a recording or break its chain. It costs only
time bounds, and only for the gap.

- Patterns carry on. A slot with no live notary links no ticks; its seed still
  mixes `prev_seed`, any beacon the recorder can fetch itself, and `latest`.
- `latest` then names the newest session block whether or not it is receipted,
  so patterns keep depending on what the cameras just saw. This applies when
  the recorder holds no receipt younger than `max_receipt_age_ms`; otherwise
  the receipted block is required.
- Commits carry on, are kept, and are sent in order once a notary is back.
  Their receipts then bound the whole gap from above, as the last tick before
  it does from below.

A verifier reports such slots as `unanchored`, with the length of each gap. For
them it still proves order and continuity: each pattern follows from the last,
and each frame hash sits between the patterns around it. It does not claim a
short forgery window, because during the gap the recorder could have predicted
or steered its own patterns. `Policy.max_gap_ms` (default 0, meaning no gap is
accepted as live) decides what that is worth.

### What has to happen live

Only three things: randomness reaching the screen, light reaching the camera,
and the hash of what was captured reaching a notary. Everything else, reading
the QR codes, motion, 3D, pulse, detectors, happens later and may take as long
as it likes, so nothing on the live path may wait for it.

A commit must not wait for a playable file either. A `video` block is a run of
the encoder's output, normally one frame, hashed as it leaves the encoder. It need
not start at a keyframe or decode on its own: the `init` block followed by all
`video` blocks in commit order is the playable file. Media bytes are uploaded
whenever convenient, during or after the session.

Rules for the recorder:
0. Slots start every `slot_ms` on the recorder's clock, whatever the segment
   boundaries are doing. A commit links the slots that began during its
   segment; with `slot_ms = segment_ms` and two unsynchronised clocks that is
   sometimes none and sometimes two.
1. A slot links the newest tick from each notary whose stream is live. A notary
   that has gone quiet for more than a few tick intervals is left out rather
   than used with old entropy; `min_notaries` decides whether the rest suffice.
2. A slot links the newest receipt it holds for this session from each notary
   (the open receipt until a commit receipt arrives).
3. Slot `seq` is contiguous across the whole session, from 0.
4. At most one tick and one receipt per notary, and one beacon per source.

### Known limit: seed grinding

A recorder cannot predict a tick, but it can choose *which* recent tick,
receipt or beacon to link, and so choose among a handful of seeds. Rule 7 of
section 8 and `max_window_ms` bound the handful: with 500 ms ticks and a 2 s
window that is about four ticks per notary. The QR carries 64 bits of the seed per slot
and is out of reach. The colours carry 6 bits and the torch 2, so in direct
mode a forger with a tight enough loop could steer a slot toward a colour it
prepared. Until the pattern carries more bits per slot or the tick choice is
pinned, direct-mode evidence should be read with `max_window_ms` set near two
tick intervals. **TODO.**

### Capture modes

The recorder does not have to say which situation it is in. With `mode = 0`
the screen shows the full pattern either way and the examiner decides from the
footage: if the camera sees the session's own QR, the recording is treated as
reflected, otherwise as direct. An app may notice the same thing while
recording and change what it draws around the pattern, such as a preview; that
choice is not part of any hash.

| | Direct (mode 1) | Reflected (mode 2) |
|---|---|---|
| Screen points at | the user | a mirror |
| Front camera (primary) sees | the face, lit by the screen | the mirror: user, phone, and the screen's own reflection |
| Back camera (secondary, optional) sees | the mirror | the face, lit by the LED |
| Pattern evidence | scene tint follows the palette | screen colour and QR visible in frame, mirror-reversed |
| Rigid-body evidence | none | the reflected screen moves as this phone's camera and IMU say it must |

Both cameras record together, on one clock, into the same commits. Between them
they see both sides of the phone, and each side needs its own changing light:
the screen lights the side the front camera sees, and the LED lights the side
the back camera sees. A recorder that uses both cameras should set the torch
bit, with a way to turn it off.

**Projected (mode 3).** Nothing moves by itself: a projector stands between two
fixed cameras, the left one (as seen from behind the projector) primary, the right one secondary. There
is no screen, LED or IMU. The evidence is that both cameras see the slot's field,
bent by one and the same scene (section 8, "Projected light").

The user moves the phone throughout. IMU samples are committed with each
segment so the examiner can compare gyro rotation against optical flow.

IMU block format: magic `IMU1`, then little-endian 60-byte records of
`f64 t_s` (video timebase), `3×f32` rotation rate (rad/s, device axes),
`3×f32` user acceleration (G), `3×f32` gravity (G, device axes), `4×f32`
attitude quaternion in the order x, y, z, w (reference frame: x arbitrary,
z vertical).

### Sound and place

Optional. Each block is one `info` part of a commit and starts with four letters that say what it holds.

- `SND1`: `u8` which part of the sound (0 the mains' hum, 1 the echo), three zero bytes, `u32` samples a second, `f64` time of the first sample in ms on the
  recorder's clock, then `i16` samples, all little-endian. Part 0 holds only 5 Hz to either side of each multiple of the mains' frequency up to 1 kHz, part 1 only
  15 to 19.5 kHz. The phone sends part 0 at 3000 samples a second and 32 times louder than it was, part 1 at 48000 and 64 times louder. Speech is not intelligible from either: from 24
  clips of 9 speakers (VCTK) a recogniser (Whisper large-v3-turbo) got 0 to 1% of the words, as many as by chance, and 99% from the clips themselves.
- `SNP1`: JSON `{"slot", "time_ms"}`, one block for each issued sound: the `seq` of the slot whose seed it was made from, and when it left the speaker on the
  recorder's clock, at most 250 ms after that slot's `time_ms`.
- `PLC1`: JSON with `salt` (16 random bytes in hex), `time_ms`, `at` [latitude, longitude], `error_m`, `height_m`, `height_error_m`, `simulated`, `hpa`. Somebody
  who does not want to tell the place leaves the block out of what they share; its hash stays, and the salt keeps anyone from guessing the place from it.
- `CAP1`: the bytes of `capture.json`, in the last commit of every recording. It is the recorder's word, but it can't be changed afterwards.

**Issued sound.** Every 200 ms the phone plays the sound of the newest slot, 9600 samples at 48 kHz:

```
bytes = SHA-256("boreal/2/sound" || seed || u32_be(i)) for i = 0..56, joined
phase[j] = 2π · u16_be(bytes[2j..2j+2]) / 65536          for j = 0..898
x[t] = Σ_j cos(2π (3001 + j) t / 9600 + phase[j])        for t = 0..9599
x[t] *= ½ − ½ cos(π t / 240), x[9599 − t] *= ½ − ½ cos(π (t + 1) / 240)   for t = 0..239
x /= max |x|
```

The phone plays it from the earpiece and listens with the front microphone, which both face what the screen faces; only a recording that
asks for actions aloud uses the loudspeaker. `capture.json` says which it was and how loud, on the recorder's word.

It lies between 15.005 and 19.495 kHz. For the seed `00 01 .. 1f`, x at 0, 100, 1000, 4800, 9000, 9599 is 0, 0.014397, −0.018953, 0.116128, 0.376108, −0.000011.

The examiner holds them against logs of the mains' frequency and the reports of all weather stations (`examiner/checks/surroundings/check.py`).

Reflected-mode screen layout, in units of the screen width W, origin at the
screen centre, x right and y up as the user sees it. The upper colour fills
the top half of the screen and the lower colour the bottom half. Two QR symbols are drawn straight onto it: dark modules black,
light modules the palette colour, no card and no border. Each has side
`s = min(0.80 W, 0.38 H)`; the upper one is centred at `(0, +(s/2 + 0.10 W))`
and the lower at `(0, −(s/2 + 0.10 W))`. The colour around and between them is
their quiet zone and is where
the examiner reads the colour. The six finder patterns are the fiducials the
rigid-body check measures; nothing else is drawn.

## 6. Notary API (HTTP, JSON)

| Method | Path | Result |
|---|---|---|
| GET | `/v2/info` | key, `tick_ms`, peers, beacons enabled |
| GET | `/v2/head` | newest signed tick |
| GET | `/v2/ticks?from=&limit=` | signed ticks, at most 1000 |
| GET | `/v2/leaves?from=&limit=` | `{next, ticks: [{seq, leaves}]}`: the receipt ids under each tick that has any; `next` is where to go on |
| GET | `/v2/stream` | server-sent events: `{tick, blocks}`, the signed tick and the beacon blocks it links for the first time |
| GET | `/v2/live` | WebSocket: the client sends entries in the order of their numbers without waiting; the server sends `{"receipt": …}` or `{"error": …}` for each and `{"tick": …, "blocks": […]}` for every tick. With `?every=MS`, ticks come no closer together than that |
| POST | `/v2/entry` | entry → signed receipt |
| GET | `/v2/block/{id}` | a tick, beacon or peer head of the last minutes |
| GET | `/v2/beacons` | newest beacon block per source |
| GET | `/v2/signatures` | `{beacon id: signature}`: what drand signed the beacons of the last minutes with |
| GET | `/v2/peers` | known peers |
| GET | `/v2/to/{key}/v2/...` | the same request to the notary with that key, for `info`, `head`, `block`, `beacons`, `signatures`, `peers`, `ticks` and `leaves` |
| GET | `/v2/to/{key}/v2/live` | WebSocket: a recording made with that notary through this one |

An entry is sent as

```json
{"author": "<session key, hex>", "seq": 18, "hash": "<block id, hex>", "sig": "<hex>"}
```

and with anything else in it is refused. The notary checks the signature and that the number is the next one of this
key. Number 0 starts a session. For each number it takes one hash: another one is refused with 409, and the same
entry again gets the same receipt for as long as the notary remembers it. That is what keeps a recording to one version of itself. The notary doesn't
know which entry is the last.

What a notary keeps. Anyone may send to a notary, so it is built to be useless as a
place to store or publish things:

- Entries are checked and dropped. They are neither stored nor served; the recorder
  keeps them and brings them with its receipts.
- What is published for each is one leaf, the salted receipt id: 32 bytes its sender
  could neither choose nor predict. The log holds leaves and ticks and nothing else
  about entries.
- To keep a session to one chain and to know a block sent again, a notary keeps a
  journal apart from the log: for the newest 2048 entries of each session their number
  and time, with tags of key and entry made with its own secret. A session is dropped
  from it ten minutes after its last entry, and is off the disk within ten more. It holds
  20,000 sessions and about a million entries, one address 256 sessions and 125,000 entries. When there is no
  room for a new session, those not heard from for 30 seconds are dropped early, an
  address's own first; a session in use never is. With many entries about, only the newest
  600 of a session are remembered. The
  salt is made with the same secret, so a receipt can be given again without having
  been kept.
- One address (for IPv6, one /64) may use 1000 units a second, with four seconds'
  worth at once. An entry or a request is one, a new session or a stream 50, and 50 ticks
  or their leaves one more; a recording needs about 150. Past that it is served more
  slowly, and a request that would wait over four seconds gets 503. An address may
  hold 64 recordings or streams and 128 connections of any kind. One on which nothing goes
  either way for a minute is closed. A message may be 1 KB. An IPv6 /48 as a whole gets
  sixteen times what one address does.
- Ticks keep their full rate for ten seconds after somebody connects or sends an
  entry. A tick takes about 110 bytes in the log and an entry 33. Both count for the
  address that caused them: it may add 1 GB in a day, and everybody together 20 GB. As
  the 20 GB run out, what one address may use shrinks in proportion, so whoever used most is
  turned away first. What was used is forgiven evenly over a day. A new recording is
  taken only while a tenth of the address's share is left.
- With less than 2 GB free on its disk a notary takes no new recordings, and with less than 1 GB no
  entries at all. It still ticks, slowly, and answers whoever checks a recording.
- What peers, beacons and timestamp services answer is read up to 1 MB, and what is
  passed on of it is at most 16 KB.

These numbers are the defaults; whoever runs a notary can change the rate, the daily amounts and the space kept free.
An entry refused for any of these reasons gets 503.

What this does not do:

- When a leaf appeared, and how many did, is public, so a sender can write by how many
  entries it sends per tick: a reviewer got a 48-byte sentence through at 200 bits a
  second. That is some 2 MB a day from one address, far less than what is refused.
- Limits are per address. Many addresses together can still keep a notary busy, and
  recorders behind one address share its allowance. Five hundred that all write what they may
  leave a newcomer about 40 MB a day, enough for some twenty minutes of recording.
- A notary that has dropped a session cannot say whether a bundle has all of it. A
  bundle therefore counts as whole only if it ends in a `close` whose hash enough notaries
  received as soon after the last commit as commits are after each other, each of them
  having been there for the last pattern too. Without one, or with one
  made later, what it holds is proven and more may have followed (`closed` in the report).
- A receipt goes out once its leaf is with the operating system, not yet on the disk: a
  crash of the notary loses nothing, but if its machine loses power, receipts from the
  last tick may name leaves the log no longer has. Such a recording fails its check with
  that notary, and needs the others.
- One chain per key holds at one notary and for as long as it keeps the session. A
  second chain opened later carries later receipts, which is what gives it away.

Checking a receipt: a recording brings the path from it to the root of tick `seq + 1`
(section 7), and nobody is asked. Without it, fetch the leaves of that tick, check that they
make the root in it, and that the receipt's id is among them. Whoever asks does so for a
range, so the notary does not learn which entry it is about.

A recorder uses `/v2/live`. Entries are sent as the blocks are made, so several may be
in flight, in the order of their numbers. `/v2/entry` and
`/v2/stream` remain for simple clients and tests.

An entry the notary does not receipt is answered on `/v2/live` with

```json
{"error": {"id": "<entry id, hex>", "status": 409, "message": "expected number 7", "next": 7}}
```

`status` is the HTTP status `POST /v2/entry` would have returned for the same
entry and `message` its error text. `id` is absent when the message could not
be read as an entry (`status` 400).

| Status | Meaning | The recorder |
|---|---|---|
| 400, 413, 422 | the entry is malformed or too large | gives up on that entry |
| 404 | the notary does not know the session, or has dropped it | goes back to `next`, which is 0 |
| 409 with `next` | the notary has only the entries before `next` | goes back to `next` |
| 409 without | the key has already begun a session: this is another number 0, or one the notary no longer remembers | gives up on that entry |
| 500 and above | the notary is in trouble or the address asks too much | keeps the entry and tries again |

Resending. A notary that lost the end of its log, or did not hear from a session for
ten minutes, has forgotten entries it receipted and refuses everything after them, so a
recorder does not rely on a receipt meaning the entry never has to be sent again:

1. After every reconnect the recorder sends again, in order, the last 64
   entries that were already answered, then everything unanswered. For an entry
   the notary still holds this returns the same receipt.
2. Over a wireless link one connection can be stuck for half a second after the link is back, so a recorder keeps
   two open to each notary, the second with `?every=100`. When a receipt is overdue, everything unanswered goes
   out on the other one, and so does what follows.
3. Told to go back, it drops the connection, reconnects and sends from `next` on. If it is refused again before
   anything new is receipted, or `next` lies beyond the refused entry, that is final.

An entry sent again to a notary that had forgotten it gets a second receipt, with a
later tick and time. The first stays in the bundle. The second does only if a slot links it and the
recorder still holds its tick. A verifier goes by the earlier one: it says when the hash was
there, the later only that it still was.

### Forwarding

`/v2/info` lists in `forwards_to` the keys of the notaries that this one follows, and `{url}/v2/to/{key}` can be used
wherever a notary's URL is expected, except for `/v2/stream` and `POST /v2/entry`. What is sent there goes on to the
notary with that key, and its answers come back unchanged.

- The other notary sees this one's address instead of the caller's. It still sees the entries, and so the key of the
  session. The notary in between sees both.
- Nothing can be changed on the way: entries, receipts and ticks are all signed. The notary in between can only answer
  with its own key, drop messages or delay them. The command-line recorder therefore checks that `info` returns the key
  in the URL; the apps don't yet.
- Only notaries this one follows can be reached, only by the paths in the table, and only one step further. No header
  of the caller's goes along, and a redirect is not followed.
- The other notary sees one address for all callers. So the notary in between says who it is: the header
  `x-alethes-notary: {key}.{time}.{signature}` signs `SHA-256("boreal/2/forward" || 0x00 || key of the other notary ||
  own key || time)`, the time in milliseconds as eight bytes, and holds for 30 seconds. If the other notary follows
  that key, it counts it like an IPv6 /48, with sixteen times one address's share. Otherwise it counts as one address.
- The notary in between charges its callers before anything goes on. A forwarded message costs four times as much of
  the caller's rate, which is enough for one recording. A caller, or a whole network of them, can have eight
  forwarded recordings and requests open, and can cause a quarter of one address's daily amount of log at other
  notaries. All callers together can have 64 recordings and 32 requests open.
- A key belongs to the first URL that shows a head signed with it, until the notary is started again.
- It adds the way between the two notaries to every receipt's time.

### Peers and the DHT

Notaries poll each peer's head and link changed heads from their own ticks.
No notary can rewrite its history without contradicting what its peers signed.

A notary could also show one chain to somebody and another to everybody else. Its peers
link the one they were shown, so a verifier follows the links between the notaries of a
recording: what notary A shows has to lead to a tick that each notary following A has
linked, looking up to five seconds past the recording. If a peer linked a tick by A that
has the number of a tick A shows and another id, both are signed by A, and that is proof
(`online.links`). A peer holds the ticks it linked for some minutes only. Later the lie
shows as a link that is missing, which confirms nothing and proves nothing
(`online.reached`). This works as long as one of the notaries is honest and follows the
one that lies. A verifier that asks through a proxy or another notary cannot be told from others.

Blocks are the unit a DHT stores: the key is the block id and `get(id)` is the
only primitive a verifier needs. Peer discovery sits behind one interface
(`PeerSource`: list peers, announce self); this revision ships a static list.
**TODO:** a Kademlia DHT keyed by block id and notary key, bootstrapped from an
existing network, and gossip of session heads so a fork sent to two notaries is
caught without a verifier asking both. Raw ids are already plain SHA-256, which
is what IPFS's raw codec uses.

## 7. Bundle

A directory (or tar of one):

```
manifest.json   { version: 2, head: id, blocks: [ {block, sig?} ... ], files: { raw id: filename },
                  evidence: { every, received, ticks, beacons } }
parts/<file>    raw blocks
capture.json    optional: what the recorder tells of its cameras, screen and clocks. A copy is among the parts
```

`head` is the last block of the session chain. `blocks`, in any order, holds:

- the session chain and every slot its commits link;
- every receipt for the entry of a session block, from each notary;
- every tick linked by the open block, a slot or a receipt;
- every beacon linked by a slot, and (recommended, for showing where the
  entropy came from) every beacon linked by an included tick.

Links out of that set are left dangling. A bundle with no `parts` files is still
verifiable for timing; pixel checks are skipped. If some files are there, all have to be, apart from `info` parts,
which may be kept back.

### Evidence

`evidence` is what a verifier would otherwise ask the notaries for. With it a recording is
checked with nothing but itself and the keys of the notaries one trusts, also years later
and when the notaries are gone.

```
every:    n
received: [ { entry, notary, receipt, tick, index, path } ... ]
ticks:    [ signed tick ... ]
beacons:  { beacon id: signature }
```

Every receipt is in `blocks`, signed, and says which notary received which hash and when. (`alethes received DIR
[HASH or FILE]` lists them; a file's hash is among the raw links of a commit.) What `evidence` adds is that the receipts are
in the notaries' logs. Each block names the one before it, so a receipt for one covers all up to it, and a few are enough:

- `every` says how few. Of each notary the receipts for the first and the last block it has signed for are shown, and
  one for each stretch of `every` blocks of the chain. Which one is drawn after the end:

  ```
  seed  = SHA-256("alethes/moments" || 0 || ids of the ticks over the last block's receipts, sorted, one per trusted notary that signed for it)
  block = of the commits with a slot among blocks k·every .. (k+1)·every − 1,
          the one at u64_be(SHA-256(seed || u64_be(k))[0..8]) mod their number
  ```

  The recorder cannot know those ticks before the end. `every` may be at most the number of blocks times 1000 ms, divided
  by the time from the first receipt to the last on the notary's clock where that is longest, and never over 2^20. That makes
  it about one a second. It is never under 1. A stretch without such a commit has none drawn, and a notary that did not sign for the one drawn
  shows none there. If `every` is 1 or absent,
  all receipts are shown. A verifier that trusts other notaries than the recorder used mostly draws others, and will then find some missing.
- `received` has one record for each receipt that is shown. `entry` is the id of the entry received, `notary` a key, `receipt` the
  id of the signed receipt, and `path` the RFC 6962 path, from the leaf up, from leaf `index` to the root of the
  notary's tick number `tick`.
- `ticks` holds the ticks needed that are not in `blocks`: those over the receipts shown; each notary's log from the
  last tick the recording needs of it, the one over its last receipt or a later one in `blocks`, to one that every other
  notary has linked, usually within a second; and the ticks that do so. Because each tick names the one before, that end
  stands for the whole log before it. If `every` is 1, `ticks` and `blocks` together hold every tick from the first the
  recording needs to the last, and every tick one of those links.
- `beacons` has drand's signature (quicknet) for each of its values, since the block holds only the hash.

The recorder adds it when the recording is over, so it costs the recording no time. The phone
app does so in the background, before it uploads. The bundle is written first, and then the recorder asks
each notary for those ticks and leaves. If that fails, anyone who can reach the notaries can add it later
(`alethes collect DIR --notary KEY@URL`, with `--all` for every receipt and tick). What was there and is right
stays, and what is wrong is dropped. Nothing
in it has to be believed, because all of it is signed or leads to something that is. A part that
is missing is reported as missing and proves nothing; a part that is wrong fails.

It holds no addresses. A verifier decides by itself which keys it trusts, and must not take
them from the recording. Other recordings made at the same time show only as leaves and hashes in the paths,
which say nothing about them.

### A film with its proof inside

One camera's film can carry its proof, so that the file alone can be checked. The proof is a `uuid` box (type
`alethes.proof.v1`) at the very end of the fragmented MP4; players skip it. It is an excerpt of the bundle:

- the whole chain, open to close, and its slots. This is what ties the film to a signature: every fragment's hash is
  in a commit, and every commit names the one before. Only the first and the last block carry the session key's signature;
- the receipts that `evidence` shows, with the ticks linked by the blocks they are for, and beside each the tick over it
  and its place there. Where `evidence` shows every receipt, about one a second is drawn from them in the same way.

A verifier draws the moments again and reports two things: `within_ms`, how closely every fragment is dated by what is
kept, and `drawn`, the same at the drawn moments, whose own ticks and receipts are there. The ticks in a film prove
that the notary signed them, not that others saw the same log: the ticks between them and the other notaries' links are left
out. Whoever needs that uses the whole recording, or asks the notaries (`--online`). In five recordings of 13 to 27
seconds, 30 to 58 receipts of about 5000 dated the drawn moments to 81 to 108 ms (median). The proof was 4% of the file, almost
all of it the chain. (`alethes seal DIR --out film.mp4`, then `alethes verify film.mp4`.)

### When a notary goes back on its word

A receipt is a notary's signature under the promise that it will be in the log under the next tick. A log that doesn't
have it shows that the notary broke that promise, and says nothing against the recorder. So a verifier that finds a
notary's log contradicting its own signatures leaves that notary out, its ticks and receipts both, and judges by the
others (`online.word`). If they are fewer than `min_notaries`, the recording fails. A notary that has signed two
different ticks with one number, one in a recording and one in its log or both in a recording, is caught by those two
signatures alone. One that doesn't answer has denied nothing, and what it signed counts.


## 8. Verification

Structural (any verifier, offline). Check names are stable and appear in
reports:

1. `open`, `chain`: every block is well formed and every signature verifies
   against its `author`, for the session's blocks in the form its `version` says. The session chain runs from `head` back to the open
   block by `prev`, with contiguous `seq`. Slot `seq` is contiguous.
2. `ticks`, `receipts`: ticks and receipts are signed by a trusted notary.
3. `receipts.coverage`: every session block has a receipt from at least
   `min_notaries` notaries.
4. `slots.ticks`, `slots.receipts`: each slot's ticks are in the bundle. Its
   `latest` is the newest block its receipts are for. Its
   receipts are for earlier blocks of this session, and at least `min_notaries`
   of them are recent: received no more than `max_receipt_age_ms` (default 1000)
   before the slot's newest tick, on the same notary's clock.
5. `parts`: raw ids match the files present. If any is present, only `info` parts may be missing.
   `capture`: `capture.json` is the last `CAP1` part, byte for byte. The report's `capture` says `signed`, `changed`, or
   `unsigned` where no such part is present, as in recordings from before 2026-12-28.
   `bundle`: no block is there twice. The session's chain, a tick or a receipt leads to every block, and a commit has every name
   in `files`. An altered block has another id, so this is what finds an altered beacon, which nobody signs.
6. `timing.window`: for each slot and at least `min_notaries` notaries,
   `0 <= receipt.time_ms − tick.time_ms <= max_window_ms`, where the receipt is
   the one for the commit that links the slot. Every tick the open block links is
   in the bundle.
7. `slots.ticks`: per notary, the ticks linked by successive slots never go
   backwards.
8. `slots.cadence`: challenges keep coming. On the clocks of at least `min_notaries` notaries, the
   receipts for the commits linking slots `k` and `k + 1` are at most
   `slot_ms + 2 × segment_ms + max_window_ms` apart, and so are the receipt
   for the last slot's commit and the receipt for the last commit. A session
   cannot show one pattern and then coast. An accepted gap excuses no more than its own length.
   Slots inside one are also excused from 4 and 6 (section 5).
9. `evidence.ticks`, `evidence.inclusion`: of each trusted notary's ticks in the bundle none is earlier than the one before,
   and each links the one before if that is there. Every receipt that is drawn is under the tick after it, and says it
   was given no later than that, give or take 100 ms. What `received` says matches the receipt, and names one place for it.
   A drawn receipt that is not shown is missing; so is any tick between them if `every` is 1.
10. `evidence.links`: of the trusted notaries with a tick or receipt in `blocks`, each links a tick at or past the last one needed of every other, on the
    stretch of log that is shown. If one doesn't, also because it follows no other, that is missing. Two different ticks with the same number, signed by one
    notary, fail this wherever they turn up.
11. `evidence.beacons`: drand's BLS signature (quicknet, the one chain whose signatures are asked for) and Cloudflare's Roughtime signature are checked against
    keys built into the verifier. A notary that linked a drand value more than five seconds before it
    was made, or whose clock was more than five seconds ahead when Roughtime saw its tick, fails.
    This holds for the beacons in the bundle; one that was left out can't be checked.
    Everything else, NIST, block hashes, RFC 3161 and OpenTimestamps, is taken on the notaries'
    word and counted as such. The phone app checks only that a drand value is the hash of
    its signature. It has no `evidence.beacons`.

The report's `evidence` is `{complete, every, missing}`: whether the recording held what 9 and 10 need and drand's
signatures, for how many blocks of the chain one receipt of each notary is shown, and what it lacks. It says what is there, not that it is right: that is
what the checks are for, and both are needed. A recording without it can pass 1 to 8, and the report says that its place in the
logs was not checked. A verifier that wants more than that must insist on `complete`.

What this cannot show: that a notary shows everybody the chain it signed here. Where the evidence is complete, the
links rule that out as long as one other notary of the recording is honest and follows it. If all of them work together
with the recorder, neither this nor asking them helps. Unless `every` is 1, the log between the receipts shown is not seen, only
committed to by its end: a notary that logged something else there would have to sign two ticks with one number to show another
log. Asking finds that, and whether a notary still shows the same log today.

Online (optional): fetch each notary's chain and confirm every tick in `blocks` is on it
and every receipt is included in the following tick (`online.ticks`,
`online.inclusion`); follow the links between the notaries
(`online.links`, section 6); re-fetch beacon values (`online.beacons`). A notary that does not answer fails `online.reached` alone:
the recording is then unconfirmed, not contradicted.

Content (examiner): recompute each slot's pattern and compare it with what the
video shows; compare IMU against optical flow; in reflected mode, check that
the screen in the picture is the reflection of the device that recorded it;
run forgery detectors. Pattern, motion and rigid-body checks are the evidence.
Detector scores are advisory.

### What the examiner is trying to catch

Two families: **synthetic media** (face swap, reenactment, generated video) and
**presentation attacks** (something held up to a real camera). The timing
checks only squeeze the first family; a printed photo or a mask in front of an
honest phone passes every one of them, so it has to be caught in the content.

| Attack | Expected to give it away |
|---|---|
| Printed photo, flat or bent | no depth relief; face moves as one plane when the phone moves; no blink, no pulse |
| Video replayed on a screen | flat like a photo; emits its own light, so it responds wrongly to the challenge colours; moire and refresh banding |
| Paper or resin mask | right shape, but no pulse and little expression; eye holes and edges; skin does not reflect like paint |
| Silicone mask, worn | shape and some expression are right; pulse missing or not matching across the face; skin colour response |
| Face swap or reenactment on live video | face geometry disagrees with the head and the camera motion; light on the face disagrees with the challenge; detector scores |
| Fully generated scene | camera motion disagrees with the IMU; parallax, light and depth disagree with each other |
| Injected video (no real camera) | must satisfy pattern, motion, parallax, light and depth together, inside the window |

Discriminators, each reported as its own evidence:

- **3D consistency:** as the phone moves, face and background points must move
  as one static 3D scene plus expression, with camera rotation matching the
  gyro. A plane fits a photo; it does not fit a head.
- **Light consistency:** the part of the image that follows the challenge
  colours is an image lit from the phone's position. Its shading must match the
  face's shape, and the eyes should show the screen's glint.
- **Depth:** where the phone has a depth camera, its maps must show a head, and
  must agree with the parallax in the video.
- **Life:** pulse, blinking, expression.
- **Detectors:** learned deepfake and spoof classifiers, advisory.

IMU and depth are reported by the phone. They bind a forger to one more thing
to fake consistently and in time; they do not prove the phone is honest.

### Projected light (mode 3)

The rig films any scene. Where the cameras and the projector stand is worked out from
the recording itself. Then every lit cell is a ray with a name nobody could guess before the slot, and
the examiner checks that:

- **Pattern:** at the surface found from *other* slots, the cells of this slot are lit
  as its seed says. Each pair is one coin toss, so agreement has a plain probability.
- **Shape:** left camera with projector, right camera with projector, and left with
  right camera give the same surface, each to its measured error.
- **Colour:** every place the light reaches changes colour as its patch was told to,
  far out of focus too. No light goes missing in a solid block, and no dots are missing
  in the middle of sharp ones.
- **Depth:** the scene is no smooth sheet, as a picture of a scene is.

When somebody is in the picture, their face is also checked for the pattern and for a
head's shape. That is told and not counted.

A forger who wants to swap a part of the scene has to know the shape under every pixel, relight it
with a pattern that did not exist one window earlier, and do it twice, for two
viewpoints that agree.

### Rigid body (reflected mode)

The phone is one rigid body: its screen, camera and IMU cannot move relative to
each other. In a mirror, the camera therefore sees its own screen under a pose
that is a pure reflection, with one unknown plane. For each frame the examiner
recovers the pose of the screen's image from the QR finder patterns and checks
that:

- the image is mirror-reversed;
- the recovered orientation is a reflection (two degrees of freedom, not three);
- one constant camera-to-screen offset explains every frame;
- the mirror's normal, carried into the world by the IMU's gravity and
  attitude, stays put while the phone turns.

A screen composited onto other footage, or a second display showing the right
pattern, has to satisfy all four against an IMU trace it does not control.
