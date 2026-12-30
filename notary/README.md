# Notary, recorder and verifier

Rust reference implementation of [the protocol](../docs/PROTOCOL.md): a notary server, a reference recorder with
scripted attacks, and an offline verifier.

<picture><source media="(prefers-color-scheme: dark)" srcset="../docs/img/notary-window-dark.svg"><img src="../docs/img/notary-window.svg" alt="The random value in tick 32 goes into a pattern, which is shown and filmed on a cup. A hash made from the film reaches the notary 48 ms after that tick, so the pattern was filmed within those 48 ms." width="880"></picture>

A notary does two things. It publishes a chain of signed **ticks** with fresh random values, which recorders turn into
patterns. And it signs a **receipt** with the time for every hash a recorder sends.

<picture><source media="(prefers-color-scheme: dark)" srcset="../docs/img/notary-message-dark.svg"><img src="../docs/img/notary-message.svg" alt="The recorder signs and sends a number and a hash, and keeps the film. The notary signs a receipt with the hash, the time, a random salt and its newest tick. Only the hash of that receipt becomes public." width="880"></picture>

A number, a hash and a signature are all it's ever sent: no video and nothing about the device. The hash (shortened to four digits in
the drawings) is that of the recorder's own note, which names the film's hash and the note before it. So whoever
changes one thing changes every hash after it. The signature is made with a key that is new for each recording.

## Run

```bash
cargo build --release
./target/release/alethes-notary --listen 127.0.0.1:8797 --data-dir work/a --peer http://127.0.0.1:8798
```

In a second terminal:

```bash
./target/release/alethes-notary --listen 127.0.0.1:8798 --data-dir work/b --peer http://127.0.0.1:8797
```

In a third:

```bash
N=(--notary http://127.0.0.1:8797 --notary http://127.0.0.1:8798 --min-notaries 2)
./target/release/alethes run "${N[@]}" --out work/honest          # six simulated seconds
./target/release/alethes verify work/honest --online "${N[@]}" --max-window-ms 300
./target/release/alethes attacks "${N[@]}" --out work/attacks     # an honest run, then ten attacks; about a minute
./target/release/alethes watch http://127.0.0.1:8797              # the ticks as they come
```

`--help` lists the options of each command. With segments of a second, pass about twice their length as
`--max-receipt-age-ms` to both `run` and `verify`: the newest receipt a slot can hold is a whole segment old by then.

## What a tick holds

Everything that arrived since the last tick, as one hash, next to the hash of that tick, public random values, other
notaries' newest ticks and a random value of its own.

A receipt names the newest tick there was when the hash arrived, and its id is a leaf of the tick after that. So it's
fixed between two ticks. The notary's clock can still be wrong, which is why a recording uses more than one notary.

While somebody records, there's a tick every 5 ms (`--tick-ms`), otherwise one a second (`--idle-tick-ms`).

## How a recording uses two notaries

A pattern is made from the newest ticks of both, and every hash goes to both. So each of them measures the window by itself,
as in the first drawing.

It's measured on each notary's own clock: `receipt.time_ms - tick.time_ms`. The shorter it is, the stronger the
evidence. `alethes verify` reports it for every slot. It's meant to be weighed, not to be passed: `--max-window-ms` is
only a backstop, 5000 by default, past which a recording is rejected.

## Checking a receipt

<picture><source media="(prefers-color-scheme: dark)" srcset="../docs/img/notary-check-dark.svg"><img src="../docs/img/notary-check.svg" alt="The notary hashes all receipts since the last tick two at a time down to one hash and signs it in a tick. Whoever checks a recording works out the same hash from the file alone." width="880"></picture>

A recording brings all of this along: which notary received which hash, the path from each receipt to its tick, and
the notaries' ticks from beginning to end. So `verify` asks nobody. It needs the keys of the notaries you trust and works
without a network, also after the notaries are gone:

```bash
./target/release/alethes verify DIR --trust KEY --trust KEY --min-notaries 2
./target/release/alethes received DIR seg_00012.bsyn      # who received this file's hash, and when
./target/release/alethes collect DIR --notary KEY@URL     # for a recording that lacks it, while its notaries still answer
```

The report lists what a recording lacks. `verify --online` asks each notary for its ticks and leaves over the time of the recording, and checks that every tick
is on its chain and every receipt under the tick after it. Because it asks for a range, the notary doesn't learn which
receipts it's interested in.

It also follows the links between the notaries. A notary could show you one chain and everybody else another, but the
others link the chain they were shown, about once a second. If they linked a different tick with the same number, both
are signed by the same notary, and the recording fails (`online.links`). The others keep what they linked only for some
minutes. After that the lie shows only as a missing link, and the recording counts as not confirmed (`online.reached`).

To keep a notary from telling who is checking, ask through another one (see [Forwarding](#forwarding)), or set
`HTTP_PROXY` and `HTTPS_PROXY`, and `verify` asks through that proxy.

## A film that carries its proof

```bash
./target/release/alethes seal work/recording --out film.mp4   # --camera 2 for the other one
./target/release/alethes verify film.mp4 --online "${N[@]}"
```

`film.mp4` plays anywhere. Its last box holds the chain of hashes and a few of the notaries' signatures, about 4% of the file.
A few are enough because each hash covers everything before it. The notaries' ticks after the end of the recording
decide which ones are kept, so the recorder can't pick the good moments. If a notary later denies what it signed, its
signatures in the film show it: `verify` leaves it out and goes by the others. The file has to stay as it is. A
platform that converts videos changes every hash.

## What a notary stores

| File | Contents | Public |
|---|---|---|
| `ticks.log` | ticks, and the salted receipt ids under them | yes |
| `sessions.log` | for each recent hash its number and time, with tags only this notary can make; dropped about ten minutes after a recording's last one | no |
| `notary.key` | the signing key | no |
| `ticks.safe` | how far `ticks.log` is known to be on the disk | no |

- **Size.** Measured with two local notaries: about 0.5 MB an hour idle and 70 MB an hour during a recording. Nothing
  is ever removed from `ticks.log`.
- **Crashes.** A receipt is sent once its leaf has been handed to the operating system, and a tick is published once it,
  its leaves and the numbers they came under have been synced. If the notary crashes, nothing it gave out is lost.
- **Power cuts.** On macOS the sync doesn't empty the drive's own cache, so a power cut can lose the last moments,
  including ticks that were already published. `--full-sync` closes that gap, but ticks can then stall for hundreds of
  milliseconds. On Linux the flag changes nothing.
- **Abuse.** Strangers can't choose anything that is kept or published, and there are limits to how much they can make
  a notary keep. The details are in [the protocol](../docs/PROTOCOL.md), section 6, and `tests/abuse.rs` tries to get around them:

| Limit | Default | Option |
|---|---|---|
| Hashes a second from one address; a recording needs about 150 | 1000 | `--max-blocks-per-second` |
| What one address may add to the log in a day; an hour's recording takes about 100 MB | 1 GB | `--max-mb-per-day` |
| The same for everybody together | 20 GB | `--max-mb-per-day-in-all` |
| Free disk space below which no new recording is taken | 2 GB | `--keep-free-mb` |

Behind a reverse proxy, every client has the proxy's address, so they'd all share one address's limits.

## Forwarding

A notary passes recordings and questions on to the notaries it follows (`--peer`). Add `/v2/to/` and the other notary's
key to its URL to use the other one through it:

```bash
A=http://127.0.0.1:8787; B=$(curl -s http://127.0.0.1:8788/v2/info | jq -r .key)
./target/release/alethes run --notary $A --notary $A/v2/to/$B --out work/forwarded
```

B signs as usual, but sees A's address instead of yours. That helps if B refuses to serve you, or if you don't want it
to know who is asking. A can't change anything, because everything is signed. It can only drop or delay it.

If B follows A too, it gives A sixteen times one address's share for all its callers together. A limits each caller, so
that one can't use that up. Only recordings over `/v2/live` and the requests of `verify --online` are forwarded, so
`watch` and `run --no-live` need B's own URL. The details are in
[the protocol](../docs/PROTOCOL.md), section 6, and `tests/forward.rs` tries to misuse it.

## Where random values come from

Every tick has 32 fresh random bytes of the notary's own. Beside those it links public values, unless it's started with
`--no-beacons`: drand, NIST, and the newest block hashes of Bitcoin, Ethereum, Arbitrum, Base and Solana. Whoever makes
a block has some influence on its hash, so these never replace the notary's own bytes.

While somebody records, the notary also sends the id of its newest tick, and nothing else, to timestamp services:
DigiCert, FreeTSA and GlobalSign (RFC 3161), Cloudflare Roughtime, and two OpenTimestamps calendars. Their answers are
linked in later ticks. The verifier checks the signatures of drand and Cloudflare against keys built into it. It reads the
time in the RFC 3161 answers but does **not** check their signatures yet, and says so.

## Code

| Folder | What |
|---|---|
| `crates/alethes-core` | blocks and their encoding, pattern derivation, bundles, verifier, test vectors |
| `crates/alethes-notary` | the notary: ticks, receipts, HTTP and WebSocket interface, beacons, peers, log |
| `crates/alethes-cli` | the `alethes` command: `run`, `verify`, `received`, `collect`, `attacks`, `vectors`, `watch`; `examples/load.rs` puts a notary under load |
| `vectors/v3.json` | test vectors, checked by the tests; `v2.json` for recordings from before 2026-12-30 |

```bash
cargo +nightly fmt && cargo test --release
./target/release/alethes vectors > vectors/v3.json   # only after a deliberate change of the protocol
```

## Reading a report

- A slot is `anchored` when enough notaries bound when its pattern was made. Runs of slots that aren't are listed in
  `gaps`, and `--max-gap-ms` (default 0) decides whether a recording with gaps passes.
- `online.beacons` fails if a drand or NIST value doesn't match. A chain block it can't find, or that differs within 15
  minutes of the recording, is reported as "could not be confirmed" and doesn't fail.
- `segments[].parts[].file` is relative to the recording's folder.
