# Alethes

What if we light a scene with distributed randomness, film it, and get each frame time-notarized? This creates a
verifiable time window in which the frame was made. Real recordings could easily fit in a short window. A deepfake
made that fast should be impaired enough for us to detect it offline, even if the attacker has far more resources than
we do.

Alethes does this with a pattern made from random values that were published a moment earlier, and servers called
notaries sign a hash of each frame as soon as it's filmed. A fake frame has to be finished between those two moments,
with the right light in it. The notaries never get the video, only hashes of it.

The concept is explained at [jaamesd.github.io/alethes](https://jaamesd.github.io/alethes/).

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/how-it-works-dark.svg"><img src="docs/img/how-it-works.svg" alt="Random values are hashed, and the hash decides a pattern of colored dots. A projector throws it on the scene, a camera films it, and the hash of each frame goes to the notaries, which sign it. The signature goes into the next pattern." width="880"></picture>

A filled block is a hash and an outlined one a signature. This is the projector setup. The phone setup uses
colored light and QR codes on its own screen.

Faking stays possible, and anyone can still publish an unsigned video. The aim is to make a signed fake cost and risk
more than it's worth.

This is a research prototype. The time limit doesn't stop a live face swap; so far only the camera's own noise gives one
away ([test](examiner/notes/LIVE-SWAPS.md)). Its thresholds were set on
recordings of one person.

## Two setups

| | Phone | Projector |
|---|---|---|
| Pattern | The phone's screen and flash, seen in a mirror | A projector that lights the whole scene |
| Cameras | The phone's front and back cameras | Two cameras beside the projector |
| Runs on | iPhone | Mac |
| Code | [apps/phone](apps/phone/README.md) | [apps/projector](apps/projector/README.md) |

Both use the same protocol, the same notaries and the same examiner, which runs the verifier and then checks the
picture.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/parts-dark.svg"><img src="docs/img/parts.svg" alt="While filming, an app sends hashes to two notaries and gets signatures back. Afterwards the video can go to the examiner, which checks it with the notaries and shows the result." width="880"></picture>

## Folders

| Folder | |
|---|---|
| [docs](docs) | [The protocol](docs/PROTOCOL.md), and [how results are shown](docs/DESIGN.md) |
| [notary](notary/README.md) | The notary, a reference recorder with scripted attacks, the verifier, and test vectors (Rust) |
| [apps/core](apps/core) | Recording and verifying, shared by both apps (Swift) |
| [apps/phone](apps/phone/README.md) | The iPhone app |
| [apps/projector](apps/projector/README.md) | The Mac app |
| [examiner](examiner/README.md) | Checks a recording's signatures and picture, and shows the result in a browser (Python) |
| [page](page/README.md) | The [website](https://jaamesd.github.io/alethes/) |

## Quick start

Start two notaries that know each other:

```bash
cd notary && cargo build --release
./target/release/alethes-notary --listen 0.0.0.0:8777 --data-dir data/a --peer http://127.0.0.1:8778 &
./target/release/alethes-notary --listen 0.0.0.0:8778 --data-dir data/b --peer http://127.0.0.1:8777 &
```

Simulate a six-second recording and verify it:

```bash
N=(--notary http://127.0.0.1:8777 --notary http://127.0.0.1:8778 --min-notaries 2)
./target/release/alethes run "${N[@]}" --out work/first
./target/release/alethes verify work/first "${N[@]}"
```

A recording brings the notaries' side of the story with it, so this asks them only for their keys. Give the keys
yourself (`--trust KEY`) and it needs no network at all.

For real recordings, build one of the two apps and start the [examiner](examiner/README.md).

## Limitations

- A scene prepared in advance can be relit live. Something fake in front of the camera, such as a screen, a mask or a
  staged scene, has to be caught by checks of the picture.
- An attacker who controls the camera can try several patterns and keep the best one. See "Known limit: seed
  grinding" in [the protocol](docs/PROTOCOL.md).
- A forger can compute during the whole window, from the newest random value to the signature. With the projector that is 121
  to 130 ms, and in an honest recording 100 to 110 of them pass between the display and the camera's frame. A forger who
  generates the pictures without a camera can spend them on computing, and no check accounts for that. I haven't tested
  a generator that tries this live.
- The length of the window should be a score. The examiner reports it for every pattern but doesn't score it, and rejects
  a recording outright past a fixed five seconds.
- The verifier follows links between the notaries of a recording, but not on to other notaries. The check built into the
  phone app follows them only in what a recording carries, not when it asks the notaries. The notaries don't compare
  their records with each other on their own.
- Of the public randomness and timestamps, only the signatures of drand and Cloudflare are checked. NIST, block hashes and
  the other timestamp services are taken on the notaries' word. The phone app checks none of them.
- Notaries don't find each other. Their addresses are given by hand.
- Nothing is ever removed from a notary's log. How fast strangers can make it grow is limited.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Recordings show people's faces, so none are included. Please never add any.

## License

[MIT](LICENSE), except for a few parts that come from others:

- `examiner/checks/noise/blocks/hevc.patch` changes FFmpeg's HEVC decoder and is under FFmpeg's license, LGPL 2.1 or later.
- The points and triangles of the average face in `examiner/checks/solid/solid.py` are MediaPipe's canonical face model, under the
  [Apache License 2.0](LICENSES/Apache-2.0.txt), copyright The MediaPipe Authors. They're stored here in another form.
- The hands on the website are based on the [VALID avatars](page/public/avatar-license.txt), MIT.
- `examiner/tests/data/metars.csv.gz` is a file of weather reports from the US National Weather Service, in the public
  domain.
- `steadied()` in `examiner/projector/room.py` follows the idea of librealsense's temporal filter. No code was copied.
- The detectors and other models that the examiner downloads have licenses of their own. Some allow only
  non-commercial use. The [notes](examiner/notes/DETECTORS.md) list them.
