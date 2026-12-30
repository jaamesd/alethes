# Contributing

Bug reports, measurements and attacks that get through are as welcome as code. For anything larger than a fix, open
an issue first, so that we can agree on it before you spend time on it.

## Never add recordings

They show faces and rooms, and git keeps them forever. That includes stills, sound, and sensor noise patterns, which
identify a camera. Tests use made-up recordings instead: `examiner/tools/virtual_phone.py` simulates the phone setup
and `examiner/projector/sim.py` the projector setup. Say in the issue what you recorded and what happened.

## Tests

Run those of the parts you changed. Each one works without a phone, a projector or footage.

| Part | Command | Needs |
|---|---|---|
| `notary` | `cargo +nightly fmt && cargo test --release` | Rust |
| `apps/core` | `swift test --package-path apps/core` | Xcode |
| `apps/phone` | `apps/phone/scripts/check.sh` | Xcode, and `notary` built |
| `apps/projector` | `apps/projector/build.sh`, which also checks a simulated recording | Xcode, and notaries running |
| `examiner` | `./setup.sh` once, then `./test.sh` | uv, Node, zsh; Linux on x86-64 or a Mac with Apple silicon |
| `page` | `python3 page/build.py`, then look at `page/public/index.html` | librsvg |

On Linux, the [Dockerfile](Dockerfile) has everything for the notary and the examiner:

```bash
docker build -t alethes .
docker run --rm -it -v "$PWD":/alethes alethes
```

The apps need a Mac, and so does rebuilding a scene in 3D. The notary's own tests also pass on Linux (tried on ARM).

## Changing the protocol

The Rust and Swift implementations have to agree to the byte. Change [docs/PROTOCOL.md](docs/PROTOCOL.md) first, then
both implementations, then write new test vectors with `alethes vectors`. Recordings made with the version before must stay verifiable.

## Claims

If a change affects what a result means, say what you measured, on how many recordings, and what would prove it wrong.
Things that were tried and dropped belong in `examiner/notes` as well.

A new check of a recording is one folder: [how to add one](examiner/README.md#adding-a-check).

Contributions are under the [MIT license](LICENSE).
