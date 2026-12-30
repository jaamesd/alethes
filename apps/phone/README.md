# The phone setup

You hold an iPhone with its screen toward a mirror. The screen shows the pattern as colors and QR codes, the front
camera films the mirror, and the back camera films you, lit by the flash.

<picture><source media="(prefers-color-scheme: dark)" srcset="../../docs/img/phone-setup-dark.svg"><img src="../../docs/img/phone-setup.svg" alt="A person holds the phone with its screen toward a mirror. The front camera films the mirror, the back camera films the person." width="880"></picture>

| | |
|---|---|
| `AlethesApp/` | the Xcode app: entry point, `Info.plist`, icon, `project.yml` |
| `AlethesKit/Sources/AlethesUI` | the app itself: cameras, pattern, gallery, recording page, uploads |
| `AlethesKit/Sources/AlethesKit` | the first protocol, kept so that the app still opens its oldest recordings |
| `AlethesKit/Sources/alethes-ui-smoke` | runs everything but the cameras on a Mac |
| [`../core`](../core) | the protocol: recording, encoding and verifying |

## Checks on the Mac

```
scripts/check.sh          # everything that needs no phone; build ../../notary first
swift test --package-path AlethesKit
```

`swift build` works with the Command Line Tools alone. SwiftUI's `@State` is spelled
`@LocalState` in this code because its macro plugin ships only with Xcode. Nothing in the
checks runs the camera, the LED, the display link or a background upload session; those
exist only on a phone.

## Build and install on a phone

Needs Xcode and XcodeGen (`brew install xcodegen`). If `xcode-select -p` does not point at
Xcode, prefix the commands with `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer`.

1. Sign in: Xcode → Settings → Accounts → add your Apple Account. Note the Team ID
   (ten characters, shown in the developer portal under Membership, or after step 3 in
   the project's Signing & Capabilities tab).
2. Phone: connect it by cable, unlock it and trust the Mac. Then Settings → Privacy &
   Security → Developer Mode → on, and restart when asked. (The switch appears once the
   phone has been connected to a Mac with Xcode open.)
3. Generate the project and set the team:

   ```
   cd AlethesApp
   xcodegen generate
   open AlethesApp.xcodeproj      # target AlethesApp → Signing & Capabilities → Team
   ```

   With a free personal team the bundle identifier must be one nobody else has
   registered; change `dev.boreal.app` in `project.yml` if Xcode says it is taken.
4. Build and install, either with Run in Xcode or:

   ```
   xcrun devicectl list devices                       # find the phone's identifier
   xcodebuild -project AlethesApp.xcodeproj -scheme AlethesApp \
     -destination 'id=<identifier>' -derivedDataPath ../build/DerivedData \
     -allowProvisioningUpdates DEVELOPMENT_TEAM=<team id> build
   xcrun devicectl device install app --device <identifier> \
     ../build/DerivedData/Build/Products/Debug-iphoneos/AlethesApp.app
   xcrun devicectl device process launch --device <identifier> dev.boreal.app
   ```

5. With a personal team, trust the developer on the phone before the first launch:
   Settings → General → VPN & Device Management.

Compile-only builds, no signing needed:

```
xcodebuild -project AlethesApp.xcodeproj -scheme AlethesApp \
  -destination 'generic/platform=iOS Simulator' -derivedDataPath ../build/DerivedData build
xcodebuild -project AlethesApp.xcodeproj -scheme AlethesApp \
  -destination 'generic/platform=iOS' -derivedDataPath ../build/DerivedData CODE_SIGNING_ALLOWED=NO build
```

## First run

The app opens on the viewfinder. The pill at the top left shows how many notaries answer and
opens the server addresses; the LED button is at the top right; the record button and the
gallery are at the bottom. There is no settings page. iOS asks for local-network, camera and
motion access the first time each is used.

The app looks for notaries at `http://127.0.0.1:8777` and `http://127.0.0.1:8778`
(`AppSettings.fastNotaries`). Servers can also be given at launch; they replace what is
stored and are kept for later launches from the home screen:

```
xcrun devicectl device process launch --device <identifier> --console \
  --environment-variables '{"ALETHES_WITNESSES":"http://host:8777,http://host2:8777","ALETHES_VALIDATOR":"http://host:8788"}' \
  dev.boreal.app
```

Recordings are stored as ordinary bundles in the app's Documents folder
(`Recordings/<date>-<id>/`), visible in the Files app, and readable by the verifiers as they are.

## Logs

Everything a session does is logged under subsystem `dev.boreal.app`, categories `app`,
`session`, `witness` and `capture`: start and stop, camera configuration, every commit,
every receipt, every error. The same lines go to stderr, which `devicectl ... launch
--console` prints. From the unified log:

```
log stream --level info --predicate 'subsystem == "dev.boreal.app"'      # simulator or Mac
```

or Console.app with the phone selected and the same subsystem as the filter.

## What the app records

One session of the block protocol with two cameras:

| File | Contents |
| --- | --- |
| `manifest.json` | `{"version":2,…}`: every block of the session (open, slots, commits, receipts, ticks, beacons) |
| `parts/init.mp4`, `parts/seg_NNNNNN.m4s` | front camera, HEVC, one fragment per frame, numbered by commit |
| `parts/init2.mp4`, `parts/seg2_NNNNNN.m4s` | back camera, 720p |
| `parts/imu_NNNNNN.bin` | `IMU1`, 60-byte little-endian records at 100 Hz, in small batches |
| `notaries.json` | notary addresses and keys of the session |
| `capture.json` | a signed copy is in the last commit (`CAP1`): frame size, clock offsets, screen size, pattern layout in mm, detected situation, diagnostics |
| `playback.mp4`, `playback_back.mp4` | not committed: fragments joined for the player; rebuilt on demand, never sent |

Flow. `RecordController` configures the cameras, shows the layout on white for
`CaptureTuning.armSeconds` while exposure settles, locks exposure and white balance, then
opens a `FastRecorder` (the only file besides `FastBundle` that talks to `AlethesCore`).
Every camera frame goes to its encoder and is committed by itself; every display refresh
asks the recorder whether a new pattern is due (33 ms slots) and draws it. Nothing waits
for anything else: a late receipt delays neither the next pattern nor the next commit, and
a frame the encoder cannot take is dropped and counted. There is no sound.

Bitrates. Front `16 Mbit/s × pixels·fps / (3840·2160·30)`, back
`3 Mbit/s × pixels·fps / (1280·720·30)` (`FastRecorder.bitrate`).

Clocks. Fragment timestamps start at zero. `capture.json` gives `pts_origin_s` (the capture
clock at file time zero) and `pts_to_wall_ms`, so `wall_ms = pts_ms + pts_to_wall_ms`. IMU
`t_s` is `CMDeviceMotion.timestamp` on the capture clock. A slot's time is the wall-clock
time of the display refresh that first showed its pattern.

Pattern screen. `MirrorLayout` is the single source for the drawing and for `layout` in
`capture.json` (millimetres, origin at the screen centre, x right, y up): two QR symbols
(`qrs`, with `fiducials_mm`), the screen in two colours split at `colour_split_mm`,
`colour_patches_mm` (rectangles of nothing but colour), and `stop_control_mm`. The stop
button is always drawn, 60 pt, bottom centre inside the safe area, clear of both symbols
and their quiet zones. With the QR emitter off `qrs` is empty. Millimetres are
`pt * scale / ppi * 25.4` with the ppi from a table by model (`ScreenMetrics.ppi`).

Situation. While recording the app looks for the session's own QR codes in a few camera
frames a second (`SituationDetector`) and records what it saw as `detected_situation`
(`reflected`, `direct`, `unknown`) with its spans in `capture.json`.

LED. On by default; it runs in the same multi-camera session as the back camera, at levels
up to `CaptureTuning.torchMaxLevel` (0.4). If it does not light, the emitter is switched off
for that session and a note is recorded.

## Gallery, recording page, graph

The gallery lists recordings of both protocols with a verdict line. A block-protocol
recording's summary is verified once and kept in `Recordings/.summaries/`, keyed by the
manifest's size and date, the trusted keys and the policy; "Check notary logs again" on the
recording page verifies afresh. The recording page shows both cameras side by side, the
facts, the checks and any warnings, and links to the graph.

The graph (`LoopGraph`, `LoopGraphView`) has four rows: public sources, pattern, recording
hash, notaries. A pattern leads down to the hash of the frames that filmed it, the hash to
the notaries' signatures, and the signatures up to the pattern made from them. Drag to
scroll, pinch or use the buttons to zoom, tap a mark to read it and to light its turn of
the loop. At the fitted width only some patterns are drawn; zooming in draws all of them.

## Sending to the examiner

With an examiner address set, a finished recording is sent by itself (`UploadManager`):

1. `PUT /v1/bundle/{session}/bundle.tar`: one plain tar of `manifest.json`, `capture.json`
   and `parts/*`, written once to Caches and sent from the file by a background-capable
   upload session. The examiner answers `{"files": n}`.
2. `POST /v1/bundle/{session}/validate`, then `GET …/report` until it is done.

An examiner that answers 404, 405 or 501 to the tar gets the files one by one instead; 400
or 413 does the same for that recording only. Any other failure waits 2, 4, 8 … 60 s and
tries again, and at once when the network returns, when the app becomes active and at
launch, when every finished recording without a verdict is queued, oldest first. The
gallery shows "Waiting for the examiner" meanwhile. Only a 4xx about the recording itself
(not 404, 405, 408, 409, 429) is final: "Refused by the examiner".
