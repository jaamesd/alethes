import AlethesKit
import Foundation

AlethesLog.mirrorToStderr = CommandLine.arguments.contains("--log")

// alethes-swift-client --witness URL [--witness URL]... --out DIR [--segments 6] [--segment-ms 1000]
//   [--slot-ms 500] [--mode 2] [--beacons] [--slow-ms N]
// Runs a synthetic session like the reference client's and writes a bundle.
let args = Args(CommandLine.arguments, switches: ["beacons", "quiet", "log"])
func say(_ s: String) {
    if !args.has("quiet") { print(s) }
}

func die(_ msg: String) -> Never {
    FileHandle.standardError.write(Data("error: \(msg)\n".utf8))
    exit(2)
}

// Delays every post to one witness, to show that a slow witness does not hold the pattern back.
struct SlowTransport: WitnessTransport {
    let inner: WitnessClient
    let delayMs: UInt64
    var key: Hash32 { inner.key }
    var label: String { inner.label }

    func post(_ entry: Entry) async throws -> Signed<Receipt> {
        try await Task.sleep(nanoseconds: delayMs * 1_000_000)
        return try await inner.post(entry)
    }

    func tick(seq: UInt64) async throws -> Signed<Tick> { try await inner.tick(seq: seq) }
    func inclusion(of receipt: Signed<Receipt>) async throws -> InclusionProof? { try await inner.inclusion(of: receipt) }
}

guard let outPath = args.string("out"), !args.all("witness").isEmpty else {
    die("usage: alethes-swift-client --witness URL... --out DIR [--segments N] [--segment-ms N] [--slot-ms N] [--mode 1|2] [--beacons] [--slow-ms N]")
}
let out = URL(fileURLWithPath: outPath)
let segments = args.int("segments", 6)
let segmentMs = UInt32(args.int("segment-ms", 400))
let slotMs = UInt32(args.int("slot-ms", 400))
let slowMs = UInt64(args.int("slow-ms", 0))

var clients = [WitnessClient]()
var feeds = [TickFeed]()
for u in args.all("witness") {
    do {
        let c = try WitnessClient(url: u)
        let info = try await c.info()
        say("witness \(c.urlString)  key \(info.witness.short)  tick_ms \(info.tickMs)  clock offset \(Int64(info.timeMs) - Int64(nowMs())) ms")
        clients.append(c)
    } catch {
        say("witness \(u) is unreachable, continuing without it: \(error.localizedDescription)")
    }
}
guard !clients.isEmpty else { die("no witness is reachable") }

var transports: [WitnessTransport] = clients
if slowMs > 0 {
    transports[0] = SlowTransport(inner: clients[0], delayMs: slowMs)
    say("delaying every post to \(clients[0].urlString) by \(slowMs) ms")
}

var cfg = SessionEngine.Config(
    mode: UInt8(args.int("mode", 2)), emitters: Proto.emitScreen | Proto.emitQR, slotMs: slotMs, segmentMs: segmentMs,
    device: "alethes-swift-client/0.1"
)
let engine: SessionEngine
do {
    try? FileManager.default.removeItem(at: out)
    engine = try SessionEngine(config: cfg, witnesses: transports, dir: out)
} catch {
    die("\(error)")
}
for c in clients {
    let f = TickFeed(client: c)
    f.onTick { engine.ingest($0) }
    f.onBackfill { engine.ingest($0, live: false) }
    f.start()
    feeds.append(f)
}

var beaconTask: Task<Void, Never>?
if args.has("beacons") {
    if let a = await Beacons.fetchDrand() {
        engine.setBeacon(a)
        say("drand round \(a.index)")
    }
    beaconTask = Task {
        while !Task.isCancelled {
            try? await Task.sleep(nanoseconds: 3_000_000_000)
            if let a = await Beacons.fetchDrand() {
                engine.setBeacon(a)
            }
        }
    }
}

do {
    try await engine.open()
} catch {
    die("\(error)")
}
let sid = engine.sessionId!
say("session \(sid)")

func randomBytes(_ n: Int) -> [UInt8] {
    var g = SystemRandomNumberGenerator()
    return (0..<n).map { _ in UInt8.random(in: 0...255, using: &g) }
}

let perSegment = max(1, Int(segmentMs / slotMs))
let t0 = Date()
var slotTimes = [Double]()
var worstLate = 0.0
var n = 0
for index in 0..<segments {
    let tStart = nowMs()
    var shown = [(UInt32, Hash32)]()
    for _ in 0..<perSegment {
        let due = t0.addingTimeInterval(Double(n) * Double(slotMs) / 1000)
        let wait = due.timeIntervalSinceNow
        if wait > 0 {
            try? await Task.sleep(nanoseconds: UInt64(wait * 1e9))
        }
        worstLate = max(worstLate, -due.timeIntervalSinceNow * 1000)
        var next = try engine.nextSlot()
        var held = 0
        while next == nil, held < 100 {
            if held == 0 { say("  no live witness: holding the previous pattern") }
            try? await Task.sleep(nanoseconds: 100_000_000)
            held += 1
            next = try engine.nextSlot()
        }
        guard let p = next else { die("no witness came back within 10 s") }
        slotTimes.append(Date().timeIntervalSince(t0))
        shown.append((p.slot.index, p.pattern.seed))
        let snap = engine.snapshot
        let ages = snap.witnesses.map { $0.tickAgeMs.map { "\($0)" } ?? "-" }.joined(separator: "/")
        say("  slot \(p.slot.index)  \(p.pattern.colorName)  qr \(p.pattern.qr) \(p.pattern.qr2)  ticks \(p.slot.ticks.count)  receipts \(p.slot.receipts.count)  tick age \(ages) ms  window \(snap.lastWindowMs.map { "\($0)" } ?? "-") ms")
        n += 1
    }
    let due = t0.addingTimeInterval(Double(n) * Double(slotMs) / 1000)
    if due.timeIntervalSinceNow > 0 {
        try? await Task.sleep(nanoseconds: UInt64(due.timeIntervalSinceNow * 1e9))
    }
    let media = Synthetic.media(seeds: shown, padding: randomBytes(4096))
    let imu = Array("IMU1".utf8) + randomBytes(600)
    let parts = [
        try engine.writePart(kind: Proto.partSynthetic, name: String(format: "seg_%05d.bsyn", index), data: Data(media)),
        try engine.writePart(kind: Proto.partIMU, name: String(format: "imu_%05d.bin", index), data: Data(imu)),
    ]
    try engine.commit(parts: parts, tStartMs: tStart, tEndMs: nowMs())
}

let manifest = try await engine.close()
beaconTask?.cancel()
for f in feeds {
    f.stop()
}

let snap = engine.snapshot
for w in snap.witnesses {
    print("witness \(w.label)  status \(w.status)  receipts \(w.received)  included \(w.included)  pending \(w.pending)  rtt \(w.lastRttMs.map { "\($0)" } ?? "-") ms")
}
let gaps = zip(slotTimes.dropFirst(), slotTimes).map { ($0 - $1) * 1000 }
print(String(format: "slot cadence: target %d ms, observed %.0f..%.0f ms, worst lateness %.1f ms", slotMs, gaps.min() ?? 0, gaps.max() ?? 0, worstLate))
print("wrote \(out.path) (\(manifest.commits.count) commits, \(manifest.receipts.count) receipts, \(manifest.ticks.count) ticks)")

let policy = Policy(trusted: clients.map(\.key), minWitnesses: min(args.int("min-witnesses", clients.count), clients.count))
var report = Verifier.verify(manifest, partsDir: out.appendingPathComponent("parts"), policy: policy)
report.checks.append(contentsOf: await OnlineVerifier.checks(manifest, witnesses: clients))
report.ok = report.checks.allSatisfy(\.ok)
print(report.text)
exit(report.ok ? 0 : 1)
