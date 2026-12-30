import CryptoKit
import AlethesKit
import AlethesUI
import Foundation

// Builds the same view models the app's recordings browser and graph view use, and prints them.
func runBundleSmoke(dir: URL, witnesses urls: [String], refresh: Bool) async throws {
    var clients = [WitnessClient]()
    for u in urls {
        let c = try WitnessClient(url: u)
        try await c.info()
        clients.append(c)
    }
    if refresh {
        let r = await LogSync.refresh(dir: dir, witnesses: clients)
        print("refresh from witnesses: +\(r.receiptsAdded) receipts, +\(r.ticksAdded) ticks, +\(r.entriesAdded) entries, +\(r.proofsAdded) inclusion proofs\(r.errors.isEmpty ? "" : ", errors: \(r.errors)")")
    }
    guard let d = BundleAnalysis.analyze(dir: dir, options: .init(extraTrusted: clients.map(\.key))) else {
        print("unreadable bundle at \(dir.path)")
        exit(1)
    }
    let s = d.summary
    print("recording \(s.id): \(s.situationLabel), \(s.durationMs) ms, \(s.segments) segments, \(s.slots) slots, \(s.bytes) bytes, closed \(s.closed)")
    print("status: \(s.status.label)\(s.failed.isEmpty ? "" : " (\(s.failed.joined(separator: ", ")))"); receipts in log \(s.receiptsIncluded)/\(s.receiptsTotal)")
    if let n = d.trustNote {
        print("trust: \(n)")
    }
    for c in d.report.checks {
        print("  \(c.ok ? "ok  " : "FAIL") \(c.name): \(c.detail)")
    }
    print("segments:")
    for r in d.segments.prefix(3) {
        let cells = r.receipts.map { "\($0.witness.short)=\($0.state.rawValue)" }.joined(separator: " ")
        print("  #\(r.index) commit \(r.commit.short) slots \(r.slots) bytes \(r.bytes) window \(r.windowMsMin.map(String.init) ?? "-")..\(r.windowMsMax.map(String.init) ?? "-") ms  \(cells)")
    }
    let e = d.entropy
    print("entropy: \(e.slots.count) slots; ticks used " + e.ticksPerWitness.map { "\($0.witness.short): \($0.count) (#\($0.firstSeq)..#\($0.lastSeq))" }.joined(separator: ", "))
    for kind in [Proto.anchorDrand, Proto.anchorNist, Proto.anchorBitcoin, Proto.anchorTick] {
        let a = e.anchors(kind: kind)
        guard let lo = a.first?.anchor.index, let hi = a.last?.anchor.index else { continue }
        print("  \(anchorLabel(kind)): \(a.count) (\(lo)..\(hi)), via ticks \(a.filter { !$0.viaTicks.isEmpty }.count), fetched by client \(a.filter(\.viaClient).count)")
    }
    if let first = e.slots.first {
        print("  slot 0: \(first.colorName) qr \(first.qr) \(first.qr2), ticks " + first.ticks.map { "\($0.witness.short)#\($0.seq)@\($0.timeMs ?? 0) entropy \($0.entropy?.short ?? "?")" }.joined(separator: ", "))
    }
    let g = d.graph
    print("graph: \(g.nodes.count) nodes, \(g.edges.count) edges, \(g.durationMs) ms, \(g.unresolvedPeerHeads) peer heads outside the bundle")
    print("  lanes: " + g.lanes.map(\.title).joined(separator: " | "))
    print("  nodes: " + GraphModel.NodeKind.allCases.map { "\($0.rawValue) \(g.count($0))" }.joined(separator: ", "))
    print("  edges: " + GraphModel.EdgeKind.allCases.map { "\($0.rawValue) \(g.count($0))" }.joined(separator: ", "))
    let bad = g.nodes.filter { $0.signatureOK == false }.count
    print("  signatures: \(g.nodes.filter { $0.signatureOK == true }.count) ok, \(bad) bad")
    let layout = g.layout(pxPerSecond: 120)
    let hit = g.nodes.firstIndex { $0.id == "slot:0" }.flatMap { g.nearest(to: layout.points[$0], in: layout) }
    print("  layout at 120 px/s: \(Int(layout.size.width))x\(Int(layout.size.height)) pt; tap on slot 0 hits \(hit.map { g.nodes[$0].id } ?? "nothing") with \(hit.map { g.edges(touching: $0).count } ?? 0) edges")
    let plan = ValidatorClient.plan(bundle: dir, manifest: d.manifest)
    print("upload plan: \(plan.files.count) files, \(plan.totalBytes) bytes; video \(d.hasVideo ? VideoAssembler.assemble(bundle: dir, manifest: d.manifest)?.lastPathComponent ?? "failed" : "none (synthetic parts)")")
    let tar = dir.deletingLastPathComponent().appendingPathComponent("\(dir.lastPathComponent).tar")
    try Tar.write(directory: dir, root: "alethes-\(d.manifest.open.id.short)", to: tar, excluding: [VideoAssembler.fileName])
    print("export: \(tar.lastPathComponent), \((try? FileManager.default.attributesOfItem(atPath: tar.path)[.size] as? Int) ?? 0) bytes")
}

func anchorLabel(_ kind: UInt8) -> String {
    switch kind {
    case Proto.anchorTick: return "peer witness heads"
    case Proto.anchorDrand: return "drand rounds"
    case Proto.anchorNist: return "NIST pulses"
    case Proto.anchorBitcoin: return "Bitcoin heights"
    default: return "kind \(kind)"
    }
}

func describeJSON(_ v: JSONValue, indent: String = "  ") {
    for c in v.children {
        if c.value.isContainer {
            print("\(indent)\(c.key): \(c.value.text)")
            describeJSON(c.value, indent: indent + "  ")
        } else {
            print("\(indent)\(c.key): \(c.value.text)")
        }
    }
}

// Sends a recording through the app's upload manager to a stand-in examiner and checks what
// went over the wire: one tar or file by file, a stall, an examiner that is not there yet, a refusal.
@MainActor
func runUploadSmoke(dir: URL, validator: String, args: Args) async throws {
    guard let client = ValidatorClient(url: validator), let m = BundleFiles.load(dir: dir) else {
        print("bad examiner address, or not a bundle: \(dir.path)")
        exit(2)
    }
    let stallSeconds = Double(args.string("stall-seconds") ?? "10") ?? 10
    let stalled = args.string("expect-stall")
    let want = args.string("expect") ?? "tar"
    let tars = URL(fileURLWithPath: args.string("tar-dir") ?? "out/test/tar")
    ValidatorClient.tarDirectory = tars
    try? FileManager.default.removeItem(at: tars)
    try? FileManager.default.removeItem(at: dir.appendingPathComponent(UploadRecord.fileName))
    let plan = ValidatorClient.plan(bundle: dir, files: m)
    let parts = plan.files.filter { $0.tail.hasPrefix("parts/") }.count
    let manager = UploadManager()
    manager.pollSeconds = 0.2
    manager.stallSeconds = stallSeconds
    manager.firstDelaySeconds = 1
    var seen = [String]()
    func look() {
        guard let s = manager.state(for: dir) else { return }
        let name: String
        switch s {
        case .waiting: name = "waiting"
        case .sending: name = "sending"
        case .examining: name = "examining"
        case .examined: name = "examined"
        case .retrying: name = "retrying"
        case .failed: name = "failed"
        }
        if seen.last != name { seen.append(name) }
    }
    func wait() async {
        while !manager.idle {
            look()
            try? await Task.sleep(nanoseconds: 20_000_000)
        }
        // the last state is set as the work ends
        look()
    }
    var failures = 0
    func check(_ ok: Bool, _ what: String) {
        print("  \(ok ? "ok  " : "FAIL") \(what)")
        if !ok { failures += 1 }
    }
    func finish() -> Never {
        print(failures == 0 ? "UPLOAD OK" : "UPLOAD FAILED (\(failures))")
        exit(failures == 0 ? 0 : 1)
    }
    let t0 = Date()
    manager.send(dir, to: validator)
    await wait()
    let first = manager.state(for: dir)
    let took = Date().timeIntervalSince(t0)
    let record = UploadRecord.load(dir: dir)
    print("first run: states \(seen.joined(separator: " -> ")), \(first?.label ?? "-"), \(String(format: "%.1f", took)) s, \(record?.stored.count ?? 0) of \(plan.files.count) files confirmed, \(plan.totalBytes) bytes")

    if want == "refused" {
        if case .failed(let why)? = first {
            check(record?.status == "refused" && !seen.contains("retrying"), "a recording the examiner refuses is not tried again: \(why.prefix(80))")
        } else {
            check(false, "a recording the examiner refuses ends refused")
        }
        manager.resume([dir], to: validator)
        check(manager.idle, "and resuming leaves it alone")
        finish()
    }
    guard case .examined? = first, let report = manager.report(for: dir)?.report else {
        check(false, "the recording ends examined (\(first?.label ?? "-"))")
        finish()
    }
    func count(_ name: String, in r: JSONValue? = report) -> Int {
        if case .number(let n)? = r?["puts"]?[name] { return Int(n) }
        return 0
    }
    let partPuts = plan.files.filter { $0.tail.hasPrefix("parts/") }.map { count($0.tail) }
    if args.has("expect-retries") || stalled == "bundle.tar" {
        let n = seen.filter { $0 == "retrying" }.count
        check(n >= 1 && seen.last == "examined", "\(stalled == nil ? "the examiner was not there at first" : "the tar did not get through at first"): \(n) tries waited (shown as \"\(UploadManager.State.retrying("").label)\"), then it went through by itself")
    } else {
        check(seen == ["waiting", "sending", "examining", "examined"] || seen == ["sending", "examining", "examined"], "the states shown are waiting, sending, examining, examined")
    }
    // every file the examiner holds is the file on disk
    var same = 0
    for f in plan.files {
        if let d = try? Data(contentsOf: f.file), report["files"]?[f.tail]?.string == SHA256.hash(data: d).map { String(format: "%02x", $0) }.joined() { same += 1 }
    }
    check(same == plan.files.count, "the examiner holds all \(plan.files.count) files, byte for byte (\(same) match)")
    if want == "tar" {
        check(count("bundle.tar") == (stalled == "bundle.tar" ? 2 : 1) && partPuts.allSatisfy { $0 == 0 } && count("manifest.json") == 0, "one tar went (PUT bundle.tar \(count("bundle.tar")) time(s)) and no single file")
        check(((try? FileManager.default.contentsOfDirectory(atPath: tars.path)) ?? []).isEmpty, "the tar is gone from the cache once the examiner has it")
        if stalled == "bundle.tar" {
            check(took >= stallSeconds && took < stallSeconds + 15, "a tar that hangs is given up after \(Int(stallSeconds)) s without progress and sent again from the start")
        }
    } else {
        check(count("bundle.tar") == 1 && partPuts.allSatisfy { $0 >= 1 }, "the examiner answered 404 to the tar, and every file went singly")
        if let stalled {
            // a part small enough to leave in one write is "sent"; what is then missing is the answer, which gets 30 s
            let size = ((try? FileManager.default.attributesOfItem(atPath: dir.appendingPathComponent("parts/\(stalled)").path))?[.size] as? Int) ?? 0
            let limit = size < 256 * 1024 ? 30.0 : stallSeconds
            let sending = 12 + Double(parts) / 200 // file by file, a long recording takes a while by itself
            check(took >= limit && took < limit + sending, "a part of \(size) bytes that hangs half way is given up after \(Int(limit)) s without \(limit == stallSeconds ? "progress" : "an answer")")
            check(count("parts/\(stalled)") == 2, "that part was sent twice (\(count("parts/\(stalled)"))), and the upload went on to finish")
        }
        // again: nothing the examiner confirmed is sent a second time
        let again = try await client.upload(bundle: dir, files: m, have: record?.stored ?? [:], progress: { _, _ in })
        check(again.skipped.count == parts && again.sent.allSatisfy { !$0.hasPrefix("parts/") }, "a second file-by-file run skips all \(parts) parts and sends only \(again.sent.joined(separator: ", "))")
    }
    // asked again, with everything already there: only the examination is asked for
    let before = count("bundle.tar") + partPuts.reduce(0, +)
    seen = []
    manager.send(dir, to: validator)
    await wait()
    let after = manager.report(for: dir)?.report
    let now = count("bundle.tar", in: after) + plan.files.filter { $0.tail.hasPrefix("parts/") }.map { count($0.tail, in: after) }.reduce(0, +)
    if case .examined? = manager.state(for: dir) {
        check(now == before, "sending again ends examined without sending a file twice")
    } else {
        check(false, "sending again ends examined")
    }
    manager.resume([dir], to: validator)
    check(manager.idle, "an examined recording is not queued again at launch")
    finish()
}
