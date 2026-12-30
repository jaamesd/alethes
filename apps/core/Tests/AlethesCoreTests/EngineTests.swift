import XCTest
@testable import AlethesCore
private typealias Pattern = AlethesCore.Pattern

// Needs live notaries: ALETHES_NOTARIES=http://127.0.0.1:8781,http://127.0.0.1:8782 (scripts/notaries.sh start)
final class EngineTests: XCTestCase {
    // What lies beside the manifest cannot be changed or taken away unnoticed.
    private func altered(_ dir: URL, _ policy: Policy) throws {
        let about = dir.appendingPathComponent("capture.json"), was = try Data(contentsOf: about)
        try (was + Data(" ".utf8)).write(to: about)
        XCTAssertEqual(try Verifier.verify(directory: dir, policy: policy).failed, ["capture"])
        try was.write(to: about)
        let m = try Manifest(directory: dir)
        let film = dir.appendingPathComponent("parts/" + m.files.values.filter { $0.hasSuffix(".m4s") || $0.hasSuffix(".mp4") }.sorted().last!)
        let kept = try Data(contentsOf: film)
        try FileManager.default.removeItem(at: film)
        XCTAssertEqual(try Verifier.verify(directory: dir, policy: policy).failed, ["parts"])
        try kept.write(to: film)
        XCTAssertTrue(try Verifier.verify(directory: dir, policy: policy).ok)
    }

    func testOwnEncoderAndTwoCameras() async throws { try await record(Proto.emitScreen | Proto.emitQR) }
    func testLowerSymbolHeld() async throws { try await record(Proto.emitScreen | Proto.emitQR | Proto.emitSteady) }

    // One number that JSON cannot hold costs the description, not the recording, and what is left is signed.
    func testUnusableDescription() async throws {
        guard let list = ProcessInfo.processInfo.environment["ALETHES_NOTARIES"] else { throw XCTSkip("ALETHES_NOTARIES is not set") }
        let notaries = list.split(separator: ",").map { NotaryEndpoint(url: URL(string: String($0))!) }
        let out = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("../../out/test-\(UUID().uuidString)").standardizedFileURL
        defer { try? FileManager.default.removeItem(at: out) }
        var c = FastSession.Config(notaries: notaries, directory: out)
        c.ownBeacons = false
        let s = try await FastSession.open(c)
        let begin = Timeline.now
        for k in 0..<30 {
            let t = begin + Double(k) / 30
            while Timeline.now < t { usleep(500) }
            _ = s.slotDue(at: t)
            s.frameEncoded(bytes: Data([1, UInt8(k)]), pts: t, camera: .primary, initSegment: k == 0 ? Data("init".utf8) : nil)
        }
        let summary = try await s.close { _ in try JSONEncoder().encode(["hfov_deg": Double.nan]) }
        XCTAssertEqual(summary.notes.count, 1)
        XCTAssertTrue(summary.notes.first?.contains("could not be described") ?? false)
        XCTAssertEqual(summary.commits, 30)
        var policy = Policy(trusted: try await withThrowingTaskGroup(of: NotaryEndpoint.self) { g in
            for n in notaries { g.addTask { try await n.withKey() } }
            return try await g.reduce(into: []) { $0.append($1) }
        }.compactMap(\.key))
        policy.minNotaries = notaries.count
        let read = try Verifier.verify(directory: out, policy: policy)
        XCTAssertEqual(read.capture, "signed")
        XCTAssertFalse(read.failed.contains("capture"))
    }

    private func record(_ emitters: UInt8) async throws {
        guard let list = ProcessInfo.processInfo.environment["ALETHES_NOTARIES"] else { throw XCTSkip("ALETHES_NOTARIES is not set") }
        let notaries = list.split(separator: ",").map { NotaryEndpoint(url: URL(string: String($0))!) }
        let out = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("../../out/test-\(UUID().uuidString)").standardizedFileURL
        var c = FastSession.Config(notaries: notaries, directory: out)
        c.ownBeacons = false
        c.emitters = emitters
        let s = try await FastSession.open(c)
        let refresh = 1.0 / 60, begin = Timeline.now
        var drawings: [(at: Double, d: Drawing)] = []
        for k in 0..<120 {
            let t = begin + Double(k) * refresh
            while Timeline.now < t { usleep(500) }
            if let d = s.slotDue(at: t) { drawings.append((t, d)) }
            // frames on the odd refreshes, two bytes of "film" each, the back camera from the third on
            guard k % 2 == 1 else { continue }
            s.imuSamples([IMUSample(t: t, rotation: .zero, acceleration: .zero, gravity: .zero, attitude: .zero)])
            s.frameEncoded(bytes: Data([1, UInt8(k)]), pts: t, camera: .primary, initSegment: k == 1 ? Data("init".utf8) : nil)
            if k >= 5 { s.frameEncoded(bytes: Data([2, UInt8(k)]), pts: t, camera: .secondary, initSegment: k == 5 ? Data("init2".utf8) : nil) }
        }
        let summary = try await s.close()
        XCTAssertEqual(summary.notes, [])
        XCTAssertEqual(summary.commits - summary.motionCommits, 60 + 58)
        XCTAssertEqual(drawings.map(\.d.slot), Array(0..<UInt64(drawings.count)))
        XCTAssertGreaterThan(drawings.count, 55)

        let hold = Double(Pattern.flashMs) / 1000 - 0.001
        for light in [{ (d: Drawing) in d.upperRGB }, { $0.lowerRGB }] {
            let changes = zip(drawings, drawings.dropFirst()).filter { light($0.d) != light($1.d) }.map { $1.at }
            for (a, b) in zip(changes, changes.dropFirst()) { XCTAssertGreaterThanOrEqual(b - a, hold) }
        }

        let known = try await withThrowingTaskGroup(of: NotaryEndpoint.self) { g in
            for n in notaries { g.addTask { try await n.withKey() } }
            return try await g.reduce(into: []) { $0.append($1) }
        }
        let added = try await Collect.add(to: out, notaries: known)
        XCTAssertTrue(added)
        var r = try Verifier.verify(directory: out, policy: Policy(trusted: known.compactMap(\.key), minNotaries: notaries.count))
        r.add(await Online.checks(try Manifest(directory: out), notaries: known))
        XCTAssertTrue(r.ok, "\(r.checks.filter { !$0.ok })")
        XCTAssertEqual(r.capture, "signed")
        try altered(out, Policy(trusted: known.compactMap(\.key), minNotaries: notaries.count))
        // the recording brought all of that with it
        XCTAssertEqual(r.evidence.missing, [])
        func placed(_ r: Report) -> Int { r.checks.first { $0.name == "evidence.inclusion" }.flatMap { Int($0.detail.prefix { $0.isNumber }) } ?? 0 }
        XCTAssertGreaterThan(r.evidence.every!, 1)
        XCTAssertLessThan(placed(r), summary.commits)
        // what was taken out is fetched again, and all of it if that is asked for
        var torn = try Manifest(directory: out)
        torn.evidence!.received.removeLast()
        try torn.save(to: out)
        try await Collect.add(to: out, notaries: known)
        XCTAssertEqual(try Verifier.verify(directory: out, policy: Policy(trusted: known.compactMap(\.key), minNotaries: notaries.count)).evidence, r.evidence)
        try await Collect.add(to: out, notaries: known, all: true)
        let whole = try Verifier.verify(directory: out, policy: Policy(trusted: known.compactMap(\.key), minNotaries: notaries.count))
        XCTAssertTrue(whole.ok && whole.evidence.complete, "\(whole.evidence)")
        XCTAssertEqual(whole.evidence.every, 1)
        // the open block, the close, and the commit with what the examiner is told of the cameras
        XCTAssertEqual(placed(whole), (summary.commits + 3) * notaries.count)
        // a notary that says nothing is unanswered; one that answers without the record counts against it
        let dead = NotaryEndpoint(url: URL(string: "http://127.0.0.1:9")!, key: known[0].key)
        let quiet = await Online.checks(try Manifest(directory: out), notaries: [dead] + known.dropFirst())
        XCTAssertEqual(quiet.filter { !$0.ok }.map(\.name), ["online.reached"])
        if known.count > 1 {
            let wrong = await Online.checks(try Manifest(directory: out), notaries: [NotaryEndpoint(url: known[1].url, key: known[0].key)])
            XCTAssertEqual(wrong.filter { !$0.ok }.map(\.name), ["online.ticks", "online.inclusion"])
        }
        // what was drawn is what the verifier derives
        for (x, y) in zip(drawings, r.slots) {
            XCTAssertEqual(x.d.upperRGB, y.shown.upperRGB)
            XCTAssertEqual(x.d.lowerRGB, y.shown.lowerRGB)
            XCTAssertEqual(x.d.changedSymbol == 0 ? x.d.upperQR : x.d.lowerQR, y.shown.qr)
            if emitters & Proto.emitSteady != 0 { XCTAssertEqual(x.d.lowerQR, r.slots[Int(y.epoch2)].lowerText) } else { XCTAssertNil(y.lowerText) }
        }
        let film = out.appendingPathComponent("film")
        try FastSession.joinVideo(bundle: out, camera: .secondary, to: film)
        XCTAssertEqual(try Data(contentsOf: film).prefix(7), Data("init2".utf8) + [2, 5])
    }
}
