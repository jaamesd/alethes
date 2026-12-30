import Foundation
import Testing
@testable import AlethesKit

func scratch(_ name: String) -> URL {
    // apps/phone/out/test/<name>, never a system temp directory
    var url = URL(fileURLWithPath: #filePath)
    for _ in 0..<4 {
        url.deleteLastPathComponent()
    }
    url.appendPathComponent("out/test/\(name)")
    try? FileManager.default.removeItem(at: url)
    return url
}

func waitUntil(_ ms: Int = 3000, _ cond: () -> Bool) async -> Bool {
    for _ in 0..<(ms / 5) {
        if cond() { return true }
        try? await Task.sleep(nanoseconds: 5_000_000)
    }
    return cond()
}

struct Rig {
    let witnesses: [LocalWitness]
    let engine: SessionEngine
    let dir: URL
    var segment = 0

    init(_ name: String, witnesses n: Int = 2, tickMs: UInt64 = 30, staleMs: UInt64 = 2500, slotMs: UInt32 = 500) throws {
        dir = scratch(name)
        witnesses = (0..<n).map { LocalWitness(label: "local-\($0)") }
        var cfg = SessionEngine.Config(mode: Proto.modeMirror, emitters: 3, slotMs: slotMs, segmentMs: 1000, device: "test")
        cfg.minSlotMs = min(slotMs, Proto.minSlotMs)
        cfg.staleTickMs = staleMs
        cfg.retryMinMs = 20
        cfg.retryMaxMs = 40
        engine = try SessionEngine(config: cfg, witnesses: witnesses, dir: dir)
        for w in witnesses {
            let e = engine
            w.subscribe { e.ingest($0) }
            w.start(tickMs: tickMs)
        }
    }

    var policy: Policy { Policy(trusted: witnesses.map(\.key)) }

    // One segment: `slots` slots, then a commit holding a synthetic part that lists them.
    @discardableResult
    mutating func segment(slots n: Int = 2, cutBeforeSlots: Bool = false) throws -> Signed<Commit>? {
        let start = nowMs()
        var shown = [(UInt32, Hash32)]()
        if !cutBeforeSlots {
            for _ in 0..<n {
                let p = try #require(try engine.nextSlot())
                shown.append((p.slot.index, p.pattern.seed))
            }
        }
        let data = Data(cutBeforeSlots ? Array("IMU1".utf8) + [UInt8(segment)] : Synthetic.media(seeds: shown, padding: [UInt8(segment)]))
        let part = try engine.writePart(kind: cutBeforeSlots ? Proto.partIMU : Proto.partSynthetic, name: "seg_\(segment).bin", data: data)
        segment += 1
        return try engine.commit(parts: [part], tStartMs: start, tEndMs: nowMs(), cutMs: cutBeforeSlots ? 0 : nil)
    }

    func received(_ w: Int) -> Int { engine.snapshot.witnesses[w].received }

    func stop() {
        for w in witnesses {
            w.stop()
        }
    }
}

func failures(_ r: Report) -> String {
    r.checks.filter { !$0.ok }.map { "\($0.name): \($0.detail)" }.joined(separator: " | ")
}

@Suite(.serialized) struct Engine {
    @Test func twoWitnessesVerifyAndReceiptsGetIncluded() async throws {
        var rig = try Rig("happy")
        defer { rig.stop() }
        try await rig.engine.open()
        for i in 0..<5 {
            try rig.segment()
            let e = rig
            #expect(await waitUntil { e.received(0) == i + 2 && e.received(1) == i + 2 })
        }
        let m = try await rig.engine.close()
        #expect(m.commits.count == 5 && m.close != nil && m.receipts.count == 14)
        var p = rig.policy
        p.minWitnesses = 2
        let r = Verifier.verify(m, partsDir: rig.dir.appendingPathComponent("parts"), policy: p)
        #expect(r.ok, "\(failures(r))")
        #expect(r.checks.contains { $0.name == "pattern.synthetic" && $0.ok })
        let snap = rig.engine.snapshot
        #expect(snap.witnesses.allSatisfy { $0.included == 7 && $0.pending == 0 })
        let onDisk = try Manifest.load(dir: rig.dir)
        #expect(onDisk.commits.map(\.id) == m.commits.map(\.id))
        let side = try #require(Sidecar.load(dir: rig.dir))
        #expect(side.inclusion.count == 14)
        for rc in m.receipts {
            #expect(side.inclusion[rc.id.hex]?.verifies(for: rc) == true)
        }
    }

    @Test func witnessGoingSilentIsLeftOutAndSessionStillVerifies() async throws {
        var rig = try Rig("silent", staleMs: 150)
        defer { rig.stop() }
        try await rig.engine.open()
        for i in 0..<2 {
            try rig.segment()
            let e = rig
            #expect(await waitUntil { e.received(0) == i + 2 && e.received(1) == i + 2 })
        }
        rig.witnesses[1].down = true
        try await Task.sleep(nanoseconds: 250_000_000)
        for i in 2..<8 {
            let c = try #require(try rig.segment())
            #expect(c.body.slots.allSatisfy { $0.ticks.map(\.witness) == [rig.witnesses[0].key] }, "a silent witness must not supply ticks")
            let e = rig
            #expect(await waitUntil { e.received(0) == i + 2 })
        }
        #expect(rig.received(1) == 3)
        if case .unreachable = rig.engine.snapshot.witnesses[1].status {} else {
            Issue.record("witness 1 should be reported unreachable")
        }
        let m = try await rig.engine.close(drainMs: 300, inclusionMs: 300)
        #expect(m.commits.count == 8 && m.close != nil)
        let dir = rig.dir.appendingPathComponent("parts")
        let r1 = Verifier.verify(m, partsDir: dir, policy: rig.policy)
        #expect(r1.ok, "\(failures(r1))")
        var p2 = rig.policy
        p2.minWitnesses = 2
        let r2 = Verifier.verify(m, partsDir: dir, policy: p2)
        #expect(!r2.ok && r2.failed.contains("receipts.coverage"))
    }

    @Test func backlogIsFlushedInOrderWhenAWitnessReturns() async throws {
        var rig = try Rig("backlog", staleMs: 150)
        defer { rig.stop() }
        try await rig.engine.open()
        try rig.segment()
        var e = rig
        #expect(await waitUntil { e.received(1) == 2 })
        rig.witnesses[1].down = true
        try await Task.sleep(nanoseconds: 250_000_000)
        for i in 1..<4 {
            try rig.segment()
            e = rig
            #expect(await waitUntil { e.received(0) == i + 2 })
        }
        #expect(rig.engine.snapshot.witnesses[1].pending == 3)
        rig.witnesses[1].down = false
        e = rig
        #expect(await waitUntil { e.received(1) == 5 }, "the backlog should drain once the witness is back")
        try await Task.sleep(nanoseconds: 100_000_000)
        try rig.segment()
        let m = try await rig.engine.close()
        #expect(rig.witnesses[1].entryCount == 7)
        #expect(m.receipts.count == 14)
        let r = Verifier.verify(m, partsDir: rig.dir.appendingPathComponent("parts"), policy: rig.policy)
        #expect(r.ok, "\(failures(r))")
        // the witness that was away received old commits late; it cannot vouch for their timing
        var p2 = rig.policy
        p2.minWitnesses = 2
        p2.maxWindowMs = 200
        let r2 = Verifier.verify(m, partsDir: rig.dir.appendingPathComponent("parts"), policy: p2)
        // on a loaded machine the slot after its return can also come before its newest receipt does
        #expect(r2.failed.contains("timing.window") && Set(r2.failed).isSubset(of: ["timing.window", "slots.receipts"]), "\(failures(r2))")
    }

    @Test func slowWitnessDoesNotStallSlotsOrCommits() async throws {
        var rig = try Rig("slow")
        defer { rig.stop() }
        try await rig.engine.open()
        rig.witnesses[1].postDelayMs = 150
        var worst = 0.0
        var behind = 0
        for i in 0..<5 {
            let t = Date()
            try rig.segment()
            worst = max(worst, Date().timeIntervalSince(t) * 1000)
            let e = rig
            #expect(await waitUntil { e.received(0) == i + 2 })
            behind += rig.received(1) < rig.received(0) ? 1 : 0
            try await Task.sleep(nanoseconds: 200_000_000)
        }
        #expect(worst < 50, "slot and commit calls took up to \(worst) ms")
        #expect(behind == 5, "the slow witness should trail the fast one after every commit")
        let m = try await rig.engine.close()
        #expect(m.receipts.count == 14)
        var p = rig.policy
        p.minWitnesses = 2
        let r = Verifier.verify(m, partsDir: rig.dir.appendingPathComponent("parts"), policy: p)
        #expect(r.ok, "\(failures(r))")
    }

    @Test func segmentWithoutSlotsIsCarriedIntoTheNextCommit() async throws {
        var rig = try Rig("defer")
        defer { rig.stop() }
        try await rig.engine.open()
        try rig.segment()
        #expect(try rig.segment(cutBeforeSlots: true) == nil)
        #expect(rig.engine.snapshot.deferredParts == 1)
        let c = try #require(try rig.segment())
        #expect(c.body.index == 1 && c.body.parts.count == 2 && c.body.parts[0].kind == Proto.partIMU)
        // parts left over at close with no slot shown since are committed with a fresh slot
        #expect(try rig.segment(cutBeforeSlots: true) == nil)
        let m = try await rig.engine.close()
        #expect(m.commits.count == 3 && m.commits[2].body.slots.count == 1)
        #expect(m.commits.flatMap(\.body.slots).map(\.index) == Array(0..<5))
        let r = Verifier.verify(m, partsDir: rig.dir.appendingPathComponent("parts"), policy: rig.policy)
        #expect(r.ok, "\(failures(r))")
        #expect(r.partsVerified == 4)
    }

    @Test func bundleCutOffMidSessionStillVerifies() async throws {
        var rig = try Rig("partial")
        defer { rig.stop() }
        try await rig.engine.open()
        for i in 0..<3 {
            try rig.segment()
            let e = rig
            #expect(await waitUntil { e.received(0) == i + 2 && e.received(1) == i + 2 })
        }
        // a commit that no witness has seen must not make the bundle on disk unverifiable
        rig.witnesses[0].down = true
        rig.witnesses[1].down = true
        try rig.segment()
        rig.engine.flush()
        let m = try Manifest.load(dir: rig.dir)
        #expect(m.commits.count == 3 && m.close == nil)
        var p = rig.policy
        p.minWitnesses = 2
        let r = Verifier.verify(m, partsDir: rig.dir.appendingPathComponent("parts"), policy: p)
        #expect(r.ok, "\(failures(r))")
        #expect(FileManager.default.fileExists(atPath: rig.dir.appendingPathComponent("parts/seg_3.bin").path))
    }

    @Test func noLiveWitnessMeansNoSlot() async throws {
        var rig = try Rig("nolive", staleMs: 120)
        defer { rig.stop() }
        try await rig.engine.open()
        try rig.segment()
        for w in rig.witnesses {
            w.down = true
        }
        try await Task.sleep(nanoseconds: 250_000_000)
        #expect(try rig.engine.nextSlot() == nil)
        rig.witnesses[0].down = false
        let e = rig
        #expect(await waitUntil { (try? e.engine.nextSlot()) != nil })
    }

    @Test func refusalIsFinalAndTheOtherWitnessCarriesOn() async throws {
        struct Refuser: WitnessTransport {
            let inner: LocalWitness
            var key: Hash32 { inner.key }
            var label: String { "refuser" }
            func post(_ entry: Entry) async throws -> Signed<Receipt> {
                if case .commit(let c) = entry, c.body.index == 1 { throw WitnessError.http(409, "expected index 9") }
                return try await inner.post(entry)
            }
            func tick(seq: UInt64) async throws -> Signed<Tick> { try await inner.tick(seq: seq) }
            func inclusion(of receipt: Signed<Receipt>) async throws -> InclusionProof? { try await inner.inclusion(of: receipt) }
        }
        let dir = scratch("refuse")
        let a = LocalWitness(label: "a"), b = LocalWitness(label: "b")
        let engine = try SessionEngine(config: .init(mode: 1, emitters: 1, device: "test"), witnesses: [a, Refuser(inner: b)], dir: dir)
        for w in [a, b] {
            w.subscribe { engine.ingest($0) }
            w.start(tickMs: 30)
        }
        defer {
            a.stop()
            b.stop()
        }
        try await engine.open()
        for i in 0..<4 {
            let p = try #require(try engine.nextSlot())
            let part = try engine.writePart(kind: Proto.partSynthetic, name: "s\(i)", data: Data(Synthetic.media(seeds: [(p.slot.index, p.pattern.seed)], padding: [])))
            try engine.commit(parts: [part], tStartMs: nowMs(), tEndMs: nowMs())
            #expect(await waitUntil { engine.snapshot.witnesses[0].received == i + 2 })
        }
        let m = try await engine.close(drainMs: 500, inclusionMs: 500)
        #expect(engine.snapshot.witnesses[1].status == .refused("409 expected index 9"))
        #expect(b.entryCount == 2)
        let r = Verifier.verify(m, partsDir: dir.appendingPathComponent("parts"), policy: Policy(trusted: [a.key, b.key]))
        #expect(r.ok, "\(failures(r))")
    }

    @Test func configIsValidated() throws {
        let w = LocalWitness(label: "w")
        let dir = scratch("config")
        #expect(throws: EngineError.self) { try SessionEngine(config: .init(mode: 1, emitters: 1, slotMs: 399, segmentMs: 1000, device: "d"), witnesses: [w], dir: dir) }
        #expect(throws: EngineError.self) { try SessionEngine(config: .init(mode: 1, emitters: 1, slotMs: 500, segmentMs: 400, device: "d"), witnesses: [w], dir: dir) }
        #expect(throws: EngineError.self) { try SessionEngine(config: .init(mode: 3, emitters: 1, device: "d"), witnesses: [w], dir: dir) }
        #expect(throws: EngineError.self) { try SessionEngine(config: .init(mode: 1, emitters: 1, device: "d"), witnesses: [w, w], dir: dir) }
        let e = try SessionEngine(config: .init(mode: 1, emitters: 1, device: String(repeating: "é", count: 300)), witnesses: [w], dir: dir)
        #expect(e.config.device.utf8.count <= 256)
    }

    @Test func tarHoldsEveryFile() throws {
        let dir = scratch("tar/src")
        try FileManager.default.createDirectory(at: dir.appendingPathComponent("parts"), withIntermediateDirectories: true)
        try Data("hello".utf8).write(to: dir.appendingPathComponent("manifest.json"))
        try Data(repeating: 7, count: 700).write(to: dir.appendingPathComponent("parts/a.bin"))
        let out = dir.deletingLastPathComponent().appendingPathComponent("b.tar")
        try Tar.write(directory: dir, root: "bundle", to: out)
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/tar")
        p.arguments = ["-tvf", out.path]
        let pipe = Pipe()
        p.standardOutput = pipe
        try p.run()
        p.waitUntilExit()
        let listing = String(decoding: pipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        #expect(p.terminationStatus == 0)
        #expect(listing.contains("bundle/manifest.json") && listing.contains("bundle/parts/a.bin") && listing.contains(" 700 "))
    }

    @Test func colourIsHeldForAtLeast400MsWhateverTheSlotLength() async throws {
        // today's slots: every slot shows its own colour, as the validator expects
        for slotMs: UInt32 in [400, 500, 1000] {
            let rig = try Rig("hold-\(slotMs)", slotMs: slotMs)
            defer { rig.stop() }
            try await rig.engine.open()
            for _ in 0..<6 {
                let p = try #require(try rig.engine.nextSlot())
                #expect(p.rgb == p.pattern.rgb && p.colourSlot == p.slot.index)
            }
        }
        // shorter ones: the colour comes from every n-th slot and stays in between
        for (slotMs, every): (UInt32, UInt32) in [(200, 2), (100, 4), (50, 8), (33, 13)] {
            let rig = try Rig("hold-\(slotMs)", slotMs: slotMs)
            defer { rig.stop() }
            try await rig.engine.open()
            var colours = [UInt32: [UInt8]]()
            var changes = 0
            var last: [UInt8]?
            for i in 0..<UInt32(every * 3) {
                let p = try #require(try rig.engine.nextSlot())
                #expect(p.colourSlot == i - i % every)
                if i % every == 0 {
                    #expect(p.rgb == p.pattern.rgb)
                    colours[p.colourSlot] = p.rgb
                }
                #expect(p.rgb == colours[p.colourSlot])
                if let l = last, l != p.rgb { changes += 1 }
                last = p.rgb
            }
            #expect(changes <= 2 && Double(every) * Double(slotMs) >= 400 && Double(every - 1) * Double(slotMs) < 400)
        }
    }

    @Test func aSlotDerivedAheadJoinsNoCommitUntilItIsOnScreen() async throws {
        var rig = try Rig("prepared")
        defer { rig.stop() }
        try await rig.engine.open()
        let first = try #require(try rig.engine.nextSlot())
        let ahead = try #require(try rig.engine.prepareSlot())
        #expect(ahead.slot.index == first.slot.index + 1)
        let part = try rig.engine.writePart(kind: Proto.partIMU, name: "a.bin", data: Data("IMU1".utf8))
        let c0 = try #require(try rig.engine.commit(parts: [part], tStartMs: nowMs(), tEndMs: nowMs() + 1, cutMs: nowMs() + 10_000))
        #expect(c0.body.slots.map(\.index) == [first.slot.index])
        // not on screen yet: the next cut finds no slot and holds its part
        let part2 = try rig.engine.writePart(kind: Proto.partIMU, name: "b.bin", data: Data("IMU1b".utf8))
        #expect(try rig.engine.commit(parts: [part2], tStartMs: nowMs(), tEndMs: nowMs() + 1, cutMs: nowMs() + 10_000) == nil)
        let shownAt = nowMs() + 5
        rig.engine.slotDisplayed(index: ahead.slot.index, tMs: shownAt)
        let part3 = try rig.engine.writePart(kind: Proto.partIMU, name: "c.bin", data: Data("IMU1c".utf8))
        let c1 = try #require(try rig.engine.commit(parts: [part3], tStartMs: nowMs(), tEndMs: nowMs() + 1, cutMs: nowMs() + 10_000))
        #expect(c1.body.slots.map(\.index) == [ahead.slot.index] && c1.body.slots[0].tMs == shownAt && c1.body.parts.count == 2)
        // one more is derived and never shown; closing still leaves a bundle that verifies
        _ = try rig.engine.prepareSlot()
        let m = try await rig.engine.close()
        let r = Verifier.verify(m, partsDir: rig.dir.appendingPathComponent("parts"), policy: rig.policy)
        #expect(r.ok, "\(failures(r))")
        #expect(m.commits.flatMap(\.body.slots).map(\.index) == [0, 1])
    }

    @Test func slotColourAndCommitTimersAreIndependent() {
        var clock = SessionClock(slotMs: 33, commitMs: 100)
        #expect(clock.slotsPerColour == 13 && SessionClock(slotMs: 500, commitMs: 1000).slotsPerColour == 1 && SessionClock(slotMs: 400, commitMs: 1000).slotsPerColour == 1)
        #expect(SessionClock(slotMs: 50, colourHoldMs: 100, commitMs: 100).colourHoldSeconds == 0.4)
        clock.startCommits(at: 10.0)
        var slots = 0
        var colourChanges = 0
        var commits = Set<Int>()
        // a 120 Hz display for three seconds
        for frame in 0..<360 {
            let t = 10.0 + Double(frame) / 120
            if clock.slotDue(at: t) {
                clock.slotStarted(at: t)
                if clock.colourSlot(for: UInt32(slots)) == UInt32(slots) { colourChanges += 1 }
                slots += 1
            }
            commits.insert(clock.commitIndex(at: t)!)
        }
        #expect(slots >= 88 && slots <= 91, "\(slots) slots")
        #expect(colourChanges == (slots + 12) / 13 && colourChanges <= 8)
        #expect(commits == Set(0..<30) && clock.commitBoundary(3) == 10.3)
        // a stall does not make the slot timer race to catch up
        clock.slotStarted(at: 100)
        #expect(!clock.slotDue(at: 100.02) && clock.slotDue(at: 100.033))
    }
}
