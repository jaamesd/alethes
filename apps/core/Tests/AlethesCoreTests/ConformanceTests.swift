import XCTest
@testable import AlethesCore
private typealias Pattern = AlethesCore.Pattern

private func path(_ relative: String) -> URL {
    URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("../../../../" + relative).standardizedFileURL
}

private func vectors(_ name: String) -> [String: Any] {
    try! JSONSerialization.jsonObject(with: Data(contentsOf: path("notary/vectors/\(name).json"))) as! [String: Any]
}

// Everything again for recordings from before notaries were sent hashes only.
final class OlderConformanceTests: ConformanceTests {
    static let older = vectors("v2")
    override var v: [String: Any] { Self.older }
    override var version: UInt8 { 2 }
}

class ConformanceTests: XCTestCase {
    static let newest = vectors("v3")
    var v: [String: Any] { Self.newest }
    var version: UInt8 { 3 }

    func testEntries() throws {
        guard version >= 3 else { return }
        let key = Keypair(seed: bytes(obj(v["keys"])["session_seed"]))!
        for name in ["open", "commit", "close"] {
            let want = obj(obj(v["entries"])[name]), block = try checkEntry(obj(v["blocks"])[name])
            let (s, entry) = Signed.telling(block.block, with: key)
            XCTAssertEqual(entry.id, hash(want["id"]))
            XCTAssertEqual(entry.hash, block.id)
            XCTAssertEqual(block.block.told(3, id: block.id), entry.id)
            XCTAssertEqual(block.block.told(2, id: block.id), block.id)
            XCTAssertNil(s.problem(sessionVersion: 3))
            XCTAssertNotNil(s.problem(sessionVersion: 2))
            // signatures are not the same bytes each time, everything else is
            var mine = try JSONSerialization.jsonObject(with: Data(entry.json.utf8)) as! [String: Any], theirs = obj(want["json"])
            XCTAssertTrue(verifySig(entry.author, entry.id, Sig(hex: theirs["sig"] as! String)!))
            mine["sig"] = nil
            theirs["sig"] = nil
            XCTAssertEqual(mine as NSDictionary, theirs as NSDictionary)
        }
    }

    func obj(_ a: Any?) -> [String: Any] { a as! [String: Any] }
    func hash(_ a: Any?) -> Hash32 { Hash32(hex: a as! String)! }
    func bytes(_ a: Any?) -> [UInt8] { Hex.decode(a as! String)! }

    func checkEntry(_ any: Any?) throws -> Signed {
        let e = obj(any)
        let s = try Wire.signed(e["json"])
        XCTAssertEqual(s.block.canon, bytes(e["canonical"]))
        XCTAssertEqual(try Block.decode(s.block.canon), s.block)
        XCTAssertEqual(s.id, hash(e["id"]))
        XCTAssertNil(s.problem(sessionVersion: version))
        XCTAssertEqual(try Wire.signed(json: Data(Wire.encode(s))), s)
        let mine = try JSONSerialization.jsonObject(with: Data(Wire.encode(s))) as! NSDictionary
        XCTAssertEqual(mine, obj(e["json"]) as NSDictionary)
        return s
    }

    func testBlocks() throws {
        var kinds = Set<UInt8>()
        for e in obj(v["blocks"]).values { kinds.insert(try checkEntry(e).block.kind) }
        XCTAssertEqual(kinds.count, Kind.allCases.count)
    }

    func testKeysAndSignatures() throws {
        let k = obj(v["keys"])
        for n in ["notary_a", "notary_b", "session"] {
            let key = Keypair(seed: bytes(k["\(n)_seed"]))!
            XCTAssertEqual(key.publicKey, hash(k["\(n)_pk"]))
            let id = H(Array("x".utf8))
            XCTAssertTrue(verifySig(key.publicKey, id, key.sign(id)))
        }
        let commit = try checkEntry(obj(v["blocks"])["commit"])
        var bad = commit.sig!.bytes
        bad[5] ^= 1
        XCTAssertNotNil(Signed(commit.block, sig: Sig(bad)).problem(sessionVersion: version))
        XCTAssertNotNil(Signed(commit.block).problem(sessionVersion: version))
        // a signature on an unsigned kind has to verify too
        let slot = try checkEntry(obj(v["blocks"])["slot"])
        XCTAssertNotNil(Signed(slot.block, sig: Sig(bad)).problem())
    }

    func testLinkOrder() throws {
        let lo = obj(v["link_order"])
        _ = try checkEntry(lo["sorted"])
        XCTAssertThrowsError(try Block.decode(bytes(obj(lo["unsorted"])["canonical"])))
        XCTAssertThrowsError(try Wire.signed(obj(lo["unsorted"])["json"]))
        var j = obj(obj(lo["sorted"])["json"])
        j["extra"] = 1
        XCTAssertThrowsError(try Wire.signed(j))
    }

    private func pattern(_ p: Pattern, _ any: Any?, _ note: String) {
        let e = obj(any)
        XCTAssertEqual(p.seed, hash(e["seed"]), note)
        XCTAssertEqual(p.qr, e["qr"] as? String, note)
        XCTAssertEqual(Int(p.symbol), e["symbol"] as? Int, note)
        XCTAssertEqual(Int(p.upperIndex), e["color_index"] as? Int, note)
        XCTAssertEqual(Int(p.lowerIndex), e["color2_index"] as? Int, note)
        XCTAssertEqual(Int(p.torchIndex), e["torch_index"] as? Int, note)
        XCTAssertEqual(p.torchLevel, e["torch_level"] as? Double, note)
        XCTAssertEqual(p.upperName, e["color_name"] as? String, note)
        XCTAssertEqual(p.lowerName, e["color2_name"] as? String, note)
        XCTAssertEqual(p.upperRGB.map(Int.init), e["rgb"] as? [Int], note)
        XCTAssertEqual(p.lowerRGB.map(Int.init), e["rgb2"] as? [Int], note)
    }

    func testSeedChains() throws {
        let s = obj(v["seed"])
        let sid = hash(s["session"])
        var seeds = [String: [Hash32]]()
        for name in ["chain", "slot_1_later_time_ms", "slot_1_without_its_beacon_link"] {
            let chain = s[name] as! [[String: Any]]
            let slots = try chain.map { try checkEntry($0["slot"]).block }
            let own = Pattern.own(session: sid, slots: slots)
            var prev = sid
            for (c, p) in zip(chain, own) {
                XCTAssertEqual(hash(c["prev_seed"]), prev)
                XCTAssertEqual(DH(Pattern.seedTag, bytes(c["seed_input"])), p.seed)
                pattern(p, c["pattern"], name)
                prev = p.seed
            }
            seeds[name] = own.map(\.seed)
        }
        XCTAssertEqual(seeds["chain"], seeds["slot_1_later_time_ms"])
        XCTAssertNotEqual(seeds["chain"], seeds["slot_1_without_its_beacon_link"])
    }

    func testCadence() throws {
        let c = obj(v["cadence"])
        let slotMs = UInt32(c["slot_ms"] as! Int)
        XCTAssertEqual(Int(Pattern.flashMs), c["flash_ms"] as? Int)
        XCTAssertEqual(Int(Pattern.epochLength(slotMs: slotMs)), c["epoch_len"] as? Int)
        let cases = c["slots"] as! [[String: Any]]
        let own = Pattern.own(session: hash(c["session"]), slots: try cases.map { try checkEntry($0["slot"]).block })
        for (k, e) in cases.enumerated() {
            let (up, low) = (Pattern.epoch(UInt64(k), slotMs: slotMs), Pattern.epoch2(UInt64(k), slotMs: slotMs))
            XCTAssertEqual(Int(up), e["epoch"] as? Int)
            XCTAssertEqual(Int(low), e["epoch2"] as? Int)
            pattern(own[k], e["own"], "own \(k)")
            guard up < own.count, low < own.count else { continue }
            pattern(own[k].shown(upper: own[Int(up)], lower: own[Int(low)]), e["shown"], "shown \(k)")
        }
        try checkBundle(c["bundle"])
    }

    func testSteady() throws {
        let c = obj(v["steady"])
        try checkBundle(c["bundle"])
        let b = obj(c["bundle"])
        let parts = b["parts"] as! [String: String]
        let r = Verifier.verify(try Manifest(json: b["manifest"]!), policy: policy(b["policy"])) { parts[$0].flatMap(Hex.decode).map { Data($0) } }
        let texts = c["symbols"] as! [[String]]
        XCTAssertEqual(r.slots.map { [$0.shown.qr, r.slots[Int($0.epoch2)].lowerText!] }, texts)
    }

    func testRawAndMerkle() {
        let r = obj(v["raw"])
        XCTAssertEqual(H(bytes(r["bytes"])), hash(r["id"]))
        let m = obj(v["merkle"])
        let leaves = (m["leaves"] as! [String]).map { hash($0) }
        XCTAssertEqual(Merkle.root(leaves), hash(m["root"]))
        XCTAssertEqual(Merkle.root([leaves[0]]), hash(m["single_leaf_root"]))
        XCTAssertEqual(Merkle.proof(leaves, index: 3), (m["proof"] as! [String]).map { hash($0) })
        for n in 1..<20 {
            let l = (0..<n).map { H([UInt8($0)]) }
            for i in 0..<n {
                XCTAssertTrue(Merkle.verify(id: l[i], index: i, count: n, path: Merkle.proof(l, index: i), root: Merkle.root(l)))
                XCTAssertFalse(Merkle.verify(id: .zero, index: i, count: n, path: Merkle.proof(l, index: i), root: Merkle.root(l)))
            }
        }
    }

    func policy(_ any: Any?) -> Policy {
        let d = obj(any)
        var p = Policy(trusted: (d["trusted"] as! [String]).map { hash($0) }, minNotaries: d["min_notaries"] as! Int)
        p.maxWindowMs = UInt64(d["max_window_ms"] as! Int)
        p.maxReceiptAgeMs = UInt64(d["max_receipt_age_ms"] as! Int)
        p.minSlotMs = UInt32(d["min_slot_ms"] as! Int)
        p.minSegmentMs = UInt32(d["min_segment_ms"] as! Int)
        p.maxGapMs = UInt64(d["max_gap_ms"] as! Int)
        return p
    }

    func checkBundle(_ any: Any?) throws {
        let b = obj(any)
        let m = try Manifest(json: b["manifest"]!)
        let parts = b["parts"] as! [String: String]
        let p = policy(b["policy"])
        let report = Verifier.verify(m, policy: p) { parts[$0].flatMap(Hex.decode).map { Data($0) } }
        XCTAssertTrue(report.ok, "\(report.checks)")
        let want = obj(b["report"])
        for (k, x) in report.json {
            XCTAssertEqual((x as! NSObject), want[k] as? NSObject, k)
        }
        XCTAssertEqual(Set(report.json.keys), Set(want.keys))
        if let bare = b["checks_without_parts"] {
            let r = Verifier.verify(m, policy: p) { _ in nil }
            XCTAssertEqual(Report.json(r.checks) as NSArray, bare as! NSArray)
        }
        // changed media and a changed manifest are both refused
        XCTAssertEqual(Verifier.verify(m, policy: p) { parts[$0].flatMap(Hex.decode).map { Data($0 + [0]) } }.failed, ["parts"])
        var cut = m
        cut.blocks.removeAll { $0.block.isKind(.receipt) && $0.block.author == p.trusted[0] }
        XCTAssertTrue(Verifier.verify(cut, policy: p) { _ in nil }.failed.contains("receipts.coverage"))
    }

    func testActions() throws {
        let c = obj(v["actions"])
        XCTAssertEqual(Pattern.actions, c["names"] as? [String])
        XCTAssertEqual(Int(Pattern.actionMs), c["action_ms"] as? Int)
        for x in c["of_seeds"] as! [Any] { XCTAssertEqual(Pattern.action(hash(obj(x)["seed"])), obj(x)["index"] as? Int) }
        XCTAssertTrue(Pattern.asks(0, slotMs: 16) && Pattern.asks(188, slotMs: 16) && !Pattern.asks(187, slotMs: 16))
    }

    func testOutage() throws {
        let c = obj(v["outage"])
        let b = obj(c["bundle"])
        let m = try Manifest(json: b["manifest"]!)
        let parts = b["parts"] as! [String: String]
        for (gap, want) in [(0, c["checks_with_max_gap_ms_0"]), (4000, c["checks_with_max_gap_ms_4000"]), (5000, obj(b["report"])["checks"])] {
            var p = policy(b["policy"])
            p.maxGapMs = UInt64(gap)
            let r = Verifier.verify(m, policy: p) { parts[$0].flatMap(Hex.decode).map { Data($0) } }
            XCTAssertEqual(Report.json(r.checks) as NSArray, want as! NSArray, "max gap \(gap)")
            if gap == 5000 {
                XCTAssertTrue(r.ok)
                XCTAssertEqual(r.json as NSDictionary, obj(b["report"]) as NSDictionary)
            }
        }
    }

    // A bundle that carries its notaries' logs is judged as in Rust, whole or changed, and written as it was read.
    func testEvidence() throws {
        let c = obj(v["evidence"])
        let m = try Manifest(json: c["manifest"]!)
        let p = policy(obj(v["bundle"])["policy"])
        func said(_ m: Manifest) -> NSDictionary {
            let r = Verifier.verify(m, policy: p) { _ in nil }
            return ["checks": Report.json(r.checks.filter { $0.name.hasPrefix("evidence.") }), "evidence": r.evidence.json]
        }
        XCTAssertEqual(said(m), obj(c["report"]) as NSDictionary)
        var moved = m, short = m
        moved.evidence!.received[1].entry = m.evidence!.received[0].entry
        XCTAssertEqual(said(moved), obj(c["another_entry"]) as NSDictionary)
        short.evidence!.received.removeLast()
        XCTAssertEqual(said(short), obj(c["one_place_missing"]) as NSDictionary)

        var twice = m, alone = m
        var other = m.evidence!.received[0]
        other.index ^= 1
        twice.evidence!.received.insert(other, at: 0)
        XCTAssertEqual(said(twice), obj(c["first_place_said_twice"]) as NSDictionary)
        alone.evidence!.ticks.removeAll { $0.block.author == p.trusted[1] && !$0.block.links(Rel.tick).isEmpty }
        XCTAssertEqual(said(alone), obj(c["second_notary_links_nothing"]) as NSDictionary)

        let again = try JSONSerialization.jsonObject(with: m.encoded())
        XCTAssertEqual(obj(obj(again)["evidence"]) as NSDictionary, obj(obj(c["manifest"])["evidence"]) as NSDictionary)

        // put together from the logs, it is what Rust put together
        let logs = p.trusted.map { key -> NotaryLog in
            let ticks = (m.blocks + m.evidence!.ticks).filter { $0.block.isKind(.tick) && $0.block.author == key }
            let mine = m.evidence!.received.filter { $0.notary == key }
            let leaves = Dictionary(grouping: mine, by: \.tick).mapValues { $0.sorted { $0.index < $1.index }.map(\.receipt) }
            return NotaryLog(notary: key, ticks: Dictionary(uniqueKeysWithValues: ticks.map { ($0.block.seq, $0) }), leaves: leaves)
        }
        let made = Evidence.gather(m, trusted: p.trusted, logs, others: [], beacons: [:], every: 1)
        XCTAssertEqual(made.received, m.evidence!.received)
        XCTAssertEqual(Set(made.ticks.map(\.id)), Set(m.evidence!.ticks.map(\.id)))
    }

    // Few receipts, drawn afterwards: the same ones as in Rust.
    func testDrawn() throws {
        let c = obj(obj(v["evidence"])["drawn"])
        let m = try Manifest(json: c["manifest"]!), p = policy(obj(v["bundle"])["policy"])
        func said(_ m: Manifest) -> NSDictionary {
            let r = Verifier.verify(m, policy: p) { _ in nil }
            return ["checks": Report.json(r.checks.filter { $0.name.hasPrefix("evidence.") }), "evidence": r.evidence.json]
        }
        XCTAssertEqual(said(m), obj(c["report"]) as NSDictionary)
        var fewer = m, short = m
        fewer.evidence!.every = 5
        XCTAssertEqual(said(fewer), obj(c["one_in_five"]) as NSDictionary)
        short.evidence!.received.remove(at: 2)
        XCTAssertEqual(said(short), obj(c["one_place_missing"]) as NSDictionary)
        let draw = Draw(m, p.trusted)
        let ticks = Dictionary((m.blocks + m.evidence!.ticks).filter { $0.block.isKind(.tick) }.map { ("\($0.block.author.hex) \($0.block.seq)", $0.id) }, uniquingKeysWith: { a, _ in a })
        let ids = draw.deciding.compactMap { ticks["\($0.notary.hex) \($0.tick)"] }
        XCTAssertEqual(Set(draw.shown(4, ids).map(\.id)), Set(m.evidence!.received.map(\.receipt)))
        XCTAssertEqual(draw.every, 4)

        let part = obj(c["second_notary_late_and_early_gone"])
        let late = try Manifest(json: part["manifest"]!)
        XCTAssertEqual(said(late), obj(part["report"]) as NSDictionary)
        let logs = p.trusted.map { key -> NotaryLog in
            let ticks = (late.blocks + late.evidence!.ticks).filter { $0.block.isKind(.tick) && $0.block.author == key }
            return NotaryLog(notary: key, ticks: Dictionary(ticks.map { ($0.block.seq, $0) }, uniquingKeysWith: { a, _ in a }), leaves: [:])
        }
        let made = Evidence.gather(late, trusted: p.trusted, logs, others: [], beacons: [:], every: 4)
        XCTAssertEqual(Set(made.ticks.map(\.id)), Set(late.evidence!.ticks.map(\.id)))
    }

    // Collecting again loses nothing that was right, and keeps nothing that was wrong.
    func testMerged() throws {
        let m = try Manifest(json: obj(obj(v["evidence"])["drawn"])["manifest"]!), e = m.evidence!
        var old = e, new = e
        old.received = Array(e.received.prefix(9))
        old.received[0].index ^= 1
        new.received = Array(e.received.dropFirst(8))
        old.ticks = Array(e.ticks.prefix(e.ticks.count / 2))
        new.ticks = Array(e.ticks.dropFirst(e.ticks.count / 2))
        let made = Evidence.merged(m, new, old)
        // whichever of the two is wrong
        var bad = e
        bad.received[2].path = []
        bad.ticks[0] = Signed(bad.ticks[0].block, sig: bad.ticks[1].sig)
        for (a, b) in [(bad, e), (e, bad)] {
            let both = Evidence.merged(m, a, b)
            XCTAssertEqual(Set(both.received.map(\.receipt)), Set(e.received.map(\.receipt)))
            XCTAssertFalse(both.received.contains { $0.receipt == e.received[2].receipt && $0.path != e.received[2].path })
            XCTAssertEqual(Set(both.ticks.map(\.id)), Set(e.ticks.map(\.id)))
            XCTAssertTrue(both.ticks.allSatisfy { $0.problem() == nil })
        }
        XCTAssertEqual(Set(made.received.map(\.receipt)), Set(e.received.dropFirst().map(\.receipt)))
        XCTAssertEqual(Set(made.ticks.map(\.id)), Set(e.ticks.map(\.id)))
    }

    func testAfterAGap() throws {
        let c = obj(obj(v["outage"])["after_a_gap"])
        let r = Verifier.verify(try Manifest(json: c["manifest"]!), policy: policy(c["policy"])) { _ in nil }
        XCTAssertEqual(Report.json(r.checks) as NSArray, c["checks"] as! NSArray)
        XCTAssertEqual(r.failed, ["slots.cadence"])
    }

    func testTimesMayBeAnything() {
        XCTAssertEqual(apart(5, 3), 2)
        XCTAssertEqual(apart(3, 5), -2)
        XCTAssertEqual(apart(.max, 0), .max)
        XCTAssertEqual(apart(0, .max), .min)
        XCTAssertEqual(apart(1 << 63, 0), .max)
        XCTAssertEqual(apart(0, 1 << 63), .min)
    }

    func testTimestamps() throws {
        let c = obj(v["timestamps"])
        let tick = try checkEntry(c["tick"]), beacon = try checkEntry(c["beacon"]), next = try checkEntry(c["next_tick"])
        let d = beacon.block.beaconData!
        let stamp = try XCTUnwrap(Timestamp.read(d.source, d.value))
        XCTAssertEqual(stamp, .init(covers: tick.id.bytes, timeMs: beacon.block.seq))
        XCTAssertEqual(next.block.links(Rel.beacon), [beacon.id])
        // counted in a recording whether or not a tick in it links it
        var m = try Manifest(json: obj(v["bundle"])["manifest"]!)
        m.blocks.append(beacon)
        let read = Verifier.verify(m, policy: policy(obj(v["bundle"])["policy"])) { _ in nil }.checks.first { $0.name == "beacons.timestamps" }
        XCTAssertEqual(read?.detail, "1 read, service time 250..250 ms after the notary's for 1; 0 pending attestations not read; signatures not verified")
        var bare = beacon.block
        bare.links = []
        XCTAssertNotNil(bare.problem())
        var linked = Block.beacon(source: "bitcoin", seq: 1, value: [0])
        linked.links = [Link(Rel.tick, tick.id)]
        XCTAssertNotNil(linked.problem())
        // hostile input is refused, never a crash
        for n in d.value.indices { XCTAssertThrowsError(try Timestamp.read("rfc3161/x", Array(d.value[..<n]))) }
        // real answers, kept with the Rust tests
        let fixtures = path("notary/crates/alethes-core/tests/fixtures")
        let request = try Data(contentsOf: fixtures.appendingPathComponent("rough.req"))
        let response = try Data(contentsOf: fixtures.appendingPathComponent("rough.resp"))
        let digest = Hex.decode(try String(contentsOf: fixtures.appendingPathComponent("digest.hex"), encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines))!
        let exchange = [UInt8](request + response)
        XCTAssertEqual(try Timestamp.read("roughtime/x", exchange), .init(covers: digest, timeMs: 1_797_949_033_000))
        for n in stride(from: 0, to: exchange.count, by: 7) { XCTAssertThrowsError(try Timestamp.read("roughtime/x", Array(exchange[..<n]))) }
        XCTAssertNil(try Timestamp.read("ots/x", [1, 2]))
    }

    func testBundle() throws { try checkBundle(v["bundle"]) }
}

final class FieldTests: XCTestCase {
    func testVectors() throws {
        let v = try JSONSerialization.jsonObject(with: Data(contentsOf: path("notary/vectors/field.json"))) as! [String: Any]
        for c in v["cases"] as! [[String: Any]] {
            let seed = Hash32(hex: c["seed"] as! String)!
            let f = Field(seed: seed, colourSeed: seed)
            var packed = [UInt8](repeating: 0, count: (f.left.count + 7) / 8)
            for (i, b) in f.left.enumerated() where b { packed[i / 8] |= 0x80 >> UInt8(i % 8) }
            XCTAssertEqual(H(packed).hex, c["left_sha256"] as! String)
            XCTAssertEqual(f.colours.map(Int.init), c["colours"] as! [Int])
            let px = f.pixels()
            XCTAssertEqual(px.count, 240 * 135)
            for i in stride(from: 0, to: px.count, by: 2) { XCTAssertTrue((px[i] == 0xFF00_0000) != (px[i + 1] == 0xFF00_0000)) }
        }
    }
}
