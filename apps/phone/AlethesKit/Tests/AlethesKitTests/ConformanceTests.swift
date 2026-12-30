import Foundation
import Testing
@testable import AlethesKit

struct VectorObject<T: AlethesObject>: Decodable {
    let tag: String
    let body: T
    let canonical: String
    let id: Hash32
    let signer: Hash32
    let sig: Sig
}

struct Vectors: Decodable {
    struct Keys: Decodable {
        let witness_seed: String
        let witness_pk: Hash32
        let session_seed: String
        let session_pk: Hash32
    }

    struct Objects: Decodable {
        let tick0: VectorObject<Tick>
        let tick1: VectorObject<Tick>
        let open: VectorObject<SessionOpen>
        let receipt_open: VectorObject<Receipt>
        let commit: VectorObject<Commit>
        let close: VectorObject<SessionClose>
    }

    struct SlotVector: Decodable {
        let session: Hash32
        let slot: Slot
        let pattern: Pattern
    }

    struct MerkleVector: Decodable {
        let leaves: [Hash32]
        let root: Hash32
        let proof_index: Int
        let proof: [Hash32]
        let single_leaf_root: Hash32
    }

    let version: Int
    let keys: Keys
    let objects: Objects
    let slots: [SlotVector]
    let merkle: MerkleVector

    static func load() throws -> Vectors {
        var url = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        url.appendPathComponent("v1.json")
        return try JSONDecoder().decode(Vectors.self, from: Data(contentsOf: url))
    }
}

func check<T: AlethesObject>(_ name: String, _ v: VectorObject<T>) {
    #expect(T.tag == v.tag, "\(name) tag")
    #expect(Hex.encode(v.body.canon) == v.canonical, "\(name) canonical bytes")
    #expect(v.body.id == v.id, "\(name) id")
    #expect(verifySig(pk: v.signer, id: v.body.id, sig: v.sig), "\(name) signature")
    #expect(Signed(body: v.body, sig: v.sig).verify(v.signer), "\(name) signed wrapper")
    var bad = v.sig.bytes
    bad[0] ^= 1
    #expect(!verifySig(pk: v.signer, id: v.body.id, sig: Sig(bad)!), "\(name) corrupted signature must fail")
}

@Suite struct Conformance {
    let v: Vectors

    init() throws {
        v = try Vectors.load()
    }

    @Test func keysDeriveFromSeeds() throws {
        let wk = try #require(Keypair(seed: Hex.decode(v.keys.witness_seed)!))
        let sk = try #require(Keypair(seed: Hex.decode(v.keys.session_seed)!))
        #expect(wk.publicKey == v.keys.witness_pk)
        #expect(sk.publicKey == v.keys.session_pk)
    }

    @Test func objectsReproduceCanonicalBytesAndIds() {
        check("tick0", v.objects.tick0)
        check("tick1", v.objects.tick1)
        check("open", v.objects.open)
        check("receipt_open", v.objects.receipt_open)
        check("commit", v.objects.commit)
        check("close", v.objects.close)
        #expect(v.objects.open.signer == v.keys.session_pk)
        #expect(v.objects.tick0.signer == v.keys.witness_pk)
    }

    @Test func ownSignaturesVerifyAndDiffer() throws {
        let sk = try #require(Keypair(seed: Hex.decode(v.keys.session_seed)!))
        let open = Signed(signing: v.objects.open.body, with: sk)
        #expect(open.verify(v.keys.session_pk))
        #expect(!open.verify(v.keys.witness_pk))
        let commit = Signed(signing: v.objects.commit.body, with: sk)
        #expect(commit.verify(v.keys.session_pk))
    }

    @Test func jsonRoundTripKeepsIds() throws {
        let c = Signed(body: v.objects.commit.body, sig: v.objects.commit.sig)
        let entry = Entry.commit(c)
        let data = try AlethesJSON.encode(entry)
        let obj = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        #expect(obj["kind"] as? String == "commit")
        #expect(Set(obj.keys) == ["kind", "body", "sig"])
        let body = obj["body"] as! [String: Any]
        #expect(Set(body.keys) == ["session", "index", "prev", "t_start_ms", "t_end_ms", "parts", "slots"])
        #expect(body["t_end_ms"] as? UInt64 == 1_700_000_001_600)
        let back = try AlethesJSON.decode(Entry.self, from: data)
        #expect(back.id == v.objects.commit.id)

        let open = try AlethesJSON.encode(Signed(body: v.objects.open.body, sig: v.objects.open.sig))
        let o = (try JSONSerialization.jsonObject(with: open) as! [String: Any])["body"] as! [String: Any]
        #expect(Set(o.keys) == ["version", "session_pk", "mode", "emitters", "slot_ms", "segment_ms", "nonce", "client_time_ms", "device", "ticks"])
        #expect(o["device"] as? String == "vector-device/1 (ünïcode)")
        let tick = try AlethesJSON.encode(v.objects.tick1.body)
        let t = try JSONSerialization.jsonObject(with: tick) as! [String: Any]
        #expect(Set(t.keys) == ["witness", "seq", "time_ms", "prev", "entropy", "anchors", "root", "count"])
        let r = try JSONSerialization.jsonObject(with: AlethesJSON.encode(v.objects.receipt_open.body)) as! [String: Any]
        #expect(Set(r.keys) == ["witness", "entry", "recv_time_ms", "tick_seq", "tick_id"])
    }

    @Test func slotSeedsAndPatterns() {
        #expect(v.slots.count == 2)
        for s in v.slots {
            let p = Pattern(session: s.session, slot: s.slot)
            #expect(p.seed == s.pattern.seed)
            #expect(p == s.pattern)
            #expect(p.qr == s.pattern.qr && p.qr2 == s.pattern.qr2)
            #expect(p.qr.count == 24 && p.qr2.count == 24 && p.qr != p.qr2)
            // both symbols name the same session and slot
            #expect(p.qr.prefix(11) == p.qr2.prefix(11))
        }
        #expect(v.slots[0].pattern.qr2 == "U72NYIQAAAAOLDEA3LXXDCK4")
        #expect(v.slots[0].session == v.objects.open.id)
    }

    @Test func merkle() {
        let m = v.merkle
        #expect(Merkle.root(m.leaves) == m.root)
        #expect(Merkle.proof(m.leaves, index: m.proof_index) == m.proof)
        #expect(Merkle.root(Array(m.leaves[..<1])) == m.single_leaf_root)
        #expect(Merkle.verify(id: m.leaves[m.proof_index], index: m.proof_index, count: m.leaves.count, path: m.proof, root: m.root))
        #expect(!Merkle.verify(id: m.leaves[0], index: m.proof_index, count: m.leaves.count, path: m.proof, root: m.root))
        #expect(Merkle.root([]) == .zero)
        #expect(v.objects.tick1.body.root == Merkle.root([v.objects.receipt_open.id]))
    }

    @Test func merkleProofsForEverySize() {
        for n in 1..<20 {
            let leaves = (0..<n).map { H([UInt8($0)]) }
            let r = Merkle.root(leaves)
            for i in 0..<n {
                let p = Merkle.proof(leaves, index: i)
                #expect(Merkle.verify(id: leaves[i], index: i, count: n, path: p, root: r))
                #expect(!Merkle.verify(id: H(Array("x".utf8)), index: i, count: n, path: p, root: r))
            }
        }
    }

    @Test func vectorSessionVerifies() {
        let o = v.objects
        let m = Manifest(
            open: Signed(body: o.open.body, sig: o.open.sig),
            commits: [Signed(body: o.commit.body, sig: o.commit.sig)],
            close: Signed(body: o.close.body, sig: o.close.sig),
            receipts: [Signed(body: o.receipt_open.body, sig: o.receipt_open.sig)],
            ticks: [Signed(body: o.tick0.body, sig: o.tick0.sig), Signed(body: o.tick1.body, sig: o.tick1.sig)]
        )
        let r = Verifier.verify(m, partsDir: nil, policy: Policy(trusted: [v.keys.witness_pk]))
        let byName = Dictionary(uniqueKeysWithValues: r.checks.map { ($0.name, $0) })
        for name in ["open", "ticks", "receipts", "chain", "slots.ticks", "slots.receipts", "parts"] {
            #expect(byName[name]?.ok == true, "\(name): \(byName[name]?.detail ?? "missing")")
        }
        // the vector set has no receipt for the commit or the close
        #expect(byName["receipts.coverage"]?.ok == false)
        #expect(byName["timing.window"]?.ok == false)
        #expect(r.slots.map(\.qr) == v.slots.map(\.pattern.qr))
        #expect(r.slots.map(\.qr2) == v.slots.map(\.pattern.qr2))
        #expect(r.partsMissing == 3)
    }
}
