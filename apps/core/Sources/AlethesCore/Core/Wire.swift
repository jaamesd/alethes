import Foundation

// JSON transport. Encoding is written by hand because a commit is encoded on the live path;
// decoding is strict: unknown fields, bad hex and misordered links are errors, as in Rust.
public enum Wire {
    // MARK: encode

    static func append(_ s: String, to out: inout [UInt8]) { out.append(contentsOf: s.utf8) }

    static func hex(_ h: Hash32, to out: inout [UInt8]) {
        for w in [h.w0, h.w1, h.w2, h.w3] {
            for i in 0..<16 { out.append(Hex.digits[Int(truncatingIfNeeded: w >> UInt64(60 - 4 * i)) & 15]) }
        }
    }

    static func quoted(_ s: String) -> String {
        let d = (try? JSONSerialization.data(withJSONObject: s, options: [.fragmentsAllowed, .withoutEscapingSlashes])) ?? Data("\"\"".utf8)
        return String(decoding: d, as: UTF8.self)
    }

    public static func encode(_ s: Signed) -> [UInt8] {
        var o = [UInt8]()
        o.reserveCapacity(400 + 110 * s.block.links.count)
        encode(s, to: &o)
        return o
    }

    public static func encode(_ s: Signed, to o: inout [UInt8]) {
        let b = s.block
        append("{\"block\":{\"kind\":\"\(b.kindName)\",\"author\":\"", to: &o)
        hex(b.author, to: &o)
        append("\",\"seq\":\(b.seq),\"time_ms\":\(b.timeMs),\"links\":[", to: &o)
        for (i, l) in b.links.enumerated() {
            append(i == 0 ? "{\"rel\":\"" : ",{\"rel\":\"", to: &o)
            append(Rel.name(l.rel) ?? "unknown", to: &o)
            append("\",\"id\":\"", to: &o)
            hex(l.id, to: &o)
            append("\",\"len\":\(l.len)}", to: &o)
        }
        append("],\"data\":{", to: &o)
        if let d = b.beaconData {
            append("\"source\":\(quoted(d.source)),\"value\":\"\(Hex.encode(d.value))\"", to: &o)
        } else if let d = b.tickData {
            append("\"entropy\":\"\(d.entropy.hex)\",\"root\":\"\(d.root.hex)\",\"count\":\(d.count)", to: &o)
        } else if let d = b.openData {
            append("\"version\":\(d.version),\"mode\":\(d.mode),\"emitters\":\(d.emitters),\"slot_ms\":\(d.slotMs),\"segment_ms\":\(d.segmentMs),\"nonce\":\"\(d.nonce.hex)\",\"device\":\(quoted(d.device))", to: &o)
        } else if let t = b.tStartMs {
            append("\"t_start_ms\":\(t)", to: &o)
        } else if b.isKind(.receipt), !b.data.isEmpty {
            append("\"salt\":\"\(Hex.encode(b.data))\"", to: &o)
        }
        append("}}", to: &o)
        if let sig = s.sig { append(",\"sig\":\"\(sig.hex)\"", to: &o) }
        append("}", to: &o)
    }

    // MARK: decode

    struct Object {
        let d: [String: Any]

        init(_ any: Any?, fields: Set<String>, _ what: String) throws {
            guard let d = any as? [String: Any] else { throw ProtoError("\(what) is not an object") }
            if let extra = d.keys.first(where: { !fields.contains($0) }) { throw ProtoError("\(what) has an unknown field \(extra)") }
            self.d = d
        }

        func string(_ k: String) throws -> String {
            guard let s = d[k] as? String else { throw ProtoError("\(k) is not a string") }
            return s
        }

        func hash(_ k: String) throws -> Hash32 {
            guard let h = Hash32(hex: try string(k)) else { throw ProtoError("\(k) is not 32 bytes of hex") }
            return h
        }

        func int<T: FixedWidthInteger>(_ k: String, _: T.Type = T.self) throws -> T {
            guard let n = Wire.unsigned(d[k]), let v = T(exactly: n) else { throw ProtoError("\(k) is not an integer in range") }
            return v
        }
    }

    static func unsigned(_ any: Any?) -> UInt64? {
        guard let n = any as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID(), !CFNumberIsFloatType(n) else { return nil }
        // a negative number wraps in uint64Value and is caught by comparing back
        guard n.compare(NSNumber(value: n.uint64Value)) == .orderedSame else { return nil }
        return n.uint64Value
    }

    static func data(_ kind: Kind, _ any: Any?) throws -> [UInt8] {
        switch kind {
        case .beacon:
            let o = try Object(any, fields: ["source", "value"], "data")
            guard let value = Hex.decode(try o.string("value")) else { throw ProtoError("value is not hex") }
            return BeaconData(source: try o.string("source"), value: value).canon
        case .tick:
            let o = try Object(any, fields: ["entropy", "root", "count"], "data")
            return TickData(entropy: try o.hash("entropy"), root: try o.hash("root"), count: try o.int("count")).canon
        case .open:
            let o = try Object(any, fields: ["version", "mode", "emitters", "slot_ms", "segment_ms", "nonce", "device"], "data")
            return OpenData(version: try o.int("version"), mode: try o.int("mode"), emitters: try o.int("emitters"),
                            slotMs: try o.int("slot_ms"), segmentMs: try o.int("segment_ms"),
                            nonce: try o.hash("nonce"), device: try o.string("device")).canon
        case .commit:
            var e = Enc()
            e.u64(try Object(any, fields: ["t_start_ms"], "data").int("t_start_ms"))
            return e.bytes
        case .receipt:
            let o = try Object(any, fields: ["salt"], "data")
            return o.d["salt"] == nil ? [] : try o.hash("salt").bytes
        case .slot, .close:
            _ = try Object(any, fields: [], "data")
            return []
        }
    }

    // `any` comes from JSONSerialization.
    public static func signed(_ any: Any?) throws -> Signed {
        let top = try Object(any, fields: ["block", "sig"], "signed block")
        let o = try Object(top.d["block"], fields: ["kind", "author", "seq", "time_ms", "links", "data"], "block")
        guard let kind = Kind.byName[try o.string("kind")] else { throw ProtoError("unknown kind") }
        guard let list = o.d["links"] as? [Any] else { throw ProtoError("links is not a list") }
        let links = try list.map { item -> Link in
            let l = try Object(item, fields: ["rel", "id", "len"], "link")
            guard let rel = Rel.byName[try l.string("rel")] else { throw ProtoError("unknown link relation") }
            return Link(rel, try l.hash("id"), len: try l.int("len"))
        }
        let b = Block(unchecked: kind.rawValue, author: try o.hash("author"), seq: try o.int("seq"), timeMs: try o.int("time_ms"),
                      links: links, data: try data(kind, o.d["data"]))
        if let why = b.problem() { throw ProtoError(why) }
        var sig: Sig?
        if let s = top.d["sig"], !(s is NSNull) {
            guard let hex = s as? String, let v = Sig(hex: hex) else { throw ProtoError("sig is not 64 bytes of hex") }
            sig = v
        }
        return Signed(b, sig: sig)
    }

    public static func signed(json: Data) throws -> Signed { try signed(try JSONSerialization.jsonObject(with: json)) }
}

public struct Manifest: Sendable {
    public var version: UInt8
    // last block of the session chain
    public var head: Hash32
    public var blocks: [Signed]
    // raw block id (hex) to file name under `parts/`
    public var files: [String: String]
    // what the notaries would be asked for; nil until it has been fetched
    public var evidence: Evidence?

    public init(version: UInt8 = Proto.version, head: Hash32, blocks: [Signed], files: [String: String]) {
        self.version = version
        self.head = head
        self.blocks = blocks
        self.files = files
    }

    public init(json any: Any) throws {
        guard let d = any as? [String: Any], let files = d["files"] as? [String: String], let list = d["blocks"] as? [Any],
              let v = Wire.unsigned(d["version"]).flatMap({ UInt8(exactly: $0) }), let head = (d["head"] as? String).flatMap({ Hash32(hex: $0) })
        else { throw ProtoError("not a manifest") }
        self.init(version: v, head: head, blocks: try list.map(Wire.signed), files: files)
        if let e = d["evidence"], !(e is NSNull) { evidence = try Evidence(json: e) }
    }

    // Which version of the protocol the session follows; the oldest if that cannot be told.
    public var sessionVersion: UInt8 {
        let byId = Dictionary(blocks.map { ($0.id, $0.block) }, uniquingKeysWith: { $1 })
        var at: Hash32? = head
        for _ in 0...blocks.count {
            guard let b = at.flatMap({ byId[$0] }) else { break }
            if let o = b.openData { return o.version }
            at = b.link(Rel.prev)
        }
        return blocks.lazy.compactMap(\.block.openData).first?.version ?? Proto.oldestSession
    }

    // For what a receipt can name as its entry, the id of the block that was meant.
    public var told: [Hash32: Hash32] {
        let v = sessionVersion
        return Dictionary(blocks.filter(\.block.isSessionKind).map { ($0.block.told(v, id: $0.id), $0.id) }, uniquingKeysWith: { $1 })
    }

    public init(directory: URL) throws {
        try self.init(json: try JSONSerialization.jsonObject(with: Data(contentsOf: directory.appendingPathComponent("manifest.json"))))
    }

    public func encoded() -> Data {
        var o = [UInt8]()
        o.reserveCapacity(1024 * (blocks.count + 1))
        Wire.append("{\"version\":\(version),\"head\":\"\(head.hex)\",\"blocks\":[\n", to: &o)
        for (i, b) in blocks.enumerated() {
            if i > 0 { Wire.append(",\n", to: &o) }
            Wire.encode(b, to: &o)
        }
        Wire.append("\n],\"files\":{", to: &o)
        for (i, f) in files.sorted(by: { $0.value < $1.value }).enumerated() {
            Wire.append("\(i > 0 ? "," : "")\n\"\(f.key)\":\(Wire.quoted(f.value))", to: &o)
        }
        Wire.append("\n}", to: &o)
        if let evidence {
            Wire.append(",\"evidence\":", to: &o)
            evidence.encode(to: &o)
        }
        Wire.append("}\n", to: &o)
        return Data(o)
    }

    public func save(to directory: URL) throws {
        try FileManager.default.createDirectory(at: directory.appendingPathComponent("parts"), withIntermediateDirectories: true)
        try encoded().write(to: directory.appendingPathComponent("manifest.json"), options: .atomic)
    }
}
