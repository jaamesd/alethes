import CryptoKit
import Foundation

public enum Hex {
    static let digits = Array("0123456789abcdef".utf8)

    public static func encode<S: Sequence>(_ bytes: S) -> String where S.Element == UInt8 {
        var out = [UInt8]()
        out.reserveCapacity(bytes.underestimatedCount * 2)
        for b in bytes {
            out.append(digits[Int(b >> 4)])
            out.append(digits[Int(b & 15)])
        }
        return String(decoding: out, as: UTF8.self)
    }

    public static func decode(_ s: String) -> [UInt8]? {
        let u = Array(s.utf8)
        guard u.count % 2 == 0 else { return nil }
        var out = [UInt8]()
        out.reserveCapacity(u.count / 2)
        for i in stride(from: 0, to: u.count, by: 2) {
            guard let hi = nibble(u[i]), let lo = nibble(u[i + 1]) else { return nil }
            out.append(hi << 4 | lo)
        }
        return out
    }

    private static func nibble(_ c: UInt8) -> UInt8? {
        switch c {
        case 48...57: return c - 48
        case 97...102: return c - 87
        case 65...70: return c - 55
        default: return nil
        }
    }
}

// Four big-endian words, so ids compare, hash and copy without touching the heap.
public struct Hash32: Hashable, Comparable, Sendable, CustomStringConvertible {
    let w0, w1, w2, w3: UInt64

    public static let zero = Hash32(w0: 0, w1: 0, w2: 0, w3: 0)

    init(w0: UInt64, w1: UInt64, w2: UInt64, w3: UInt64) {
        self.w0 = w0
        self.w1 = w1
        self.w2 = w2
        self.w3 = w3
    }

    init(raw p: UnsafeRawBufferPointer) {
        precondition(p.count == 32)
        func word(_ i: Int) -> UInt64 { UInt64(bigEndian: p.loadUnaligned(fromByteOffset: i * 8, as: UInt64.self)) }
        self.init(w0: word(0), w1: word(1), w2: word(2), w3: word(3))
    }

    init(_ digest: SHA256.Digest) {
        self = digest.withUnsafeBytes { Hash32(raw: $0) }
    }

    public init?<S: Sequence>(_ bytes: S) where S.Element == UInt8 {
        let b = Array(bytes)
        guard b.count == 32 else { return nil }
        self = b.withUnsafeBytes { Hash32(raw: $0) }
    }

    public init?(hex: String) {
        guard hex.utf8.count == 64, let b = Hex.decode(hex) else { return nil }
        self.init(b)
    }

    public static func random() -> Hash32 {
        var g = SystemRandomNumberGenerator()
        return Hash32(w0: g.next(), w1: g.next(), w2: g.next(), w3: g.next())
    }

    public var bytes: [UInt8] {
        var out = [UInt8]()
        out.reserveCapacity(32)
        append(to: &out)
        return out
    }

    func append(to out: inout [UInt8]) {
        withUnsafeBytes(of: (w0.bigEndian, w1.bigEndian, w2.bigEndian, w3.bigEndian)) { out.append(contentsOf: $0) }
    }

    public subscript(_ i: Int) -> UInt8 {
        let w = i < 8 ? w0 : i < 16 ? w1 : i < 24 ? w2 : w3
        return UInt8(truncatingIfNeeded: w >> UInt64(56 - 8 * (i % 8)))
    }

    public var hex: String { Hex.encode(bytes) }
    public var short: String { Hex.encode(bytes[..<4]) }
    public var data: Data { Data(bytes) }
    public var description: String { hex }

    public static func < (a: Hash32, b: Hash32) -> Bool {
        (a.w0, a.w1, a.w2, a.w3) < (b.w0, b.w1, b.w2, b.w3)
    }
}

public struct Sig: Hashable, Sendable {
    public let bytes: [UInt8]

    public init?<S: Sequence>(_ bytes: S) where S.Element == UInt8 {
        let b = Array(bytes)
        guard b.count == 64 else { return nil }
        self.bytes = b
    }

    public init?(hex: String) {
        guard let b = Hex.decode(hex) else { return nil }
        self.init(b)
    }

    public var hex: String { Hex.encode(bytes) }
}

public struct Enc {
    public var bytes: [UInt8] = []

    public init(capacity: Int = 0) {
        bytes.reserveCapacity(capacity)
    }

    public mutating func u8(_ v: UInt8) { bytes.append(v) }
    public mutating func u32(_ v: UInt32) { withUnsafeBytes(of: v.bigEndian) { bytes.append(contentsOf: $0) } }
    public mutating func u64(_ v: UInt64) { withUnsafeBytes(of: v.bigEndian) { bytes.append(contentsOf: $0) } }
    public mutating func b32(_ v: Hash32) { v.append(to: &bytes) }

    public mutating func bytes(_ v: [UInt8]) {
        u32(UInt32(v.count))
        bytes.append(contentsOf: v)
    }

    public mutating func str(_ v: String) { bytes(Array(v.utf8)) }

    public mutating func links(_ v: [Link]) {
        u32(UInt32(v.count))
        for l in v {
            u8(l.rel)
            b32(l.id)
            u64(l.len)
        }
    }
}

public struct Dec {
    private let b: [UInt8]
    private var at = 0

    public init(_ bytes: [UInt8]) { b = bytes }

    public var left: Int { b.count - at }

    private mutating func take(_ n: Int) -> ArraySlice<UInt8>? {
        guard n >= 0, left >= n else { return nil }
        defer { at += n }
        return b[at..<at + n]
    }

    public mutating func u8() -> UInt8? { take(1)?.first }
    public mutating func u32() -> UInt32? { take(4)?.reduce(0) { $0 << 8 | UInt32($1) } }
    public mutating func u64() -> UInt64? { take(8)?.reduce(0) { $0 << 8 | UInt64($1) } }
    public mutating func b32() -> Hash32? { take(32).flatMap { Hash32($0) } }

    public mutating func bytes() -> [UInt8]? {
        guard let n = u32() else { return nil }
        return take(Int(n)).map(Array.init)
    }

    public mutating func str() -> String? { bytes().flatMap { String(validating: $0, as: UTF8.self) } }
}

extension String {
    // String(validating:as:) needs iOS 18
    init?(validating bytes: [UInt8], as: UTF8.Type) {
        let s = String(decoding: bytes, as: UTF8.self)
        guard Array(s.utf8) == bytes else { return nil }
        self = s
    }
}

public func H<D: DataProtocol>(_ data: D) -> Hash32 { Hash32(SHA256.hash(data: data)) }

public func DH(_ tag: String, _ body: [UInt8]) -> Hash32 {
    var h = SHA256()
    h.update(data: Array(tag.utf8))
    h.update(data: [UInt8(0)])
    h.update(data: body)
    return Hash32(h.finalize())
}

public struct Keypair: Sendable {
    private let key: Curve25519.Signing.PrivateKey
    public let publicKey: Hash32

    private init(_ k: Curve25519.Signing.PrivateKey) {
        key = k
        publicKey = Hash32(k.publicKey.rawRepresentation)!
    }

    public init() { self.init(Curve25519.Signing.PrivateKey()) }

    public init?(seed: [UInt8]) {
        guard let k = try? Curve25519.Signing.PrivateKey(rawRepresentation: seed) else { return nil }
        self.init(k)
    }

    // CryptoKit signatures are randomised: compare by verifying, never by bytes
    public func sign(_ id: Hash32) -> Sig {
        guard let s = try? key.signature(for: id.bytes), let sig = Sig(s) else { fatalError("Ed25519 signing failed") }
        return sig
    }
}

public func verifySig(_ pk: Hash32, _ id: Hash32, _ sig: Sig) -> Bool {
    guard let key = try? Curve25519.Signing.PublicKey(rawRepresentation: pk.bytes) else { return false }
    return key.isValidSignature(sig.bytes, for: id.bytes)
}

public func nowMs() -> UInt64 { UInt64(max(0, Date().timeIntervalSince1970 * 1000)) }
