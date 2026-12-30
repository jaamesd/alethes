import CryptoKit
import Foundation

public struct Enc {
    public var bytes: [UInt8] = []

    public init() {}

    public mutating func u8(_ v: UInt8) {
        bytes.append(v)
    }

    public mutating func u32(_ v: UInt32) {
        withUnsafeBytes(of: v.bigEndian) { bytes.append(contentsOf: $0) }
    }

    public mutating func u64(_ v: UInt64) {
        withUnsafeBytes(of: v.bigEndian) { bytes.append(contentsOf: $0) }
    }

    public mutating func b32(_ v: Hash32) {
        bytes.append(contentsOf: v.bytes)
    }

    public mutating func bytes(_ v: [UInt8]) {
        u32(UInt32(v.count))
        bytes.append(contentsOf: v)
    }

    // length is the UTF-8 byte count, not the character count
    public mutating func str(_ v: String) {
        bytes(Array(v.utf8))
    }

    public mutating func list<T: Canon>(_ v: [T]) {
        u32(UInt32(v.count))
        for item in v {
            item.enc(&self)
        }
    }
}

public protocol Canon {
    func enc(_ e: inout Enc)
}

public extension Canon {
    var canon: [UInt8] {
        var e = Enc()
        enc(&e)
        return e.bytes
    }
}

extension Hash32: Canon {
    public func enc(_ e: inout Enc) {
        e.b32(self)
    }
}

public func H<D: DataProtocol>(_ data: D) -> Hash32 {
    Hash32(unchecked: Array(SHA256.hash(data: data)))
}

public func DH(_ tag: String, _ body: [UInt8]) -> Hash32 {
    var h = SHA256()
    h.update(data: Array(tag.utf8))
    h.update(data: [UInt8(0)])
    h.update(data: body)
    return Hash32(unchecked: Array(h.finalize()))
}

public protocol AlethesObject: Canon, Codable {
    static var tag: String { get }
}

public extension AlethesObject {
    var id: Hash32 { DH(Self.tag, canon) }
}

public struct Keypair: Sendable {
    private let key: Curve25519.Signing.PrivateKey

    public init() {
        key = Curve25519.Signing.PrivateKey()
    }

    public init?(seed: [UInt8]) {
        guard let k = try? Curve25519.Signing.PrivateKey(rawRepresentation: Data(seed)) else { return nil }
        key = k
    }

    public var seed: [UInt8] { Array(key.rawRepresentation) }
    public var publicKey: Hash32 { Hash32(unchecked: Array(key.publicKey.rawRepresentation)) }

    // CryptoKit signatures are randomised: compare by verifying, never by bytes
    public func sign(id: Hash32) -> Sig {
        let s = (try? key.signature(for: Data(id.bytes))) ?? Data(count: 64)
        return Sig(s)!
    }
}

public func verifySig(pk: Hash32, id: Hash32, sig: Sig) -> Bool {
    guard let key = try? Curve25519.Signing.PublicKey(rawRepresentation: Data(pk.bytes)) else { return false }
    return key.isValidSignature(Data(sig.bytes), for: Data(id.bytes))
}

public struct Signed<T: AlethesObject>: Codable {
    public var body: T
    public var sig: Sig

    public init(body: T, sig: Sig) {
        self.body = body
        self.sig = sig
    }

    public init(signing body: T, with key: Keypair) {
        self.body = body
        sig = key.sign(id: body.id)
    }

    public var id: Hash32 { body.id }

    public func verify(_ pk: Hash32) -> Bool {
        verifySig(pk: pk, id: body.id, sig: sig)
    }
}

extension Signed: Sendable where T: Sendable {}
