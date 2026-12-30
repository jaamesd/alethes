import Foundation

public enum Hex {
    private static let digits = Array("0123456789abcdef".utf8)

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

public struct Hash32: Hashable, Comparable, Codable, Sendable, CustomStringConvertible {
    public let bytes: [UInt8]

    public static let zero = Hash32(unchecked: [UInt8](repeating: 0, count: 32))

    init(unchecked: [UInt8]) {
        bytes = unchecked
    }

    public init?<S: Sequence>(_ bytes: S) where S.Element == UInt8 {
        let b = Array(bytes)
        guard b.count == 32 else { return nil }
        self.bytes = b
    }

    public init?(hex: String) {
        guard let b = Hex.decode(hex), b.count == 32 else { return nil }
        bytes = b
    }

    public static func random() -> Hash32 {
        var g = SystemRandomNumberGenerator()
        return Hash32(unchecked: (0..<32).map { _ in UInt8.random(in: 0...255, using: &g) })
    }

    public var hex: String { Hex.encode(bytes) }
    public var short: String { Hex.encode(bytes[..<4]) }
    public var data: Data { Data(bytes) }
    public var description: String { hex }
    public var isZero: Bool { self == .zero }

    public static func < (a: Hash32, b: Hash32) -> Bool {
        a.bytes.lexicographicallyPrecedes(b.bytes)
    }

    public init(from decoder: Decoder) throws {
        let s = try decoder.singleValueContainer().decode(String.self)
        guard let v = Hash32(hex: s) else {
            throw DecodingError.dataCorrupted(.init(codingPath: decoder.codingPath, debugDescription: "bad hex length"))
        }
        self = v
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.singleValueContainer()
        try c.encode(hex)
    }
}

public struct Sig: Hashable, Codable, Sendable {
    public let bytes: [UInt8]

    public init?<S: Sequence>(_ bytes: S) where S.Element == UInt8 {
        let b = Array(bytes)
        guard b.count == 64 else { return nil }
        self.bytes = b
    }

    public init?(hex: String) {
        guard let b = Hex.decode(hex), b.count == 64 else { return nil }
        bytes = b
    }

    public var hex: String { Hex.encode(bytes) }

    public init(from decoder: Decoder) throws {
        let s = try decoder.singleValueContainer().decode(String.self)
        guard let v = Sig(hex: s) else {
            throw DecodingError.dataCorrupted(.init(codingPath: decoder.codingPath, debugDescription: "bad hex length"))
        }
        self = v
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.singleValueContainer()
        try c.encode(hex)
    }
}

public struct HexBytes: Hashable, Codable, Sendable {
    public var bytes: [UInt8]

    public init(_ bytes: [UInt8]) {
        self.bytes = bytes
    }

    public var hex: String { Hex.encode(bytes) }

    public init(from decoder: Decoder) throws {
        let s = try decoder.singleValueContainer().decode(String.self)
        guard let v = Hex.decode(s) else {
            throw DecodingError.dataCorrupted(.init(codingPath: decoder.codingPath, debugDescription: "bad hex"))
        }
        bytes = v
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.singleValueContainer()
        try c.encode(hex)
    }
}

public enum AlethesJSON {
    public static func encoder(pretty: Bool = false) -> JSONEncoder {
        let e = JSONEncoder()
        e.outputFormatting = pretty ? [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes] : [.sortedKeys, .withoutEscapingSlashes]
        return e
    }

    public static func encode<T: Encodable>(_ v: T, pretty: Bool = false) throws -> Data {
        try encoder(pretty: pretty).encode(v)
    }

    public static func decode<T: Decodable>(_ type: T.Type, from data: Data) throws -> T {
        try JSONDecoder().decode(type, from: data)
    }
}

public func nowMs() -> UInt64 {
    UInt64(max(0, Date().timeIntervalSince1970 * 1000))
}

// NSLock's own methods are flagged in async functions; none of the critical sections here suspend.
public final class Lock: @unchecked Sendable {
    private let l = NSLock()

    public init() {}

    public func lock() {
        l.lock()
    }

    public func unlock() {
        l.unlock()
    }

    public func sync<T>(_ body: () throws -> T) rethrows -> T {
        l.lock()
        defer { l.unlock() }
        return try body()
    }
}
