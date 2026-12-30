import CryptoKit
import Foundation

// Answers from public timestamp services, as carried in beacon blocks. What is read here is what
// a token says: the hash it covers and the service's time. No signature is verified.
enum Timestamp {
    struct Stamp: Equatable {
        let covers: [UInt8]
        let timeMs: UInt64
    }

    static func isService(_ source: String) -> Bool { ["rfc3161/", "roughtime/", "ots/"].contains { source.hasPrefix($0) } }

    // nil for a kind that says nothing readable without the service: an OpenTimestamps attestation.
    static func read(_ source: String, _ value: [UInt8]) throws -> Stamp? {
        if source.hasPrefix("rfc3161/") {
            guard let s = rfc3161(value[...]) else { throw ProtoError("not a timestamp token that can be read") }
            return s
        }
        if source.hasPrefix("roughtime/") {
            guard let s = roughtime(value[...]) else { throw ProtoError("not a Roughtime exchange that can be read") }
            return s
        }
        if source.hasPrefix("ots/") { return nil }
        throw ProtoError("not a timestamp service")
    }

    typealias Bytes = ArraySlice<UInt8>

    // MARK: RFC 3161, DER

    // one element: its content and what follows it
    private static func element(_ b: Bytes, _ tag: UInt8) -> (Bytes, Bytes)? {
        guard b.count >= 2, b.first == tag else { return nil }
        let first = b[b.startIndex + 1]
        var rest = b.dropFirst(2)
        var len = Int(first)
        if first >= 0x80 {
            // indefinite lengths are not DER, and nothing here is over 4 GiB
            let n = Int(first & 0x7f)
            guard n > 0, n <= 4, rest.count >= n else { return nil }
            len = rest.prefix(n).reduce(0) { $0 << 8 | Int($1) }
            rest = rest.dropFirst(n)
        }
        return rest.count >= len ? (rest.prefix(len), rest.dropFirst(len)) : nil
    }

    private static let signedData: [UInt8] = [0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x07, 0x02]
    private static let tstInfo: [UInt8] = [0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x09, 0x10, 0x01, 0x04]

    private static func rfc3161(_ token: Bytes) -> Stamp? {
        guard let (contentInfo, _) = element(token, 0x30), let (type, a) = element(contentInfo, 0x06), Array(type) == signedData,
              let (wrapped, _) = element(a, 0xa0), let (signed, _) = element(wrapped, 0x30), let (_, b) = element(signed, 0x02),
              let (_, c) = element(b, 0x31), let (encap, _) = element(c, 0x30), let (inner, d) = element(encap, 0x06), Array(inner) == tstInfo,
              let (explicit, _) = element(d, 0xa0), let (octets, _) = element(explicit, 0x04), let (info, _) = element(octets, 0x30),
              let (_, e) = element(info, 0x02), let (_, f) = element(e, 0x06), let (imprint, g) = element(f, 0x30),
              let (_, hashed) = element(imprint, 0x30), let (covers, _) = element(hashed, 0x04), let (_, h) = element(g, 0x02),
              let (time, _) = element(h, 0x18), let ms = generalizedTime(Array(time)) else { return nil }
        return Stamp(covers: Array(covers), timeMs: ms)
    }

    // "YYYYMMDDHHMMSS[.f...]Z" as milliseconds since 1970
    static func generalizedTime(_ text: [UInt8]) -> UInt64? {
        guard text.last == UInt8(ascii: "Z") else { return nil }
        let parts = text.dropLast().split(separator: UInt8(ascii: "."), maxSplits: 1, omittingEmptySubsequences: false)
        let whole = Array(parts[0])
        let digit = { (c: UInt8) in c >= 48 && c <= 57 }
        guard whole.count == 14, whole.allSatisfy(digit) else { return nil }
        func part(_ r: Range<Int>) -> Int { whole[r].reduce(0) { $0 * 10 + Int($1 - 48) } }
        let (y, m, d, hh, mm, ss) = (part(0..<4), part(4..<6), part(6..<8), part(8..<10), part(10..<12), part(12..<14))
        guard y >= 1970, (1...12).contains(m), (1...31).contains(d), hh <= 23, mm <= 59, ss <= 60 else { return nil }
        // days from civil, for the proleptic Gregorian calendar
        let adjusted = m <= 2 ? y - 1 : y
        let era = adjusted / 400, yoe = adjusted - era * 400
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + (153 * ((m + 9) % 12) + 2) / 5 + d - 1
        let days = era * 146_097 + doe - 719_468
        var ms = 0
        for (c, scale) in zip(parts.count > 1 ? Array(parts[1].prefix(3)) : [], [100, 10, 1]) {
            guard digit(c) else { return nil }
            ms += Int(c - 48) * scale
        }
        return days < 0 ? nil : UInt64((days * 86400 + hh * 3600 + mm * 60 + ss) * 1000 + ms)
    }

    // MARK: Roughtime

    private static func word(_ b: Bytes, _ at: Int) -> Int? {
        guard at >= 0, at + 4 <= b.count else { return nil }
        return (0..<4).reduce(0) { $0 | Int(b[b.startIndex + at + $1]) << (8 * $1) }
    }

    private static func unframe(_ b: Bytes) -> (Bytes, Bytes)? {
        guard b.prefix(8).elementsEqual("ROUGHTIM".utf8), let n = word(b, 8), b.count >= 12 + n else { return nil }
        return (b.dropFirst(12).prefix(n), b.dropFirst(12 + n))
    }

    private static func field(_ m: Bytes, _ tag: String) -> Bytes? {
        guard let n = word(m, 0), n > 0, n <= 64, m.count >= 8 * n,
              let i = (0..<n).first(where: { m.dropFirst(4 * n + 4 * $0).prefix(4).elementsEqual(tag.utf8) }) else { return nil }
        let from = i == 0 ? 0 : word(m, 4 * i)
        let to = i + 1 == n ? m.count - 8 * n : word(m, 4 * (i + 1))
        guard let from, let to, from <= to, 8 * n + to <= m.count else { return nil }
        return m.dropFirst(8 * n + from).prefix(to - from)
    }

    private static func sha512Half(_ parts: [Bytes]) -> Bytes {
        var h = SHA512()
        for p in parts { h.update(data: Array(p)) }
        return Array(h.finalize())[..<32]
    }

    // The request as sent, then the response. The nonce counts only if it leads to the signed root.
    private static func roughtime(_ exchange: Bytes) -> Stamp? {
        guard let (request, rest) = unframe(exchange), let (response, after) = unframe(rest), after.isEmpty,
              let nonce = field(request, "NONC"), let signed = field(response, "SREP"), let root = field(signed, "ROOT"),
              let path = field(response, "PATH"), let indexField = field(response, "INDX"), indexField.count == 4, let index = word(indexField, 0),
              path.count % 32 == 0, path.count <= 32 * 32, let midpoint = field(signed, "MIDP"), midpoint.count == 8 else { return nil }
        // drafts differ on which side a sibling goes; either way the nonce is bound to the root
        let leads = [false, true].contains { flip in
            var hash = sha512Half([[0], nonce])
            for level in 0..<path.count / 32 {
                let node = path.dropFirst(32 * level).prefix(32)
                hash = (index >> level & 1 == 1) != flip ? sha512Half([[1], node, hash]) : sha512Half([[1], hash, node])
            }
            return hash.elementsEqual(root)
        }
        let seconds = midpoint.reversed().reduce(UInt64(0)) { $0 << 8 | UInt64($1) }
        let (ms, over) = seconds.multipliedReportingOverflow(by: 1000)
        return leads ? Stamp(covers: Array(nonce), timeMs: over ? .max : ms) : nil
    }
}
