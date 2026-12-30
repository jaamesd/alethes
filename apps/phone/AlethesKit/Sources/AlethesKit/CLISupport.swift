import Foundation

public struct Args {
    private var flags: [String: [String]] = [:]
    public private(set) var positional: [String] = []

    public init(_ argv: [String], switches: Set<String>) {
        var i = 1
        while i < argv.count {
            let a = argv[i]
            if a.hasPrefix("--") {
                let name = String(a.dropFirst(2))
                if switches.contains(name) {
                    flags[name, default: []].append("true")
                } else if i + 1 < argv.count {
                    flags[name, default: []].append(argv[i + 1])
                    i += 1
                }
            } else {
                positional.append(a)
            }
            i += 1
        }
    }

    public func all(_ name: String) -> [String] { flags[name] ?? [] }
    public func has(_ name: String) -> Bool { flags[name] != nil }
    public func string(_ name: String) -> String? { flags[name]?.last }
    public func int(_ name: String, _ fallback: Int) -> Int { flags[name]?.last.flatMap(Int.init) ?? fallback }
}

public extension Report {
    // Same layout as the reference CLI's report.
    var text: String {
        func pad(_ s: String, _ n: Int) -> String { s + String(repeating: " ", count: max(0, n - s.count)) }
        let bits = String(emitters, radix: 2)
        var out = "session \(session)  mode \(mode)  emitters 0b\(String(repeating: "0", count: max(0, 3 - bits.count)) + bits)\n"
        for c in checks {
            out += "  \(c.ok ? "ok  " : "FAIL") \(pad(c.name, 18)) \(c.detail)\n"
        }
        let windows = slots.compactMap(\.windowMs)
        if let lo = windows.min(), let hi = windows.max() {
            out += "  forgery window per slot: \(lo)..\(hi) ms over \(slots.count) slots, \(segments.count) segments\n"
        }
        out += ok ? "VERIFIED" : "REJECTED"
        return out
    }
}
