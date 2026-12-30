import AlethesCore
import Foundation

struct Options {
    private var values: [String: [String]] = [:]
    private(set) var plain: [String] = []

    init(_ args: [String]) {
        var i = 0
        while i < args.count {
            if args[i].hasPrefix("--") {
                let hasValue = i + 1 < args.count && !args[i + 1].hasPrefix("--")
                values[String(args[i].dropFirst(2)), default: []].append(hasValue ? args[i + 1] : "")
                i += hasValue ? 2 : 1
            } else {
                plain.append(args[i])
                i += 1
            }
        }
    }

    func all(_ k: String) -> [String] { values[k] ?? [] }
    func has(_ k: String) -> Bool { values[k] != nil }
    func string(_ k: String, _ d: String) -> String { values[k]?.last ?? d }
    func number(_ k: String, _ d: Double) -> Double { values[k]?.last.flatMap(Double.init) ?? d }
}

func fail(_ m: String) -> Never {
    FileHandle.standardError.write(Data((m + "\n").utf8))
    exit(2)
}

func spread(_ v: [Double]) -> String {
    guard !v.isEmpty else { return "-" }
    let s = v.sorted()
    func at(_ q: Double) -> Double { s[min(s.count - 1, Int(q * Double(s.count)))] }
    return String(format: "%.2f / %.2f / %.2f / %.2f", s[0], at(0.5), at(0.95), s[s.count - 1])
}

let arguments = Array(CommandLine.arguments.dropFirst())
let options = Options(Array(arguments.dropFirst()))
switch arguments.first {
case "run": try await record(options)
case "verify": try await verify(options)
case "windows": try windows(options)
case "inspect": try await inspect(options)
case "encode": try await encodeOnly(options)
default: fail("""
usage:
  alethes-fast-client run --notary URL [--notary URL] --out DIR [--size WxH] [--fps N] [--hz N] [--cameras 1|2] [--size2 WxH]
                         [--seconds S] [--slot-ms N] [--segment-ms N] [--bitrate N] [--no-beacons] [--drain S]
                         [--plain | --low-latency] [--imu-batch-ms N] [--draw-lead-ms N]
  alethes-fast-client verify DIR [--notary URL | --trust HEX] [--min-notaries N] [--max-gap-ms N] [--online] [--json]
  alethes-fast-client windows DIR      forgery window per slot and per moment
  alethes-fast-client inspect DIR      compares the film of a synthetic bundle with its slots
  alethes-fast-client encode OUT       the encoder and file writer alone
""")
}
