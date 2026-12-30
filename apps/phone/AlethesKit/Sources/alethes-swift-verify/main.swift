import AlethesKit
import Foundation

AlethesLog.mirrorToStderr = CommandLine.arguments.contains("--log")

// alethes-swift-verify <bundle_dir> [--witness URL]... [--trust HEX]... [--min-witnesses N]
//   [--max-window-ms N] [--max-receipt-lag N] [--min-slot-ms N] [--online] [--json]
let args = Args(CommandLine.arguments, switches: ["online", "json", "log"])
guard let path = args.positional.first else {
    FileHandle.standardError.write(Data("usage: alethes-swift-verify <bundle_dir> [--witness URL]... [--trust HEX]... [--online] [--json]\n".utf8))
    exit(2)
}

// same exit status as the reference tool: 1 for anything that is not a verified bundle
func fail(_ msg: String) -> Never {
    FileHandle.standardError.write(Data("error: \(msg)\n".utf8))
    exit(1)
}

var policy = Policy(
    minWitnesses: args.int("min-witnesses", 1),
    maxWindowMs: UInt64(args.int("max-window-ms", 5000)),
    maxReceiptLag: UInt32(args.int("max-receipt-lag", 3)),
    minSlotMs: UInt32(args.int("min-slot-ms", 400))
)
for t in args.all("trust") {
    guard let k = Hash32(hex: t) else { fail("--trust takes 64 hex characters") }
    policy.trusted.append(k)
}
var clients = [WitnessClient]()
for u in args.all("witness") {
    do {
        let c = try WitnessClient(url: u)
        policy.trusted.append(try await c.info().witness)
        clients.append(c)
    } catch {
        fail("contacting \(u): \(error)")
    }
}

let dir = URL(fileURLWithPath: path)
do {
    let m = try Manifest.load(dir: dir)
    var report = Verifier.verify(m, partsDir: dir.appendingPathComponent("parts"), policy: policy)
    if args.has("online") {
        report.checks.append(contentsOf: await OnlineVerifier.checks(m, witnesses: clients))
        report.ok = report.checks.allSatisfy(\.ok)
    }
    if args.has("json") {
        print(String(decoding: try AlethesJSON.encode(report, pretty: true), as: UTF8.self))
    } else {
        print(report.text)
    }
    exit(report.ok ? 0 : 1)
} catch {
    fail("\(error)")
}
