import AlethesKit
import AlethesUI
import Foundation

AlethesLog.mirrorToStderr = CommandLine.arguments.contains("--log")

// alethes-ui-smoke writer --witness URL... --out DIR [--seconds 5]
// alethes-ui-smoke bundle DIR [--witness URL]...
let args = Args(CommandLine.arguments, switches: ["refresh", "audio", "forget", "log", "back", "one-camera", "expect-retries"])
do {
    switch args.positional.first {
    case "writer":
        guard let out = args.string("out"), !args.all("witness").isEmpty else {
            print("usage: alethes-ui-smoke writer --witness URL... --out DIR [--seconds N]")
            exit(2)
        }
        try await runWriterSmoke(witnesses: args.all("witness"), out: URL(fileURLWithPath: out), seconds: args.int("seconds", 5), audio: args.has("audio"), width: args.int("width", 640), height: args.int("height", 360), codec: args.string("codec").flatMap(SegmentWriter.Codec.init), back: args.has("back"), backLag: Double(args.string("back-lag") ?? "0") ?? 0, slotMs: args.int("slot-ms", 400), segmentMs: args.int("segment-ms", 400))
    case "bundle":
        guard args.positional.count >= 2 else {
            print("usage: alethes-ui-smoke bundle DIR [--witness URL]... [--refresh]")
            exit(2)
        }
        try await runBundleSmoke(dir: URL(fileURLWithPath: args.positional[1]), witnesses: args.all("witness"), refresh: args.has("refresh"))
    case "render":
        guard args.positional.count >= 2, let o = args.string("out") else {
            print("usage: alethes-ui-smoke render BUNDLE_DIR --out DIR")
            exit(2)
        }
        try runRenderSmoke(bundle: URL(fileURLWithPath: args.positional[1]), out: URL(fileURLWithPath: o))
    case "replay":
        try await replaySituation(URL(fileURLWithPath: args.positional[1]), session: args.positional[2])
    case "room":
        try keepRoom(URL(fileURLWithPath: args.positional[1]), out: URL(fileURLWithPath: args.positional[2]))
    case "detect":
        guard let o = args.string("out") else {
            print("usage: alethes-ui-smoke detect [BUNDLE_DIR] --out DIR")
            exit(2)
        }
        try runDetectSmoke(out: URL(fileURLWithPath: o), bundle: args.positional.count >= 2 ? URL(fileURLWithPath: args.positional[1]) : nil)
    case "pattern":
        guard let o = args.string("out") else {
            print("usage: alethes-ui-smoke pattern --out DIR")
            exit(2)
        }
        try await runPatternSmoke(out: URL(fileURLWithPath: o))
    case "fast":
        guard let o = args.string("out") else {
            print("usage: alethes-ui-smoke fast --out DIR [--notary URL]... [--seconds N] [--front WxH] [--back WxH | --one-camera] [--slot-ms N]")
            exit(2)
        }
        func size(_ k: String, _ d: (Int, Int)) -> (Int, Int) {
            let p = (args.string(k) ?? "").split(separator: "x").compactMap { Int($0) }
            return p.count == 2 ? (p[0], p[1]) : d
        }
        let urls = args.all("notary").isEmpty ? AppSettings.fastNotaries : args.all("notary")
        try await runFastSmoke(out: URL(fileURLWithPath: o), notaries: urls, seconds: Double(args.string("seconds") ?? "6") ?? 6, front: size("front", (1080, 1920)),
                               back: args.has("one-camera") ? nil : size("back", (720, 1280)), slotMs: args.int("slot-ms", 33))
    case "bitrate":
        guard let o = args.string("out") else {
            print("usage: alethes-ui-smoke bitrate --out DIR [--width PX]... [--rate MBIT]... [--frames N] [--grain LEVELS]")
            exit(2)
        }
        let widths = args.all("width").compactMap { Double($0) }
        let rates = args.all("rate").compactMap { Double($0) }
        try await runBitrateSmoke(out: URL(fileURLWithPath: o), widths: widths.isEmpty ? [180, 135] : widths, rates: rates.isEmpty ? [45, 24, 16, 12, 8, 6, 4, 3, 2, 1] : rates, frames: args.int("frames", 90), grain: Double(args.string("grain") ?? "2.5") ?? 2.5)
    case "settings":
        // run once with ALETHES_WITNESSES / ALETHES_VALIDATOR set, then once without and with --forget
        let suite = "dev.boreal.smoke"
        let s = AppSettings(defaults: UserDefaults(suiteName: suite)!)
        print("witnesses \(s.witnessURLs) validator \(s.validatorURL.isEmpty ? "-" : s.validatorURL) slot \(s.slotMs) segment \(s.segmentMs)")
        if args.has("forget") {
            UserDefaults.standard.removePersistentDomain(forName: suite)
        }
    case "upload":
        guard args.positional.count >= 2, let v = args.string("validator") else {
            print("usage: alethes-ui-smoke upload DIR --validator URL [--expect tar|files|refused] [--expect-stall NAME] [--stall-seconds N] [--expect-retries] [--tar-dir DIR]")
            exit(2)
        }
        try await runUploadSmoke(dir: URL(fileURLWithPath: args.positional[1]), validator: v, args: args)
    default:
        print("usage: alethes-ui-smoke writer|bundle|upload|render|detect|pattern|settings ...")
        exit(2)
    }
} catch {
    print("error: \(error)")
    exit(1)
}
