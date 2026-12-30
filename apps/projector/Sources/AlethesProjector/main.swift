import AppKit
import AVFoundation
import AlethesCore
import CQuiet
import Foundation

let arguments = CommandLine.arguments
func option(_ name: String) -> String? { arguments.firstIndex(of: "--" + name).flatMap { $0 + 1 < arguments.count ? arguments[$0 + 1] : nil } }
func json(_ path: String?) -> Any? { path.flatMap { try? JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: $0))) } }

if arguments.contains(where: { ["--check", "--check-recording", "--check-window", "--record", "--lab", "--probe", "--meter", "--rates", "--starts"].contains($0) }) { quiet_crashes() }
if let s = option("check-recording").flatMap(Double.init) {
    setvbuf(stdout, nil, _IOLBF, 0)
    Task.detached {
        do {
            let looked = checkLook(), recorded = try await checkRecording(seconds: s), ok = looked && recorded
            print(ok ? "RECORDING OK" : "RECORDING FAILED")
            exit(ok ? 0 : 1)
        } catch {
            print("RECORDING FAILED: \(error)")
            exit(1)
        }
    }
    dispatchMain()
}
if arguments.contains("--list") {
    for d in CameraFeed.all() {
        let sizes = Set(d.formats.map { f -> String in
            let s = CMVideoFormatDescriptionGetDimensions(f.formatDescription), c = CMFormatDescriptionGetMediaSubType(f.formatDescription)
            let four = String(bytes: [24, 16, 8, 0].map { UInt8(c >> UInt32($0) & 0xFF) }, encoding: .ascii) ?? "?"
            return "\(s.width)x\(s.height)@\(Int(f.videoSupportedFrameRateRanges.map(\.maxFrameRate).max() ?? 0)) \(four)"
        })
        print("camera \(d.localizedName) \(d.uniqueID): \(sizes.sorted().joined(separator: ", "))")
    }
    MainActor.assumeIsolated {
        for s in Projector.candidates() { print("display \(s.localizedName) \(Int(s.frame.width * s.backingScaleFactor))x\(Int(s.frame.height * s.backingScaleFactor))@\(s.maximumFramesPerSecond)") }
    }
    exit(0)
}
if let maps = option("simulate"), let out = option("out") {
    Task.detached {
        do {
            try await simulate(URL(fileURLWithPath: maps), to: URL(fileURLWithPath: out), seconds: Double(option("seconds") ?? "8")!, fps: Double(option("fps") ?? "30")!,
                               slotMs: UInt32(option("slot-ms") ?? "50")!, notaries: option("notaries")?.components(separatedBy: ",") ?? RigRecorder.standardNotaries,
                               calibration: json(option("calibration")))
            exit(0)
        } catch {
            print("failed: \(error)")
            exit(1)
        }
    }
    dispatchMain()
}
if arguments.contains("--check") {
    // everything but the hardware, from a window of two points in a corner: every pixel where it belongs, and the refreshes on time
    NSApplication.shared.setActivationPolicy(.accessory)
    Task { @MainActor in
        guard let screen = NSScreen.screens.last, let p = try? Projector(screen, corner: true) else { print("CHECK FAILED: no display"); exit(1) }
        let seed = Hash32(hex: String(repeating: "5a", count: 32))!, f = Field(seed: seed, colourSeed: seed), cells = f.pixels()
        let got = p.rendered(.init(width: Field.columns, height: Field.rows, pixels: cells), width: 1920, height: 1080)
        let wrong = got.indices.filter { got[$0] != cells[$0 / 1920 / 8 * Field.columns + $0 % 1920 / 8] }.count
        var bad = got.isEmpty ? 1 : wrong
        for m in Measure.pictures() where m.name.count > 2 && !["white", "black"].contains(m.name) {
            let px = p.rendered(m.picture, width: 1920, height: 1080), across = m.name.first == "x", bit = Int(m.name.dropFirst().dropLast())!, inv = m.name.last == "n"
            bad += stride(from: 0, to: px.count, by: 97).filter { i in let v = across ? i % 1920 : i / 1920; return (px[i] == 0xFFFF_FFFF) != (((v ^ v >> 1) >> bit & 1 == 1) != inv) }.count
        }
        final class Times: @unchecked Sendable { let lock = NSLock(); var at: [(Double, Double)] = [] }
        let times = Times()
        p.drive { t in times.lock.withLock { times.at.append((t, Timeline.now)) }; return .plain(UInt8(times.at.count % 2 * 40)) }
        try? await Task.sleep(for: .seconds(2))
        let at = times.lock.withLock { times.at }, gaps = zip(at.dropFirst(), at).map { ($0.0 - $1.0) * 1000 }.sorted(), ahead = at.map { ($0.0 - $0.1) * 1000 }.sorted()
        p.close()
        print("wrong pixels \(bad); \(at.count) refreshes in 2 s at \(p.hz) Hz, gap median \(gaps.isEmpty ? 0 : gaps[gaps.count / 2].rounded()) worst \((gaps.last ?? 0).rounded()) ms, asked \(ahead.isEmpty ? 0 : ahead[ahead.count / 2].rounded()) ms ahead")
        print(bad == 0 && at.count > 60 ? "CHECK OK" : "CHECK FAILED")
        exit(bad == 0 && at.count > 60 ? 0 : 1)
    }
    NSApplication.shared.run()
}
if let folder = option("send") {
    // whatever waits in a folder of recordings, as the app sends it
    Task.detached {
        await Sender(URL(fileURLWithPath: folder)) { print($0) }.run()
        exit(0)
    }
    dispatchMain()
}
// from a shell, macOS would ask for the cameras in the name of whatever runs the shell
if getppid() != 1 {
    print("Open it as an app: open \"build/Alethes Projector.app\"")
    exit(2)
}
// after a crash macOS would ask about old windows and hold everything up until answered
UserDefaults.standard.set(true, forKey: "ApplePersistenceIgnoreState")
// a pointer swept over the whole window for a few seconds, as events reach it: outside any task
if arguments.contains("--check-window") {
    nonisolated(unsafe) var n = 0
    Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { _ in
        n += 1
        for w in NSApplication.shared.windows {
            guard let v = w.contentView?.superview else { continue }
            for x in stride(from: 4.0, to: v.bounds.width, by: 12) { for y in stride(from: 4.0, to: v.bounds.height, by: 12) { _ = v.hitTest(NSPoint(x: x, y: y)) } }
        }
        print("swept \(n), windows \(NSApplication.shared.windows.count)")
        fflush(stdout)
        if n == 24 {
            print("WINDOW OK")
            exit(0)
        }
    }
}
AlethesProjectorApp.main()
