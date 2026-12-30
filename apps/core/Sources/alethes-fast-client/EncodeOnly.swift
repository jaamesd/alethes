import AlethesCore
import Foundation

func size(_ o: Options, _ name: String = "size", _ standard: String = "1920x1080") -> (Int, Int) {
    let p = o.string(name, standard).split(separator: "x").compactMap { Int($0) }
    guard p.count == 2 else { fail("--\(name) takes WxH") }
    return (p[0], p[1])
}

func lowLatency(_ o: Options) -> Bool? { o.has("plain") ? false : o.has("low-latency") ? true : nil }

// The encoder and file writer alone: latency, and a file to try in players.
func encodeOnly(_ o: Options) async throws {
    guard let out = o.plain.first else { fail("encode needs an output file") }
    let (w, h) = size(o)
    let fps = Int(o.number("fps", 30))
    final class Box: @unchecked Sendable {
        var data = Data()
        var latency: [Double] = []
        var keys = 0
    }
    let box = Box()
    var c = CameraEncoder.Config(width: w, height: h, fps: fps)
    c.lowLatencyRateControl = lowLatency(o)
    let timeline = Timeline()
    let encoder = try CameraEncoder(c, timeline: timeline) { f in
        if let i = f.initSegment { box.data.append(i) }
        box.data.append(f.bytes)
        box.keys += f.isKey ? 1 : 0
        box.latency.append((f.encodedAt - f.submittedAt) * 1000)
    }
    let camera = SyntheticCamera(width: w, height: h)
    let clock = Metronome("camera", period: 1 / Double(fps), start: Timeline.now + 0.1) { k, _ in
        if let p = camera.frame(k, mark: DrawnMark(slot: 0, upper: [0, 228, 248], lower: [248, 198, 72])) { encoder.submit(p, pts: Timeline.now) }
    }
    try await Task.sleep(for: .seconds(o.number("seconds", 4)))
    clock.stop()
    await encoder.finish()
    try box.data.write(to: URL(fileURLWithPath: out))
    print("low latency \(encoder.isLowLatency) frames \(box.latency.count) keys \(box.keys) dropped \(encoder.droppedFrames) failed \(encoder.failedFrames) bytes \(box.data.count)")
    print("encode ms min/median/p95/max \(spread(box.latency))")
}
