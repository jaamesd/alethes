import AlethesCore
import CoreVideo
import Foundation

// The recorder's own encoder, away from a session and a clock: frames go in as fast as it takes
// them, stamped one frame time apart, and what comes out is one playable file.
func encodeOffline(width: Int, height: Int, fps: Int, bitrate: Int, frames: Int, to out: URL, frame: (Int) -> CVPixelBuffer?) async throws -> (bytes: Int, keyframes: Int) {
    final class Sink: @unchecked Sendable {
        let lock = NSLock()
        var head = Data()
        var body = [(Double, Data)]()
        var keys = 0
    }
    let sink = Sink()
    let encoder = try CameraEncoder(.init(camera: .primary, width: width, height: height, fps: fps, bitrate: bitrate), timeline: Timeline()) { f in
        sink.lock.withLock {
            if let i = f.initSegment { sink.head = i }
            sink.body.append((f.pts, f.bytes))
            if f.isKey { sink.keys += 1 }
        }
    }
    let start = Timeline.now
    for k in 0..<frames {
        guard let image = frame(k) else { continue }
        // submit refuses while the encoder is behind; here nothing is lost by waiting for it
        while !encoder.submit(image, pts: start + Double(k) / Double(fps)) {
            try await Task.sleep(nanoseconds: 2_000_000)
        }
    }
    await encoder.finish()
    let (head, body, keys) = sink.lock.withLock { (sink.head, sink.body.sorted { $0.0 < $1.0 }.map(\.1), sink.keys) }
    var file = head
    for b in body { file.append(b) }
    try file.write(to: out)
    return (body.reduce(0) { $0 + $1.count }, keys)
}

func fastPalette() -> [[UInt8]] { Pattern.palette.map(\.rgb) }
