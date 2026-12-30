import AlethesCore
import AppKit
import CoreVideo
import Foundation

// A whole recording without cameras or projector: made-up frames and refreshes at full speed through the real recorder and the real notaries.
func checkRecording(seconds: Double) async throws -> Bool {
    let to = FileManager.default.temporaryDirectory.appendingPathComponent("alethes-check-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: to) }
    let r = try await RigRecorder(notaries: RigRecorder.standardNotaries, directory: to, sizes: [.left: (1920, 1080), .right: (1920, 1080)], turns: [.left: 270, .right: 90],
                                  fps: 60, slotMs: 17, level: 0.6, device: "check")
    var made: [CVPixelBuffer] = []
    for n in 0..<4 {
        var p: CVPixelBuffer?
        CVPixelBufferCreate(nil, 1920, 1080, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, [kCVPixelBufferIOSurfacePropertiesKey: [:] as [String: Any]] as CFDictionary, &p)
        guard let p else { return false }
        CVPixelBufferLockBaseAddress(p, [])
        for plane in 0..<2 { memset(CVPixelBufferGetBaseAddressOfPlane(p, plane)!, Int32(plane == 0 ? 60 + 30 * n : 128), CVPixelBufferGetBytesPerRowOfPlane(p, plane) * CVPixelBufferGetHeightOfPlane(p, plane)) }
        CVPixelBufferUnlockBaseAddress(p, [])
        made.append(p)
    }
    nonisolated(unsafe) let frames = made
    let start = Timeline.now + 0.05, end = start + seconds
    await withCheckedContinuation { (done: CheckedContinuation<Void, Never>) in
        Thread.detachNewThread {
            var n = 0
            while true {
                let t = start + Double(n) / 60
                if t > end { break }
                Thread.sleep(forTimeInterval: max(0, t - Timeline.now))
                _ = r.refresh(t)
                for side in Side.allCases { r.frame(frames[n % frames.count], t + 0.006, side) }
                n += 1
            }
            done.resume()
        }
    }
    let s = try await r.close(capture: [:])
    let want = seconds * 60
    print("made-up recording: \(s.traces.count) frames, \(s.slots) patterns, missed \(s.missedSlots), unsigned \(s.unreceipted.values.reduce(0, +)), notes \(s.notes)")
    // the keys are the recording's own: this asks whether it holds together, not who signed it
    let keys = Set(try Manifest(directory: to).blocks.filter { $0.block.isKind(.receipt) }.map(\.block.author))
    let read = try Verifier.verify(directory: to, policy: Policy(trusted: Array(keys)))
    print("read back: failed \(read.failed), capture.json \(read.capture ?? "missing")")
    return Double(s.traces.count) > 1.8 * want && Double(s.slots) > 0.8 * want && read.ok && read.capture == "signed"
}

// The look at the changing pattern, on made-up pictures 110 ms late: one camera upright, one on its head, both noisy, and one that sees nothing.
func checkLook() -> Bool {
    let every = 97, w = 1920, h = 1080, late = 0.110
    let steps = (0..<8).map { 10 + 0.265 * Double($0) }
    let states = (0...8).map { i in pattern((i + 1) / 2 % 2 == 1, i / 2 % 2 == 1, level: 0.6).pixels.map { Float($0 >> 8 & 0xFF) } }
    func film(turned: Bool, light: Float) -> [(Double, [Float])] {
        (0..<150).map { n in
            let t = 9.7 + Double(n) / 60, state = states[steps.filter { $0 + late <= t }.count]
            return (t, stride(from: 0, to: w * h, by: every).map { i in
                let x = turned ? w - 1 - i % w : i % w, y = turned ? h - 1 - i / w : i / w
                return 40 + light * state[y / Field.cell * Field.columns + x / Field.cell] + Float.random(in: -12...12)
            })
        }
    }
    let l = read([.left: film(turned: false, light: 0.2), .right: film(turned: true, light: 0.1)], steps, widths: [.left: w, .right: w], every: every)
    let none = read([.left: film(turned: false, light: 0)], steps, widths: [.left: w], every: every)
    let a = l.halves[.left], b = l.halves[.right]
    print("look: \(l.late.map { Int($0 * 1000) } ?? -1) ms late, upper half at \(Int(a?.top.y ?? -1)) and \(Int(b?.top.y ?? -1)), seen in the dark \(none.late != nil)")
    guard let late = l.late, let a, let b else { return false }
    return abs(late - 0.110) < 0.010 && a.top.y < a.low.y && b.top.y > b.low.y && min(a.low.sum, b.top.sum) > 330 && none.late == nil && none.halves.isEmpty
}
