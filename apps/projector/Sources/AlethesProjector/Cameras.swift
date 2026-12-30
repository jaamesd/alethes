import AVFoundation
import AlethesCore
import CUVC
import VideoToolbox

enum Side: String, CaseIterable, Sendable {
    // as seen from behind the projector
    case left, right
    var camera: Camera { self == .left ? .primary : .secondary }
}

// One USB camera: its pictures with host-clock times, and its settings held still.
final class CameraFeed: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    typealias Sink = @Sendable (CVPixelBuffer, Double) -> Void
    let device: AVCaptureDevice
    let session = AVCaptureSession()
    let fps: Double
    private let across: Int, down: Int
    // clockwise, to stand a camera mounted on its side upright
    private var _turn = 0
    var turn: Int { lock.withLock { _turn } }
    private var rotation: VTPixelRotationSession?
    private var pool: CVPixelBufferPool?
    private(set) var healthy = false
    var width: Int { turn % 180 == 0 ? across : down }
    var height: Int { turn % 180 == 0 ? down : across }
    private let queue: DispatchQueue
    private let output = AVCaptureVideoDataOutput()
    private let lock = NSLock()
    private var sinks: [Int: Sink] = [:]
    // get each frame first, as the camera gave it
    private var firsts: [Int: Sink] = [:]
    private var next = 0
    private(set) var dropped = 0
    private var astray: Double?
    private var frames = 0, running = false, epoch = 0
    private(set) var restarts = 0
    private var gain = 0
    private(set) var settings: [String: Int] = [:]

    static func all() -> [AVCaptureDevice] {
        AVCaptureDevice.DiscoverySession(deviceTypes: [.external], mediaType: .video, position: .unspecified).devices
            .filter { !$0.uniqueID.contains("-") }
            .sorted { $0.uniqueID < $1.uniqueID }
    }

    // `want` is the height and rate asked for; the nearest format that has both wins
    init(_ device: AVCaptureDevice, height want: Int, fps wantFps: Double, kind: String? = nil, width: Int? = nil) throws {
        self.device = device
        queue = DispatchQueue(label: "alethes.rig.camera.\(device.uniqueID)", qos: .userInteractive)
        func size(_ f: AVCaptureDevice.Format) -> CMVideoDimensions { CMVideoFormatDescriptionGetDimensions(f.formatDescription) }
        func off(_ r: AVFrameRateRange) -> Double { max(r.minFrameRate - wantFps, wantFps - r.maxFrameRate, 0) }
        func rate(_ f: AVCaptureDevice.Format) -> AVFrameRateRange? { f.videoSupportedFrameRateRanges.min { off($0) < off($1) } }
        let best = device.formats.filter { (kind == nil || fourCharacters($0) == kind) && (width == nil || Int(size($0).width) == width) }.min { a, b in
            func cost(_ f: AVCaptureDevice.Format) -> Double {
                let d = size(f), r = rate(f).map { min($0.maxFrameRate, max($0.minFrameRate, wantFps)) } ?? 0
                let wide = abs(Double(d.width) / Double(d.height) - 16.0 / 9) > 0.02 ? 5.0 : 0
                // uncompressed, USB carries half the frames it promises, or fewer
                let raw = fourCharacters(f) == "yuvs" ? 0.5 : 0
                return wide + raw + abs(log2(Double(d.height) / Double(want))) * 2 + abs(log2(wantFps / max(r, 1)))
            }
            return cost(a) < cost(b)
        }
        guard let best, let range = rate(best) else { throw ProtoError("\(device.localizedName) has no video format") }
        across = Int(size(best).width)
        down = Int(size(best).height)
        fps = min(range.maxFrameRate, max(range.minFrameRate, wantFps))
        super.init()
        gain = UserDefaults.standard.object(forKey: "gain.\(device.uniqueID)") as? Int ?? 10
        stand(UserDefaults.standard.integer(forKey: "turn.\(device.uniqueID)"))
        session.beginConfiguration()
        let input = try AVCaptureDeviceInput(device: device)
        guard session.canAddInput(input), session.canAddOutput(output) else { throw ProtoError("\(device.localizedName) cannot be opened") }
        session.addInput(input)
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                                kCVPixelBufferWidthKey as String: across, kCVPixelBufferHeightKey as String: down]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: queue)
        session.addOutput(output)
        session.commitConfiguration()
        try device.lockForConfiguration()
        device.activeFormat = best
        // a camera's 60 is 60.00024, and a duration it does not offer to the digit throws through Swift and wrecks the app
        let d = off(range) > 0 || range.maxFrameRate - range.minFrameRate < 0.01 || fps == range.maxFrameRate ? (fps <= range.minFrameRate ? range.maxFrameDuration : range.minFrameDuration)
            : CMTime(value: 1_000_000, timescale: CMTimeScale(fps * 1_000_000))
        device.activeVideoMinFrameDuration = d
        device.activeVideoMaxFrameDuration = d
        device.unlockForConfiguration()
    }

    // as the camera gives them, before any turning
    var raw: (Int, Int) { (across, down) }

    // before frames are used, or while nobody uses them
    func stand(_ degrees: Int) {
        // AVFoundation's own turning shrinks the picture to fit
        lock.withLock {
            (_turn, rotation, pool) = (degrees, nil, nil)
            guard degrees != 0 else { return }
            let on = degrees % 180 != 0
            VTPixelRotationSessionCreate(nil, &rotation)
            if let r = rotation { VTSessionSetProperty(r, key: kVTPixelRotationPropertyKey_Rotation, value: degrees == 90 ? kVTRotation_CW90 : degrees == 180 ? kVTRotation_180 : kVTRotation_CCW90) }
            CVPixelBufferPoolCreate(nil, nil, [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any],
                                               kCVPixelBufferWidthKey as String: on ? down : across, kCVPixelBufferHeightKey as String: on ? across : down] as CFDictionary, &pool)
        }
        UserDefaults.standard.set(degrees, forKey: "turn.\(device.uniqueID)")
    }

    // A camera started without being spoken to first sends damaged frames until it is stopped, three times in four.
    func start(exposure: Int = 160) {
        queue.async { [self] in
            running = true
            lock.withLock { healthy = false }
            hold(exposure: exposure, gain: nil)
            session.startRunning()
            epoch += 1
            watch(exposure, epoch, settle: 1)
        }
    }

    func stop() {
        queue.async { [self] in
            running = false
            session.stopRunning()
        }
    }

    // For as long as it runs: damage starts at a start, and now and then in the middle.
    private func watch(_ exposure: Int, _ mine: Int, settle: Double) {
        queue.asyncAfter(deadline: .now() + settle) { [self] in
            let before = lock.withLock { () -> Int in
                astray = nil
                return frames
            }
            queue.asyncAfter(deadline: .now() + 0.7) { [self] in
                guard running, mine == epoch else { return }
                let came = Double(lock.withLock { frames } - before) / 0.7, good = came > 0.8 * fps
                lock.withLock { healthy = good }
                if !good {
                    restarts += 1
                    print("\(Date()) \(device.uniqueID) sends \(Int(came)) frames a second\(lock.withLock { astray.map { ", times \($0) s off" } ?? "" }): started again")
                    fflush(stdout)
                    session.stopRunning()
                    hold(exposure: exposure, gain: nil)
                    session.startRunning()
                }
                watch(exposure, mine, settle: good ? 0.3 : 1)
            }
        }
    }

    @discardableResult
    func add(_ sink: @escaping Sink) -> Int {
        lock.withLock {
            next += 1
            sinks[next] = sink
            return next
        }
    }

    func addFirst(_ sink: @escaping Sink) -> Int {
        lock.withLock {
            next += 1
            firsts[next] = sink
            return next
        }
    }

    func remove(_ id: Int) { lock.withLock { (sinks[id], firsts[id]) = (nil, nil) } }

    func captureOutput(_ output: AVCaptureOutput, didOutput sample: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard var image = CMSampleBufferGetImageBuffer(sample) else { return }
        let own = CMSampleBufferGetPresentationTimeStamp(sample)
        let clock = session.synchronizationClock ?? CMClockGetHostTimeClock()
        let pts = CMSyncConvertTime(own, from: clock, to: CMClockGetHostTimeClock()).seconds
        // now and then a camera starts with a clock that has nothing to do with ours. A recorder drops such frames, so they count as none
        let age = CMClockGetTime(CMClockGetHostTimeClock()).seconds - pts
        guard age > -0.1, age < 1 else { return lock.withLock { (astray, dropped) = (age, dropped + 1) } }
        for s in lock.withLock({ Array(firsts.values) }) { s(image, pts) }
        let (r, p) = lock.withLock { (rotation, pool) }
        if let r, let p {
            var turned: CVPixelBuffer?
            CVPixelBufferPoolCreatePixelBuffer(nil, p, &turned)
            guard let turned, VTPixelRotationSessionRotateImage(r, image, turned) == noErr else { return lock.withLock { dropped += 1 } }
            CVBufferPropagateAttachments(image, turned)
            image = turned
        }
        for s in lock.withLock({ () -> [Sink] in
            frames += 1
            return Array(sinks.values)
        }) { s(image, pts) }
    }

    func captureOutput(_ output: AVCaptureOutput, didDrop sample: CMSampleBuffer, from connection: AVCaptureConnection) { lock.withLock { dropped += 1 } }

    // back to adjusting itself, as it came
    func auto() {
        guard let id = UInt64(device.uniqueID.replacingOccurrences(of: "0x", with: ""), radix: 16),
              let c = uvc_open(UInt32(id >> 32), UInt16(id >> 16 & 0xFFFF), UInt16(id & 0xFFFF)) else { return }
        defer { uvc_close(c) }
        for k in [UVC_AUTO_EXPOSURE, UVC_WHITE_AUTO, UVC_MAINS] {
            var v: Int32 = 0
            if uvc_get(c, k, UVC_DEFAULT, &v) == 0 { _ = uvc_set(c, k, v) }
        }
    }

    var gainNow: Int { lock.withLock { gain } }

    // The gain alone, while recording. It is remembered for the next time.
    func setGain(_ g: Int) {
        guard let id = UInt64(device.uniqueID.replacingOccurrences(of: "0x", with: ""), radix: 16),
              let c = uvc_open(UInt32(id >> 32), UInt16(id >> 16 & 0xFFFF), UInt16(id & 0xFFFF)) else { return }
        defer { uvc_close(c) }
        guard uvc_set(c, UVC_GAIN, Int32(g)) == 0 else { return }
        lock.withLock { gain = g }
        UserDefaults.standard.set(g, forKey: "gain.\(device.uniqueID)")
    }

    // Exposure in tenths of a millisecond. Whatever adjusts itself would undo the pattern's own changes of light.
    func hold(exposure: Int, gain: Int?, white: Int = 5000) {
        guard let id = UInt64(device.uniqueID.replacingOccurrences(of: "0x", with: ""), radix: 16),
              let c = uvc_open(UInt32(id >> 32), UInt16(id >> 16 & 0xFFFF), UInt16(id & 0xFFFF)) else { return }
        defer { uvc_close(c) }
        func ask(_ k: uvc_control, _ w: uvc_which) -> Int? {
            var v: Int32 = 0
            return uvc_get(c, k, w, &v) == 0 ? Int(v) : nil
        }
        // the step is a mask of the modes there are; a camera may accept one it lacks and stay on automatic
        let modes = ask(UVC_AUTO_EXPOSURE, UVC_STEP) ?? 1
        _ = uvc_set(c, UVC_AUTO_EXPOSURE, modes & 1 != 0 ? 1 : 4)
        // The standard counts in 100 microseconds. The ELP counts in 4: its frames stretch to four times the number,
        // so one that is longer than a frame costs frames.
        let unit = (ask(UVC_EXPOSURE, UVC_MAX) ?? 0) > 100_000 ? 25 : 1
        _ = uvc_set(c, UVC_EXPOSURE, Int32(min(exposure, Int(9600 / fps)) * unit))
        _ = uvc_set(c, UVC_WHITE_AUTO, 0)
        if (ask(UVC_WHITE, UVC_MAX) ?? 0) >= white { _ = uvc_set(c, UVC_WHITE, Int32(white)) } else if let v = ask(UVC_WHITE, UVC_DEFAULT) { _ = uvc_set(c, UVC_WHITE, Int32(v)) }
        _ = uvc_set(c, UVC_BACKLIGHT, Int32(ask(UVC_BACKLIGHT, UVC_MIN) ?? 0))
        _ = uvc_set(c, UVC_GAIN, Int32(lock.withLock { () -> Int in
            if let gain { self.gain = gain }
            return self.gain
        }))
        var now: [String: Int] = [:]
        for i in 0..<UVC_CONTROLS.rawValue {
            var v: Int32 = 0
            if uvc_get(c, uvc_control(rawValue: i), UVC_NOW, &v) == 0 { now[String(cString: uvc_name(uvc_control(rawValue: i)))] = Int(v) }
        }
        lock.withLock { settings = now }
    }
}

func fourCharacters(_ f: AVCaptureDevice.Format) -> String {
    let c = CMFormatDescriptionGetMediaSubType(f.formatDescription)
    return String(bytes: [24, 16, 8, 0].map { UInt8(c >> UInt32($0) & 0xFF) }, encoding: .ascii) ?? "?"
}

// The luma plane of a frame, packed.
func luma(_ p: CVPixelBuffer) -> [UInt8] {
    CVPixelBufferLockBaseAddress(p, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(p, .readOnly) }
    let w = CVPixelBufferGetWidthOfPlane(p, 0), h = CVPixelBufferGetHeightOfPlane(p, 0), row = CVPixelBufferGetBytesPerRowOfPlane(p, 0)
    guard let base = CVPixelBufferGetBaseAddressOfPlane(p, 0) else { return [] }
    var out = [UInt8](repeating: 0, count: w * h)
    out.withUnsafeMutableBytes { o in for y in 0..<h { memcpy(o.baseAddress! + y * w, base + y * row, w) } }
    return out
}

// How crisp the middle of a picture is, for turning a focus ring by: higher is better, the light divided out.
// Fine detail finds the very top; coarse detail still tells better from worse when a lens is far off.
func crispness(_ p: CVPixelBuffer) -> Double {
    CVPixelBufferLockBaseAddress(p, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(p, .readOnly) }
    let w = CVPixelBufferGetWidthOfPlane(p, 0), h = CVPixelBufferGetHeightOfPlane(p, 0), row = CVPixelBufferGetBytesPerRowOfPlane(p, 0)
    guard let b = CVPixelBufferGetBaseAddressOfPlane(p, 0)?.assumingMemoryBound(to: UInt8.self) else { return 0 }
    var light = 0.0, n = 0.0, sums = [0.0, 0.0, 0.0]
    let reach = [2, 8, 32]
    for y in stride(from: h / 4, to: 3 * h / 4, by: 3) {
        for x in stride(from: w / 4, to: 3 * w / 4, by: 3) {
            let i = y * row + x, c = Double(b[i])
            for (k, r) in reach.enumerated() {
                let dx = Double(b[i + r]) - c, dy = Double(b[i + r * row]) - c
                sums[k] += (dx * dx + dy * dy) / Double(r)
            }
            light += c
            n += 1
        }
    }
    let mean = max(light / n - 16, 4)
    return sums.reduce(0) { $0 + ($1 / n).squareRoot() } / mean * 100
}
