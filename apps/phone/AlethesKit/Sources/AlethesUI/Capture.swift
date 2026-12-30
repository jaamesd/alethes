import AVFoundation
import AlethesKit
import Foundation

public enum CaptureTuning {
    // time for auto exposure and white balance to converge before they are locked
    public static var settleSeconds = 1.0
    // of which this long with the lit pattern on screen, the view that will be recorded
    public static var litSeconds = 0.6
    // a frame is handed over sooner the shorter it is, and rests on a newer pattern
    public static let fps = 60
    // the LED is bright at arm's length from a mirror: the pattern's levels are scaled to this
    public static var torchMaxLevel = 0.4
    // the back camera gives way first when two cameras do not fit: frame size, then frame rate
    public static let backWidth = 1280
    public static let backFrameRates = [60, 30, 24, 15]
    // screen brightness while the camera films the screen's reflection; nil leaves it at full
    public static var reflectedScreenBrightness: Double? = ProcessInfo.processInfo.environment["ALETHES_REFLECTED_BRIGHTNESS"].flatMap(Double.init).map { min(1, max(0.2, $0)) }
}

public enum CaptureError: Error, CustomStringConvertible {
    case denied
    case noCamera
    case configuration(String)
    case unsupported

    public var description: String {
        switch self {
        case .denied: return "Camera access was denied. Allow it in Settings to record."
        case .noCamera: return "This device has no front camera."
        case .configuration(let m): return "The camera could not be set up: \(m)"
        case .unsupported: return "Recording needs an iPhone camera."
        }
    }
}

#if os(iOS)
// Front camera, microphone and, where the phone can run both, the back camera, in one session
// so that all three share a clock. The front camera is the primary recording. The back camera
// is also what keeps the LED drivable; when it is not to be recorded its frames are dropped.
final class CapturePipeline: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, AVCaptureAudioDataOutputSampleBufferDelegate, @unchecked Sendable {
    struct Intrinsics {
        var fx: Double
        var fy: Double
        var cx: Double
        var cy: Double
        var width: Int
        var height: Int

        // The same camera for a picture turned clockwise; pixel centres are at whole numbers.
        func turned(_ degrees: Int) -> Intrinsics {
            let w = Double(width - 1), h = Double(height - 1)
            return switch degrees {
            case 90: Intrinsics(fx: fy, fy: fx, cx: h - cy, cy: cx, width: height, height: width)
            case 180: Intrinsics(fx: fx, fy: fy, cx: w - cx, cy: h - cy, width: width, height: height)
            case 270: Intrinsics(fx: fy, fy: fx, cx: cy, cy: w - cx, width: height, height: width)
            default: self
            }
        }
    }

    struct Exposure {
        var duration: Double
        var iso: Double
        // how far the scene is from what auto exposure would aim for, in EV
        var offset: Double
    }

    private(set) var session = AVCaptureSession()
    private var keeper: PhaseKeeper?
    private let samples = DispatchQueue(label: "alethes.capture.samples", qos: .userInteractive)
    private let backSamples = DispatchQueue(label: "alethes.capture.back", qos: .userInteractive)
    private let control = DispatchQueue(label: "alethes.capture.control")
    private let videoOut = AVCaptureVideoDataOutput()
    private let audioOut = AVCaptureAudioDataOutput()
    private let backOut = AVCaptureVideoDataOutput()
    private var front: AVCaptureDevice?
    private var back: AVCaptureDevice?
    private var backConnection: AVCaptureConnection?
    private var observers: [NSObjectProtocol] = []
    private var pressure: NSKeyValueObservation?
    // touched only on the samples queue
    private var onVideo: ((CMSampleBuffer) -> Void)?
    private var onAudio: ((CMSampleBuffer) -> Void)?
    private var seen: (intrinsics: Intrinsics?, frames: Int) = (nil, 0)
    // a lens zooms a little as it focuses: its focal length whenever it changed, by the frame's own time
    private var focal: [(pts: Double, fx: Double)] = []
    // touched only on the back camera's queue
    private var backFocal: [(pts: Double, fx: Double)] = []
    private var onBack: ((CMSampleBuffer) -> Void)?
    private var seenBack: (intrinsics: Intrinsics?, frames: Int) = (nil, 0)

    // attached while the session is being configured, so showing it later changes nothing
    let previewLayer = AVCaptureVideoPreviewLayer()
    // called once if the session stops delivering: a runtime error or an interruption
    var onFailure: ((String) -> Void)?
    // called when heat or load says the second camera has to go
    var onPressure: ((String) -> Void)?
    private(set) var multiCam = false
    // the back camera is in the session and its frames are wanted
    private(set) var recordsBack = false
    // why the back camera is not recorded, when it was asked for
    private(set) var backRefusal: String?
    private(set) var hasAudio = false
    private(set) var hasPreview = false
    private(set) var mirrored = false
    private(set) var rotation = 0.0
    // clockwise quarter turns still to be made to a camera's frames, in degrees
    private(set) var turn = 0
    private(set) var backTurn = 0
    private(set) var backRotation = 0.0
    private(set) var rotationSource = ""
    private(set) var stabilizationOff = false
    private(set) var intrinsicsEnabled = false
    private(set) var backFps = CaptureTuning.fps
    private(set) var hardwareCost: Float?
    private(set) var systemPressureCost: Float?
    private(set) var formatLog: [String] = []
    private(set) var notes: [String] = []

    static func authorize() async throws -> Bool {
        guard await AVCaptureDevice.requestAccess(for: .video) else { throw CaptureError.denied }
        return await AVCaptureDevice.requestAccess(for: .audio)
    }

    // `recordBack` asks for the second video; `torch` only for the LED. Either needs the back
    // camera in the session, which only a multi-camera session allows next to the front one.
    func configure(resolution: CaptureResolution, recordBack: Bool, torch: Bool, audio: Bool, preview: Bool) throws {
        guard let f = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front) else { throw CaptureError.noCamera }
        front = f
        if recordBack || torch {
            back = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back)
            if !AVCaptureMultiCamSession.isMultiCamSupported {
                backRefusal = "this phone cannot run two cameras at once"
            } else if back == nil {
                backRefusal = "no back camera"
            } else if let b = back {
                let mc = AVCaptureMultiCamSession()
                do {
                    try configureMultiCam(mc, front: f, back: b, resolution: resolution, recordBack: recordBack, audio: audio, preview: preview)
                    session = mc
                    multiCam = true
                    recordsBack = recordBack
                    AlethesLog.capture.notice("multi-camera session configured, back camera \(recordBack ? "recorded" : "open for the LED only"), hardware cost \(mc.hardwareCost), system pressure cost \(mc.systemPressureCost), \(describeConfiguration())")
                    return
                } catch {
                    backRefusal = "the two-camera session was refused (\(describe(error)))"
                    AlethesLog.capture.error("multi-camera session unavailable: \(describe(error))")
                    // the outputs must be free again before the single-camera session can take them
                    mc.beginConfiguration()
                    mc.connections.forEach { mc.removeConnection($0) }
                    mc.outputs.forEach { mc.removeOutput($0) }
                    mc.inputs.forEach { mc.removeInput($0) }
                    mc.commitConfiguration()
                    previewLayer.session = nil
                    backConnection = nil
                    hasAudio = false
                    hasPreview = false
                    notes.removeAll()
                }
            }
            if let why = backRefusal {
                AlethesLog.capture.error("front camera only: \(why)")
            }
        }
        try configureSingle(front: f, resolution: resolution, audio: audio, preview: preview)
        AlethesLog.capture.notice("front camera session configured, preset \(session.sessionPreset.rawValue), \(describeConfiguration())")
    }

    private func describeConfiguration() -> String {
        let d = formatInfo
        return "format \(d.width)x\(d.height), audio \(hasAudio), rotation \(rotation) from \(rotationSource), mirrored \(mirrored), stabilisation off \(stabilizationOff), intrinsics \(intrinsicsEnabled)"
    }

    private func prepareOutputs() {
        videoOut.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange]
        videoOut.alwaysDiscardsLateVideoFrames = true
        videoOut.setSampleBufferDelegate(self, queue: samples)
        audioOut.setSampleBufferDelegate(self, queue: samples)
    }

    private func configureSingle(front f: AVCaptureDevice, resolution: CaptureResolution, audio: Bool, preview: Bool) throws {
        session.beginConfiguration()
        defer { session.commitConfiguration() }
        let input = try AVCaptureDeviceInput(device: f)
        guard session.canAddInput(input) else { throw CaptureError.configuration("front camera input refused") }
        session.addInput(input)
        if resolution == .uhd4k, session.canSetSessionPreset(.hd4K3840x2160) {
            session.sessionPreset = .hd4K3840x2160
        } else {
            if resolution == .uhd4k {
                notes.append("4K is not available from this front camera; recording 1080p")
            }
            session.sessionPreset = session.canSetSessionPreset(.hd1920x1080) ? .hd1920x1080 : .high
        }
        prepareOutputs()
        guard session.canAddOutput(videoOut) else { throw CaptureError.configuration("video output refused") }
        session.addOutput(videoOut)
        if audio, let mic = AVCaptureDevice.default(for: .audio), let ai = try? AVCaptureDeviceInput(device: mic), session.canAddInput(ai), session.canAddOutput(audioOut) {
            session.addInput(ai)
            session.addOutput(audioOut)
            hasAudio = true
        }
        setFrameRate(f, CaptureTuning.fps)
        capShutter(f)
        orient(videoOut.connection(with: .video), device: f, primary: true)
        formatLog = ["front \(Self.formatText(f.activeFormat)) at \(CaptureTuning.fps) fps, single-camera session"]
        if preview {
            previewLayer.session = session
            previewLayer.videoGravity = .resizeAspectFill
            hasPreview = true
        }
    }

    private static func dims(_ fm: AVCaptureDevice.Format) -> CMVideoDimensions { CMVideoFormatDescriptionGetDimensions(fm.formatDescription) }

    private static func maxRate(_ fm: AVCaptureDevice.Format) -> Double { fm.videoSupportedFrameRateRanges.map(\.maxFrameRate).max() ?? 0 }

    private static func formatText(_ fm: AVCaptureDevice.Format) -> String {
        let d = dims(fm)
        return "\(d.width)x\(d.height) up to \(Int(maxRate(fm))) fps\(fm.isVideoBinned ? " binned" : ""), fov \(String(format: "%.1f", fm.videoFieldOfView))"
    }

    // The formats a camera offers a multi-camera session at `fps`, one per frame size: of
    // several with the same size, the cheapest for the hardware (binned, lowest top frame rate),
    // or the one whose sensor is read out quickest. A sensor that can do more frames per second
    // hands each one over sooner, whatever rate it is run at, and the hardware is charged only
    // for the rate in use.
    private static func multiCamFormats(_ d: AVCaptureDevice, fps: Int, quickest: Bool = false) -> [AVCaptureDevice.Format] {
        var best = [Int64: AVCaptureDevice.Format]()
        // the kind the encoder takes as it is
        let plain = d.formats.filter { CMFormatDescriptionGetMediaSubType($0.formatDescription) == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange }
        for fm in plain.isEmpty ? d.formats : plain where fm.isMultiCamSupported && fm.videoSupportedFrameRateRanges.contains(where: { $0.minFrameRate <= Double(fps) && $0.maxFrameRate >= Double(fps) }) {
            let key = Int64(dims(fm).width) << 32 | Int64(dims(fm).height)
            if let old = best[key] {
                let cheaper = (fm.isVideoBinned && !old.isVideoBinned) || (fm.isVideoBinned == old.isVideoBinned && maxRate(fm) < maxRate(old))
                // not at the price of a narrower view
                let quicker = fm.videoFieldOfView > old.videoFieldOfView * 0.95 && (maxRate(fm) > maxRate(old) || (maxRate(fm) == maxRate(old) && fm.isVideoBinned && !old.isVideoBinned))
                if !(quickest ? quicker : cheaper) { continue }
            }
            best[key] = fm
        }
        return best.values.sorted { Int(dims($0).width) * Int(dims($0).height) > Int(dims($1).width) * Int(dims($1).height) }
    }

    // Front sizes to try, best first: 16:9 at the wanted width or under, then anything smaller.
    private static func frontChoices(_ d: AVCaptureDevice, resolution: CaptureResolution) -> [AVCaptureDevice.Format] {
        let limit: Int32 = resolution == .uhd4k ? 3840 : 1920
        let all = multiCamFormats(d, fps: CaptureTuning.fps, quickest: true).filter { dims($0).width <= limit && dims($0).width >= 1280 }
        let wide = all.filter { dims($0).width * 9 == dims($0).height * 16 }
        return wide + all.filter { fm in !wide.contains { $0 === fm } }
    }

    // Back sizes to try: 720p first, then smaller ones, then larger ones as a last resort.
    private static func backChoices(_ d: AVCaptureDevice, fps: Int) -> [AVCaptureDevice.Format] {
        let all = multiCamFormats(d, fps: fps)
        let target = all.filter { Int(dims($0).width) == CaptureTuning.backWidth }.sorted { dims($0).height < dims($1).height }
        let smaller = all.filter { Int(dims($0).width) < CaptureTuning.backWidth }
        let larger = all.filter { Int(dims($0).width) > CaptureTuning.backWidth }.reversed()
        return target + smaller + larger
    }

    private func configureMultiCam(_ mc: AVCaptureMultiCamSession, front f: AVCaptureDevice, back b: AVCaptureDevice, resolution: CaptureResolution, recordBack: Bool, audio: Bool, preview: Bool) throws {
        for d in [f, b] {
            let name = d.position == .front ? "front" : "back"
            let list = d.formats.filter(\.isMultiCamSupported).map(Self.formatText)
            AlethesLog.capture.notice("multi-camera formats, \(name) camera (\(list.count)): \(list.joined(separator: "; "))")
        }
        let fronts = Self.frontChoices(f, resolution: resolution)
        guard let firstFront = fronts.first, let firstBack = Self.backChoices(b, fps: CaptureTuning.fps).first else { throw CaptureError.configuration("no multi-camera format") }

        mc.beginConfiguration()
        var open = true
        defer {
            if open { mc.commitConfiguration() }
        }
        let fi = try AVCaptureDeviceInput(device: f)
        let bi = try AVCaptureDeviceInput(device: b)
        guard mc.canAddInput(fi), mc.canAddInput(bi) else { throw CaptureError.configuration("camera inputs refused") }
        mc.addInputWithNoConnections(fi)
        mc.addInputWithNoConnections(bi)
        prepareOutputs()
        backOut.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange]
        backOut.alwaysDiscardsLateVideoFrames = true
        backOut.setSampleBufferDelegate(self, queue: backSamples)
        guard mc.canAddOutput(videoOut), mc.canAddOutput(backOut) else { throw CaptureError.configuration("video outputs refused") }
        mc.addOutputWithNoConnections(videoOut)
        mc.addOutputWithNoConnections(backOut)
        guard let fp = fi.ports(for: .video, sourceDeviceType: f.deviceType, sourceDevicePosition: f.position).first,
              let bp = bi.ports(for: .video, sourceDeviceType: b.deviceType, sourceDevicePosition: b.position).first
        else { throw CaptureError.configuration("camera ports missing") }
        let fc = AVCaptureConnection(inputPorts: [fp], output: videoOut)
        let bc = AVCaptureConnection(inputPorts: [bp], output: backOut)
        guard mc.canAddConnection(fc), mc.canAddConnection(bc) else { throw CaptureError.configuration("camera connections refused") }
        mc.addConnection(fc)
        mc.addConnection(bc)
        backConnection = bc
        if audio, let mic = AVCaptureDevice.default(for: .audio), let ai = try? AVCaptureDeviceInput(device: mic), mc.canAddInput(ai), mc.canAddOutput(audioOut) {
            mc.addInputWithNoConnections(ai)
            mc.addOutputWithNoConnections(audioOut)
            if let ap = ai.ports.first(where: { $0.mediaType == .audio }) {
                let ac = AVCaptureConnection(inputPorts: [ap], output: audioOut)
                if mc.canAddConnection(ac) {
                    mc.addConnection(ac)
                    hasAudio = true
                }
            }
        }
        if preview {
            previewLayer.setSessionWithNoConnection(mc)
            let pc = AVCaptureConnection(inputPort: fp, videoPreviewLayer: previewLayer)
            if mc.canAddConnection(pc) {
                mc.addConnection(pc)
                previewLayer.videoGravity = .resizeAspectFill
                hasPreview = true
            }
        }

        // The session prices a pair of formats only once it is committed, so candidates are
        // tried one after another: the best front size first, and for each the back camera
        // smaller and then slower, until one fits the hardware budget.
        func apply(_ ff: AVCaptureDevice.Format, _ bf: AVCaptureDevice.Format, _ rate: Int) throws -> (Float, Float) {
            if !open {
                mc.beginConfiguration()
                open = true
            }
            for (d, fm, r) in [(f, ff, CaptureTuning.fps), (b, bf, rate)] {
                try d.lockForConfiguration()
                d.activeFormat = fm
                d.activeVideoMinFrameDuration = CMTime(value: 1, timescale: CMTimeScale(r))
                d.activeVideoMaxFrameDuration = CMTime(value: 1, timescale: CMTimeScale(r))
                d.unlockForConfiguration()
            }
            // the hardware is charged for the top rate of a format unless told the rate in use
            fi.videoMinFrameDurationOverride = CMTime(value: 1, timescale: CMTimeScale(CaptureTuning.fps))
            bi.videoMinFrameDurationOverride = CMTime(value: 1, timescale: CMTimeScale(rate))
            mc.commitConfiguration()
            open = false
            return (mc.hardwareCost, mc.systemPressureCost)
        }
        var tried = [(front: AVCaptureDevice.Format, back: AVCaptureDevice.Format, rate: Int, hardware: Float, pressure: Float)]()
        var chosen: Int?
        search: for ff in fronts {
            for rate in recordBack ? CaptureTuning.backFrameRates : [CaptureTuning.backFrameRates.last ?? 15] {
                // without a recording the back camera only has to be open: smallest and slowest
                let backs = recordBack ? Self.backChoices(b, fps: rate) : Array(Self.multiCamFormats(b, fps: rate).reversed())
                for bf in backs.prefix(3) {
                    let (hw, sp) = try apply(ff, bf, rate)
                    tried.append((ff, bf, rate, hw, sp))
                    AlethesLog.capture.notice("multi-camera candidate: front \(Self.formatText(ff)), back \(Self.formatText(bf)) at \(rate) fps: hardware cost \(hw), system pressure cost \(sp)")
                    if hw <= 1, sp <= 1 {
                        chosen = tried.count - 1
                        break search
                    }
                    if tried.count >= 24 { break search }
                }
            }
        }
        _ = (firstFront, firstBack)
        // nothing sustainable: take the best that at least fits the hardware
        let pick = chosen ?? tried.firstIndex { $0.hardware <= 1 }
        guard let pick else { throw CaptureError.configuration("two cameras exceed the hardware budget in every format tried") }
        let c = tried[pick]
        if pick != tried.count - 1 {
            _ = try apply(c.front, c.back, c.rate)
        }
        hardwareCost = mc.hardwareCost
        systemPressureCost = mc.systemPressureCost
        backFps = c.rate
        formatLog = ["front \(Self.formatText(c.front)) at \(CaptureTuning.fps) fps", "back \(Self.formatText(c.back)) at \(c.rate) fps\(recordBack ? "" : ", not recorded")", "multi-camera session, \(tried.count) candidate(s) tried"]
        if resolution == .uhd4k, Self.dims(c.front).width < 3840 {
            notes.append("With two cameras the front camera records \(Self.dims(c.front).width)x\(Self.dims(c.front).height), not 4K: \(fronts.contains { Self.dims($0).width >= 3840 } ? "4K with a second camera is over the hardware budget" : "this phone offers no 4K front format to a two-camera session").")
        }
        if c.pressure > 1 {
            notes.append("Two cameras are more than this phone can sustain for long; the second may stop if the phone heats up.")
        }
        capShutter(f)
        capShutter(b)
        keeper = PhaseKeeper(front: f, back: recordBack && c.rate == CaptureTuning.fps ? b : nil, fps: CaptureTuning.fps, on: control)
        keeper?.start()
        // these are per connection and need the formats settled first
        mc.beginConfiguration()
        orient(fc, device: f, primary: true)
        orient(bc, device: b, primary: false)
        mc.commitConfiguration()
    }

    private func setFrameRate(_ d: AVCaptureDevice, _ fps: Int) {
        guard d.activeFormat.videoSupportedFrameRateRanges.contains(where: { $0.minFrameRate <= Double(fps) && $0.maxFrameRate >= Double(fps) }) else { return }
        guard (try? d.lockForConfiguration()) != nil else { return }
        d.activeVideoMinFrameDuration = CMTime(value: 1, timescale: CMTimeScale(fps))
        d.activeVideoMaxFrameDuration = CMTime(value: 1, timescale: CMTimeScale(fps))
        d.unlockForConfiguration()
    }

    // Auto exposure may not go slower than this, so a moving phone does not smear the frames.
    private func capShutter(_ d: AVCaptureDevice) {
        guard (try? d.lockForConfiguration()) != nil else { return }
        // left to itself iOS turns video HDR on, which hands every frame over 8 ms later
        d.automaticallyAdjustsVideoHDREnabled = false
        if d.activeFormat.isVideoHDRSupported { d.isVideoHDREnabled = false }
        let cap = CMTime(seconds: limits(d).maxDuration, preferredTimescale: 1_000_000)
        d.activeMaxExposureDuration = CMTimeMaximum(d.activeFormat.minExposureDuration, cap)
        d.unlockForConfiguration()
    }

    private func limits(_ d: AVCaptureDevice) -> ExposurePlanner.Limits {
        ExposurePlanner.Limits(minDuration: d.activeFormat.minExposureDuration.seconds, minISO: Double(d.activeFormat.minISO), maxISO: Double(d.activeFormat.maxISO))
    }

    var exposureLimits: ExposurePlanner.Limits? { front.map(limits) }

    // Upright portrait pixels, not mirrored and not stabilised: the validator measures geometry
    // in these frames, with the intrinsics delivered alongside.
    private func orient(_ c: AVCaptureConnection?, device: AVCaptureDevice, primary: Bool) {
        guard let c else { return }
        if c.isVideoMirroringSupported {
            c.automaticallyAdjustsVideoMirroring = false
            c.isVideoMirrored = false
        }
        let angle = portraitAngle(device, primary: primary)
        // The pixels stay as the sensor gives them and the file says which way is up: turning them
        // takes 4 ms a frame.
        var turn = 0
        if c.isVideoRotationAngleSupported(0) {
            c.videoRotationAngle = 0
            turn = Int(angle)
        } else if c.isVideoRotationAngleSupported(angle) {
            c.videoRotationAngle = angle
        }
        if c.isVideoStabilizationSupported {
            c.preferredVideoStabilizationMode = .off
        }
        if c.isCameraIntrinsicMatrixDeliverySupported {
            c.isCameraIntrinsicMatrixDeliveryEnabled = true
        }
        // read on the capture queues, which have no frames yet
        if primary {
            self.turn = turn
            mirrored = c.isVideoMirrored
            rotation = Double(angle)
            stabilizationOff = !c.isVideoStabilizationSupported || c.preferredVideoStabilizationMode == .off
            intrinsicsEnabled = c.isCameraIntrinsicMatrixDeliveryEnabled
        } else {
            backTurn = turn
            backRotation = Double(angle)
        }
    }

    // The app is portrait only, so the angle is the fixed one for a portrait phone, not one that
    // follows gravity: a phone lying flat when recording starts must not come out sideways.
    private func portraitAngle(_ d: AVCaptureDevice, primary: Bool) -> CGFloat {
        let coordinator = AVCaptureDevice.RotationCoordinator(device: d, previewLayer: nil)
        var source = "assumed 90 for portrait"
        var angle: CGFloat = 90
        if #available(iOS 27.0, *) {
            source = "videoRotationAngleRelativeToDeviceOrientation(portrait)"
            angle = coordinator.videoRotationAngleRelative(toDeviceOrientation: .portrait)
        } else {
            let level = coordinator.videoRotationAngleForHorizonLevelCapture
            if level == 90 || level == 270 {
                source = "videoRotationAngleForHorizonLevelCapture"
                angle = level
            }
        }
        if primary {
            rotationSource = source
        }
        return angle
    }

    func setHandlers(video: ((CMSampleBuffer) -> Void)?, audio: ((CMSampleBuffer) -> Void)?, back: ((CMSampleBuffer) -> Void)? = nil) {
        samples.async {
            self.onVideo = video
            self.onAudio = audio
        }
        backSamples.async {
            self.onBack = back
        }
    }

    func start() async {
        let nc = NotificationCenter.default
        observers = [
            nc.addObserver(forName: AVCaptureSession.runtimeErrorNotification, object: session, queue: nil) { [weak self] n in
                let e = (n.userInfo?[AVCaptureSessionErrorKey] as? NSError)?.localizedDescription ?? "unknown"
                AlethesLog.capture.error("capture session runtime error: \(e)")
                self?.onFailure?("The camera stopped: \(e)")
            },
            nc.addObserver(forName: AVCaptureSession.wasInterruptedNotification, object: session, queue: nil) { [weak self] n in
                let reason = (n.userInfo?[AVCaptureSessionInterruptionReasonKey] as? NSNumber).map { "reason \($0.intValue)" } ?? "unknown reason"
                AlethesLog.capture.error("capture session interrupted: \(reason)")
                self?.onFailure?("The camera was interrupted (\(reason)).")
            },
            nc.addObserver(forName: ProcessInfo.thermalStateDidChangeNotification, object: nil, queue: nil) { [weak self] _ in
                let state = ProcessInfo.processInfo.thermalState
                AlethesLog.capture.notice("thermal state \(state.rawValue)")
                if state == .serious || state == .critical {
                    self?.onPressure?("the phone got hot (thermal state \(state == .serious ? "serious" : "critical"))")
                }
            },
        ]
        pressure = front?.observe(\.systemPressureState, options: [.new]) { [weak self] d, _ in
            let level = d.systemPressureState.level
            AlethesLog.capture.notice("system pressure \(level.rawValue), factors \(d.systemPressureState.factors.rawValue)")
            if level == .serious || level == .critical || level == .shutdown {
                self?.onPressure?("the camera system came under pressure (\(level.rawValue))")
            }
        }
        await withCheckedContinuation { (k: CheckedContinuation<Void, Never>) in
            control.async {
                if !self.session.isRunning {
                    self.session.startRunning()
                }
                AlethesLog.capture.notice("capture session running: \(self.session.isRunning)")
                k.resume()
            }
        }
    }

    // How long after a refresh the front camera's frames start, for whoever draws; safe after `stop`.
    var frameStart: @Sendable () -> Double? {
        let k = keeper
        return { k?.frameStart }
    }

    func stop() {
        keeper?.stop()
        keeper = nil
        observers.forEach(NotificationCenter.default.removeObserver)
        observers = []
        pressure?.invalidate()
        pressure = nil
        onFailure = nil
        onPressure = nil
        setHandlers(video: nil, audio: nil)
        control.async {
            self.setTorchNow(0)
            self.unlockExposure()
            if self.session.isRunning {
                self.session.stopRunning()
            }
        }
    }

    // Stops the back camera's frames without touching the session's shape: the front camera
    // keeps delivering and the LED stays drivable.
    func disableBack() {
        recordsBack = false
        backSamples.async {
            self.onBack = nil
        }
        control.async {
            self.backConnection?.isEnabled = false
            AlethesLog.capture.notice("back camera connection disabled")
        }
    }

    var clock: CMClock { session.synchronizationClock ?? CMClockGetHostTimeClock() }

    // The sensor format, which is landscape: its width becomes the portrait frame's long side.
    var formatInfo: (width: Int, height: Int, fov: Double?) { Self.info(front) }
    var backFormatInfo: (width: Int, height: Int, fov: Double?) { Self.info(back) }

    private static func info(_ d: AVCaptureDevice?) -> (width: Int, height: Int, fov: Double?) {
        guard let d else { return (0, 0, nil) }
        let dim = dims(d.activeFormat)
        let fov = Double(d.activeFormat.videoFieldOfView)
        return (Int(dim.width), Int(dim.height), fov > 0 ? fov : nil)
    }

    var intrinsics: Intrinsics? { samples.sync { seen.intrinsics } }
    var backIntrinsics: Intrinsics? { backSamples.sync { seenBack.intrinsics } }
    var focalChanges: [(pts: Double, fx: Double)] { samples.sync { focal } }
    var backFocalChanges: [(pts: Double, fx: Double)] { backSamples.sync { backFocal } }

    var stabilizationActive: Bool {
        guard let c = videoOut.connection(with: .video) else { return false }
        return c.activeVideoStabilizationMode != .off
    }

    var exposure: Exposure? {
        guard let d = front else { return nil }
        return Exposure(duration: d.exposureDuration.seconds, iso: Double(d.iso), offset: Double(d.exposureTargetOffset))
    }

    // Fixes exposure at exactly this time and ISO, and white balance and focus as they are.
    // Call once auto exposure and white balance have settled; later calls only move exposure.
    func lockExposure(duration: Double, iso: Double) async -> (exposure: Bool, whiteBalance: Bool) {
        guard let d = front, (try? d.lockForConfiguration()) != nil else { return (false, false) }
        defer { d.unlockForConfiguration() }
        var w = d.whiteBalanceMode == .locked
        if !w, d.isWhiteBalanceModeSupported(.locked) {
            d.whiteBalanceMode = .locked
            w = true
        }
        if d.focusMode != .continuousAutoFocus, d.isFocusModeSupported(.continuousAutoFocus) {
            d.focusMode = .continuousAutoFocus
        }
        guard d.isExposureModeSupported(.custom) else {
            if d.isExposureModeSupported(.locked) {
                d.exposureMode = .locked
                return (true, w)
            }
            return (false, w)
        }
        let f = d.activeFormat
        let t = CMTimeClampToRange(CMTime(seconds: duration, preferredTimescale: 1_000_000), range: CMTimeRange(start: f.minExposureDuration, end: f.maxExposureDuration))
        let i = min(f.maxISO, max(f.minISO, Float(iso)))
        await withCheckedContinuation { (k: CheckedContinuation<Void, Never>) in
            d.setExposureModeCustom(duration: t, iso: i) { _ in k.resume() }
        }
        return (true, w)
    }

    private func unlockExposure() {
        guard let d = front, (try? d.lockForConfiguration()) != nil else { return }
        if d.isExposureModeSupported(.continuousAutoExposure) {
            d.exposureMode = .continuousAutoExposure
        }
        if d.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance) {
            d.whiteBalanceMode = .continuousAutoWhiteBalance
        }
        d.unlockForConfiguration()
    }

    // True if the LED really lights while the cameras run.
    func probeTorch() async -> Bool {
        guard let b = back, b.hasTorch, b.isTorchAvailable else {
            AlethesLog.capture.notice("torch probe: no drivable LED")
            return false
        }
        setTorch(0.05)
        try? await Task.sleep(nanoseconds: 250_000_000)
        let lit = b.isTorchActive
        setTorch(0)
        AlethesLog.capture.notice("torch probe: LED \(lit ? "lights" : "does not light") while the cameras run (multi camera \(multiCam))")
        return lit
    }

    func setTorch(_ level: Double) {
        control.async {
            self.setTorchNow(level)
        }
    }

    private func setTorchNow(_ level: Double) {
        guard let b = back, b.hasTorch, (try? b.lockForConfiguration()) != nil else { return }
        defer { b.unlockForConfiguration() }
        if level <= 0 {
            if b.torchMode != .off {
                b.torchMode = .off
            }
        } else if b.isTorchAvailable {
            try? b.setTorchModeOn(level: min(Float(level), AVCaptureDevice.maxAvailableTorchLevel))
        }
    }

    // A 3x3 column-major float matrix in a CFData; it describes the buffer it is attached to.
    // What comes back is for the upright picture.
    private func readIntrinsics(_ sample: CMSampleBuffer, turn: Int) -> Intrinsics? {
        guard let data = CMGetAttachment(sample, key: kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix, attachmentModeOut: nil) as? Data, data.count >= 48,
              let pb = CMSampleBufferGetImageBuffer(sample)
        else { return nil }
        let m = data.withUnsafeBytes { raw in (0..<12).map { raw.loadUnaligned(fromByteOffset: $0 * 4, as: Float.self) } }
        return Intrinsics(fx: Double(m[0]), fy: Double(m[5]), cx: Double(m[8]), cy: Double(m[9]), width: CVPixelBufferGetWidth(pb), height: CVPixelBufferGetHeight(pb)).turned(turn)
    }

    // Kept to the changes worth a tenth of a pixel at the picture's edge, and to the last ten minutes at thirty a second.
    private func follow(_ sample: CMSampleBuffer, turn: Int, _ list: inout [(pts: Double, fx: Double)]) {
        guard let k = readIntrinsics(sample, turn: turn) else { return }
        if let last = list.last, abs(k.fx - last.fx) < last.fx * 5e-5 { return }
        if list.count >= 18000 { list.removeFirst(9000) }
        list.append((CMSampleBufferGetPresentationTimeStamp(sample).seconds, k.fx))
    }

    // The matrix should describe the rotated buffer: principal point near its centre, focal
    // length matching the field of view across the long side.
    private func check(_ i: Intrinsics, _ name: String, fov: Double?) {
        AlethesLog.capture.notice(String(format: "%@ intrinsics for %dx%d: fx %.1f fy %.1f cx %.1f cy %.1f", name, i.width, i.height, i.fx, i.fy, i.cx, i.cy))
        let expected = fov.map { Double(max(i.width, i.height)) / 2 / tan($0 * .pi / 360) }
        let centred = abs(i.cx - Double(i.width) / 2) < Double(i.width) * 0.1 && abs(i.cy - Double(i.height) / 2) < Double(i.height) * 0.1
        let focal = expected.map { abs(i.fx - $0) < $0 * 0.15 } ?? true
        if !centred || !focal {
            AlethesLog.capture.error(String(format: "%@ intrinsics look wrong for a %dx%d buffer: expected cx %.0f cy %.0f fx about %.0f; they may describe the unrotated sensor frame", name, i.width, i.height, Double(i.width) / 2, Double(i.height) / 2, expected ?? 0))
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        if output !== audioOut { keeper?.saw(output === videoOut ? 0 : 1, CMSampleBufferGetPresentationTimeStamp(sampleBuffer).seconds) }
        if output === videoOut {
            if seen.intrinsics == nil, seen.frames < 90 {
                seen.frames += 1
                seen.intrinsics = readIntrinsics(sampleBuffer, turn: turn)
                if let i = seen.intrinsics {
                    check(i, "front", fov: formatInfo.fov)
                }
            }
            follow(sampleBuffer, turn: turn, &focal)
            onVideo?(sampleBuffer)
        } else if output === backOut {
            guard let onBack else { return }
            if seenBack.intrinsics == nil, seenBack.frames < 90 {
                seenBack.frames += 1
                seenBack.intrinsics = readIntrinsics(sampleBuffer, turn: backTurn)
                if let i = seenBack.intrinsics {
                    check(i, "back", fov: backFormatInfo.fov)
                }
            }
            follow(sampleBuffer, turn: backTurn, &backFocal)
            onBack(sampleBuffer)
        } else if output === audioOut {
            onAudio?(sampleBuffer)
        }
    }
}
#endif
