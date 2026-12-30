import AVFoundation
import AlethesKit
import CoreGraphics
import Foundation
import SwiftUI

public struct RecordHUD: Equatable, Sendable {
    public struct WitnessLine: Equatable, Sendable, Identifiable {
        public var id: String { short }
        public var short: String
        public var received: Int
        public var included: Int
        public var pending: Int
        public var ok: Bool
        public var tickAgeMs: UInt64?

        public init(short: String, received: Int, included: Int, pending: Int, ok: Bool, tickAgeMs: UInt64?) {
            self.short = short
            self.received = received
            self.included = included
            self.pending = pending
            self.ok = ok
            self.tickAgeMs = tickAgeMs
        }
    }

    public init() {}

    public var segments = 0
    public var slots = 0
    public var elapsed = 0.0
    public var lastWindowMs: Int64?
    public var tickAgeMs: UInt64?
    public var holding = false
    public var witnesses: [WitnessLine] = []
}

func describe(_ error: Error) -> String {
    switch error {
    case let e as EngineError: return e.description
    case let e as WitnessError: return e.description
    case let e as CaptureError: return e.description
    case let e as ValidatorError: return e.description
    case let e as FastError: return e.description
    default: return error.localizedDescription
    }
}

// The size of the frames each camera delivers, noted before the recording so its encoder exists in time.
final class FrameSizes: @unchecked Sendable {
    private let lock = NSLock()
    private var sizes: [(Int, Int)?] = [nil, nil]

    func note(_ camera: Int, _ sample: CMSampleBuffer) {
        guard let b = CMSampleBufferGetImageBuffer(sample) else { return }
        let s = (CVPixelBufferGetWidth(b), CVPixelBufferGetHeight(b))
        lock.lock()
        sizes[camera] = s
        lock.unlock()
    }

    func size(_ camera: Int) -> (Int, Int)? {
        lock.lock()
        defer { lock.unlock() }
        return sizes[camera]
    }
}

// Runs one recording: notaries, cameras, the on-screen challenge, and the bundle. The cameras,
// the motion sensor and the encoders talk to the recorder on their own threads; this object,
// on the main thread, only draws each slot and keeps the notes.
@MainActor
public final class RecordController: ObservableObject {
    public enum Phase: Equatable {
        case idle
        case preparing(String)
        case recording
        case finishing
        case finished(URL)
        case failed(String)
    }

    @Published public private(set) var phase = Phase.idle
    @Published public private(set) var hud = RecordHUD()
    @Published public private(set) var notes: [String] = []
    @Published public private(set) var previewReady = false
    // seconds left to point the phone the way it will record, 0 while the session opens
    // the lit pattern is up and the exposure is settling on it
    @Published public private(set) var arming = false
    // what the camera makes of how the phone is held; decides what may be drawn over the pattern
    @Published public private(set) var situation = Situation.unknown
    @Published public private(set) var qrDrawn = true
    @Published public private(set) var cameras = 1

    // the pattern screen; a slot's finished images are swapped into its layers on the display link
    public let display = PatternDisplay()

    private var task: Task<Void, Never>?
    private var fast: FastRecorder?
    private let frames = FrameClock()
    private let motion = MotionRecorder()
    private var hostClock = ClockMap()
    // capture-clock seconds minus host-clock seconds
    private var clockShift = 0.0
    private var emitters: UInt8 = 0
    private var startedAt = 0.0
    private var frameCount = 0
    private var torchLevel = 0.0
    private var drawMs = (total: 0.0, max: 0.0, count: 0)
    // slots are painted off the main thread, which only hears of them
    private var painting = false
    // what the person is asked to do now
    @Published public private(set) var action: String?
    #if os(iOS)
    private lazy var prompter = Prompter()
    private var sound: SoundLoop?
    private lazy var surroundings = Surroundings()
    #endif
    private var info = CaptureInfo(deviceModel: DeviceInfo.machine)
    private var bundleDir: URL?
    private var stopping = false
    private var layoutMismatchNoted = false
    private var layoutModules = 0
    private var moduleMismatchNoted = false
    private let detector = SituationDetector()
    private var tracker: SituationTracker?
    private var watching = 0
    private var armed = Situation.unknown
    private var armLight: (light: ScreenMeter.Light, time: Double)?
    private var armSeen = 0
    private var exposureBase: Double?
    private var exposureChangedAt = -Double.infinity
    private var exposureBusy = false
    private var brightness = 1.0
    // why the recording must not begin after all
    private var gaveUp: String?
    private let pace = Pace()
    private static let screenShareKey = "screenShareOfRoom"
    private var mirrorMeter = MirrorMeter(share: UserDefaults.standard.object(forKey: RecordController.screenShareKey) as? Double)
    private var secondRunning = false
    #if os(iOS)
    private(set) var pipeline: CapturePipeline?
    #endif

    public init() {
        display.onSize = { [weak self] s in self?.emitterDrawn(size: s) }
    }

    public var isBusy: Bool {
        switch phase {
        case .preparing, .recording, .finishing: return true
        default: return false
        }
    }

    public func reset() {
        if !isBusy {
            phase = .idle
            notes = []
        }
    }

    // The session's open block declares no mode: it is written before anything can be detected.
    // What was detected goes in capture.json.
    public func start(settings: AppSettings, store: RecordingStore) {
        guard !isBusy else { return }
        notes = []
        hud = RecordHUD()
        display.clear()
        torchLevel = 0
        drawMs = (0, 0, 0)
        bundleDir = nil
        fast = nil
        stopping = false
        layoutMismatchNoted = false
        moduleMismatchNoted = false
        arming = false
        situation = .unknown
        qrDrawn = true
        cameras = 1
        armed = .unknown
        armLight = nil
        armSeen = 0
        tracker = nil
        exposureBase = nil
        exposureChangedAt = -.infinity
        exposureBusy = false
        brightness = 1
        gaveUp = nil
        mirrorMeter = MirrorMeter(share: mirrorMeter.share)
        secondRunning = false
        phase = .preparing("Contacting notaries")
        AlethesLog.app.notice("record start: notaries \(settings.witnessURLs.joined(separator: ", ")), slot \(settings.fastSlotMs) ms, both cameras \(settings.bothCameras), LED \(settings.wantsLED), phone beacons \(settings.clientBeacon)")
        task = Task { [weak self] in
            await self?.run(settings: settings, store: store)
        }
    }

    private func note(_ s: String) {
        notes.append(s)
        info.extra.notes.append(s)
        AlethesLog.app.error("note: \(s)")
    }

    // What is known so far, for a recording that is cut off. Once it closes the file is signed and stays as it is.
    private func keepInfo() {
        guard phase == .recording, let dir = bundleDir else { return }
        try? info.save(dir: dir)
    }

    // now, on the clock the video frames are stamped with
    private var captureNow: Double { ClockMap.hostNow + clockShift }

    private func run(settings: AppSettings, store: RecordingStore) async {
        do {
            info = CaptureInfo(deviceModel: DeviceInfo.machine)
            info.extra.app = DeviceInfo.deviceString
            guard !settings.witnessURLs.isEmpty else { throw EngineError.config("No notary address is set.") }

            #if os(iOS)
            _ = try await CapturePipeline.authorize()
            let cam = CapturePipeline()
            // the block protocol has no sound part, so the microphone stays off
            try cam.configure(resolution: settings.resolution, recordBack: settings.bothCameras, torch: settings.wantsLED, audio: false, preview: true)
            pipeline = cam
            cam.onFailure = { [weak self] why in
                Task { @MainActor in
                    self?.note(why)
                    if case .preparing = self?.phase { self?.gaveUp = why }
                    self?.stop(reason: "capture failure")
                }
            }
            cam.onPressure = { [weak self] why in
                Task { @MainActor in
                    self?.stopSecondCamera(why)
                }
            }
            async let answering = FastRecorder.resolve(settings.witnessURLs)
            await cam.start()
            previewReady = true
            let cameraStarted = Date()
            for n in cam.notes {
                note(n)
            }
            if settings.bothCameras, !cam.recordsBack {
                let why = cam.backRefusal ?? "the back camera is unavailable"
                note("Recording with the front camera only: \(why).")
                info.extra.secondCamera = "not recorded: \(why)"
            } else if !settings.bothCameras {
                info.extra.secondCamera = "not recorded: switched off"
            }
            cameras = cam.recordsBack ? 2 : 1
            let captureClock = ClockMap(clock: cam.clock)
            hostClock = ClockMap()
            clockShift = (hostClock.offsetMs - captureClock.offsetMs) / 1000

            let found = await answering
            for e in found.errors {
                note(e)
            }
            guard !found.notaries.isEmpty else { throw EngineError.config("No notary is reachable.") }
            AlethesLog.app.notice("notaries answering: \(found.notaries.map { "\($0.url) key \($0.key.prefix(8))" }.joined(separator: ", "))")
            try Task.checkCancellation()

            phase = .preparing("Locking exposure and white balance")
            // Exposure has to settle on the view that will be recorded: the pattern layout, lit.
            // A camera that reads it there is looking at a reflection.
            ScreenControl.raise()
            let detector = self.detector
            detector.turn = cam.turn
            detector.onRead { [weak self] r, n in
                Task { @MainActor in
                    self?.handle(r, watch: n)
                }
            }
            watching = detector.watch(for: settings.emitQR ? .texts(Set(QRCode.placeholderTexts)) : nil)
            let sizes = FrameSizes()
            cam.setHandlers(video: {
                sizes.note(0, $0)
                detector.offer($0)
            }, audio: nil, back: cam.recordsBack ? { sizes.note(1, $0) } : nil)
            arming = true
            let settle = max(CaptureTuning.litSeconds, CaptureTuning.settleSeconds - Date().timeIntervalSince(cameraStarted))
            try await Task.sleep(nanoseconds: UInt64(settle * 1e9))
            // the screen was in the picture if the last look, within a second, read it
            let lit = armLight.flatMap { captureNow - $0.time < 1.0 ? $0.light : nil }
            armed = lit != nil ? .reflected : .unknown
            AlethesLog.capture.notice("before recording the camera \(armed == .reflected ? "read the screen's reflection" : "did not read the screen"): \(self.armSeen) of \(detector.stats.checked) frames, \(Int(detector.stats.meanCheckMs)) ms a frame")
            if let l = cam.exposureLimits {
                info.exposureLimits = .init(l)
            }
            info.exposureEvents = []
            var gain = lit.flatMap { ExposurePlanner.gain(for: $0) } ?? 1, dim = 1.0
            if let lit, ExposurePlanner.clips(lit), let e = cam.exposure, e.duration * e.iso > 0 {
                mirrorMeter.room = e.duration * e.iso
                let p = mirrorMeter.plan()
                (gain, dim) = (p.exposure / mirrorMeter.room, p.brightness)
            }
            let locked = await lockExposure(cam, gain: gain, reason: lit == nil ? "start" : "start, metered on the reflected screen")
            if CaptureTuning.reflectedScreenBrightness == nil { setBrightness(dim, reason: "start") }
            info.exposureLocked = locked.exposure
            info.wbLocked = locked.whiteBalance
            if !locked.exposure || !locked.whiteBalance {
                note("Exposure or white balance could not be locked; colour evidence will be weaker.")
            }

            var torchUsable = false
            if settings.wantsLED {
                torchUsable = await cam.probeTorch()
                if !torchUsable {
                    note(cam.multiCam ? "The LED did not light; the LED emitter is off for this session." : "The LED cannot be driven while only the front camera runs on this device; the LED emitter is off for this session.")
                }
            }
            info.extra.torch = settings.wantsLED ? (torchUsable ? "on" : "requested, unavailable") : "off"
            info.extra.torchMaxLevel = torchUsable ? CaptureTuning.torchMaxLevel : nil
            info.extra.session = cam.multiCam ? (cam.recordsBack ? "multi camera, front and back recorded" : "multi camera (back camera opened for the LED, not recorded)") : "single camera"
            info.extra.formats = cam.formatLog
            info.extra.hardwareCost = cam.hardwareCost.map(Double.init)
            info.extra.systemPressureCost = cam.systemPressureCost.map(Double.init)
            emitters = settings.emitters(torchUsable: torchUsable)

            if settings.recordsSound, await SoundLoop.allowed() {
                let s = SoundLoop()
                do {
                    try s.prepare(aloud: emitters & FastRecorder.emitActions != 0)
                    sound = s
                    info.extra.sound = s.route
                } catch {
                    await s.stop()
                    note("The sound could not be recorded: \(describe(error)).")
                }
            }
            if emitters & FastRecorder.emitActions != 0 { prompter.prepare(shared: sound != nil) }

            phase = .preparing("Opening the session")
            guard let front = sizes.size(0) else { throw EngineError.config("The front camera delivered no frames.") }
            let dir = store.newBundleDir()
            bundleDir = dir
            var cfg = FastRecorder.Config(notaries: found.notaries, directory: dir)
            cfg.slotMs = UInt32(settings.fastSlotMs)
            cfg.frameMs = UInt32(1000 / CaptureTuning.fps)
            cfg.emitters = emitters
            cfg.device = DeviceInfo.deviceString
            cfg.ownBeacons = settings.clientBeacon
            let fast = try await FastRecorder.open(cfg)
            self.fast = fast
            try Task.checkCancellation()
            try fast.addCamera(0, width: front.0, height: front.1, turn: cam.turn, fps: CaptureTuning.fps)
            secondRunning = false
            if cam.recordsBack {
                if let back = sizes.size(1), (try? fast.addCamera(1, width: back.0, height: back.1, turn: cam.backTurn, fps: cam.backFps)) != nil {
                    secondRunning = true
                } else {
                    note("The back camera delivered no frames an encoder could take; recording with the front camera only.")
                    info.extra.secondCamera = "not recorded: no encoder"
                    cameras = 1
                }
            }

            // device motion is stamped on the host clock, the recorder's own
            motion.timeOffset = 0
            motion.onSample = { fast.motion(t: $0.t, rotation: $0.rotation, acceleration: $0.acceleration, gravity: $0.gravity, attitude: $0.attitude) }
            motion.start()
            let shift = clockShift
            let both = secondRunning
            cam.setHandlers(video: {
                fast.frame($0, camera: 0, shift: shift)
                detector.offer($0)
            }, audio: nil, back: both ? { fast.frame($0, camera: 1, shift: shift) } : nil)

            let f = cam.formatInfo
            info.frame = .init(width: front.0, height: front.1, fps: CaptureTuning.fps, codec: "hevc")
            info.hfovDeg = f.fov
            info.hfovAxis = f.fov == nil ? nil : "long"
            info.videoMirrored = cam.mirrored
            info.stabilization = cam.stabilizationActive ? "on" : "off"
            info.ptsToWallMs = captureClock.offsetMs
            let drawQR = emitters & FastRecorder.emitQR != 0
            if let m = ScreenControl.metrics {
                info.screen = .init(m)
                info.extra.safeAreaPt = [m.topInsetPt, m.bottomInsetPt]
                // every slot's text is 24 characters, so one probe gives the module count of them all
                layoutModules = drawQR ? QRCode.symbol(String(repeating: "A", count: 24))?.modules ?? 0 : 0
                info.layout = .init(mirror: m, modules: layoutModules)
            } else {
                info.layout = .init(mode: 2)
            }
            info.extra.videoRotationDegrees = cam.rotation
            info.extra.rotationSource = cam.rotationSource
            info.extra.secondCameraRotationDegrees = secondRunning ? cam.backRotation : nil
            info.extra.audio = false
            info.extra.imuRateHz = MotionRecorder.rateHz
            info.extra.imuAvailable = motion.available
            info.extra.imuClockShiftSeconds = 0
            info.extra.displayRefreshHz = ScreenControl.refreshHz
            info.extra.screenUpdateLatencyMsEstimate = ScreenControl.refreshHz.map { 1000 / $0 }
            info.extra.slotMs = Int(cfg.slotMs)
            info.extra.commitMs = Int(cfg.frameMs)
            info.extra.colourHoldMs = FastRecorder.colourHoldMs
            info.extra.protocolVersion = 2
            info.extra.bitrates = [FastRecorder.bitrate(camera: 0, width: front.0, height: front.1, fps: CaptureTuning.fps)]
                + (secondRunning ? sizes.size(1).map { [FastRecorder.bitrate(camera: 1, width: $0.0, height: $0.1, fps: cam.backFps)] } ?? [] : [])
            if cam.stabilizationActive {
                note("Video stabilisation could not be switched off; geometry in the frames is not exact.")
            }

            if let gaveUp { throw EngineError.config(gaveUp) }
            #if os(iOS)
            guard UIApplication.shared.applicationState != .background else { throw EngineError.config("The app was left before the recording began.") }
            #endif
            info.detectedSituation = Situation.unknown.rawValue
            var seenBefore = CaptureInfo.SituationStats()
            seenBefore.beforeRecording = armed.rawValue
            info.extra.situation = seenBefore
            // from here on only this session's own symbols count
            tracker = SituationTracker(start: captureNow)
            watching = detector.watch(for: drawQR ? Hash32(hex: fast.sessionHex).map { .session($0) } : nil)
            ScreenControl.raise()
            startedAt = ClockMap.hostNow
            pace.start()
            frameCount = 0
            arming = false
            display.clear()
            phase = .recording
            AlethesLog.app.notice("recording: bundle \(dir.lastPathComponent), session \(fast.sessionHex.prefix(8)), emitters \(emitters), capture \(info.extra.session), front \(front.0)x\(front.1), back \(sizes.size(1).map { "\($0.0)x\($0.1)" } ?? "none"), formats \(cam.formatLog.joined(separator: "; ")), rotation \(cam.rotation) (\(cam.rotationSource)), mirrored \(cam.mirrored), IMU \(motion.available), capture clock \(String(format: "%.4f", clockShift)) s from the host clock")
            sound?.begin(wallMs: { fast.wallMs($0) }, kept: { fast.info($0) })
            if settings.recordsPlace { surroundings.start { fast.info($0) } }
            painting = display.begin(drawQR: emitters & FastRecorder.emitQR != 0, colour: emitters & FastRecorder.emitScreen != 0, due: { fast.slotDue(at: $0) }, frameStart: cam.frameStart) { [weak self] d, ms in
                DispatchQueue.main.async { MainActor.assumeIsolated { self?.shown(d, ms) } }
            }
            frames.start { [weak self] target, interval in
                MainActor.assumeIsolated {
                    self?.frame(target, interval)
                }
            }
            #else
            throw CaptureError.unsupported
            #endif
        } catch {
            // the session was opened but nothing was filmed: end it and leave no empty recording
            if let f = fast {
                _ = try? await f.close(drain: 0) { [info] _ in info }
            }
            if let dir = bundleDir {
                try? FileManager.default.removeItem(at: dir)
                bundleDir = nil
            }
            await cleanup()
            AlethesLog.app.error("record start failed: \(describe(error))")
            phase = error is CancellationError ? .idle : .failed(describe(error))
        }
    }

    public func cancel() {
        if case .preparing = phase {
            task?.cancel()
        }
    }

    // Once per display refresh. Where slots are not painted, also ask whether one starts at this refresh and,
    // if so, put it on the layers.
    private func frame(_ target: Double, _ interval: Double) {
        guard phase == .recording, let fast else { return }
        frameCount += 1
        if !painting, let d = fast.slotDue(at: target) {
            let t0 = ClockMap.hostNow
            show(d)
            shown(d, (ClockMap.hostNow - t0) * 1000)
        }
        if frameCount % 30 == 0 {
            refreshHUD(fast)
        }
    }

    private func show(_ d: FastDrawing) {
        display.show(d, drawQR: emitters & FastRecorder.emitQR != 0, colour: emitters & FastRecorder.emitScreen != 0)
    }

    // What follows from a slot being on its way to the glass.
    private func shown(_ d: FastDrawing, _ ms: Double) {
        guard phase == .recording else { return }
        drawMs = (drawMs.total + ms, max(drawMs.max, ms), drawMs.count + 1)
        if display.modules != layoutModules, display.modules > 0, !moduleMismatchNoted {
            moduleMismatchNoted = true
            note("Slot \(d.slot) has \(display.modules)-module QR symbols, not the \(layoutModules) that capture.json describes.")
        }
        if let a = d.action {
            action = a
            #if os(iOS)
            prompter.say(a)
            #endif
        }
        #if os(iOS)
        sound?.slot(d.slot, d.soundSeed)
        // the pattern's own levels stop at 0.4; the pipeline sets the LED on a queue of its own
        if emitters & FastRecorder.emitTorch != 0, d.torchLevel != torchLevel {
            torchLevel = d.torchLevel
            pipeline?.setTorch(d.torchLevel)
        }
        #endif
        if hud.holding == d.anchored {
            hud.holding = !d.anchored
            AlethesLog.session.notice("slot \(d.slot): \(d.anchored ? "a notary is live again" : "no notary is live; patterns go on, undated")")
        }
    }

    private func refreshHUD(_ fast: FastRecorder) {
        let l = fast.live
        var h = RecordHUD()
        h.segments = l.frames[0]
        h.slots = l.slots
        h.elapsed = ClockMap.hostNow - startedAt
        h.holding = !l.anchored
        if h != hud {
            hud = h
        }
    }

    // MARK: situation and exposure

    private func apply(_ tr: SituationTracker) {
        detector.effort = tr.effort
        display.setQRVisible(tr.qrDrawn)
        if qrDrawn != tr.qrDrawn {
            qrDrawn = tr.qrDrawn
        }
    }

    private func handle(_ r: SituationDetector.Read, watch: Int) {
        guard watch == watching else { return }
        if arming {
            if r.found {
                armSeen += 1
            }
            armLight = r.light.map { ($0, r.time) } ?? (r.found ? armLight : nil)
            return
        }
        guard phase == .recording || phase == .finishing, var tr = tracker else { return }
        let changed = tr.read(at: r.time, found: r.found, face: r.face)
        tracker = tr
        apply(tr)
        if changed {
            situationChanged(tr.situation)
        }
        meter(r, tr.situation)
    }

    private func situationChanged(_ s: Situation) {
        situation = s
        info.detectedSituation = tracker?.overall.rawValue
        info.situationSpans = tracker?.spans.map(CaptureInfo.SituationSpan.init)
        let st = detector.stats
        AlethesLog.capture.notice("situation \(s.rawValue): the session's QR was read in \(st.seen) of \(st.checked) frames checked, \(st.skippedBusy) skipped, \(Int(st.meanCheckMs)) ms a frame")
        #if os(iOS)
        if s != .reflected, let e = pipeline?.exposure {
            // nothing to meter on but the scene: go where auto exposure would
            let why = s == .direct ? "direct" : "reflection lost"
            mirrorMeter.stop()
            // a mirror lost for a moment comes back, so only a face up close brings the display up at once
            if s == .direct { setBrightness(1, reason: why) }
            if s == .direct || mirrorMeter.room > e.duration * e.iso * 1.5 {
                adjustExposure(gain: pow(2, -e.offset), reason: why, force: true)
            }
        } else if s == .reflected, let b = CaptureTuning.reflectedScreenBrightness {
            setBrightness(b, reason: "reflected")
        }
        #endif
        keepInfo()
    }

    private func meter(_ r: SituationDetector.Read, _ s: Situation) {
        #if os(iOS)
        // a frame from before the last change says nothing about the exposure in force
        guard let e = pipeline?.exposure, !exposureBusy, r.time > exposureChangedAt + 0.1 else { return }
        let share = mirrorMeter.share
        if let m = mirrorMeter.read(r, s, exposure: e.duration * e.iso, brightness: brightness, changedAt: exposureChangedAt, at: captureNow),
           captureNow - exposureChangedAt >= (m.urgent ? ExposurePlanner.minSecondsWhileClipping : MirrorMeter.settleSeconds) {
            adjustExposure(gain: m.gain, reason: m.reason, urgent: true)
            if CaptureTuning.reflectedScreenBrightness == nil, abs(m.brightness - brightness) > 0.01 {
                setBrightness(m.brightness, reason: m.reason)
                exposureChangedAt = captureNow
            }
        }
        if mirrorMeter.share != share { UserDefaults.standard.set(mirrorMeter.share, forKey: Self.screenShareKey) }
        #endif
    }

    private func setBrightness(_ b: Double, reason: String) {
        guard abs(b - brightness) > 0.01 else { return }
        brightness = b
        ScreenControl.set(brightness: b)
        #if os(iOS)
        if let e = pipeline?.exposure {
            record(.init(ptsSeconds: CaptureInfo.round3(captureNow), reason: String(format: "screen brightness %.2f, %@", b, reason), iso: e.iso, durationSeconds: e.duration, bias: bias(e.duration * e.iso)))
        }
        #endif
    }

    private func bias(_ product: Double) -> Double {
        guard let base = exposureBase, base > 0, product > 0 else { return 0 }
        return (log2(product / base) * 100).rounded() / 100 + 0
    }

    private func record(_ e: CaptureInfo.ExposureEvent) {
        info.exposureEvents = (info.exposureEvents ?? []) + [e]
        AlethesLog.capture.notice(String(format: "exposure event at %.3f s: %@, ISO %.0f, 1/%.0f s, %+.2f EV", e.ptsSeconds, e.reason, e.iso, 1 / max(e.durationSeconds, 1e-6), e.bias))
    }

    #if os(iOS)
    @discardableResult
    private func lockExposure(_ cam: CapturePipeline, gain: Double, reason: String) async -> (exposure: Bool, whiteBalance: Bool) {
        guard let e = cam.exposure, let limits = cam.exposureLimits else { return (false, false) }
        if exposureBase == nil {
            exposureBase = e.duration * e.iso
            mirrorMeter.room = e.duration * e.iso
        }
        let next = ExposurePlanner.split(duration: e.duration, iso: e.iso, gain: gain, limits: limits)
        exposureChangedAt = captureNow
        let r = await cam.lockExposure(duration: next.duration, iso: next.iso)
        record(.init(ptsSeconds: CaptureInfo.round3(captureNow), reason: reason, iso: (next.iso * 10).rounded() / 10, durationSeconds: next.duration, bias: bias(next.duration * next.iso)))
        info.exposureBias = bias(next.duration * next.iso)
        if reason == "direct" { mirrorMeter.room = next.duration * next.iso }
        return r
    }
    #endif

    // At most one change a second, so the picture's brightness is steady between the events, unless the screen is blown out.
    private func adjustExposure(gain: Double, reason: String, force: Bool = false, urgent: Bool = false) {
        #if os(iOS)
        guard let cam = pipeline, let e = cam.exposure, let limits = cam.exposureLimits, !exposureBusy else { return }
        guard captureNow - exposureChangedAt >= (urgent ? ExposurePlanner.minSecondsWhileClipping : ExposurePlanner.minSecondsBetweenChanges) else {
            if force {
                // too soon after the last change: try again when the second is over
                let wait = ExposurePlanner.minSecondsBetweenChanges - (captureNow - exposureChangedAt)
                Task { [weak self] in
                    try? await Task.sleep(nanoseconds: UInt64(max(0.05, wait) * 1e9))
                    if let self, self.phase == .recording, let now = self.pipeline?.exposure {
                        self.adjustExposure(gain: pow(2, -now.offset), reason: reason)
                    }
                }
            }
            return
        }
        let next = ExposurePlanner.split(duration: e.duration, iso: e.iso, gain: gain, limits: limits)
        let step = log2(next.duration * next.iso / (e.duration * e.iso))
        guard abs(step) >= 0.1 else { return }
        exposureBusy = true
        Task { [weak self] in
            await self?.lockExposure(cam, gain: gain, reason: reason)
            self?.exposureBusy = false
            self?.keepInfo()
        }
        #endif
    }

    // Heat or load: the back camera goes, the recording carries on with the front one.
    private func stopSecondCamera(_ why: String) {
        guard secondRunning, phase == .recording else { return }
        secondRunning = false
        cameras = 1
        #if os(iOS)
        pipeline?.disableBack()
        #endif
        note("The back camera stopped because \(why); recording continues with the front camera.")
        info.extra.secondCamera = "stopped: \(why)"
        info.extra.secondCameraStoppedPtsSeconds = CaptureInfo.round3(captureNow)
        fast?.stopCamera(1)
    }

    // The pattern layout reports the size it was laid out at. Its millimetre positions in
    // capture.json assume that is the whole screen.
    public func emitterDrawn(size: CGSize) {
        guard phase == .recording || arming else { return }
        info.extra.drawnSizePt = [Double(size.width), Double(size.height)]
        guard let m = ScreenControl.metrics else { return }
        if abs(m.widthPt - size.width) > 0.5 || abs(m.heightPt - size.height) > 0.5 {
            if !layoutMismatchNoted {
                layoutMismatchNoted = true
                note("The pattern layout was drawn at \(Int(size.width))x\(Int(size.height)) pt, not the full \(Int(m.widthPt))x\(Int(m.heightPt)) pt screen; the fiducial positions in capture.json are off.")
            }
        } else {
            AlethesLog.app.notice("pattern layout drawn at \(size.width)x\(size.height) pt, the full screen")
        }
    }

    public func stop(reason: String = "user") {
        guard phase == .recording, !stopping else { return }
        stopping = true
        phase = .finishing
        ScreenControl.beginFinishing()
        AlethesLog.app.notice("record stop (\(reason)) after \(String(format: "%.1f", ClockMap.hostNow - startedAt)) s, \(hud.segments) segments")
        Task { [weak self] in
            await self?.finish()
        }
    }

    private func finish() async {
        frames.stop()
        display.end()
        pace.stop()
        action = nil
        motion.onSample = nil
        var result: Phase
        do {
            guard let fast, let dir = bundleDir else { throw EngineError.notOpen }
            #if os(iOS)
            pipeline?.setHandlers(video: nil, audio: nil)
            if torchLevel > 0 {
                pipeline?.setTorch(0)
            }
            #endif
            let st = detector.stats
            tracker?.finish(at: captureNow)
            let found = tracker?.overall ?? .unknown
            #if os(iOS)
            surroundings.stop()
            await sound?.stop()
            if let n = sound?.restarts, n > 0 { note("The sound was interrupted and started again \(n == 1 ? "once" : "\(n) times").") }
            sound = nil
            #endif
            let s = try await fast.close(drain: 3) { [self] s in captureInfo(s, st, found) }
            for n in s.notes {
                note(n)
            }
            for (url, n) in s.unreceipted.sorted(by: { $0.key < $1.key }) where n > 0 {
                note("\(url) left \(n) blocks without a receipt.")
            }
            AlethesLog.capture.notice("situation over the recording: \(found.rawValue), \(tracker?.spans.count ?? 0) span(s), the session's QR in \(st.seen) of \(st.checked) frames checked, \(info.exposureEvents?.count ?? 0) exposure event(s)")
            AlethesLog.app.notice("fast session \(s.sessionHex.prefix(8)): \(s.commits) commits (\(s.motionCommits) motion only), frames \(s.framesCommitted) committed \(s.framesDropped) dropped \(s.framesFailed) failed, slots \(s.slots) (\(s.missedSlots) missed, \(s.lateSlots) late, \(s.unanchoredSlots) undated), encode ms \(s.encodeMs.map { $0.map { "\($0)" } ?? "-" }.joined(separator: " / ")), frame in to last receipt ms \(s.frameToLastReceiptMs.map { "\($0)" } ?? "-"), drawing a slot \(info.extra.fast?.drawMsMean ?? 0) ms mean \(info.extra.fast?.drawMsMax ?? 0) max")
            result = s.framesCommitted[0] == 0 ? .failed("Nothing was recorded: no frame reached a notary.") : .finished(dir)
        } catch {
            result = .failed(describe(error))
        }
        await cleanup()
        switch result {
        case .finished(let dir): AlethesLog.app.notice("recording saved: \(dir.lastPathComponent), \(info.cameras?.map { "\($0.position) \($0.width)x\($0.height) \($0.codec)" }.joined(separator: ", ") ?? ""), intrinsics \(info.intrinsics != nil), \(info.extra.droppedFrames) frames dropped")
        case .failed(let why): AlethesLog.app.error("recording failed: \(why)")
        default: break
        }
        phase = result
    }

    // Everything about the recording that is told in capture.json, once its frames are counted.
    private func captureInfo(_ s: FastSummary, _ st: SituationDetector.Stats, _ found: Situation) -> CaptureInfo {
        // every time in capture.json is on the files' clock, which starts at the first frame
        let zero = (s.originHost ?? startedAt) + clockShift
        func file(_ t: Double) -> Double { CaptureInfo.round3(t - zero) }
        info.ptsToWallMs = (s.originHost ?? startedAt) * 1000 + s.wallOffsetMs
        info.ptsOriginSeconds = s.originHost
        info.frame.width = s.sizes[0][0]
        info.frame.height = s.sizes[0][1]
        info.frame.codec = "hevc"
        info.extra.firstVideoPtsSeconds = 0
        info.extra.firstVideoWallMs = UInt64(max(0, info.ptsToWallMs))
        info.extra.droppedFrames = s.framesDropped[0] + s.framesFailed[0]
        var front = CaptureInfo.Camera(partKind: 17, position: "front")
        front.width = info.frame.width
        front.height = info.frame.height
        front.fps = info.frame.fps
        front.codec = info.frame.codec
        front.hfovDeg = info.hfovDeg
        var list = [front]
        #if os(iOS)
        if let k = pipeline?.intrinsics {
            // the matrix belongs to the frame it came with; say so if that is not the recorded size
            if k.width == info.frame.width, k.height == info.frame.height {
                info.intrinsics = .init(fx: k.fx, fy: k.fy, cx: k.cx, cy: k.cy)
                list[0].intrinsics = info.intrinsics
                list[0].focal = pipeline.flatMap { CaptureInfo.Camera.changes($0.focalChanges, from: zero) }
            } else {
                note("Intrinsics were delivered for \(k.width)x\(k.height), not the recorded frame size; left out.")
            }
            info.extra.intrinsicsFrame = [k.width, k.height]
        } else {
            note("The camera delivered no intrinsic matrix.")
        }
        if s.framesCommitted[1] > 0, let cam = pipeline {
            var back = CaptureInfo.Camera(partKind: 18, position: "back")
            back.width = s.sizes[1][0]
            back.height = s.sizes[1][1]
            back.fps = cam.backFps
            back.codec = "hevc"
            back.hfovDeg = cam.backFormatInfo.fov
            if let k = cam.backIntrinsics, k.width == back.width, k.height == back.height {
                back.intrinsics = .init(fx: k.fx, fy: k.fy, cx: k.cx, cy: k.cy)
                back.focal = CaptureInfo.Camera.changes(cam.backFocalChanges, from: zero)
            }
            list.append(back)
            info.camerasShareClock = true
            info.extra.secondCameraDroppedFrames = s.framesDropped[1] + s.framesFailed[1]
        }
        #endif
        info.cameras = list
        info.detectedSituation = found.rawValue
        func span(_ x: SituationTracker.Span) -> CaptureInfo.SituationSpan {
            var o = CaptureInfo.SituationSpan(x)
            o.fromPtsSeconds = file(o.fromPtsSeconds)
            o.toPtsSeconds = file(o.toPtsSeconds)
            return o
        }
        info.situationSpans = tracker?.spans.map(span)
        info.extra.qrDrawnSpans = emitters & FastRecorder.emitQR != 0 ? tracker?.drawn.map(span) : nil
        info.extra.qrReshows = tracker.map { max(0, $0.drawn.count - 1) }
        info.exposureEvents = info.exposureEvents?.map {
            var e = $0
            e.ptsSeconds = file(e.ptsSeconds)
            return e
        }
        info.extra.secondCameraStoppedPtsSeconds = info.extra.secondCameraStoppedPtsSeconds.map(file)
        var seen = CaptureInfo.SituationStats()
        seen.framesChecked = st.checked
        seen.framesWithQR = st.seen
        seen.framesSkippedBusy = st.skippedBusy
        seen.firstSeenPtsSeconds = st.firstSeen.map(file)
        seen.lastSeenPtsSeconds = st.lastSeen.map(file)
        seen.meanCheckMs = (st.meanCheckMs * 10).rounded() / 10
        seen.beforeRecording = armed.rawValue
        info.extra.situation = seen
        var figures = CaptureInfo.FastFigures(s)
        figures.drawMsMean = drawMs.count > 0 ? (drawMs.total / Double(drawMs.count) * 1000).rounded() / 1000 : nil
        figures.drawMsMax = drawMs.count > 0 ? (drawMs.max * 1000).rounded() / 1000 : nil
        figures.symbolsMade = display.symbolsMade
        info.extra.fast = figures
        return info
    }

    private func cleanup() async {
        frames.stop()
        display.end()
        pace.stop()
        motion.onSample = nil
        motion.stop()
        action = nil
        #if os(iOS)
        surroundings.stop()
        await sound?.stop()
        sound = nil
        if emitters & FastRecorder.emitActions != 0 { prompter.stop() }
        pipeline?.stop()
        pipeline = nil
        #endif
        previewReady = false
        arming = false
        detector.onRead(nil)
        detector.watch(for: nil)
        ScreenControl.restore()
        ScreenControl.endFinishing()
        fast = nil
        tracker = nil
        display.clear()
    }
}
