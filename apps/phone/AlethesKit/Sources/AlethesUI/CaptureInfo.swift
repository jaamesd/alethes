import Foundation

// capture.json: written next to manifest.json and uploaded with it. It tells the validator how
// the pixels and the IMU samples relate to the physical phone. Informational only: it is not a
// committed part and nothing in it is trusted by the verifier.
public struct CaptureInfo: Codable, Sendable {
    public struct Frame: Codable, Sendable {
        public var width = 0
        public var height = 0
        public var fps = 30
        public var codec = "h264"

        public init(width: Int = 0, height: Int = 0, fps: Int = 30, codec: String = "h264") {
            self.width = width
            self.height = height
            self.fps = fps
            self.codec = codec
        }
    }

    // pixels, for the frame as delivered: upright portrait, not mirrored
    public struct Intrinsics: Codable, Sendable {
        public var fx: Double
        public var fy: Double
        public var cx: Double
        public var cy: Double

        public init(fx: Double, fy: Double, cx: Double, cy: Double) {
            self.fx = fx
            self.fy = fy
            self.cx = cx
            self.cy = cy
        }
    }

    public struct Screen: Codable, Sendable {
        public var widthPt: Double
        public var heightPt: Double
        public var scale: Double
        public var ppi: Int
        public var widthMm: Double
        public var heightMm: Double

        enum CodingKeys: String, CodingKey {
            case widthPt = "width_pt"
            case heightPt = "height_pt"
            case scale, ppi
            case widthMm = "width_mm"
            case heightMm = "height_mm"
        }

        public init(_ m: ScreenMetrics) {
            widthPt = m.widthPt
            heightPt = m.heightPt
            scale = m.scale
            ppi = m.ppi
            widthMm = CaptureInfo.round2(m.mm(m.widthPt))
            heightMm = CaptureInfo.round2(m.mm(m.heightPt))
        }
    }

    // millimetres from the screen centre, x right and y up as the user views the screen
    public struct Layout: Codable, Sendable {
        public struct QR: Codable, Sendable {
            public var centerMm: [Double]
            public var sideMm: Double
            public var modules: Int

            enum CodingKeys: String, CodingKey {
                case centerMm = "center_mm"
                case sideMm = "side_mm"
                case modules
            }
        }

        public var mode: Int
        // upper symbol first
        public var qrs: [QR]?
        // finder pattern centres: upper symbol top left, top right, bottom left, then the lower one's
        public var fiducialsMm: [[Double]]?
        // the finder's solid centre square, and the outer size of the light ring around it
        public var fiducialDotMm: Double?
        public var fiducialPadMm: Double?
        // [cx, cy, half_w, half_h] of areas that show only the palette colour
        public var colourPatchesMm: [[Double]]?
        // [cx, cy, radius] of the dark disc of the stop control
        public var stopControlMm: [Double]?
        // y of the line between the upper and the lower colour; patches above it show the upper one
        public var colourSplitMm: Double?

        enum CodingKeys: String, CodingKey {
            case mode, qrs
            case stopControlMm = "stop_control_mm"
            case colourSplitMm = "colour_split_mm"
            case fiducialsMm = "fiducials_mm"
            case fiducialDotMm = "fiducial_dot_mm"
            case fiducialPadMm = "fiducial_pad_mm"
            case colourPatchesMm = "colour_patches_mm"
        }

        public init(mode: Int) {
            self.mode = mode
        }

        // The pattern screen as drawn. `modules` is 0 when the QR emitter is off: then there are
        // no symbols and the whole screen is one colour patch.
        public init(mirror m: ScreenMetrics, modules: Int) {
            let l = MirrorLayout(width: m.widthPt, height: m.heightPt, scale: m.scale, modules: modules, topInset: m.topInsetPt, bottomInset: m.bottomInsetPt)
            func mm(_ pt: Double) -> Double { CaptureInfo.round3(m.mm(pt)) }
            mode = 2
            qrs = l.centers.map { QR(centerMm: [mm($0.x), mm($0.y)], sideMm: mm(l.side), modules: modules) }
            fiducialsMm = l.finders.map { [mm($0.x), mm($0.y)] }
            if modules > 0 {
                fiducialDotMm = mm(l.finderDot)
                fiducialPadMm = mm(l.finderPad)
            }
            colourPatchesMm = l.patches.map { [mm($0.center.x), mm($0.center.y), mm($0.halfWidth), mm($0.halfHeight)] }
            let stop = l.layout(CGPoint(x: l.stopFrame.midX, y: l.stopFrame.midY))
            stopControlMm = [mm(stop.x), mm(stop.y), mm(l.stopFrame.width / 2)]
            colourSplitMm = mm(l.height / 2 - l.splitY)
        }
    }

    // What the search for the screen's own QR codes in the camera frames found.
    public struct SituationStats: Codable, Sendable {
        public var framesChecked = 0
        public var framesWithQR = 0
        public var framesSkippedBusy = 0
        // video timestamps of the first and last frame the session's QR was read in
        public var firstSeenPtsSeconds: Double?
        public var lastSeenPtsSeconds: Double?
        public var meanCheckMs = 0.0
        // what the camera saw just before the recording; it chose the exposure bias
        public var beforeRecording = Situation.unknown.rawValue

        public init() {}

        enum CodingKeys: String, CodingKey {
            case framesChecked = "frames_checked"
            case framesWithQR = "frames_with_qr"
            case framesSkippedBusy = "frames_skipped_busy"
            case firstSeenPtsSeconds = "first_seen_pts_s"
            case lastSeenPtsSeconds = "last_seen_pts_s"
            case meanCheckMs = "mean_check_ms"
            case beforeRecording = "before_recording"
        }
    }

    // One recorded camera. The first is the primary; the top-level keys describe it too.
    public struct Camera: Codable, Sendable {
        public var partKind: Int
        public var position: String
        public var width = 0
        public var height = 0
        public var fps = 30
        public var codec = "h264"
        public var intrinsics: Intrinsics?
        public var hfovDeg: Double?
        // [seconds, focal length in pixels] whenever it changed; the lens refocuses while recording
        public var focal: [[Double]]?

        public init(partKind: Int, position: String) {
            self.partKind = partKind
            self.position = position
        }

        enum CodingKeys: String, CodingKey {
            case partKind = "part_kind"
            case position, width, height, fps, codec, intrinsics, focal
            case hfovDeg = "hfov_deg"
        }

        // what held when the first frame was taken, and every change after it
        public static func changes(_ list: [(pts: Double, fx: Double)], from zero: Double) -> [[Double]]? {
            guard let first = list.lastIndex(where: { $0.pts <= zero + 0.001 }) ?? list.indices.first else { return nil }
            return list[first...].map { [CaptureInfo.round3(max(0, $0.pts - zero)), ($0.fx * 100).rounded() / 100] }
        }
    }

    // Every change of the primary camera's exposure, with the time it was applied.
    public struct ExposureEvent: Codable, Sendable, Equatable {
        public var ptsSeconds: Double
        public var reason: String
        public var iso: Double
        public var durationSeconds: Double
        // EV relative to what auto exposure had chosen when exposure was first locked
        public var bias: Double

        public init(ptsSeconds: Double, reason: String, iso: Double, durationSeconds: Double, bias: Double) {
            self.ptsSeconds = ptsSeconds
            self.reason = reason
            self.iso = iso
            self.durationSeconds = durationSeconds
            self.bias = bias
        }

        enum CodingKeys: String, CodingKey {
            case ptsSeconds = "pts_s"
            case reason, iso
            case durationSeconds = "duration_s"
            case bias
        }
    }

    public struct ExposureLimits: Codable, Sendable, Equatable {
        public var maxDurationSeconds: Double
        public var preferredMaxDurationSeconds: Double
        public var minDurationSeconds: Double
        public var minISO: Double
        public var maxISO: Double

        public init(_ l: ExposurePlanner.Limits) {
            maxDurationSeconds = l.maxDuration
            preferredMaxDurationSeconds = l.preferredMaxDuration
            minDurationSeconds = l.minDuration
            minISO = l.minISO
            maxISO = l.maxISO
        }

        enum CodingKeys: String, CodingKey {
            case maxDurationSeconds = "max_duration_s"
            case preferredMaxDurationSeconds = "preferred_max_duration_s"
            case minDurationSeconds = "min_duration_s"
            case minISO = "min_iso"
            case maxISO = "max_iso"
        }
    }

    public struct SituationSpan: Codable, Sendable, Equatable {
        public var fromPtsSeconds: Double
        public var toPtsSeconds: Double
        public var situation: String

        public init(_ s: SituationTracker.Span) {
            fromPtsSeconds = CaptureInfo.round3(s.from)
            toPtsSeconds = CaptureInfo.round3(s.to)
            situation = s.situation.rawValue
        }

        enum CodingKeys: String, CodingKey {
            case fromPtsSeconds = "from_pts_s"
            case toPtsSeconds = "to_pts_s"
            case situation
        }
    }

    // Not part of the agreed schema: diagnostics the app also knows.
    public struct Extra: Codable, Sendable {
        // the issued sound's way out and back in; the volumes are 0 to 1, `volume` the phone's own for that output
        public struct Sound: Codable, Sendable {
            public var output, microphone: String
            public var volume, level: Double
        }

        public var app = ""
        public var videoRotationDegrees = 0.0
        public var rotationSource = ""
        public var intrinsicsFrame: [Int]?
        // the size the pattern layout was actually drawn at; should equal the screen
        public var drawnSizePt: [Double]?
        // top and bottom safe-area insets the colour patches were kept out of
        public var safeAreaPt: [Double]?
        public var audio = false
        public var session = "single camera"
        public var torch = "off"
        public var firstVideoPtsSeconds: Double?
        public var firstVideoWallMs: UInt64?
        public var displayRefreshHz: Double?
        public var screenUpdateLatencyMsEstimate: Double?
        public var imuRateHz: Double?
        public var imuAvailable = false
        public var imuClockShiftSeconds = 0.0
        public var droppedFrames = 0
        public var situation: SituationStats?
        // when the QR symbols were on screen; outside these the screen showed plain colour
        public var qrDrawnSpans: [SituationSpan]?
        public var qrReshows: Int?
        // the LED's levels are the pattern's, scaled by this
        public var torchMaxLevel: Double?
        // why there is no second camera, or why it stopped part way
        public var secondCamera: String?
        public var secondCameraStoppedPtsSeconds: Double?
        public var secondCameraLateFragments: Int?
        public var secondCameraDroppedFrames: Int?
        public var secondCameraRotationDegrees: Double?
        // the formats the cameras ran in and what the session said they cost
        public var formats: [String]?
        public var hardwareCost: Double?
        public var systemPressureCost: Double?
        public var slotMs: Int?
        public var colourHoldMs: Int?
        public var patternNotReady: Int?
        public var patternPrepareMs: Double?
        // how often a commit goes to the notaries: the front camera's frame interval
        public var commitMs: Int?
        // 2 for the block protocol; absent in recordings of the first protocol
        public var protocolVersion: Int?
        // the encoders' target rates in bit/s: front, back
        public var bitrates: [Int]?
        public var fast: FastFigures?
        public var sound: Sound?
        public var notes: [String] = []

        enum CodingKeys: String, CodingKey {
            case app
            case videoRotationDegrees = "video_rotation_deg"
            case rotationSource = "rotation_source"
            case intrinsicsFrame = "intrinsics_frame"
            case drawnSizePt = "drawn_size_pt"
            case safeAreaPt = "safe_area_pt"
            case audio, session, sound, torch
            case firstVideoPtsSeconds = "first_video_pts_s"
            case firstVideoWallMs = "first_video_wall_ms"
            case displayRefreshHz = "display_refresh_hz"
            case screenUpdateLatencyMsEstimate = "screen_update_latency_ms_estimate"
            case imuRateHz = "imu_rate_hz"
            case imuAvailable = "imu_available"
            case imuClockShiftSeconds = "imu_clock_shift_s"
            case droppedFrames = "dropped_frames"
            case situation, notes
            case qrDrawnSpans = "qr_drawn_spans"
            case qrReshows = "qr_reshows"
            case torchMaxLevel = "torch_max_level"
            case secondCamera = "second_camera"
            case secondCameraStoppedPtsSeconds = "second_camera_stopped_pts_s"
            case secondCameraLateFragments = "second_camera_late_fragments"
            case secondCameraDroppedFrames = "second_camera_dropped_frames"
            case secondCameraRotationDegrees = "second_camera_rotation_deg"
            case formats
            case hardwareCost = "hardware_cost"
            case systemPressureCost = "system_pressure_cost"
            case slotMs = "slot_ms"
            case colourHoldMs = "colour_hold_ms"
            case patternNotReady = "pattern_not_ready"
            case patternPrepareMs = "pattern_prepare_ms"
            case commitMs = "commit_ms"
            case protocolVersion = "protocol_version"
            case bitrates = "bitrates_bps"
            case fast
        }
    }

    // What the recorder measured about itself; spreads are [min, median, 95th percentile, max] in ms.
    public struct FastFigures: Codable, Sendable {
        public var commits = 0
        public var motionCommits = 0
        public var slots = 0
        public var slotsMissed = 0
        public var slotsLate = 0
        public var slotsUndated = 0
        // by camera: front, back
        public var framesCommitted = [0, 0]
        public var framesDropped = [0, 0]
        public var framesFailed = [0, 0]
        public var bytes = [0, 0]
        public var encodeMs: [[Double]?] = [nil, nil]
        public var hashAndCommitMs: [Double]?
        public var frameToLastReceiptMs: [Double]?
        // by camera, from the frame's timestamp to its arrival in the app
        public var deliveryMs: [[Double]?] = [nil, nil]
        public var frameToFirstReceiptMs: [Double]?
        // by notary, from a hash made to its signature back
        public var signMs: [[Double]?] = []
        public var slotCallMs: [Double]?
        // putting a slot on the layers, on the main thread
        public var drawMsMean: Double?
        public var drawMsMax: Double?
        public var symbolsMade: Int?

        public init(_ s: FastSummary) {
            commits = s.commits
            motionCommits = s.motionCommits
            slots = s.slots
            slotsMissed = s.missedSlots
            slotsLate = s.lateSlots
            slotsUndated = s.unanchoredSlots
            framesCommitted = s.framesCommitted
            framesDropped = s.framesDropped
            framesFailed = s.framesFailed
            bytes = s.bytes
            encodeMs = s.encodeMs
            hashAndCommitMs = s.hashAndCommitMs
            frameToLastReceiptMs = s.frameToLastReceiptMs
            deliveryMs = s.deliveryMs
            frameToFirstReceiptMs = s.frameToFirstReceiptMs
            signMs = s.signMs
            slotCallMs = s.slotCallMs
        }

        enum CodingKeys: String, CodingKey {
            case commits, slots, bytes
            case motionCommits = "motion_commits"
            case slotsMissed = "slots_missed"
            case slotsLate = "slots_late"
            case slotsUndated = "slots_undated"
            case framesCommitted = "frames_committed"
            case framesDropped = "frames_dropped"
            case framesFailed = "frames_failed"
            case encodeMs = "encode_ms"
            case hashAndCommitMs = "hash_and_commit_ms"
            case frameToLastReceiptMs = "frame_to_last_receipt_ms"
            case deliveryMs = "delivery_ms"
            case frameToFirstReceiptMs = "frame_to_first_receipt_ms"
            case signMs = "sign_ms"
            case slotCallMs = "slot_call_ms"
            case drawMsMean = "draw_ms_mean"
            case drawMsMax = "draw_ms_max"
            case symbolsMade = "symbols_made"
        }
    }

    public var deviceModel: String
    public var frame = Frame()
    public var intrinsics: Intrinsics?
    public var hfovDeg: Double?
    // which image axis the field of view spans: the sensor's width is the portrait frame's long side
    public var hfovAxis: String?
    public var videoMirrored = false
    public var stabilization = "off"
    public var exposureLocked = false
    public var wbLocked = false
    public var exposureBias = 0.0
    // wall_ms = pts_ms + this, for video timestamps and IMU t_s alike
    public var ptsToWallMs = 0.0
    // host-clock seconds of the files' time zero; block-protocol recordings only
    public var ptsOriginSeconds: Double?
    public var screen: Screen?
    public var layout = Layout(mode: 1)
    // the situation that held for most of the recording: "reflected", "direct" or "unknown";
    // absent in recordings made before this was detected
    public var detectedSituation: String?
    // how the phone was held through the recording, on the video clock
    public var situationSpans: [SituationSpan]?
    public var cameras: [Camera]?
    // both videos' timestamps and the IMU's are on one clock
    public var camerasShareClock: Bool?
    public var exposureEvents: [ExposureEvent]?
    public var exposureLimits: ExposureLimits?
    public var attitudeReference = "xArbitraryZVertical"
    public var quaternionOrder = "xyzw"
    public var extra = Extra()

    enum CodingKeys: String, CodingKey {
        case deviceModel = "device_model"
        case frame, intrinsics
        case hfovDeg = "hfov_deg"
        case hfovAxis = "hfov_axis"
        case videoMirrored = "video_mirrored"
        case stabilization
        case exposureLocked = "exposure_locked"
        case wbLocked = "wb_locked"
        case exposureBias = "exposure_bias"
        case ptsToWallMs = "pts_to_wall_ms"
        case ptsOriginSeconds = "pts_origin_s"
        case screen, layout
        case detectedSituation = "detected_situation"
        case situationSpans = "situation_spans"
        case cameras
        case camerasShareClock = "cameras_share_clock"
        case exposureEvents = "exposure_events"
        case exposureLimits = "exposure_limits"
        case attitudeReference = "attitude_reference"
        case quaternionOrder = "quaternion_order"
        case extra
    }

    public static let fileName = "capture.json"

    public init(deviceModel: String) {
        self.deviceModel = deviceModel
    }

    static func round2(_ v: Double) -> Double { (v * 100).rounded() / 100 }
    // adding zero turns a negative zero into a plain one
    static func round3(_ v: Double) -> Double { (v * 1000).rounded() / 1000 + 0 }

    public func json() throws -> Data {
        let e = JSONEncoder()
        e.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        return try e.encode(self)
    }

    // Not for a closed recording: its capture.json is signed.
    public func save(dir: URL) throws {
        try json().write(to: dir.appendingPathComponent(Self.fileName), options: .atomic)
    }

    public static func load(dir: URL) -> CaptureInfo? {
        guard let d = try? Data(contentsOf: dir.appendingPathComponent(fileName)) else { return nil }
        return try? JSONDecoder().decode(CaptureInfo.self, from: d)
    }
}
