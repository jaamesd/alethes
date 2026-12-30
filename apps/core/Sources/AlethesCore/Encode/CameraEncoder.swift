import CoreMedia
import CoreVideo
import Foundation
import os
import VideoToolbox

// One frame as it left the encoder: exactly the bytes that are hashed, stored and uploaded.
public struct EncodedFrame: Sendable {
    public let camera: Camera
    // seconds on the host clock
    public let pts: Double
    public let duration: Double
    // set on the first frame of a camera
    public let initSegment: Data?
    public let bytes: Data
    public let isKey: Bool
    public let submittedAt: Double
    public let encodedAt: Double
}

// Real-time HEVC, one fragment per frame. `submit` never waits: when the hardware falls behind,
// frames are dropped and counted instead of holding up the capture callback.
public final class CameraEncoder: @unchecked Sendable {
    public struct Config: Sendable {
        public var camera: Camera
        public var width: Int
        public var height: Int
        public var fps: Int
        public var bitrate: Int
        public var keyframeSeconds = 1.0
        // VideoToolbox's low-latency mode. nil picks what was faster: on an iPhone 16 never (1080p 8
        // against 5 ms); on an M3 Pro at 1080p (7 against 9 ms) and not at 4K (20 against 13 ms).
        public var lowLatencyRateControl: Bool?
        // Outside low-latency mode the hardware runs only as fast as it thinks it has to: frames a second it is told to expect.
        // At 240 an M3 Pro encodes two 1080p cameras in 5.4 ms a frame, against 6.7 in low-latency mode.
        public var pace = 120
        // clockwise quarter turns, in degrees, that make the picture upright. The file says so and the
        // pixels stay as they are: turning them takes the camera 4 ms a frame.
        public var turn = 0
        // frames inside the encoder before new ones are dropped; more would only add delay
        public var maxInFlight = 3

        public init(camera: Camera = .primary, width: Int, height: Int, fps: Int = 30, bitrate: Int? = nil) {
            self.camera = camera
            self.width = width
            self.height = height
            self.fps = fps
            // about 0.18 bits per pixel, 45 Mbit/s for 4K at 30 fps
            self.bitrate = bitrate ?? Int(Double(width * height * fps) * 0.18)
        }
    }

    public let config: Config
    public let timeline: Timeline
    // false when the encoder refused the low-latency mode and runs in plain real-time mode
    public let isLowLatency: Bool
    private let session: VTCompressionSession
    private let queue: DispatchQueue
    private let output: @Sendable (EncodedFrame) -> Void
    private struct Counts {
        var inFlight = 0
        var dropped = 0
        var failed = 0
    }
    private let counts = OSAllocatedUnfairLock(initialState: Counts())
    // confined to `queue`
    private var first = true
    // touched only by the encoder's output callback, which is serial for one session
    private var mp4 = FragmentedMP4()
    private var sentInit = false

    public init(_ config: Config, timeline: Timeline, output: @escaping @Sendable (EncodedFrame) -> Void) throws {
        self.config = config
        self.timeline = timeline
        self.output = output
        queue = DispatchQueue(label: "alethes.fast.encode.\(config.camera)", qos: .userInteractive)

        func create(lowLatency: Bool) -> VTCompressionSession? {
            var s: VTCompressionSession?
            let spec: [CFString: Any] = lowLatency ? [kVTVideoEncoderSpecification_EnableLowLatencyRateControl: true] : [:]
            let status = VTCompressionSessionCreate(
                allocator: nil, width: Int32(config.width), height: Int32(config.height), codecType: kCMVideoCodecType_HEVC,
                encoderSpecification: spec as CFDictionary, imageBufferAttributes: nil, compressedDataAllocator: nil,
                outputCallback: nil, refcon: nil, compressionSessionOut: &s)
            return status == noErr ? s : nil
        }
        #if os(iOS)
        let quicker = false
        #else
        let quicker = config.width * config.height <= 1920 * 1200
        #endif
        let wanted = config.lowLatencyRateControl ?? quicker
        let fast = wanted ? create(lowLatency: true) : nil
        guard let s = fast ?? create(lowLatency: false) else { throw ProtoError("no HEVC encoder for \(config.width)x\(config.height)") }
        isLowLatency = fast != nil
        session = s
        let properties: [CFString: Any] = [
            kVTCompressionPropertyKey_RealTime: true,
            kVTCompressionPropertyKey_AllowFrameReordering: false,
            kVTCompressionPropertyKey_ExpectedFrameRate: fast == nil ? max(config.fps, config.pace) : config.fps,
            kVTCompressionPropertyKey_AverageBitRate: config.bitrate,
            kVTCompressionPropertyKey_MaxKeyFrameInterval: max(1, Int(Double(config.fps) * config.keyframeSeconds)),
            kVTCompressionPropertyKey_MaxKeyFrameIntervalDuration: config.keyframeSeconds,
            kVTCompressionPropertyKey_MaxFrameDelayCount: 0,
            kVTCompressionPropertyKey_PrioritizeEncodingSpeedOverQuality: true,
            kVTCompressionPropertyKey_ProfileLevel: kVTProfileLevel_HEVC_Main_AutoLevel,
        ]
        // set one by one: an encoder that lacks a key must not lose the others
        for (k, v) in properties { VTSessionSetProperty(s, key: k, value: v as CFTypeRef) }
        VTCompressionSessionPrepareToEncodeFrames(s)
        queue.async { [self] in warmUp() }
    }

    // The first frame through a new session takes over 100 ms. A blank one from before time zero
    // pays that before the camera starts; its output is thrown away.
    private func warmUp() {
        var blank: CVPixelBuffer?
        CVPixelBufferCreate(nil, config.width, config.height, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                            [kCVPixelBufferIOSurfacePropertiesKey: [:] as [CFString: Any]] as CFDictionary, &blank)
        guard let blank else { return }
        VTCompressionSessionEncodeFrame(session, imageBuffer: blank, presentationTimeStamp: CMTime(value: -1, timescale: 1),
                                        duration: .invalid, frameProperties: nil, infoFlagsOut: nil) { _, _, _ in }
        VTCompressionSessionCompleteFrames(session, untilPresentationTimeStamp: .invalid)
    }

    deinit { VTCompressionSessionInvalidate(session) }

    public var droppedFrames: Int { counts.withLock { $0.dropped } }
    public var failedFrames: Int { counts.withLock { $0.failed } }

    // `pts` is seconds on the host clock. Safe to call from the capture callback.
    @discardableResult
    public func submit(_ image: CVPixelBuffer, pts: Double) -> Bool {
        let now = Timeline.now
        // a second camera's frame from before the shared zero has no place in its file
        let origin = timeline.start(at: pts)
        let taken = counts.withLock { c in
            guard c.inFlight < config.maxInFlight, pts >= origin else {
                c.dropped += 1
                return false
            }
            c.inFlight += 1
            return true
        }
        guard taken else { return false }
        let frame = UncheckedImage(image: image)
        queue.async { [self] in encode(frame.image, pts: pts, origin: origin, submittedAt: now) }
        return true
    }

    private struct UncheckedImage: @unchecked Sendable { let image: CVPixelBuffer }

    private func encode(_ image: CVPixelBuffer, pts: Double, origin: Double, submittedAt: Double) {
        let time = FragmentedMP4.ticks(pts - origin)
        // the file has to open with a frame that decodes on its own
        let options = first ? [kVTEncodeFrameOptionKey_ForceKeyFrame: true] as CFDictionary : nil
        first = false
        let status = VTCompressionSessionEncodeFrame(
            session, imageBuffer: image, presentationTimeStamp: CMTime(value: Int64(time), timescale: Int32(FragmentedMP4.timescale)),
            duration: .invalid, frameProperties: options, infoFlagsOut: nil
        ) { [weak self] status, flags, sample in
            self?.encoded(status, flags, sample, pts: pts, time: time, submittedAt: submittedAt)
        }
        if status != noErr { lost() }
    }

    private func lost() {
        counts.withLock {
            $0.inFlight -= 1
            $0.failed += 1
        }
    }

    private func encoded(_ status: OSStatus, _ flags: VTEncodeInfoFlags, _ sample: CMSampleBuffer?, pts: Double, time: UInt64, submittedAt: Double) {
        let at = Timeline.now
        guard status == noErr, !flags.contains(.frameDropped), let sample, let payload = CMSampleBufferGetDataBuffer(sample),
              let format = CMSampleBufferGetFormatDescription(sample) else { return lost() }
        let info = (CMSampleBufferGetSampleAttachmentsArray(sample, createIfNecessary: false) as? [[CFString: Any]])?.first
        let isKey = !(info?[kCMSampleAttachmentKey_NotSync] as? Bool ?? false)
        let duration = 1 / Double(config.fps)
        do {
            let head = sentInit ? nil : try FragmentedMP4.initSegment(format, turned: config.turn)
            let bytes = try mp4.fragment(payload: payload, time: time, duration: UInt32(FragmentedMP4.ticks(duration)), isKey: isKey)
            sentInit = true
            counts.withLock { $0.inFlight -= 1 }
            output(EncodedFrame(camera: config.camera, pts: pts, duration: duration, initSegment: head, bytes: bytes,
                                isKey: isKey, submittedAt: submittedAt, encodedAt: at))
        } catch {
            lost()
        }
    }

    // Returns once every submitted frame has been handed to `output`.
    public func finish() async {
        await withCheckedContinuation { done in
            queue.async { [self] in
                VTCompressionSessionCompleteFrames(session, untilPresentationTimeStamp: .invalid)
                done.resume()
            }
        }
    }
}
