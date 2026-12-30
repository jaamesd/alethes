import AVFoundation
import CoreMedia
import Foundation
import UniformTypeIdentifiers

// Encodes camera frames into fragmented MP4 and hands back each segment's exact bytes.
// The bytes delivered here are the ones that get hashed, stored and later uploaded.
public final class SegmentWriter: NSObject, AVAssetWriterDelegate, @unchecked Sendable {
    public struct Segment: Sendable {
        public let isInit: Bool
        public let data: Data
        // earliest presentation time and duration of the video track, on the capture clock
        public let startSeconds: Double?
        public let durationSeconds: Double?
    }

    public enum Codec: String, Sendable {
        case h264
        case hevc
    }

    public struct Config: Sendable {
        public var codec = Codec.h264
        public var width: Int
        public var height: Int
        public var fps: Int
        public var bitrate: Int
        public var segmentSeconds: Double
        public var audio: Bool
        // Where segment boundaries are counted from. A second camera is given the first
        // camera's first timestamp here, so both cut at the same moments; frames before it are dropped.
        public var origin: CMTime?

        public init(width: Int, height: Int, fps: Int = 30, bitrate: Int = 6_000_000, segmentSeconds: Double = 1, audio: Bool = true) {
            self.width = width
            self.height = height
            self.fps = fps
            self.bitrate = bitrate
            self.segmentSeconds = segmentSeconds
            self.audio = audio
        }
    }

    public let config: Config
    private let writer: AVAssetWriter
    private let video: AVAssetWriterInput
    private let audio: AVAssetWriterInput?
    private let onSegment: (Segment) -> Void
    private var started = false
    private var finished = false
    public private(set) var firstPTS: CMTime?
    public private(set) var droppedFrames = 0
    public private(set) var lastError: String?

    public init(config: Config, onSegment: @escaping (Segment) -> Void) {
        self.config = config
        self.onSegment = onSegment
        writer = AVAssetWriter(contentType: UTType(AVFileType.mp4.rawValue)!)
        writer.outputFileTypeProfile = .mpeg4AppleHLS
        writer.preferredOutputSegmentInterval = CMTime(seconds: config.segmentSeconds, preferredTimescale: 600)
        writer.shouldOptimizeForNetworkUse = false
        var compression: [String: Any] = [
            AVVideoAverageBitRateKey: config.bitrate,
            AVVideoExpectedSourceFrameRateKey: config.fps,
            // a segment can only start on a sync sample, so ask for one per segment
            AVVideoMaxKeyFrameIntervalDurationKey: config.segmentSeconds,
            // no B-frames: segments come out as soon as their last frame is encoded
            AVVideoAllowFrameReorderingKey: false,
        ]
        if config.codec == .h264 {
            compression[AVVideoProfileLevelKey] = AVVideoProfileLevelH264HighAutoLevel
        }
        video = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: config.codec == .hevc ? AVVideoCodecType.hevc : AVVideoCodecType.h264,
            AVVideoWidthKey: config.width,
            AVVideoHeightKey: config.height,
            AVVideoCompressionPropertiesKey: compression,
        ])
        video.expectsMediaDataInRealTime = true
        if config.audio {
            let a = AVAssetWriterInput(mediaType: .audio, outputSettings: [
                AVFormatIDKey: kAudioFormatMPEG4AAC,
                AVSampleRateKey: 44100,
                AVNumberOfChannelsKey: 1,
                AVEncoderBitRateKey: 64000,
            ])
            a.expectsMediaDataInRealTime = true
            audio = a
        } else {
            audio = nil
        }
        super.init()
        writer.delegate = self
        writer.add(video)
        if let audio {
            writer.add(audio)
        }
    }

    // Call every append from one serial queue.
    public func append(video sample: CMSampleBuffer) {
        guard !finished else { return }
        let pts = CMSampleBufferGetPresentationTimeStamp(sample)
        if let origin = config.origin, pts < origin { return }
        if !started {
            // segment boundaries are counted from the first frame's timestamp, or the shared origin
            writer.initialSegmentStartTime = config.origin ?? pts
            guard writer.startWriting() else {
                lastError = writer.error?.localizedDescription ?? "the writer did not start"
                finished = true
                return
            }
            writer.startSession(atSourceTime: pts)
            started = true
            firstPTS = pts
        }
        guard writer.status == .writing else {
            lastError = writer.error?.localizedDescription
            return
        }
        if video.isReadyForMoreMediaData {
            if !video.append(sample) {
                lastError = writer.error?.localizedDescription
            }
        } else {
            droppedFrames += 1
        }
    }

    public func append(audio sample: CMSampleBuffer) {
        guard started, !finished, let audio, writer.status == .writing, let first = firstPTS else { return }
        guard CMSampleBufferGetPresentationTimeStamp(sample) >= first else { return }
        if audio.isReadyForMoreMediaData {
            audio.append(sample)
        }
    }

    // The last segment is delivered before this returns.
    public func finish() async {
        guard started, !finished else {
            finished = true
            return
        }
        finished = true
        video.markAsFinished()
        audio?.markAsFinished()
        await writer.finishWriting()
        if writer.status == .failed {
            lastError = writer.error?.localizedDescription
        }
    }

    public func assetWriter(_ writer: AVAssetWriter, didOutputSegmentData segmentData: Data, segmentType: AVAssetSegmentType, segmentReport: AVAssetSegmentReport?) {
        // the last segment can hold only the tail of the audio, so fall back to any track with media
        let timed = (segmentReport?.trackReports ?? []).filter { $0.earliestPresentationTimeStamp.isNumeric && $0.duration.isNumeric && $0.duration.seconds > 0 }
        let track = timed.first { $0.mediaType == .video } ?? timed.first
        onSegment(Segment(
            isInit: segmentType == .initialization,
            data: segmentData,
            startSeconds: track.map { $0.earliestPresentationTimeStamp.seconds },
            durationSeconds: track.map { $0.duration.seconds }
        ))
    }
}

// Unix time for a timestamp on the host clock, which capture timestamps, CMDeviceMotion
// timestamps and CACurrentMediaTime all share.
public struct ClockMap: Sendable {
    // unix_ms = host_seconds * 1000 + offsetMs
    public let offsetMs: Double

    public init(clock: CMClock = CMClockGetHostTimeClock()) {
        var best = Double.infinity
        var offset = 0.0
        for _ in 0..<5 {
            let a = CMClockGetTime(clock).seconds
            let wall = Date().timeIntervalSince1970
            let b = CMClockGetTime(clock).seconds
            if b - a < best {
                best = b - a
                offset = wall * 1000 - (a + b) / 2 * 1000
            }
        }
        offsetMs = offset
    }

    public func unixMs(hostSeconds: Double) -> UInt64 {
        UInt64(max(0, hostSeconds * 1000 + offsetMs))
    }

    public static var hostNow: Double { CMClockGetTime(CMClockGetHostTimeClock()).seconds }
}
