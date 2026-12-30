import AVFoundation
import AlethesKit
import CoreMedia
import Foundation

// Turns the writers' segments into committed parts: stores the bytes, hashes exactly those bytes,
// and hands the engine one commit per media segment of the first camera, together with that
// segment's IMU samples and whatever the second camera has finished by then. It does not care
// what produced the segments, only which camera, which bytes and which time range.
public final class SegmentSink: @unchecked Sendable {
    public struct SecondaryStats: Sendable, Equatable {
        public var fragments = 0
        public var committed = 0
        // fragments that were not ready when their own commit was cut and went into a later one
        public var late = 0
        // first timestamp of each fragment, on the capture clock
        public var starts: [Double] = []
    }

    private let engine: SessionEngine
    private let clock: ClockMap
    private let motion: MotionRecorder
    private let lock = NSLock()
    // hashing, storing and committing happen here, so no encoder ever waits for them
    private let work = DispatchQueue(label: "dev.boreal.sink")
    private var cuts: SessionClock
    private var pendingInit: Data?
    private var secondaryInit: Data?
    private var waiting: [(index: Int, data: Data, start: Double)] = []
    private var stats = SecondaryStats()
    private var index = 0
    private var lastEnd: Double?
    private var lines: [String] = []
    private var failure: String?
    private var stored = 0
    public var onStall: (() -> Void)?

    public init(engine: SessionEngine, clock: ClockMap, motion: MotionRecorder) {
        self.engine = engine
        self.clock = clock
        self.motion = motion
        cuts = SessionClock(slotMs: engine.config.slotMs, colourHoldMs: engine.config.colourHoldMs, commitMs: engine.config.segmentMs)
    }

    public var log: [String] { lock.withLock { lines } }
    public var error: String? { lock.withLock { failure } }
    public var bytes: Int { lock.withLock { stored } }

    public var segments: Int {
        lock.lock()
        defer { lock.unlock() }
        return index
    }

    public var secondary: SecondaryStats {
        lock.lock()
        defer { lock.unlock() }
        return stats
    }

    // The second camera. Each of its parts is the container's init segment followed by one media
    // fragment, so a part can be opened on its own. It never triggers or delays a commit.
    public func handleSecondary(_ seg: SegmentWriter.Segment) {
        work.async { self.takeIn(seg) }
    }

    private func takeIn(_ seg: SegmentWriter.Segment) {
        lock.lock()
        defer { lock.unlock() }
        if seg.isInit {
            secondaryInit = seg.data
            return
        }
        guard let head = secondaryInit else {
            AlethesLog.capture.error("second camera: a fragment arrived before its init segment and was dropped")
            return
        }
        let start = seg.startSeconds ?? ClockMap.hostNow
        // its cuts run a little ahead of the first camera's, so judge by the middle of the fragment
        let middle = start + (seg.durationSeconds ?? cuts.commitSeconds) / 2
        waiting.append((cuts.commitIndex(at: middle) ?? stats.fragments, head + seg.data, start))
        stats.fragments += 1
        stats.starts.append(start)
    }

    // lock held. Parts for every second-camera fragment that has arrived so far.
    private func takeSecondary(for commit: Int?) throws -> [Part] {
        var parts = [Part]()
        for f in waiting {
            parts.append(try engine.writePart(kind: Proto.partVideo2, name: String(format: "back_%05d.mp4", stats.committed), data: f.data))
            stored += f.data.count
            stats.committed += 1
            if let commit, f.index < commit {
                stats.late += 1
                AlethesLog.capture.notice("second camera: fragment \(f.index) was not ready at its cut and goes into commit \(commit)")
            }
        }
        waiting = []
        return parts
    }

    public func handle(_ seg: SegmentWriter.Segment) {
        work.async { self.process(seg) }
    }

    private func process(_ seg: SegmentWriter.Segment) {
        lock.lock()
        defer { lock.unlock() }
        if seg.isInit {
            pendingInit = seg.data
            return
        }
        let start = seg.startSeconds ?? lastEnd ?? ClockMap.hostNow
        if index == 0 {
            // motion starts a little before the camera: the IMU part begins with the video
            _ = motion.drain(before: start)
            cuts.startCommits(at: start)
        }
        let end = seg.durationSeconds.map { start + $0 } ?? start
        lastEnd = end
        do {
            var parts = [Part]()
            if let i = pendingInit {
                parts.append(try engine.writePart(kind: Proto.partInit, name: "init.mp4", data: i))
                pendingInit = nil
                stored += i.count
            }
            parts.append(try engine.writePart(kind: Proto.partVideo, name: String(format: "seg_%05d.m4s", index), data: seg.data))
            let second = try takeSecondary(for: index)
            parts += second
            let imu = IMUSample.encode(motion.drain(before: end))
            parts.append(try engine.writePart(kind: Proto.partIMU, name: String(format: "imu_%05d.bin", index), data: imu))
            stored += seg.data.count + imu.count
            let tEnd = clock.unixMs(hostSeconds: end)
            let c = try engine.commit(parts: parts, tStartMs: clock.unixMs(hostSeconds: start), tEndMs: tEnd, cutMs: tEnd)
            let line = String(format: "segment %d: %d bytes, pts %.3f..%.3f s, %d second-camera part(s), %d IMU bytes, %@", index, seg.data.count, start, end, second.count, imu.count, c.map { "commit \($0.body.index) with \($0.body.slots.count) slots" } ?? "held for the next commit")
            lines.append(line)
            AlethesLog.capture.info(line)
        } catch EngineError.stalled {
            failure = EngineError.stalled.description
            AlethesLog.capture.error("segment \(index): \(EngineError.stalled.description)")
            onStall?()
        } catch {
            failure = "\(error)"
            AlethesLog.capture.error("segment \(index) could not be stored or committed: \(error)")
        }
        index += 1
    }

    // Call when every writer has finished. Second-camera fragments that came after the last
    // cut of the first camera get a commit of their own, so none is left on disk uncommitted.
    public func finish() {
        work.sync { self.finishNow() }
    }

    private func finishNow() {
        lock.lock()
        defer { lock.unlock() }
        guard !waiting.isEmpty else { return }
        do {
            let n = waiting.count
            let parts = try takeSecondary(for: nil)
            let t = clock.unixMs(hostSeconds: lastEnd ?? ClockMap.hostNow)
            let c = try engine.commit(parts: parts, tStartMs: t, tEndMs: t, force: true)
            AlethesLog.capture.notice("second camera: \(n) trailing fragment(s) \(c.map { "in commit \($0.body.index)" } ?? "held for the closing commit")")
        } catch {
            failure = "\(error)"
            AlethesLog.capture.error("second camera: trailing fragments could not be committed: \(error)")
        }
    }
}

// Just enough of the MP4 box structure to split an init segment from the media after it.
public enum MP4 {
    // Offset of the first top-level box of this type, or nil.
    public static func offset(of type: String, in data: Data) -> Int? {
        let want = Array(type.utf8)
        var at = 0
        let b = [UInt8](data.prefix(1 << 20))
        while at + 8 <= b.count {
            var size = Int(b[at]) << 24 | Int(b[at + 1]) << 16 | Int(b[at + 2]) << 8 | Int(b[at + 3])
            if Array(b[at + 4..<at + 8]) == want { return at }
            if size == 1, at + 16 <= b.count {
                size = (8..<16).reduce(0) { $0 << 8 | Int(b[at + $1]) }
            }
            guard size >= 8 else { return nil }
            at += size
        }
        return nil
    }

    public static func topLevelBoxes(_ data: Data) -> [String] {
        var out = [String]()
        var at = 0
        data.withUnsafeBytes { (b: UnsafeRawBufferPointer) in
            while at + 8 <= b.count {
                var size = Int(b[at]) << 24 | Int(b[at + 1]) << 16 | Int(b[at + 2]) << 8 | Int(b[at + 3])
                out.append(String(decoding: (at + 4..<at + 8).map { b[$0] }, as: UTF8.self))
                if size == 1, at + 16 <= b.count {
                    size = (8..<16).reduce(0) { $0 << 8 | Int(b[at + $1]) }
                }
                guard size >= 8 else { return }
                at += size
            }
        }
        return out
    }
}

public enum VideoAssembler {
    public static let fileName = "playback.mp4"

    // The init segment followed by every media segment is a playable fragmented MP4.
    // Built on demand next to the bundle; it is not part of the bundle and is never hashed.
    public static let secondaryFileName = "playback_back.mp4"

    // The second camera's parts each start with the same init segment; the playable file keeps
    // it once, from the first part, and takes only the media after it from the others.
    public static func assembleSecondary(bundle dir: URL, manifest m: Manifest) -> URL? {
        let media = m.commits.flatMap(\.body.parts).filter { $0.kind == Proto.partVideo2 }
        guard !media.isEmpty else { return nil }
        let out = dir.appendingPathComponent(secondaryFileName)
        let fm = FileManager.default
        if let made = (try? fm.attributesOfItem(atPath: out.path))?[.modificationDate] as? Date,
           let manifest = (try? fm.attributesOfItem(atPath: dir.appendingPathComponent("manifest.json").path))?[.modificationDate] as? Date, made >= manifest {
            return out
        }
        fm.createFile(atPath: out.path, contents: nil)
        guard let h = try? FileHandle(forWritingTo: out) else { return nil }
        defer { try? h.close() }
        for (i, p) in media.enumerated() {
            guard let name = m.parts[p.hash.hex], let data = try? Data(contentsOf: dir.appendingPathComponent("parts").appendingPathComponent(name)),
                  let cut = i == 0 ? 0 : MP4.offset(of: "moof", in: data)
            else {
                try? fm.removeItem(at: out)
                return nil
            }
            try? h.write(contentsOf: data.dropFirst(cut))
        }
        return out
    }

    public static func assemble(bundle dir: URL, manifest m: Manifest) -> URL? {
        let parts = m.commits.flatMap(\.body.parts)
        guard let initPart = parts.first(where: { $0.kind == Proto.partInit }) else { return nil }
        let media = parts.filter { $0.kind == Proto.partVideo }
        guard !media.isEmpty else { return nil }
        let out = dir.appendingPathComponent(fileName)
        let fm = FileManager.default
        let total = ([initPart] + media).reduce(0) { $0 + Int($1.len) }
        if let size = (try? fm.attributesOfItem(atPath: out.path))?[.size] as? Int, size == total {
            return out
        }
        fm.createFile(atPath: out.path, contents: nil)
        guard let h = try? FileHandle(forWritingTo: out) else { return nil }
        defer { try? h.close() }
        for p in [initPart] + media {
            guard let name = m.parts[p.hash.hex], let data = try? Data(contentsOf: dir.appendingPathComponent("parts").appendingPathComponent(name)) else {
                try? fm.removeItem(at: out)
                return nil
            }
            try? h.write(contentsOf: data)
        }
        return out
    }
}

// Sits between the camera callbacks and the writers. A writer is created on its camera's first
// frame, once the real buffer size is known, and nothing is written until `active` is set.
// The second camera's writer waits for the first one's first timestamp and cuts from there.
public final class CaptureRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private let sink: SegmentSink
    private let segmentSeconds: Double
    private let fps: Int
    private let wantAudio: Bool
    private var writer: SegmentWriter?
    private var second: SegmentWriter?
    // the second camera's appends take only this, so neither camera's frames wait for the other's
    private let secondLock = NSLock()
    private var secondOff = false
    private var isActive = false
    private var reported: String?
    public var forcedCodec: SegmentWriter.Codec?
    public var secondaryFps = 30
    // The second camera cuts this many of its frames before the first one. Its fragment closes
    // on the frame before the first camera's cut and so is already there when that commit is
    // made; cutting at the very same frame would leave it a few milliseconds late every time.
    public static var secondaryLeadFrames = 1.4
    public var secondaryLeadSeconds: Double { Self.secondaryLeadFrames / Double(secondaryFps) }
    public private(set) var codec = SegmentWriter.Codec.h264
    public private(set) var width = 0
    public private(set) var height = 0
    public private(set) var secondaryWidth = 0
    public private(set) var secondaryHeight = 0

    public init(sink: SegmentSink, segmentSeconds: Double, fps: Int = 30, audio: Bool) {
        self.sink = sink
        self.segmentSeconds = segmentSeconds
        self.fps = fps
        wantAudio = audio
    }

    public var active: Bool {
        get { lock.withLock { isActive } }
        set { lock.withLock { isActive = newValue } }
    }

    public var firstPTS: Double? { lock.withLock { writer?.firstPTS?.seconds } }
    public var droppedFrames: Int { lock.withLock { writer?.droppedFrames ?? 0 } }
    public var lastError: String? { lock.withLock { writer?.lastError } ?? secondLock.withLock { second?.lastError } }
    public var secondaryFirstPTS: Double? { secondLock.withLock { second?.firstPTS?.seconds } }
    public var secondaryDroppedFrames: Int { secondLock.withLock { second?.droppedFrames ?? 0 } }

    static func bitrate(_ pixels: Int) -> Int {
        pixels >= 3840 * 2160 ? 24_000_000 : pixels >= 1920 * 1080 ? 6_000_000 : 2_500_000
    }

    public func video(_ sample: CMSampleBuffer) {
        lock.lock()
        defer { lock.unlock() }
        guard isActive else { return }
        if writer == nil {
            guard let pb = CMSampleBufferGetImageBuffer(sample) else { return }
            width = CVPixelBufferGetWidth(pb)
            height = CVPixelBufferGetHeight(pb)
            let sink = self.sink
            // 4K goes out as HEVC; anything smaller as H.264
            let pixels = width * height
            var config = SegmentWriter.Config(width: width, height: height, fps: fps, bitrate: Self.bitrate(pixels), segmentSeconds: segmentSeconds, audio: wantAudio)
            config.codec = forcedCodec ?? (pixels >= 3840 * 2160 ? .hevc : .h264)
            codec = config.codec
            writer = SegmentWriter(config: config) { sink.handle($0) }
            AlethesLog.capture.notice("writer started: \(width)x\(height) \(config.codec.rawValue) at \(fps) fps, \(config.bitrate / 1000) kbit/s, \(segmentSeconds) s segments, audio \(wantAudio)")
        }
        writer?.append(video: sample)
        if let e = writer?.lastError, e != reported {
            reported = e
            AlethesLog.capture.error("writer: \(e)")
        }
    }

    // Frames of the second camera, on the same clock as the first.
    public func secondary(_ sample: CMSampleBuffer) {
        let start: CMTime? = lock.withLock { isActive ? writer?.firstPTS : nil }
        guard let origin = start else { return }
        secondLock.lock()
        defer { secondLock.unlock() }
        guard !secondOff else { return }
        if second == nil {
            guard let pb = CMSampleBufferGetImageBuffer(sample) else { return }
            secondaryWidth = CVPixelBufferGetWidth(pb)
            secondaryHeight = CVPixelBufferGetHeight(pb)
            let sink = self.sink
            var config = SegmentWriter.Config(width: secondaryWidth, height: secondaryHeight, fps: secondaryFps, bitrate: Self.bitrate(secondaryWidth * secondaryHeight), segmentSeconds: segmentSeconds, audio: false)
            config.origin = CMTimeSubtract(origin, CMTime(seconds: secondaryLeadSeconds, preferredTimescale: 90000))
            second = SegmentWriter(config: config) { sink.handleSecondary($0) }
            AlethesLog.capture.notice("second writer started: \(secondaryWidth)x\(secondaryHeight) h264 at \(secondaryFps) fps, \(config.bitrate / 1000) kbit/s, cutting \(Int(secondaryLeadSeconds * 1000)) ms ahead of the first camera, from \(String(format: "%.3f", origin.seconds)) s")
        }
        second?.append(video: sample)
    }

    // Ends the second camera's part of the recording early; the first camera carries on.
    public func stopSecondary() async {
        let w: SegmentWriter? = secondLock.withLock {
            secondOff = true
            return second
        }
        await w?.finish()
    }

    public func audio(_ sample: CMSampleBuffer) {
        lock.lock()
        defer { lock.unlock() }
        guard isActive else { return }
        writer?.append(audio: sample)
    }

    // The second camera finishes first, so its last fragment is there for the last commit.
    public func finish() async {
        let w: SegmentWriter? = lock.withLock {
            isActive = false
            return writer
        }
        let s: SegmentWriter? = secondLock.withLock {
            secondOff = true
            return second
        }
        await s?.finish()
        await w?.finish()
        sink.finish()
        AlethesLog.capture.notice("writer finished: \(w?.droppedFrames ?? 0) frames dropped, error \(w?.lastError ?? "none")\(s.map { "; second writer: \($0.droppedFrames) dropped, error \($0.lastError ?? "none")" } ?? "")")
    }
}
