import AlethesCore
import CoreMedia
import CoreVideo
import Foundation
import os

// What to put on screen from the moment a slot starts.
public struct FastDrawing: Sendable, Equatable {
    public var slot: UInt64
    public var upperRGB: [UInt8]
    public var lowerRGB: [UInt8]
    public var torchLevel: Double
    public var upperQR: String?
    public var lowerQR: String?
    // 0 upper, 1 lower: the only symbol that differs from the slot before
    public var changedSymbol: Int
    // false while no notary is live
    public var anchored: Bool
    // what the person is asked to do from here on; nil if nothing changes
    public var action: String?
    // what the slot's sound is made from
    public var soundSeed: [UInt8] = []

    public init(slot: UInt64, upperRGB: [UInt8], lowerRGB: [UInt8], torchLevel: Double = 0, upperQR: String?, lowerQR: String?, changedSymbol: Int, anchored: Bool = true, action: String? = nil) {
        self.slot = slot
        self.upperRGB = upperRGB
        self.lowerRGB = lowerRGB
        self.torchLevel = torchLevel
        self.upperQR = upperQR
        self.lowerQR = lowerQR
        self.changedSymbol = changedSymbol
        self.anchored = anchored
        self.action = action
    }
}

public struct FastNotary: Codable, Sendable, Equatable {
    public var url: String
    public var key: String

    public init(url: String, key: String) {
        self.url = url
        self.key = key
    }
}

public struct FastSummary: Sendable {
    public var sessionHex = ""
    public var commits = 0
    public var slots = 0
    public var missedSlots = 0
    public var lateSlots = 0
    public var unanchoredSlots = 0
    public var motionCommits = 0
    public var unreceipted: [String: Int] = [:]
    public var notes: [String] = []
    // by camera: front, back
    public var framesCommitted = [0, 0]
    public var framesDropped = [0, 0]
    public var framesFailed = [0, 0]
    public var bytes = [0, 0]
    public var sizes: [[Int]] = [[0, 0], [0, 0]]
    // host seconds of file time zero
    public var originHost: Double?
    // unix_ms = host_seconds * 1000 + this
    public var wallOffsetMs = 0.0
    // min, median, 95th percentile, max, in ms; nil without a sample
    public var encodeMs: [[Double]?] = [nil, nil]
    public var hashAndCommitMs: [Double]?
    public var frameToLastReceiptMs: [Double]?
    // by camera: from the frame's own timestamp until the camera handed it over
    public var deliveryMs: [[Double]?] = [nil, nil]
    // from the frame's own timestamp to the first signature on its hash: this side of the uncertainty
    public var frameToFirstReceiptMs: [Double]?
    // by notary, in the order they were given: from a frame's hash being sent to its signature coming back
    public var signMs: [[Double]?] = []
    public var slotCallMs: [Double]?
}

public struct FastError: Error, CustomStringConvertible {
    public let description: String
    public init(_ d: String) { description = d }
}

// One recording under the block protocol: a FastSession and an encoder per camera. The capture
// callbacks, the display link and the motion queue each call straight in; nothing here waits.
public final class FastRecorder: @unchecked Sendable {
    public struct Config: Sendable {
        public var notaries: [FastNotary]
        public var directory: URL
        public var slotMs: UInt32 = 33
        public var frameMs: UInt32 = 33
        public var emitters: UInt8 = 3
        public var device = "alethes"
        public var ownBeacons = true

        public init(notaries: [FastNotary], directory: URL) {
            self.notaries = notaries
            self.directory = directory
        }
    }

    public static let sidecarName = "notaries.json"
    public static let emitScreen = AlethesCore.Proto.emitScreen
    public static let emitQR = AlethesCore.Proto.emitQR
    public static let emitTorch = AlethesCore.Proto.emitTorch
    public static let emitActions = AlethesCore.Proto.emitActions
    public static let emitSteady = AlethesCore.Proto.emitSteady
    public static let colourHoldMs = Int(AlethesCore.Pattern.flashMs)
    // frames are kept from this long after the first pattern went up
    static let filmAfterSeconds = 0.02

    private struct State {
        var encoders: [CameraEncoder?] = [nil, nil]
        var stopped = [false, false]
        var filmFrom: Double?
        var closing = false
        var submitted = [0, 0]
        var refused = [0, 0]
        var encoded = [0, 0]
        var slots = 0
        var anchored = true
        var slotCall: [Double] = []
    }

    private let session: FastSession
    private let state = OSAllocatedUnfairLock(initialState: State())
    public let config: Config

    private init(_ c: Config, _ s: FastSession) {
        config = c
        session = s
    }

    // Asks every address for its key; an address that does not answer as a notary is reported and left out.
    public static func resolve(_ urls: [String]) async -> (notaries: [FastNotary], errors: [String]) {
        let found = await withTaskGroup(of: (Int, FastNotary?, String?).self) { group in
            for (i, u) in urls.enumerated() {
                group.addTask {
                    guard let url = URL(string: u) else { return (i, nil, "\(u) is not an address") }
                    do {
                        let e = try await NotaryEndpoint(url: url).withKey()
                        return (i, e.key.map { FastNotary(url: u, key: $0.hex) }, nil)
                    } catch {
                        return (i, nil, "\(u) is unreachable: \((error as? ProtoError)?.description ?? error.localizedDescription)")
                    }
                }
            }
            return await group.reduce(into: [(Int, FastNotary?, String?)]()) { $0.append($1) }.sorted { $0.0 < $1.0 }
        }
        var seen = Set<String>()
        // one notary listed under two addresses counts once
        return (found.compactMap(\.1).filter { seen.insert($0.key).inserted }, found.compactMap(\.2))
    }

    public static func open(_ c: Config) async throws -> FastRecorder {
        let endpoints = c.notaries.compactMap { n in URL(string: n.url).map { NotaryEndpoint(url: $0, key: Hash32(hex: n.key)) } }
        guard !endpoints.isEmpty else { throw FastError("No notary is reachable.") }
        var f = FastSession.Config(notaries: endpoints, directory: c.directory)
        f.slotMs = c.slotMs
        f.segmentMs = c.frameMs
        f.emitters = c.emitters
        f.device = c.device
        f.ownBeacons = c.ownBeacons
        do {
            let s = try await FastSession.open(f)
            // who was asked, so the recording can be checked later without the settings it was made with
            if let d = try? JSONEncoder().encode(c.notaries) {
                try? d.write(to: c.directory.appendingPathComponent(sidecarName))
            }
            return FastRecorder(c, s)
        } catch let e as ProtoError {
            throw FastError(e.description)
        }
    }

    public var sessionHex: String { session.id.hex }
    // seconds on the host clock; the display link, the cameras and device motion all use it
    public static var hostNow: Double { Timeline.now }
    public var originHost: Double? { session.timeline.origin }

    // MARK: display link

    // `t` is the time the refresh reaches the glass. Returns what to draw when a new slot starts.
    public func slotDue(at t: Double) -> FastDrawing? {
        let a = Timeline.now
        guard let d = session.slotDue(at: t) else { return nil }
        let took = Timeline.now - a
        state.withLock { s in
            s.slots += 1
            s.anchored = d.anchored
            s.slotCall.append(took)
            if s.filmFrom == nil { s.filmFrom = t + Self.filmAfterSeconds }
        }
        var out = FastDrawing(slot: d.slot, upperRGB: d.upperRGB, lowerRGB: d.lowerRGB, torchLevel: d.torchLevel, upperQR: d.upperQR, lowerQR: d.lowerQR,
                           changedSymbol: Int(d.changedSymbol), anchored: d.anchored, action: d.action.map { AlethesCore.Pattern.actions[$0] })
        out.soundSeed = d.soundSeed
        return out
    }

    // MARK: sound and place

    // `InfoBlock`s, from any thread
    public func info(_ blocks: [Data]) { session.info(blocks) }
    // a host time in ms on the recording's wall clock
    public func wallMs(_ host: Double) -> Double { host * 1000 + session.timeline.wallOffsetMs }

    // MARK: cameras

    // Before the first frame, so the encoder's slow first frame is paid for ahead of time.
    // What the path to an examiner can carry.
    public static func bitrate(camera: Int, width: Int, height: Int, fps: Int) -> Int {
        let pixels = Double(width * height * fps)
        // small frames need more bits per pixel: 16 Mbit/s at 4K30, 8 at 1080p30
        return Int(camera == 0 ? 8e6 * (pixels / (1920 * 1080 * 30)).squareRoot() : 3e6 * pixels / (1280 * 720 * 30))
    }

    public func addCamera(_ camera: Int, width: Int, height: Int, turn: Int = 0, fps: Int, bitrate: Int? = nil) throws {
        guard let which = Camera(rawValue: camera), width > 0, height > 0 else { throw FastError("camera \(camera) has no size") }
        let rate = bitrate ?? Self.bitrate(camera: camera, width: width, height: height, fps: fps)
        let session = self.session
        let state = self.state
        do {
            var config = CameraEncoder.Config(camera: which, width: width, height: height, fps: fps, bitrate: rate)
            config.turn = turn
            let e = try CameraEncoder(config, timeline: session.timeline) { f in
                state.withLock { $0.encoded[camera] += 1 }
                session.frameEncoded(f)
            }
            state.withLock { $0.encoders[camera] = e }
        } catch let e as ProtoError {
            throw FastError(e.description)
        }
    }

    public func hasCamera(_ camera: Int) -> Bool { state.withLock { $0.encoders[camera] != nil && !$0.stopped[camera] } }

    // From the capture callback. `pts` is seconds on the host clock.
    public func frame(_ image: CVPixelBuffer, pts: Double, camera: Int) {
        let w = CVPixelBufferGetWidth(image), h = CVPixelBufferGetHeight(image)
        let e = state.withLock { s -> CameraEncoder? in
            guard !s.closing, !s.stopped[camera], let from = s.filmFrom, pts >= from, let e = s.encoders[camera] else { return nil }
            guard e.config.width == w, e.config.height == h else {
                s.refused[camera] += 1
                return nil
            }
            s.submitted[camera] += 1
            return e
        }
        e?.submit(image, pts: pts)
    }

    // `shift` is the capture clock minus the host clock, in seconds.
    public func frame(_ sample: CMSampleBuffer, camera: Int, shift: Double = 0) {
        guard let image = CMSampleBufferGetImageBuffer(sample) else { return }
        frame(image, pts: CMSampleBufferGetPresentationTimeStamp(sample).seconds - shift, camera: camera)
    }

    public func stopCamera(_ camera: Int) {
        state.withLock { $0.stopped[camera] = true }
    }

    // MARK: motion

    // Any thread; `t` is seconds on the host clock.
    public func motion(t: Double, rotation: (Float, Float, Float), acceleration: (Float, Float, Float), gravity: (Float, Float, Float), attitude: (Float, Float, Float, Float)) {
        session.imuSamples([AlethesCore.IMUSample(
            t: t, rotation: .init(rotation.0, rotation.1, rotation.2), acceleration: .init(acceleration.0, acceleration.1, acceleration.2),
            gravity: .init(gravity.0, gravity.1, gravity.2), attitude: .init(attitude.0, attitude.1, attitude.2, attitude.3))])
    }

    // MARK: live figures

    public struct Live: Sendable, Equatable {
        public var frames = [0, 0]
        public var slots = 0
        public var anchored = true
        public var filming = false
    }

    public var live: Live {
        state.withLock { Live(frames: $0.encoded, slots: $0.slots, anchored: $0.anchored, filming: $0.filmFrom != nil) }
    }

    // MARK: close

    private static func spread(_ v: [Double]) -> [Double]? {
        guard !v.isEmpty else { return nil }
        let s = v.sorted()
        func at(_ q: Double) -> Double { (s[min(s.count - 1, Int(q * Double(s.count)))] * 100_000).rounded() / 100 }
        return [at(0), at(0.5), at(0.95), (s[s.count - 1] * 100_000).rounded() / 100]
    }

    // Lets the encoders finish, waits up to `drain` seconds for receipts, and writes the bundle. `capture` tells of the cameras and
    // the screen, given what was recorded; it is signed and written as capture.json, which nobody may change after.
    public func close(drain: Double = 3, capture: @escaping @MainActor (FastSummary) throws -> CaptureInfo) async throws -> FastSummary {
        let (encoders, refused, calls) = state.withLock { s -> ([CameraEncoder?], [Int], [Double]) in
            s.closing = true
            return (s.encoders, s.refused, s.slotCall)
        }
        for e in encoders { await e?.finish() }
        do {
            let s = try await session.close(drain: drain) { [self] s in
                try await capture(summary(s, encoders, refused, calls)).json()
            }
            return summary(s, encoders, refused, calls)
        } catch let e as ProtoError {
            throw FastError(e.description)
        }
    }

    private func summary(_ s: SessionSummary, _ encoders: [CameraEncoder?], _ refused: [Int], _ calls: [Double]) -> FastSummary {
        var out = FastSummary()
        out.sessionHex = s.session.hex
        out.commits = s.commits
        out.slots = s.slots
        out.missedSlots = s.missedSlots
        out.lateSlots = s.lateSlots
        out.unanchoredSlots = s.unanchoredSlots
        out.motionCommits = s.motionCommits
        out.unreceipted = s.unreceipted
        out.notes = s.notes
        out.originHost = session.timeline.origin
        out.wallOffsetMs = session.timeline.wallOffsetMs
        for c in Camera.allCases {
            let i = c.rawValue
            let t = s.traces.filter { $0.camera == c }
            out.framesCommitted[i] = t.count
            out.bytes[i] = t.reduce(0) { $0 + $1.bytes }
            out.framesDropped[i] = (encoders[i]?.droppedFrames ?? 0) + refused[i]
            out.framesFailed[i] = encoders[i]?.failedFrames ?? 0
            let c = encoders[i]?.config
            // as it is shown, whichever way round the pixels lie
            out.sizes[i] = c.map { $0.turn % 180 == 0 ? [$0.width, $0.height] : [$0.height, $0.width] } ?? [0, 0]
            out.encodeMs[i] = Self.spread(t.map { $0.encoded - $0.submitted })
            out.deliveryMs[i] = Self.spread(t.map { $0.submitted - $0.pts })
        }
        out.hashAndCommitMs = Self.spread(s.traces.map { $0.queued - $0.encoded })
        out.frameToLastReceiptMs = Self.spread(s.traces.compactMap { f in f.receipted.contains { $0 == nil } ? nil : f.receipted.compactMap { $0 }.max().map { $0 - f.submitted } })
        out.frameToFirstReceiptMs = Self.spread(s.traces.filter { $0.camera == .primary }.compactMap { f in f.receipted.compactMap { $0 }.min().map { $0 - f.pts } })
        out.signMs = (0..<(s.traces.first?.receipted.count ?? 0)).map { n in Self.spread(s.traces.compactMap { f in f.receipted[n].map { $0 - f.queued } }) }
        out.slotCallMs = Self.spread(calls)
        return out
    }
}
