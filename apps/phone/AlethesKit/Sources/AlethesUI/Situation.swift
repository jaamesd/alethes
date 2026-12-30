import AlethesKit
import CoreImage
import CoreMedia
import CoreVideo
import Foundation
import Vision

// How the phone is held, as far as its own camera can tell: looking at the user, or at the
// screen's reflection in a mirror.
public enum Situation: String, Codable, Sendable {
    case unknown
    case direct
    case reflected

    public var label: String {
        switch self {
        case .unknown: return "Not detected"
        case .direct: return "Direct"
        case .reflected: return "Reflected"
        }
    }
}

// Looks for the screen's own QR codes in a few camera frames a second and reports every frame
// it has read; what that means is the tracker's business. Frames are offered from the capture
// queue and read on another, one at a time; a frame that arrives while one is being read is skipped.
public final class SituationDetector: @unchecked Sendable {
    public enum Target: Sendable {
        case texts(Set<String>)
        // any QR text of this session, whatever its slot
        case session(Hash32)

        public func matches(_ text: String) -> Bool {
            switch self {
            case .texts(let t): return t.contains(text)
            case .session(let s): return SituationDetector.sessionPrefix(of: text) == Array(s.bytes[0..<4])
            }
        }
    }

    // How hard to look. Reading at full size finds a screen half as wide and costs about twice the time.
    public enum Effort: Sendable {
        // only for a face near the camera, which takes a fifth of the time
        case face
        case full
        // scaled down to `maxSide`, with every fourth frame at full size
        case light
    }

    public struct Read: Sendable {
        // the frame's timestamp, on the clock the frames are stamped with
        public var time: Double
        public var found: Bool
        // the widest face, as a share of the upright picture's width; not looked for when a symbol was read
        public var face = 0.0
        // where the symbols are, as fractions of the frame with the origin at the bottom left
        public var area: CGRect?
        // the screen's light in the picture, measured in that area
        public var light: ScreenMeter.Light?
        // no symbol was read, and one blown-out patch is large enough to be the screen
        public var blown = false
        public var fullSize: Bool
        public var ms: Double

        public init(time: Double, found: Bool, face: Double = 0, area: CGRect? = nil, light: ScreenMeter.Light? = nil, blown: Bool = false, fullSize: Bool, ms: Double) {
            (self.time, self.found, self.face, self.area, self.light, self.blown, self.fullSize, self.ms) = (time, found, face, area, light, blown, fullSize, ms)
        }
    }

    public struct Stats: Sendable, Equatable {
        public var offered = 0
        public var checked = 0
        public var seen = 0
        public var skippedBusy = 0
        public var firstSeen: Double?
        public var lastSeen: Double?
        public var totalCheckMs = 0.0
        public var meanCheckMs: Double { checked > 0 ? totalCheckMs / Double(checked) : 0 }
    }

    private let lock = Lock()
    private let queue = DispatchQueue(label: "dev.boreal.situation", qos: .utility)
    private let interval: Double
    private let maxSide: Double
    private var target: Target?
    private var generation = 0
    private var busy = false
    private var lastCheck = -Double.infinity
    private var level = Effort.full
    private var sinceFull = 0
    private var clockwise = 0
    private var counters = Stats()
    private var handler: (@Sendable (Read, Int) -> Void)?

    // `interval` seconds between frames read
    public init(interval: Double = 0.25, maxSide: Double = 1920) {
        self.interval = interval
        self.maxSide = maxSide
    }

    public var isBusy: Bool {
        lock.lock()
        defer { lock.unlock() }
        return busy
    }

    public var stats: Stats {
        lock.lock()
        defer { lock.unlock() }
        return counters
    }

    public var effort: Effort {
        get {
            lock.lock()
            defer { lock.unlock() }
            return level
        }
        set {
            lock.lock()
            level = newValue
            lock.unlock()
        }
    }

    // how far the frames have to be turned clockwise to stand upright, in degrees
    public var turn: Int {
        get {
            lock.lock()
            defer { lock.unlock() }
            return clockwise
        }
        set {
            lock.lock()
            clockwise = newValue
            lock.unlock()
        }
    }

    // called off the capture queue with each frame read and the number `watch` returned
    public func onRead(_ h: (@Sendable (Read, Int) -> Void)?) {
        lock.lock()
        handler = h
        lock.unlock()
    }

    // Starts over for a new target.
    @discardableResult
    public func watch(for t: Target?) -> Int {
        lock.lock()
        defer { lock.unlock() }
        generation += 1
        target = t
        lastCheck = -.infinity
        sinceFull = 0
        level = .full
        counters = Stats()
        return generation
    }

    public func offer(_ sample: CMSampleBuffer) {
        guard let buffer = CMSampleBufferGetImageBuffer(sample) else { return }
        offer(buffer, time: CMSampleBufferGetPresentationTimeStamp(sample).seconds)
    }

    // Cheap enough for the capture queue: it only counts, and hands one frame in a while to the reader.
    public func offer(_ buffer: CVPixelBuffer, time: Double) {
        lock.lock()
        guard let target else {
            lock.unlock()
            return
        }
        counters.offered += 1
        let near = level == .face
        guard time - lastCheck >= (near ? interval * 0.4 : interval) else {
            lock.unlock()
            return
        }
        if busy {
            counters.skippedBusy += 1
            lock.unlock()
            return
        }
        busy = true
        lastCheck = time
        let gen = generation
        let full = level == .full || sinceFull >= 3
        sinceFull = full ? 0 : sinceFull + 1
        let side = full ? Double.infinity : maxSide, turned = clockwise
        lock.unlock()
        queue.async { [self] in
            let t0 = DispatchTime.now().uptimeNanoseconds
            let found = near ? [] : Self.find(buffer, maxSide: side).filter { target.matches($0.text) }
            var read = Read(time: time, found: !found.isEmpty, area: nil, light: nil, fullSize: full, ms: 0)
            if let first = found.first {
                let area = found.dropFirst().reduce(first.box) { $0.union($1.box) }
                read.area = area
                read.light = ScreenMeter.measure(buffer, area: area)
            } else {
                read.face = Self.face(buffer, turn: turned)
                read.blown = !near && ScreenMeter.patch(buffer) >= ScreenMeter.screenPatch
            }
            read.ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
            finish(gen, read)
        }
    }

    private func finish(_ gen: Int, _ read: Read) {
        lock.lock()
        busy = false
        guard gen == generation else {
            lock.unlock()
            return
        }
        counters.checked += 1
        counters.totalCheckMs += read.ms
        if read.found {
            counters.seen += 1
            counters.firstSeen = counters.firstSeen ?? read.time
            counters.lastSeen = read.time
        }
        let h = handler
        lock.unlock()
        h?(read, gen)
    }

    // The texts of every QR symbol Vision finds in the frame, mirrored ones included.
    public static func read(_ buffer: CVPixelBuffer, maxSide: Double = 1920) -> [String] {
        find(buffer, maxSide: maxSide).map(\.text)
    }

    public static func find(_ buffer: CVPixelBuffer, maxSide: Double = 1920) -> [(text: String, box: CGRect)] {
        var image = CIImage(cvPixelBuffer: buffer)
        let long = max(image.extent.width, image.extent.height)
        if long > maxSide {
            let k = maxSide / long
            image = image.transformed(by: CGAffineTransform(scaleX: k, y: k))
        }
        func look(_ image: CIImage) -> [(text: String, box: CGRect)] {
            let request = VNDetectBarcodesRequest()
            request.symbologies = [.qr]
            guard (try? VNImageRequestHandler(ciImage: image, options: [:]).perform([request])) != nil else { return [] }
            return (request.results ?? []).compactMap { o in o.payloadStringValue.map { ($0, o.boundingBox) } }
        }
        let found = look(image)
        // a screen that is blown out reads once the picture is darkened
        return found.isEmpty ? look(image.applyingFilter("CIGammaAdjust", parameters: ["inputPower": 3])) : found
    }

    // The widest face in the frame, as a share of the upright picture's width.
    public static func face(_ buffer: CVPixelBuffer, turn: Int) -> Double {
        var image = CIImage(cvPixelBuffer: buffer)
        image = image.oriented(turn == 90 ? .right : turn == 180 ? .down : turn == 270 ? .left : .up)
        let k = 480 / min(image.extent.width, image.extent.height)
        let request = VNDetectFaceRectanglesRequest()
        try? VNImageRequestHandler(ciImage: image.transformed(by: CGAffineTransform(scaleX: k, y: k)), options: [:]).perform([request])
        return (request.results ?? []).map { Double($0.boundingBox.width) }.max() ?? 0
    }

    // The first four bytes a slot's QR text carries, which are the start of its session id.
    static func sessionPrefix(of text: String) -> [UInt8]? {
        let chars = Array(text.utf8)
        guard chars.count == 24 else { return nil }
        // seven characters hold 35 bits; the prefix is the first 32
        var v: UInt64 = 0
        for c in chars[0..<7] {
            let i: UInt64
            switch c {
            case UInt8(ascii: "A")...UInt8(ascii: "Z"): i = UInt64(c - UInt8(ascii: "A"))
            case UInt8(ascii: "2")...UInt8(ascii: "7"): i = UInt64(c - UInt8(ascii: "2")) + 26
            default: return nil
            }
            v = v << 5 | i
        }
        let p = UInt32(truncatingIfNeeded: v >> 3)
        return [UInt8(p >> 24), UInt8((p >> 16) & 0xff), UInt8((p >> 8) & 0xff), UInt8(p & 0xff)]
    }
}

// How bright the screen is in the camera's picture.
public enum ScreenMeter {
    public struct Light: Sendable, Equatable {
        // the brightest channel of the screen's lit pixels, 0...1 as encoded
        public var level: Double
        // the share of the area's pixels with a channel at the top of the range
        public var clipped: Double

        public init(level: Double, clipped: Double) { (self.level, self.clipped) = (level, clipped) }
    }

    // In three recordings a blown-out screen in a mirror was one patch of 0.8% of the picture or more, and a lit
    // room's largest was 0.2%, once 0.6%.
    public static let screenPatch = 0.007

    // `area` is in fractions of the frame, origin at the bottom left, as Vision reports boxes.
    // The symbols' light modules show the screen colour, so the top of the distribution is the screen.
    public static func measure(_ buffer: CVPixelBuffer, area: CGRect, grid: Int = 40) -> Light? {
        guard var peaks = peaks(buffer, area: area, across: grid, down: grid) else { return nil }
        peaks.sort()
        let level = Double(peaks[min(peaks.count - 1, peaks.count * 95 / 100)]) / 255
        let clipped = Double(peaks.filter { $0 >= 250 }.count) / Double(peaks.count)
        return Light(level: level, clipped: clipped)
    }

    // The largest blown-out patch, as a share of the frame.
    public static func patch(_ buffer: CVPixelBuffer) -> Double {
        let wide = CVPixelBufferGetWidth(buffer) > CVPixelBufferGetHeight(buffer), w = wide ? 192 : 108, h = wide ? 108 : 192
        guard let p = peaks(buffer, area: CGRect(x: 0, y: 0, width: 1, height: 1), across: w, down: h) else { return 0 }
        var lit = p.map { $0 >= 248 }, best = 0, stack = [Int]()
        for start in lit.indices where lit[start] {
            var n = 0
            lit[start] = false
            stack.append(start)
            while let i = stack.popLast() {
                n += 1
                let x = i % w, y = i / w
                for (nx, ny) in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)] where nx >= 0 && nx < w && ny >= 0 && ny < h && lit[ny * w + nx] {
                    lit[ny * w + nx] = false
                    stack.append(ny * w + nx)
                }
            }
            best = max(best, n)
        }
        return Double(best) / Double(w * h)
    }

    // The brightest channel at evenly spaced points of the area, row by row.
    private static func peaks(_ buffer: CVPixelBuffer, area: CGRect, across: Int, down: Int) -> [UInt8]? {
        let format = CVPixelBufferGetPixelFormatType(buffer)
        let w = CVPixelBufferGetWidth(buffer), h = CVPixelBufferGetHeight(buffer)
        guard w > 1, h > 1, area.width > 0, area.height > 0 else { return nil }
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        var peaks = [UInt8]()
        peaks.reserveCapacity(across * down)
        func points(_ body: (Int, Int) -> Void) {
            for gy in 0..<down {
                for gx in 0..<across {
                    let fx = area.minX + area.width * (Double(gx) + 0.5) / Double(across)
                    let fy = 1 - (area.minY + area.height * (Double(gy) + 0.5) / Double(down))
                    body(min(w - 1, max(0, Int(fx * Double(w)))), min(h - 1, max(0, Int(fy * Double(h)))))
                }
            }
        }
        func clamp(_ v: Double) -> UInt8 { UInt8(max(0, min(255, v.rounded()))) }
        switch format {
        case kCVPixelFormatType_32BGRA:
            guard let base = CVPixelBufferGetBaseAddress(buffer) else { return nil }
            let stride = CVPixelBufferGetBytesPerRow(buffer)
            points { x, y in
                let p = base.advanced(by: y * stride + x * 4).assumingMemoryBound(to: UInt8.self)
                peaks.append(max(p[0], p[1], p[2]))
            }
        case kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange:
            guard let yBase = CVPixelBufferGetBaseAddressOfPlane(buffer, 0), let cBase = CVPixelBufferGetBaseAddressOfPlane(buffer, 1) else { return nil }
            let yStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0), cStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 1)
            let video = format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
            points { x, y in
                let yy = Double(yBase.advanced(by: y * yStride + x).assumingMemoryBound(to: UInt8.self).pointee)
                let c = cBase.advanced(by: (y / 2) * cStride + (x / 2) * 2).assumingMemoryBound(to: UInt8.self)
                let cb = Double(c[0]) - 128, cr = Double(c[1]) - 128
                // BT.709
                let l = video ? (yy - 16) * 255 / 219 : yy
                let k = video ? 255.0 / 224 : 1.0
                let r = l + 1.5748 * cr * k, g = l - (0.1873 * cb + 0.4681 * cr) * k, b = l + 1.8556 * cb * k
                peaks.append(max(clamp(r), clamp(g), clamp(b)))
            }
        default:
            return nil
        }
        return peaks.isEmpty ? nil : peaks
    }
}

// Follows how the phone is held through a recording, both ways, and decides whether the QR symbols are on screen.
// They go only while a face so near fills the picture that the phone must be facing it. Not reading them is no
// reason to take them away: a mirror can be there and the screen blown out, blurred or covered.
public struct SituationTracker: Sendable {
    public struct Span: Sendable, Equatable {
        public var from: Double
        public var to: Double
        public var situation: Situation
    }

    // In two recordings a face filmed directly took 42% of the width or more, and one in a mirror 30% or less.
    public static let nearFace = 0.38
    public static let farFace = 0.34
    // that many frames running have to agree
    public static let looks = 2
    // not reading the symbols for this long, the reflection is lost
    public static let lostAfterSeconds = 1.2

    public private(set) var situation = Situation.unknown
    public private(set) var spans: [Span] = []
    public private(set) var drawn: [Span] = []
    public private(set) var qrDrawn = true
    private var lastFound = -Double.infinity
    private var near = 0
    private var away = 0
    private var now = 0.0

    public init(start: Double) {
        now = start
        spans = [Span(from: start, to: start, situation: .unknown)]
        drawn = [Span(from: start, to: start, situation: .unknown)]
    }

    // What the detector should be doing now.
    public var effort: SituationDetector.Effort {
        switch situation {
        case .unknown: return .full
        case .reflected: return .light
        case .direct: return .face
        }
    }

    private mutating func advance(_ t: Double) {
        now = max(now, t)
        spans[spans.count - 1].to = now
        if qrDrawn {
            drawn[drawn.count - 1].to = now
        }
    }

    private mutating func become(_ s: Situation) {
        guard s != situation else { return }
        situation = s
        spans.append(Span(from: now, to: now, situation: s))
        let on = s != .direct
        guard on != qrDrawn else { return }
        qrDrawn = on
        if on {
            drawn.append(Span(from: now, to: now, situation: s))
        }
    }

    // One frame the detector has read. Returns true if the situation changed.
    @discardableResult
    public mutating func read(at t: Double, found: Bool, face: Double) -> Bool {
        advance(t)
        let before = situation
        near = !found && face >= Self.nearFace ? near + 1 : 0
        away = !found && face < Self.farFace ? away + 1 : 0
        if found {
            lastFound = now
            become(.reflected)
        } else if near >= Self.looks {
            become(.direct)
        } else if situation == .direct ? away >= Self.looks : situation == .reflected && now - lastFound >= Self.lostAfterSeconds {
            become(.unknown)
        }
        return situation != before
    }

    public mutating func finish(at t: Double) {
        advance(t)
    }

    // The situation that held for most of the recording, for the one-word summary.
    public var overall: Situation {
        var total = [Situation: Double]()
        for s in spans {
            total[s.situation, default: 0] += s.to - s.from
        }
        if let r = total[.reflected], r > 0, r >= (total[.direct] ?? 0) { return .reflected }
        if let d = total[.direct], d > 0 { return .direct }
        return situation
    }
}

// Sets exposure so the screen keeps its colour in the picture, within a shutter-time limit
// that keeps frames sharp while the phone moves.
public enum ExposurePlanner {
    public struct Limits: Sendable, Equatable {
        public var minDuration: Double
        public var minISO: Double
        public var maxISO: Double
        // exposure time stays at or under the first if ISO allows, and never over the second
        public var preferredMaxDuration = 1.0 / 120
        public var maxDuration = 1.0 / 60

        public init(minDuration: Double, minISO: Double, maxISO: Double) {
            self.minDuration = minDuration
            self.minISO = minISO
            self.maxISO = maxISO
        }
    }

    public static let target = 0.80
    public static let tolerance = 0.06
    public static let minSecondsBetweenChanges = 1.0
    // while the screen is blown out, which hides the codes
    public static let minSecondsWhileClipping = 0.4
    static let clippedGain = 0.3

    public static func clips(_ light: ScreenMeter.Light) -> Bool { light.clipped > 0.02 || light.level >= 0.98 }

    // The factor to change exposure by for the screen's brightest channel to sit at the target,
    // or nil if it is close enough. Levels are gamma encoded, so the factor is taken in linear light.
    public static func gain(for light: ScreenMeter.Light) -> Double? {
        // how far over is unknown once it clips
        if clips(light) { return clippedGain }
        guard abs(light.level - target) > tolerance, light.level > 0.02 else { return nil }
        return min(8, max(0.25, pow(target / light.level, 2.2)))
    }

    // The same exposure, as the shortest time the limits and the ISO range allow.
    public static func split(duration: Double, iso: Double, gain: Double = 1, limits l: Limits) -> (duration: Double, iso: Double) {
        let product = duration * iso * gain
        var d = min(l.preferredMaxDuration, max(l.minDuration, product / l.minISO))
        if product / d > l.maxISO {
            d = min(l.maxDuration, max(l.minDuration, product / l.maxISO))
        }
        return (d, min(l.maxISO, max(l.minISO, product / d)))
    }
}

// Sets the exposure and the display's brightness together while the phone faces a mirror. The display is dimmed before
// the camera is darkened, so the person and the room stay visible beside the screen.
public struct MirrorMeter: Sendable {
    public struct Move: Sendable, Equatable {
        public var gain: Double
        public var brightness: Double
        public var reason: String
        public var urgent: Bool
    }

    // iOS makes the display brighter in a brighter room, so what a reflected screen needs is kept as a share of the
    // room's exposure. It was 1/25 to 1/290 at full brightness in five recordings on an iPhone 16.
    public static let usualShare = 1.0 / 80
    static let shares = 1.0 / 1000 ... 1.0
    // the display's light goes with its brightness setting to about this power
    static let displayPower = 1.6
    static let dimmest = 0.2
    // the exposure stays this far under the room's, so a dim display still stands out
    static let underRoom = 1 / 2.8
    // and never further under it than this: the codes still read when they are too bright, but the person has to be seen
    static let deepest = 1.0 / 24
    // the picture takes about a second to follow a change, so what it shows before that is not the new exposure
    public static let settleSeconds = 0.9
    // how long to look for a screen, and how long until the next look
    static let lookSeconds = 0.8
    static let secondsBetweenLooks = 2.5
    // no mirror for this long, and the display goes back to full
    static let brightAgainSeconds = 3.0

    // the exposure a reflected screen needs at full brightness, as a share of the room's
    public private(set) var share: Double
    // the exposure the room was last given, in ISO seconds, like every exposure here
    public var room = 0.0
    private var look: (until: Double, back: Double)?
    private var lookedAt = -Double.infinity
    private var seenAt = -Double.infinity
    // looks in a row that found nothing: a lamp is looked at less and less often
    private var fruitless = 0

    public init(share: Double?) {
        self.share = min(Self.shares.upperBound, max(Self.shares.lowerBound, share ?? Self.usualShare))
    }

    public mutating func stop() { look = nil }

    // As much exposure as the dimmest display allows, and then only as much display as that exposure needs.
    public func plan() -> (exposure: Double, brightness: Double) {
        let needs = share * room
        let e = min(room * Self.underRoom, max(room * Self.deepest, needs / pow(Self.dimmest, Self.displayPower)))
        return (e, min(1, max(Self.dimmest, pow(needs / e, 1 / Self.displayPower))))
    }

    private func move(from exposure: Double, _ reason: String, urgent: Bool) -> Move {
        let p = plan()
        return Move(gain: p.exposure / exposure, brightness: p.brightness, reason: reason, urgent: urgent)
    }

    // One frame the detector has read, taken with `exposure` and `brightness`, both last changed at `changedAt`.
    public mutating func read(_ r: SituationDetector.Read, _ s: Situation, exposure: Double, brightness: Double, changedAt: Double, at t: Double) -> Move? {
        guard exposure > 0 else { return nil }
        if room <= 0 { room = exposure }
        if r.found, let light = r.light {
            look = nil
            fruitless = 0
            seenAt = t
            // the first sight of a mirror while the camera is still set for the room
            if exposure > room * Self.underRoom * 1.2, ExposurePlanner.clips(light) { return move(from: exposure, "a screen in the mirror", urgent: true) }
            guard t - changedAt >= Self.settleSeconds, let gain = ExposurePlanner.gain(for: light) else { return nil }
            share = min(Self.shares.upperBound, max(Self.shares.lowerBound, exposure * pow(brightness, Self.displayPower) * gain / room))
            return move(from: exposure, String(format: "screen at %.0f%%%@", light.level * 100, ExposurePlanner.clips(light) ? ", clipping" : ""), urgent: false)
        }
        if let l = look {
            guard t >= l.until else { return nil }
            look = nil
            fruitless += 1
            return Move(gain: l.back / exposure, brightness: 1, reason: "no screen there", urgent: true)
        }
        if s == .unknown, brightness < 1, t - seenAt >= Self.brightAgainSeconds { return Move(gain: 1, brightness: 1, reason: "no mirror", urgent: false) }
        guard s == .unknown, r.blown, exposure > plan().exposure * 1.5, t - lookedAt >= Self.secondsBetweenLooks * pow(2, Double(min(fruitless, 3))) else { return nil }
        lookedAt = t
        look = (t + Self.lookSeconds, exposure)
        return move(from: exposure, "looking for the screen", urgent: true)
    }
}
