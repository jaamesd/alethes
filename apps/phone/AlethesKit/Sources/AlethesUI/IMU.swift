import Foundation
#if os(iOS)
import CoreMotion
#endif

// IMU part: magic `IMU1`, then 60-byte little-endian records.
public struct IMUSample: Sendable {
    public var t: Double
    public var rotation: (Float, Float, Float)
    public var acceleration: (Float, Float, Float)
    public var gravity: (Float, Float, Float)
    // x, y, z, w
    public var attitude: (Float, Float, Float, Float)

    public init(t: Double, rotation: (Float, Float, Float), acceleration: (Float, Float, Float), gravity: (Float, Float, Float), attitude: (Float, Float, Float, Float)) {
        self.t = t
        self.rotation = rotation
        self.acceleration = acceleration
        self.gravity = gravity
        self.attitude = attitude
    }

    public static let recordSize = 60
    public static let magic = Array("IMU1".utf8)

    public func encode(into out: inout Data) {
        func put<T>(_ v: T) {
            withUnsafeBytes(of: v) { out.append(contentsOf: $0) }
        }
        put(t.bitPattern.littleEndian)
        for f in [rotation.0, rotation.1, rotation.2, acceleration.0, acceleration.1, acceleration.2, gravity.0, gravity.1, gravity.2, attitude.0, attitude.1, attitude.2, attitude.3] {
            put(f.bitPattern.littleEndian)
        }
    }

    public static func encode(_ samples: [IMUSample]) -> Data {
        var out = Data(magic)
        out.reserveCapacity(4 + samples.count * recordSize)
        for s in samples {
            s.encode(into: &out)
        }
        return out
    }

    public static func decode(_ data: Data) -> [IMUSample]? {
        let b = [UInt8](data)
        guard b.count >= 4, Array(b[0..<4]) == magic, (b.count - 4) % recordSize == 0 else { return nil }
        func f32(_ o: Int) -> Float {
            Float(bitPattern: UInt32(b[o]) | UInt32(b[o + 1]) << 8 | UInt32(b[o + 2]) << 16 | UInt32(b[o + 3]) << 24)
        }
        var out = [IMUSample]()
        for o in stride(from: 4, to: b.count, by: recordSize) {
            var bits: UInt64 = 0
            for i in 0..<8 {
                bits |= UInt64(b[o + i]) << (8 * UInt64(i))
            }
            let v = (0..<13).map { f32(o + 8 + $0 * 4) }
            out.append(IMUSample(t: Double(bitPattern: bits), rotation: (v[0], v[1], v[2]), acceleration: (v[3], v[4], v[5]), gravity: (v[6], v[7], v[8]), attitude: (v[9], v[10], v[11], v[12])))
        }
        return out
    }
}

// Buffers device motion between segments. Timestamps are CMDeviceMotion.timestamp, seconds on
// the host clock, the same clock the capture session stamps video frames with.
public final class MotionRecorder: @unchecked Sendable {
    public static let rateHz = 100.0
    private let lock = NSLock()
    private var samples: [IMUSample] = []
    private var last: IMUSample?
    public private(set) var available = false
    // added to every timestamp, for a capture clock that is not the host clock
    public var timeOffset = 0.0
    // called on the motion queue with every sample; set it before `start`
    public var onSample: (@Sendable (IMUSample) -> Void)? {
        get {
            lock.lock()
            defer { lock.unlock() }
            return handler
        }
        set {
            lock.lock()
            handler = newValue
            lock.unlock()
        }
    }
    private var handler: (@Sendable (IMUSample) -> Void)?
    // a recorder that takes every sample as it comes keeps none here
    private static let kept = 6000
    #if os(iOS)
    private let manager = CMMotionManager()
    private let queue = OperationQueue()
    #endif

    public init() {}

    public func start() {
        #if os(iOS)
        guard manager.isDeviceMotionAvailable else { return }
        available = true
        queue.maxConcurrentOperationCount = 1
        manager.deviceMotionUpdateInterval = 1 / Self.rateHz
        manager.startDeviceMotionUpdates(using: .xArbitraryZVertical, to: queue) { [weak self] m, _ in
            guard let self, let m else { return }
            let q = m.attitude.quaternion
            let s = IMUSample(
                t: m.timestamp + self.timeOffset,
                rotation: (Float(m.rotationRate.x), Float(m.rotationRate.y), Float(m.rotationRate.z)),
                acceleration: (Float(m.userAcceleration.x), Float(m.userAcceleration.y), Float(m.userAcceleration.z)),
                gravity: (Float(m.gravity.x), Float(m.gravity.y), Float(m.gravity.z)),
                attitude: (Float(q.x), Float(q.y), Float(q.z), Float(q.w))
            )
            self.lock.lock()
            let h = self.handler
            if h == nil, self.samples.count < Self.kept {
                self.samples.append(s)
            }
            self.last = s
            self.lock.unlock()
            h?(s)
        }
        #endif
    }

    public func stop() {
        #if os(iOS)
        manager.stopDeviceMotionUpdates()
        #endif
    }

    public func add(_ s: IMUSample) {
        lock.lock()
        samples.append(s)
        last = s
        lock.unlock()
    }

    // The newest sample, whether or not it has been drained into a part.
    public var latest: IMUSample? {
        lock.lock()
        defer { lock.unlock() }
        return last
    }

    // Removes and returns the samples taken before `hostSeconds`; nil takes everything.
    public func drain(before hostSeconds: Double?) -> [IMUSample] {
        lock.lock()
        defer { lock.unlock() }
        guard let cut = hostSeconds else {
            let all = samples
            samples = []
            return all
        }
        let n = samples.prefix { $0.t < cut }.count
        let out = Array(samples.prefix(n))
        samples.removeFirst(n)
        return out
    }
}
