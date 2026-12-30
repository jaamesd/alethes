import Foundation

// `t` is CMDeviceMotion.timestamp: seconds on the host clock. The engine moves it to the video
// files' time when it writes the part.
public struct IMUSample: Sendable {
    public var t: Double
    // rad/s, then G, then G, all in device axes
    public var rotation: SIMD3<Float>
    public var acceleration: SIMD3<Float>
    public var gravity: SIMD3<Float>
    // x, y, z, w
    public var attitude: SIMD4<Float>

    public init(t: Double, rotation: SIMD3<Float>, acceleration: SIMD3<Float>, gravity: SIMD3<Float>, attitude: SIMD4<Float>) {
        self.t = t
        self.rotation = rotation
        self.acceleration = acceleration
        self.gravity = gravity
        self.attitude = attitude
    }

    static func part(_ samples: [IMUSample], origin: Double) -> Data {
        var out = Data("IMU1".utf8)
        out.reserveCapacity(4 + samples.count * 60)
        for s in samples {
            withUnsafeBytes(of: (s.t - origin).bitPattern.littleEndian) { out.append(contentsOf: $0) }
            for v in [s.rotation, s.acceleration, s.gravity] {
                for i in 0..<3 { withUnsafeBytes(of: v[i].bitPattern.littleEndian) { out.append(contentsOf: $0) } }
            }
            for i in 0..<4 { withUnsafeBytes(of: s.attitude[i].bitPattern.littleEndian) { out.append(contentsOf: $0) } }
        }
        return out
    }
}
