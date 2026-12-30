import CoreMedia
import Foundation
import os

public enum Camera: Int, CaseIterable, Sendable {
    // the camera that films what the screen shows or lights; slots are linked by its frames
    case primary, secondary

    var videoRel: UInt8 { self == .primary ? Rel.video : Rel.video2 }
    var initRel: UInt8 { self == .primary ? Rel.`init` : Rel.init2 }
}

// The one clock of a recording: seconds on the host clock, which camera timestamps, display-link
// timestamps and CMDeviceMotion timestamps share. Files start at zero, `origin` is that zero.
public final class Timeline: @unchecked Sendable {
    // unix_ms = host_seconds * 1000 + wallOffsetMs
    public let wallOffsetMs: Double
    private let zero = OSAllocatedUnfairLock<Double?>(initialState: nil)

    public init() {
        var best = Double.infinity
        var offset = 0.0
        for _ in 0..<8 {
            let a = Self.now
            let wall = Date().timeIntervalSince1970
            let b = Self.now
            if b - a < best {
                best = b - a
                offset = wall * 1000 - (a + b) / 2 * 1000
            }
        }
        wallOffsetMs = offset
    }

    public static var now: Double { CMClockGetTime(CMClockGetHostTimeClock()).seconds }

    public func wallMs(_ host: Double) -> UInt64 { UInt64(max(0, host * 1000 + wallOffsetMs)) }

    public var origin: Double? { zero.withLock { $0 } }

    // The first frame of any camera fixes the zero of every file.
    @discardableResult
    func start(at host: Double) -> Double {
        zero.withLock { z in
            if let z { return z }
            z = host
            return host
        }
    }
}
