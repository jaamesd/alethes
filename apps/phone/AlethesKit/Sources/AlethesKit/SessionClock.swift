import Foundation

// The three timers of a recording. They are independent: slots are not aligned to commits,
// and the colour changes on its own, slower schedule.
//   slot    when the next challenge pattern goes on screen
//   colour  how many slots a screen colour is kept for, so it never changes faster than the hold
//   commit  where the media is cut; every camera cuts at the same boundaries
// All times are seconds on one monotonic clock.
public struct SessionClock: Sendable, Equatable {
    public static let minColourHoldMs: UInt32 = 400

    public let slotSeconds: Double
    public let colourHoldSeconds: Double
    public let commitSeconds: Double
    public private(set) var nextSlotAt = 0.0
    public private(set) var commitOrigin: Double?

    public init(slotMs: UInt32, colourHoldMs: UInt32 = SessionClock.minColourHoldMs, commitMs: UInt32) {
        slotSeconds = Double(slotMs) / 1000
        colourHoldSeconds = Double(max(colourHoldMs, Self.minColourHoldMs)) / 1000
        commitSeconds = Double(commitMs) / 1000
    }

    // MARK: slot timer

    public func slotDue(at t: Double) -> Bool { t >= nextSlotAt }

    // Keeps the cadence unless a stall has put the schedule more than a slot behind.
    public mutating func slotStarted(at t: Double) {
        nextSlotAt = nextSlotAt + slotSeconds > t ? nextSlotAt + slotSeconds : t + slotSeconds
    }

    // MARK: colour hold

    // The colour is taken from every n-th slot and kept in between. Counting slots rather than
    // running a second clock keeps the colour sequence a function of the slot index, which a
    // verifier can reproduce, and leaves slots of 400 ms and longer exactly as they were.
    public var slotsPerColour: UInt32 { Self.slotsPerColour(slotSeconds: slotSeconds, holdSeconds: colourHoldSeconds) }

    public static func slotsPerColour(slotSeconds: Double, holdSeconds: Double) -> UInt32 {
        UInt32(max(1, (holdSeconds / slotSeconds - 1e-9).rounded(.up)))
    }

    public func colourSlot(for index: UInt32) -> UInt32 { index - index % slotsPerColour }

    // MARK: commit timer

    public mutating func startCommits(at t: Double) {
        commitOrigin = t
    }

    public func commitBoundary(_ n: Int) -> Double? {
        commitOrigin.map { $0 + Double(n) * commitSeconds }
    }

    // The commit a moment belongs to; a fragment that starts a frame late still lands in its own.
    public func commitIndex(at t: Double) -> Int? {
        commitOrigin.map { max(0, Int(((t - $0) / commitSeconds + 1e-6).rounded(.down))) }
    }
}
