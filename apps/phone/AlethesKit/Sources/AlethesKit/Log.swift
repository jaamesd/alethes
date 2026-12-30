import Foundation
import os

// Unified-log channels (subsystem dev.boreal.app), readable from a Mac with Console or
// `log stream` while a phone records. Every line is also written to stderr, which is what
// `devicectl device process launch --console` shows. Messages are marked public: they hold
// ids, counts and server addresses, never media.
public struct AlethesLog: Sendable {
    public static let subsystem = "dev.boreal.app"
    public static let session = AlethesLog("session")
    public static let witness = AlethesLog("witness")
    public static let capture = AlethesLog("capture")
    public static let app = AlethesLog("app")
    // set false to keep a command-line tool's stderr for its own output
    nonisolated(unsafe) public static var mirrorToStderr = true

    private let logger: Logger
    private let category: String

    public init(_ category: String) {
        self.category = category
        logger = Logger(subsystem: Self.subsystem, category: category)
    }

    private func mirror(_ level: String, _ s: String) {
        guard Self.mirrorToStderr else { return }
        let ms = nowMs()
        let line = String(format: "alethes %02d:%02d:%02d.%03d %@ [%@] %@\n", ms / 3_600_000 % 24, ms / 60000 % 60, ms / 1000 % 60, ms % 1000, level, category, s)
        FileHandle.standardError.write(Data(line.utf8))
    }

    // Console hides levels below notice unless asked, so only chatter goes there.
    public func debug(_ s: String) {
        logger.info("\(s, privacy: .public)")
        mirror("debug", s)
    }

    public func info(_ s: String) {
        logger.notice("\(s, privacy: .public)")
        mirror("info", s)
    }

    public func notice(_ s: String) {
        logger.notice("\(s, privacy: .public)")
        mirror("note", s)
    }

    public func error(_ s: String) {
        logger.error("\(s, privacy: .public)")
        mirror("ERROR", s)
    }
}

extension Entry {
    public var logName: String {
        switch self {
        case .open: return "open"
        case .commit(let c): return "commit \(c.body.index)"
        case .close: return "close"
        }
    }
}
