import Foundation
import Testing
@testable import AlethesUI

@Test func cachedAnswerSurvivesTheAppLearningTheRecordingsOwnNotaries() throws {
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: dir) }
    let (a, b, other) = (String(repeating: "a", count: 64), String(repeating: "b", count: 64), String(repeating: "c", count: 64))
    try Data("{}".utf8).write(to: dir.appendingPathComponent("manifest.json"))
    try JSONEncoder().encode([FastNotary(url: "http://a", key: a), FastNotary(url: "http://b", key: b)]).write(to: dir.appendingPathComponent(FastRecorder.sidecarName))
    let alone = FastBundle.cacheKey(dir, [], 2, 5000)
    #expect(alone != nil)
    #expect(FastBundle.cacheKey(dir, [b, a], 2, 5000) == alone)
    #expect(FastBundle.cacheKey(dir, [a, other], 2, 5000) != alone)
    #expect(FastBundle.cacheKey(dir, [], 1, 5000) != alone)
}
