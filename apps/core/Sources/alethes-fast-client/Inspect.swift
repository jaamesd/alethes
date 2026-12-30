import AVFoundation
import AlethesCore
import Foundation

// Decodes a synthetic bundle's film and reads the slot number out of every frame: a commit must
// link exactly the slots that its frame, and no earlier one, had on screen.
func inspect(_ o: Options) async throws {
    guard let dir = o.plain.first.map({ URL(fileURLWithPath: $0) }) else { fail("inspect needs a bundle") }
    let m = try Manifest(directory: dir)
    let film = dir.appendingPathComponent("playback.mp4")
    try FastSession.joinVideo(bundle: dir, camera: .primary, to: film)
    let asset = AVURLAsset(url: film)
    let track = try await asset.loadTracks(withMediaType: .video)[0]
    let duration = try await asset.load(.duration).seconds
    let reader = try AVAssetReader(asset: asset)
    let out = AVAssetReaderTrackOutput(track: track, outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange])
    reader.add(out)
    reader.startReading()
    var marks: [UInt32] = []
    while let s = out.copyNextSampleBuffer() {
        guard let p = CMSampleBufferGetImageBuffer(s) else { continue }
        CVPixelBufferLockBaseAddress(p, .readOnly)
        let base = CVPixelBufferGetBaseAddressOfPlane(p, 0)!.assumingMemoryBound(to: UInt8.self)
        let row = CVPixelBufferGetBytesPerRowOfPlane(p, 0), half = SyntheticCamera.bar / 2
        marks.append((0..<24).reduce(0) { $0 << 1 | (base[half * row + $1 * SyntheticCamera.bar + half] > 125 ? 1 : 0) })
        CVPixelBufferUnlockBaseAddress(p, .readOnly)
    }
    let slots = Dictionary(uniqueKeysWithValues: m.blocks.filter { $0.block.isKind(.slot) }.map { ($0.id, $0.block.seq) })
    let commits = m.blocks.map(\.block).filter { $0.isKind(.commit) && $0.link(Rel.video) != nil }.sorted { $0.seq < $1.seq }
    var newest: UInt32 = 0
    var wrong = 0
    for (c, mark) in zip(commits, marks) {
        newest = max(newest, c.links(Rel.slot).compactMap { slots[$0] }.max().map { UInt32($0) + 1 } ?? 0)
        if newest != mark { wrong += 1 }
    }
    print("decoded \(marks.count) of \(commits.count) frames, \(String(format: "%.3f", duration)) s; frames whose picture disagrees with the slots linked so far: \(wrong)")
    exit(marks.count == commits.count && wrong == 0 ? 0 : 1)
}
