import CoreGraphics
import IOSurface
import Testing
import Vision
@testable import AlethesUI

private func codes(_ image: CGImage) throws -> [(text: String, middle: CGPoint)] {
    let r = VNDetectBarcodesRequest()
    r.symbologies = [.qr]
    try VNImageRequestHandler(cgImage: image).perform([r])
    return (r.results ?? []).compactMap { o in o.payloadStringValue.map { ($0, CGPoint(x: o.boundingBox.midX, y: 1 - o.boundingBox.midY)) } }
}

private func pixel(_ image: CGImage, _ x: Int, _ y: Int) -> [Int] {
    let p = CFDataGetBytePtr(image.dataProvider!.data!)!, at = y * image.bytesPerRow + x * 4
    return [Int(p[at + 2]), Int(p[at + 1]), Int(p[at])]
}

@MainActor @Test func paintedPatternIsTheOneTheLayoutDescribes() throws {
    guard let painter = PatternPainter.make() else { return }
    let size = CGSize(width: 393, height: 852), insets = MirrorLayout.Insets()
    painter.resize(size, scale: 3, insets: insets)
    let upper = "PIT5J7IAAAUHPPCPPDTL2DOX", lower = "PIT5J7IAAAUHPPCPPDTL2DOY"
    let slot = FastDrawing(slot: 1, upperRGB: [248, 186, 240], lowerRGB: [216, 207, 184], upperQR: upper, lowerQR: lower, changedSymbol: 0)
    // the slot starts at 10 s; its colours are still on their way then and there a tenth of a second later
    _ = painter.picture(at: 10) { _ in slot }
    let half = try #require(painter.picture(at: 10 + PatternDisplay.fadeSeconds / 2) { _ in nil })
    let image = try #require(painter.picture(at: 10.1) { _ in nil })
    let read = try codes(image).sorted { $0.middle.y < $1.middle.y }
    #expect(read.map(\.text) == [upper, lower])
    let l = MirrorLayout(size: size, scale: 3, modules: painter.modules, insets: insets)
    for (r, f) in zip(read, l.frames) {
        #expect(abs(r.middle.x * size.width - f.midX) < 2 && abs(r.middle.y * size.height - f.midY) < 2)
    }
    #expect(pixel(image, 4, 4) == [248, 186, 240] && pixel(image, 4, image.height - 5) == [216, 207, 184])
    #expect(pixel(half, 4, 4) == [124, 93, 120])
    // written by hand, as on the phone: the same picture, halfway through a change of colour too
    #expect(painter.differing(at: 10 + PatternDisplay.fadeSeconds / 2) == 0)
    #expect(painter.differing(at: 10.1) == 0)
    painter.setQRVisible(false)
    #expect(painter.differing(at: 10.2) == 0)
    let bare = try #require(painter.picture(at: 10.2) { _ in nil })
    #expect(try codes(bare).isEmpty)
}

@MainActor @Test func aNewCodeBeginsWhereTheScanIsWhenAFrameStarts() throws {
    let size = CGSize(width: 393, height: 852), l = MirrorLayout(size: size, scale: 3, modules: 21, insets: MirrorLayout.Insets(top: 59, bottom: 34))
    let sweep = 1.0 / 60, code = l.frames[0]
    func first(_ start: Double?) -> (row: Int, after: Double) { PatternPainter.firstRow(l, height: size.height, sweep: sweep, frameStart: start) }
    func line(_ m: Int) -> Int { Int((code.minY + code.height * Double(m) / 21) * 3) }
    // nothing keeps the camera in step, or there are no codes: all of it at once, ahead of the scan
    #expect(first(nil) == (0, 0))
    #expect(PatternPainter.firstRow(MirrorLayout(size: size, scale: 3, modules: 0, insets: MirrorLayout.Insets()), height: size.height, sweep: sweep, frameStart: 0.007) == (0, 0))
    var last = 0
    for ms in stride(from: 5.5, through: 12, by: 0.1) {
        let f = first(ms / 1000)
        #expect((line(9)...line(15)).contains(f.row) && f.row >= last && f.after < ms / 1000)
        #expect(abs(f.after - Double(f.row) / (size.height * 3) * sweep) < 1e-9)
        last = f.row
    }
    #expect(last == line(15))
    // a frame too early to see any of it: the latest place is best for the next one
    #expect(first(0.002).row == line(15))
}

@MainActor @Test func theLinesAboveKeepTheCodeBefore() throws {
    guard let painter = PatternPainter.make() else { return }
    let size = CGSize(width: 393, height: 852)
    painter.resize(size, scale: 3, insets: MirrorLayout.Insets())
    @Sendable nonisolated func slot(_ n: UInt64, _ upper: String) -> FastDrawing { FastDrawing(slot: n, upperRGB: [248, 186, 240], lowerRGB: [216, 207, 184], upperQR: upper, lowerQR: "PIT5J7IAAAUHPPCPPDTL2DOY", changedSymbol: 0) }
    func surface() throws -> IOSurface { try #require(IOSurface(properties: [.width: 1179, .height: 2556, .bytesPerElement: 4, .pixelFormat: 0x4247_5241])) }
    func rows(_ f: IOSurface, _ r: Range<Int>) -> [UInt32] { r.flatMap { y in (0..<1179).map { (f.baseAddress + y * f.bytesPerRow).assumingMemoryBound(to: UInt32.self)[$0] } } }
    let before = try surface(), after = try surface(), torn = try surface()
    _ = painter.picture(at: 10) { _ in slot(1, "PIT5J7IAAAUHPPCPPDTL2DOX") }
    painter.write(before, at: 10.2)
    painter.write(torn, at: 10.2)
    _ = painter.picture(at: 10.3) { _ in slot(2, "PIT5J7IAAAUXPPCPPDTL2DOZ") }
    painter.write(after, at: 10.5)
    let row = PatternPainter.firstRow(MirrorLayout(size: size, scale: 3, modules: 21, insets: MirrorLayout.Insets()), height: size.height, sweep: 1.0 / 60, frameStart: 0.02).row
    painter.write(torn, at: 10.5, from: row)
    #expect(rows(torn, 0..<row) == rows(before, 0..<row) && rows(torn, row..<2556) == rows(after, row..<2556))
    #expect(rows(before, row..<2556) != rows(after, row..<2556))
}
