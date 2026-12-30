import CoreGraphics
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
