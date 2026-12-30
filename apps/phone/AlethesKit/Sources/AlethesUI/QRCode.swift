import AlethesKit
import CoreGraphics
import CoreImage
import CoreImage.CIFilterBuiltins

public enum QRCode {
    // The module grid of one symbol, without any quiet zone. Row 0 is the top row.
    public struct Symbol: Sendable, Equatable {
        public let modules: Int
        public let dark: [Bool]

        public func isDark(_ column: Int, _ row: Int) -> Bool { dark[row * modules + column] }

        // One pixel per module, black where dark and clear elsewhere, to be scaled up without smoothing.
        public var image: CGImage? {
            var px = [UInt8](repeating: 0, count: modules * modules * 4)
            for i in 0..<dark.count where dark[i] {
                px[i * 4 + 3] = 255
            }
            return px.withUnsafeMutableBytes { buf in
                CGContext(data: buf.baseAddress, width: modules, height: modules, bitsPerComponent: 8, bytesPerRow: modules * 4, space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)?.makeImage()
            }
        }
    }

    private static let context = CIContext(options: [.useSoftwareRenderer: true])
    // The generator pads its output with this many blank modules on every side.
    public static let generatorMargin = 1
    // The generator picks the encoding mode itself and takes alphanumeric for base32 text, so
    // 24 characters make a 21-module symbol at L and a 25-module one at M, Q or H.
    public static let correctionLevel = "L"
    public static let generatorName = "CIQRCodeGenerator"

    public static func symbol(_ text: String, level: String = correctionLevel) -> Symbol? {
        let f = CIFilter.qrCodeGenerator()
        f.message = Data(text.utf8)
        f.correctionLevel = level
        guard let out = f.outputImage else { return nil }
        let m = CGFloat(generatorMargin)
        let box = out.extent.insetBy(dx: m, dy: m)
        let n = Int(box.width)
        guard n >= 21, Int(box.height) == n, let image = context.createCGImage(out, from: box) else { return nil }
        var grey = [UInt8](repeating: 255, count: n * n)
        let drawn = grey.withUnsafeMutableBytes { buf -> Bool in
            guard let ctx = CGContext(data: buf.baseAddress, width: n, height: n, bitsPerComponent: 8, bytesPerRow: n, space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue) else { return false }
            ctx.interpolationQuality = .none
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: n, height: n))
            return true
        }
        return drawn ? Symbol(modules: n, dark: grey.map { $0 < 128 }) : nil
    }

    // The two symbols of one slot. The layout gives both the same size, so they must have the
    // same module count; anything else is refused rather than drawn wrong.
    public static func pair(_ upper: String, _ lower: String, level: String = correctionLevel) -> (upper: Symbol, lower: Symbol)? {
        guard let a = symbol(upper, level: level), let b = symbol(lower, level: level) else { return nil }
        guard a.modules == b.modules else {
            AlethesLog.app.error("QR symbols differ in size: \(a.modules) and \(b.modules) modules")
            assertionFailure("QR symbols of one slot must have the same module count")
            return nil
        }
        return (a, b)
    }

    // What the screen shows while the exposure settles, in place of a slot's symbols.
    public static let placeholderTexts = ["ALETHESAAAAAAAAAAAAAAAAAA", "ALETHESBBBBBBBBBBBBBBBBBB"]
    public static let placeholder = pair(placeholderTexts[0], placeholderTexts[1])

    public static func decode(_ image: CGImage) -> [String] {
        let d = CIDetector(ofType: CIDetectorTypeQRCode, context: context, options: [CIDetectorAccuracy: CIDetectorAccuracyHigh])
        return (d?.features(in: CIImage(cgImage: image)) ?? []).compactMap { ($0 as? CIQRCodeFeature)?.messageString }
    }
}
