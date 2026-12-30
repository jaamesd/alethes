import CoreGraphics
import Foundation

// Physical size of the screen, so layouts can be stated in millimetres.
public struct ScreenMetrics: Sendable, Equatable {
    public var widthPt: Double
    public var heightPt: Double
    // device pixels per point
    public var scale: Double
    public var ppi: Int
    // parts of the screen the system or the hardware covers: sensor housing, home indicator
    public var topInsetPt = 0.0
    public var bottomInsetPt = 0.0

    public init(widthPt: Double, heightPt: Double, scale: Double, ppi: Int, topInsetPt: Double = 0, bottomInsetPt: Double = 0) {
        self.widthPt = widthPt
        self.heightPt = heightPt
        self.scale = scale
        self.ppi = ppi
        self.topInsetPt = topInsetPt
        self.bottomInsetPt = bottomInsetPt
    }

    public func mm(_ pt: Double) -> Double { pt * scale / Double(ppi) * 25.4 }

    // Pixel density by model identifier; 460 covers every current 6.1 to 6.9 inch OLED iPhone.
    public static func ppi(model: String) -> Int {
        switch model {
        case "iPhone11,8", "iPhone12,1", "iPhone12,8", "iPhone14,6": return 326
        case "iPhone11,2", "iPhone11,4", "iPhone11,6", "iPhone12,3", "iPhone12,5", "iPhone13,4", "iPhone14,3", "iPhone14,8": return 458
        case "iPhone13,1", "iPhone14,4": return 476
        default: return 460
        }
    }
}

// The pattern screen: two QR symbols drawn straight onto the palette colour, one above the
// other, and below them the stop control with the lower symbol's quiet zone kept clear of it.
// W is the screen width, H its height; positions are in points from the screen centre, x to
// the right and y up as the user looks at the screen. The pair is not centred on the screen.
// The validator solves the reflected screen's pose from the six finder patterns, so the
// drawing and capture.json both come from this one description.
public struct MirrorLayout: Sendable, Equatable {
    // what the hardware and the system cover at the top and the bottom of the screen, in points
    public struct Insets: Sendable, Equatable {
        public var top: Double
        public var bottom: Double

        public init(top: Double = 0, bottom: Double = 0) {
            self.top = top
            self.bottom = bottom
        }
    }

    public static let sideWidthFraction = 0.80
    public static let gapFraction = 0.085
    public static let stopDiameter = 60.0
    public static let stopMargin = 2.0
    // plain colour kept between the lower symbol and the stop control
    public static let quietModules = 4.0
    // the upper symbol's share of the height left for both symbols and that quiet zone; exact for 21 modules
    public static let upperShare = 21.0 / 46.0
    // colour patches stay this far from any module and from the screen edge
    public static let clearFraction = 0.03
    public static let minBandFraction = 0.08
    public static let finderInsetModules = 3.5
    public static let finderDotModules = 3.0
    public static let finderPadModules = 5.0

    public struct Patch: Sendable, Equatable {
        public var center: CGPoint
        public var halfWidth: Double
        public var halfHeight: Double
    }

    public let width: Double
    public let height: Double
    public let scale: Double
    // 0 when no symbols are drawn
    public let modules: Int
    public let topInset: Double
    public let bottomInset: Double

    public init(width: Double, height: Double, scale: Double, modules: Int, topInset: Double = 0, bottomInset: Double = 0) {
        self.width = width
        self.height = height
        self.scale = max(scale, 1)
        self.modules = modules
        self.topInset = topInset
        self.bottomInset = bottomInset
    }

    public init(size: CGSize, scale: Double, modules: Int, insets: Insets) {
        self.init(width: size.width, height: size.height, scale: scale, modules: modules, topInset: insets.top, bottomInset: insets.bottom)
    }

    private var clear: Double { Self.clearFraction * width }
    private var gap: Double { 2 * Self.gapFraction * width }
    // the symbols start a clear margin below the sensor housing
    private var topLimit: Double { max(topInset, clear) + clear }

    // View coordinates of the stop control: bottom centre, inside the safe area, on whole
    // pixels. It does not depend on the module count.
    public var stopFrame: CGRect {
        func snap(_ v: Double) -> Double { (v * scale).rounded() / scale }
        let bottom = height - max(bottomInset, clear) - Self.stopMargin
        return CGRect(x: snap(width / 2 - Self.stopDiameter / 2), y: snap(bottom - Self.stopDiameter), width: Self.stopDiameter, height: Self.stopDiameter)
    }

    private var room: Double { max(0, stopFrame.minY - topLimit - gap) }
    // view y of the middle of the gap between the symbols, whatever the module count
    public var gapCenter: Double { topLimit + room * Self.upperShare + gap / 2 }
    // View y where the upper colour ends and the lower one begins, on a whole pixel: the middle
    // of the gap, which is above the middle of the screen.
    public var splitY: Double { (gapCenter * scale).rounded() / scale }
    // colour patches stay this far from the line between the two colours
    public var splitClear: Double { clear / 4 }

    public var nominalSide: Double {
        let above = room * Self.upperShare
        guard modules > 0 else { return min(Self.sideWidthFraction * width, above) }
        let n = Double(modules)
        return min(Self.sideWidthFraction * width, above, (room - above) * n / (n + Self.quietModules))
    }

    // A whole number of device pixels, so every module edge is crisp.
    public var modulePixels: Int { modules > 0 ? max(1, Int((nominalSide * scale / Double(modules)).rounded(.down))) : 0 }
    public var module: Double { Double(modulePixels) / scale }
    // the side actually drawn, at most the nominal one
    public var side: Double { Double(modules) * module }

    // View coordinates (origin top left, y down) of the upper and the lower symbol, on whole
    // pixels, each in the middle of its nominal square beside the gap.
    public var frames: [CGRect] {
        guard modules > 0 else { return [] }
        let offset = gap / 2 + nominalSide / 2
        func snap(_ v: Double) -> Double { (v * scale).rounded() / scale }
        let x = snap(width / 2 - side / 2)
        return [gapCenter - offset, gapCenter + offset].map { CGRect(x: x, y: snap($0 - side / 2), width: side, height: side) }
    }

    // centre-origin, y-up layout coordinates from view coordinates and back
    public func layout(_ p: CGPoint) -> CGPoint { CGPoint(x: p.x - width / 2, y: height / 2 - p.y) }
    public func view(_ p: CGPoint) -> CGPoint { CGPoint(x: width / 2 + p.x, y: height / 2 - p.y) }

    // upper first
    public var centers: [CGPoint] { frames.map { layout(CGPoint(x: $0.midX, y: $0.midY)) } }

    // Finder pattern centres: upper symbol top left, top right, bottom left, then the lower symbol's.
    public var finders: [CGPoint] {
        let d = side / 2 - Self.finderInsetModules * module
        return centers.flatMap { c in
            [CGPoint(x: c.x - d, y: c.y + d), CGPoint(x: c.x + d, y: c.y + d), CGPoint(x: c.x - d, y: c.y - d)]
        }
    }

    // View coordinates of the strip between the symbols that a direct recording may draw over.
    // It holds for any module count: no symbol comes nearer the centre than the gap fraction.
    public var overlayArea: CGRect {
        let half = gap / 2 - 2
        return CGRect(x: clear, y: gapCenter - half, width: width - 2 * clear, height: 2 * half)
    }

    public var finderDot: Double { Self.finderDotModules * module }
    public var finderPad: Double { Self.finderPadModules * module }

    // Rectangles that each hold one colour and nothing else: the gap between the symbols as two,
    // the upper colour's part first and then the lower colour's, then the bands above and below
    // the symbols where those are tall enough. With no symbols, the screen above the stop
    // control, again as two. The top also stays out of the area the hardware covers.
    public var patches: [Patch] {
        let top = height / 2 - max(clear, topInset)
        let bottom = height / 2 - (stopFrame.minY - clear)
        let split = height / 2 - splitY
        let half = width / 2 - clear
        func patch(_ lo: Double, _ hi: Double) -> Patch {
            Patch(center: CGPoint(x: 0, y: (lo + hi) / 2), halfWidth: half, halfHeight: (hi - lo) / 2)
        }
        let c = centers
        guard c.count == 2 else { return top > bottom ? [patch(split + splitClear, top), patch(bottom, split - splitClear)] : [] }
        var out = [Patch]()
        let gap = (c[1].y + side / 2 + clear, c[0].y - side / 2 - clear)
        if gap.1 > split + splitClear, split - splitClear > gap.0 {
            out.append(patch(split + splitClear, gap.1))
            out.append(patch(gap.0, split - splitClear))
        }
        let above = (c[0].y + side / 2 + clear, top)
        if above.1 - above.0 >= Self.minBandFraction * width {
            out.append(patch(above.0, above.1))
        }
        let below = (bottom, c[1].y - side / 2 - clear)
        if below.1 - below.0 >= Self.minBandFraction * width {
            out.append(patch(below.0, below.1))
        }
        return out
    }
}
