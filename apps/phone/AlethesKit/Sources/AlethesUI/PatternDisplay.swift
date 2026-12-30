import AlethesKit
import CoreGraphics
import Foundation
import QuartzCore

// The pattern screen as three layers: the colour, and one ready-made image per symbol, scaled
// up without smoothing. A new slot swaps the images; nothing is drawn on the main thread.
@MainActor
public final class PatternDisplay {
    // the root's own colour is the lower half's; `upperHalf` covers the screen down to the split
    public let root = CALayer()
    private let upperHalf = CALayer()
    private let symbols = [CALayer(), CALayer()]
    private var upperRGB: [UInt8] = [0, 0, 0]
    private var texts: [String?] = [nil, nil]
    private var layerSymbolsMade = 0
    public var symbolsMade: Int { painting ? painter?.symbolsMade ?? 0 : layerSymbolsMade }
    public private(set) var painting = false
    public private(set) var size = CGSize.zero
    public private(set) var scale: CGFloat = 1
    private var layerModules = 0
    public var modules: Int { painting ? painter?.modules ?? 0 : layerModules }
    public private(set) var qrVisible = true
    public private(set) var insets = MirrorLayout.Insets()
    private var rgb: [UInt8] = [0, 0, 0]
    // called when the size it is laid out at changes
    public var onSize: ((CGSize) -> Void)?
    public nonisolated static let fadeSeconds = 0.08
    // paints a recording's slots over the layers; without it the layers show them
    private let painter: PatternPainter?

    public init() {
        #if os(iOS)
        painter = PatternPainter.make()
        #else
        painter = nil
        #endif
        root.backgroundColor = CGColor(srgbRed: 0, green: 0, blue: 0, alpha: 1)
        root.masksToBounds = true
        let still: [String: CAAction] = ["contents": NSNull(), "hidden": NSNull(), "bounds": NSNull(), "position": NSNull()]
        root.actions = ["bounds": NSNull(), "position": NSNull()]
        upperHalf.actions = ["bounds": NSNull(), "position": NSNull()]
        upperHalf.backgroundColor = root.backgroundColor
        root.addSublayer(upperHalf)
        for l in symbols {
            l.magnificationFilter = .nearest
            l.minificationFilter = .nearest
            l.contentsGravity = .resize
            l.actions = still
            l.isHidden = true
            root.addSublayer(l)
        }
        if let p = painter { root.addSublayer(p.layer) }
    }

    // `scale` is device pixels per point: the symbols sit on whole pixels of it.
    public func resize(_ s: CGSize, scale k: CGFloat, insets i: MirrorLayout.Insets) {
        guard s != size || k != scale || i != insets else { return }
        size = s
        scale = k
        insets = i
        root.frame = CGRect(origin: .zero, size: s)
        painter?.resize(s, scale: k, insets: i)
        place()
        onSize?(s)
    }

    private func place() {
        guard size.width > 0 else { return }
        let l = MirrorLayout(size: size, scale: scale, modules: modules, insets: insets)
        func put(_ layer: CALayer, _ frame: CGRect) {
            #if os(macOS)
            // layers count y upwards here
            layer.frame = CGRect(x: frame.minX, y: size.height - frame.maxY, width: frame.width, height: frame.height)
            #else
            layer.frame = frame
            #endif
        }
        put(upperHalf, CGRect(x: 0, y: 0, width: size.width, height: l.splitY))
        for (layer, frame) in zip(symbols, l.frames) {
            put(layer, frame)
        }
    }

    public func setColour(_ c: [UInt8], animated: Bool = true) {
        setColours(upper: c, lower: c, animated: animated)
    }

    public func setColours(upper: [UInt8], lower: [UInt8], animated: Bool = true) {
        guard upper != upperRGB || lower != rgb else { return }
        func colour(_ c: [UInt8]) -> CGColor { CGColor(srgbRed: CGFloat(c[0]) / 255, green: CGFloat(c[1]) / 255, blue: CGFloat(c[2]) / 255, alpha: 1) }
        CATransaction.begin()
        // the cross-fade between colours stays under 100 ms
        CATransaction.setAnimationDuration(animated ? Self.fadeSeconds : 0)
        CATransaction.setDisableActions(!animated)
        if lower != rgb {
            rgb = lower
            root.backgroundColor = colour(lower)
        }
        if upper != upperRGB {
            upperRGB = upper
            upperHalf.backgroundColor = colour(upper)
        }
        CATransaction.commit()
    }

    public func setSymbols(upper: CGImage?, lower: CGImage?, modules n: Int) {
        if n != layerModules {
            layerModules = n
            place()
        }
        texts = [nil, nil]
        symbols[0].contents = upper
        symbols[1].contents = lower
        for l in symbols {
            let hide = !qrVisible || l.contents == nil
            if l.isHidden != hide { l.isHidden = hide }
        }
    }

    // A slot of the block protocol: each half has its colour, and one symbol is new. The new
    // symbol is made here, a fraction of a millisecond, because its text is only known now.
    public func show(_ d: FastDrawing, drawQR: Bool, colour: Bool = true) {
        if colour {
            setColours(upper: d.upperRGB, lower: d.lowerRGB)
        } else {
            setColour([0, 0, 0])
        }
        for (i, text) in [drawQR ? d.upperQR : nil, drawQR ? d.lowerQR : nil].enumerated() where text != texts[i] {
            texts[i] = text
            let s = text.flatMap { QRCode.symbol($0) }
            if let s {
                layerSymbolsMade += 1
                if s.modules != layerModules {
                    layerModules = s.modules
                    place()
                }
            }
            symbols[i].contents = s?.image
            let hide = !qrVisible || s == nil
            if symbols[i].isHidden != hide { symbols[i].isHidden = hide }
        }
    }

    public func setQRVisible(_ on: Bool) {
        guard on != qrVisible else { return }
        qrVisible = on
        painter?.setQRVisible(on)
        for l in symbols {
            l.isHidden = !on || l.contents == nil
        }
    }

    public func show(_ r: ReadyPattern, drawQR: Bool, colour: Bool = true) {
        setColour(colour ? r.slot.rgb : [0, 0, 0])
        if drawQR, let u = r.upper {
            setSymbols(upper: r.upperImage, lower: r.lowerImage, modules: u.modules)
        } else {
            setSymbols(upper: nil, lower: nil, modules: modules)
        }
    }

    public func showPlaceholder() {
        setColour([255, 255, 255], animated: false)
        if let p = QRCode.placeholder {
            setSymbols(upper: p.upper.image, lower: p.lower.image, modules: p.upper.modules)
        }
    }

    // Has a recording's slots painted from here on: `due` is asked at every refresh, off the main thread, and `drawn`
    // told after each new slot; `frameStart` says how long after a refresh the front camera's frames start, if they keep to it. False where that cannot be done and each slot has to be handed to `show`.
    public func begin(drawQR: Bool, colour: Bool, due: @escaping @Sendable (Double) -> FastDrawing?, frameStart: @escaping @Sendable () -> Double?, drawn: @escaping @Sendable (FastDrawing, Double) -> Void) -> Bool {
        guard let painter else { return false }
        painter.start(upper: upperRGB, lower: rgb, modules: layerModules, colour: colour, codes: drawQR, due: due, frameStart: frameStart, drawn: drawn)
        painting = true
        return true
    }

    public func end() { painter?.stop() }

    public func clear() {
        painter?.hide()
        painting = false
        setColour([0, 0, 0], animated: false)
        setSymbols(upper: nil, lower: nil, modules: modules)
        qrVisible = true
        layerSymbolsMade = 0
    }

    // The layers as a bitmap of `scale` pixels per point, for checks off screen.
    public func snapshot() -> CGImage? {
        let w = Int((size.width * scale).rounded()), h = Int((size.height * scale).rounded())
        guard w > 0, h > 0, let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
        ctx.interpolationQuality = .none
        ctx.scaleBy(x: scale, y: scale)
        CATransaction.flush()
        root.render(in: ctx)
        return ctx.makeImage()
    }
}
