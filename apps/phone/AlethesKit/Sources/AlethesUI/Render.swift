import AlethesKit
import CoreGraphics
import SwiftUI

// Off-screen renders of the custom-drawn screens, so their layout can be checked without a device.
@MainActor
public enum AlethesRender {
    private static func image<V: View>(_ view: V, size: CGSize, scale: CGFloat) -> CGImage? {
        let r = ImageRenderer(content: view.frame(width: size.width, height: size.height).environment(\.colorScheme, .light))
        r.scale = scale
        r.proposedSize = ProposedViewSize(size)
        return r.cgImage
    }

    // an iPhone 16's: sensor housing and home indicator
    public nonisolated static let phoneInsets = MirrorLayout.Insets(top: 59, bottom: 34)

    // The pattern as the phone shows it while recording; `stop` nil leaves the stop control out.
    public static func mirrorEmitter(rgb: [UInt8], upper: QRCode.Symbol?, lower: QRCode.Symbol?, size: CGSize, scale: CGFloat = 3, insets: MirrorLayout.Insets = phoneInsets, stop elapsed: Double? = 12) -> CGImage? {
        image(ZStack {
            Color(rgb: rgb)
            MirrorEmitter(upper: upper, lower: lower, scale: scale, insets: insets)
            if let elapsed {
                StopControl(kind: .stop(elapsed: elapsed), scale: scale, insets: insets) {}
            }
        }, size: size, scale: scale)
    }

    public static func armingScreen(size: CGSize, scale: CGFloat = 3, insets: MirrorLayout.Insets = phoneInsets) -> CGImage? {
        image(ArmingView(scale: scale, insets: insets), size: size, scale: scale)
    }

    // The pattern with what a direct recording draws over it; a grey block stands in for the preview.
    public static func directEmitter(rgb: [UInt8], upper: QRCode.Symbol?, lower: QRCode.Symbol?, hud: RecordHUD, size: CGSize, scale: CGFloat = 3, insets: MirrorLayout.Insets = phoneInsets) -> CGImage? {
        image(ZStack {
            Color(rgb: rgb)
            MirrorEmitter(upper: upper, lower: lower, scale: scale, insets: insets)
            DirectOverlay(hud: hud, scale: scale, insets: insets) { Color.gray }
            StopControl(kind: .stop(elapsed: hud.elapsed), scale: scale, insets: insets) {}
        }, size: size, scale: scale)
    }

    // The chain and the uncertainty under it, as a recording's page shows them.
    public static func chain(_ model: ChainModel, atMs t: Double, width: CGFloat = 365, scale: CGFloat = 3) -> CGImage? {
        image(ChainView(model: model, timeMs: t).background(Color.white), size: CGSize(width: width, height: 130), scale: scale)
    }
}
