import AlethesKit
import SwiftUI

@MainActor
func analysisOptions(_ settings: AppSettings, _ monitor: WitnessMonitor) -> BundleAnalysis.Options {
    .init(extraTrusted: monitor.knownKeys, minWitnesses: max(1, settings.minWitnesses), maxWindowMs: UInt64(max(1, settings.maxWindowMs)))
}

// The screen is the emitter here: everything drawn on top of the colour is kept small.
struct RecordingScreen: View {
    @ObservedObject var controller: RecordController
    let done: () -> Void
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            switch controller.phase {
            case .idle:
                Color.black.ignoresSafeArea()
            case .preparing(let what):
                if controller.arming {
                    ArmingView(scale: Self.pixelScale) {
                        controller.cancel()
                        done()
                    }
                } else {
                    preparing(what)
                }
            case .recording, .finishing:
                recording
            case .finished:
                result(title: "Recording saved", detail: "Opening it.", symbol: "checkmark.seal.fill", tint: .green)
            case .failed(let why):
                result(title: "Recording failed", detail: why, symbol: "xmark.octagon.fill", tint: .red)
            }
        }
        .hideSystemChrome()
        #if os(iOS)
        .background(VolumeButtonStop { controller.stop(reason: "volume button") })
        #endif
        .onChange(of: scenePhase) { _, p in
            // the pattern cannot be shown from the background, so the session ends there
            if p != .active {
                controller.stop(reason: "app left the foreground")
            }
        }
    }

    // the scale capture.json is computed with, which is not the view's under Display Zoom
    private static var pixelScale: CGFloat? { ScreenControl.metrics.map { CGFloat($0.scale) } }

    private func preparing(_ what: String) -> some View {
        ZStack {
            Color.black.ignoresSafeArea()
            VStack(spacing: 18) {
                ProgressView().controlSize(.large).tint(.white)
                Text(what).foregroundStyle(.white)
                Text("Face the camera, or turn the screen to a mirror, and keep the phone moving.\nStop with the button at the bottom of the screen or a volume button.")
                    .font(.footnote)
                    .multilineTextAlignment(.center)
                    .foregroundStyle(.white.opacity(0.7))
                notes
                Button("Cancel") {
                    controller.cancel()
                    done()
                }
                .buttonStyle(.bordered)
                .tint(.white)
            }
            .padding(32)
        }
    }

    private var notes: some View {
        VStack(alignment: .leading, spacing: 4) {
            ForEach(Array(controller.notes.enumerated()), id: \.offset) { _, n in
                Text(n).font(.caption).foregroundStyle(.yellow)
            }
        }
    }

    // The whole screen is the pattern, with the stop control below it. Only when the camera has
    // not found the screen's reflection, so nothing films the screen, are a preview and the HUD
    // drawn too, and then only in the gap between the two symbols.
    private var recording: some View {
        ZStack {
            #if os(iOS)
            PatternView(display: controller.display)
                .ignoresSafeArea()
            #endif
            // with the symbols off, the screen is plain colour and only the strip is drawn over
            if controller.situation == .direct {
                DirectOverlay(hud: controller.hud, action: controller.action, scale: Self.pixelScale) {
                    #if os(iOS)
                    if controller.previewReady, let p = controller.pipeline {
                        CameraPreview(pipeline: p)
                    }
                    #endif
                }
                .ignoresSafeArea()
                .transition(.opacity)
            }
            StopControl(kind: controller.phase == .finishing ? .busy : .stop(elapsed: controller.hud.elapsed), scale: Self.pixelScale) {
                controller.stop(reason: "stop button")
            }
            .ignoresSafeArea()
        }
    }

    private func result(title: String, detail: String, symbol: String, tint: Color) -> some View {
        ZStack {
            Color.black.ignoresSafeArea()
            VStack(spacing: 16) {
                Image(systemName: symbol).font(.system(size: 54)).foregroundStyle(tint)
                Text(title).font(.title2.bold()).foregroundStyle(.white)
                Text(detail).multilineTextAlignment(.center).foregroundStyle(.white.opacity(0.8))
                HUDView(hud: controller.hud)
                notes
                Button("Done", action: done).buttonStyle(.borderedProminent)
            }
            .padding(28)
        }
    }
}

struct HUDView: View {
    let hud: RecordHUD
    // the short form fits between the symbols of the pattern
    var compact = false

    var body: some View {
        VStack(spacing: compact ? 1 : 2) {
            Text(line)
            if hud.witnesses.isEmpty {
                EmptyView()
            } else if compact {
                Text("\(hud.witnesses.filter(\.ok).count) of \(hud.witnesses.count) notaries answering")
            } else {
                ForEach(hud.witnesses) { w in
                    Text("\(w.short)  \(w.received) confirmed · \(w.included) in log · \(w.pending) pending\(w.ok ? "" : " · unreachable")")
                }
            }
        }
        .font(.system(size: compact ? 9 : 10, design: .monospaced))
        .lineLimit(1)
        .minimumScaleFactor(0.6)
        .foregroundStyle(.white)
        .padding(.horizontal, compact ? 5 : 7)
        .padding(.vertical, 3)
        .background(.black.opacity(0.45), in: RoundedRectangle(cornerRadius: 5))
    }

    private var line: String {
        // no internal timings here: the stop control shows the time, the recording's page the rest
        var parts = hud.witnesses.isEmpty ? ["\(hud.segments) frames", "\(hud.slots) patterns"] : ["\(hud.segments) parts", "\(hud.witnesses.map(\.received).min() ?? 0) confirmed"]
        if hud.holding {
            parts.append("NO NOTARY ANSWERING")
        }
        return parts.joined(separator: " · ")
    }
}

// Before recording: the pattern layout on white, so the camera settles its exposure on the
// view it will record, and so a camera that faces a mirror can already read the screen.
// The words sit in the strip between the two symbols.
struct ArmingView: View {
    var scale: CGFloat?
    var insets: MirrorLayout.Insets?
    var cancel: () -> Void = {}
    @Environment(\.displayScale) private var displayScale

    var body: some View {
        ZStack {
            Color.white.ignoresSafeArea()
            MirrorEmitter(upper: QRCode.placeholder?.upper, lower: QRCode.placeholder?.lower, scale: scale, insets: insets).ignoresSafeArea()
            StopControl(kind: .cancel, scale: scale, insets: insets, action: cancel).ignoresSafeArea()
            GeometryReader { geo in
                let area = MirrorLayout(size: geo.size, scale: scale ?? displayScale, modules: 0, insets: insets ?? ScreenControl.insets).overlayArea
                Text("Starting").font(.callout.bold())
                .minimumScaleFactor(0.6)
                .foregroundStyle(.black)
                .frame(width: area.width, height: area.height)
                .clipped()
                .position(x: area.midX, y: area.midY)
            }
            .ignoresSafeArea()
        }
    }
}

// The one control on the pattern screen: a dark disc in MirrorLayout's stop frame, which the
// symbols and their quiet zone keep clear of.
struct StopControl: View {
    enum Kind: Equatable {
        case stop(elapsed: Double)
        case cancel
        case busy
    }

    let kind: Kind
    var scale: CGFloat?
    var insets: MirrorLayout.Insets?
    let action: () -> Void
    @Environment(\.displayScale) private var displayScale
    // how far beyond the disc a touch still counts
    static let reach = 14.0

    var body: some View {
        GeometryReader { geo in
            let f = MirrorLayout(size: geo.size, scale: scale ?? displayScale, modules: 0, insets: insets ?? ScreenControl.insets).stopFrame
            Button(action: action) {
                ZStack {
                    Circle().fill(Color(white: 0.07))
                    VStack(spacing: 3) {
                        mark
                        Text(words)
                            .font(.system(size: 11, weight: .semibold, design: .rounded))
                            .monospacedDigit()
                            .lineLimit(1)
                            .foregroundStyle(.white)
                    }
                }
                .frame(width: f.width, height: f.height)
                .padding(Self.reach)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .disabled(kind == .busy)
            .accessibilityLabel(kind == .cancel ? "Cancel recording" : "Stop recording")
            .accessibilityValue(kind == .cancel ? "" : words)
            .position(x: f.midX, y: f.midY)
        }
    }

    @ViewBuilder private var mark: some View {
        switch kind {
        case .stop, .busy:
            RoundedRectangle(cornerRadius: 4).fill(kind == .busy ? Color.gray : Color.red).frame(width: 20, height: 20)
        case .cancel:
            Image(systemName: "xmark").font(.system(size: 18, weight: .bold)).foregroundStyle(.white).frame(width: 20, height: 20)
        }
    }

    private var words: String {
        switch kind {
        case .stop(let elapsed):
            let s = max(0, Int(elapsed))
            return String(format: "%d:%02d", s / 60, s % 60)
        case .cancel: return "Cancel"
        case .busy: return "Saving"
        }
    }
}

// What a direct recording may show over the pattern: a small camera preview and the HUD,
// inside MirrorLayout's overlay area between the two symbols.
struct DirectOverlay<Preview: View>: View {
    let hud: RecordHUD
    // what the person is asked to do, in place of the figures
    var action: String?
    var scale: CGFloat?
    var insets: MirrorLayout.Insets?
    @ViewBuilder var preview: () -> Preview
    @Environment(\.displayScale) private var displayScale

    var body: some View {
        GeometryReader { geo in
            let area = MirrorLayout(size: geo.size, scale: scale ?? displayScale, modules: 0, insets: insets ?? ScreenControl.insets).overlayArea
            HStack(spacing: 6) {
                ZStack {
                    RoundedRectangle(cornerRadius: 5).fill(.black.opacity(0.35))
                    preview()
                }
                .frame(width: area.height * 9 / 16, height: area.height)
                .clipShape(RoundedRectangle(cornerRadius: 5))
                Group {
                    if let action {
                        Text(action.prefix(1).uppercased() + action.dropFirst())
                            .font(.system(size: 28, weight: .bold, design: .rounded))
                            .lineLimit(1)
                            .minimumScaleFactor(0.5)
                            .foregroundStyle(.black)
                    } else {
                        HUDView(hud: hud, compact: true)
                    }
                }
                .frame(maxWidth: .infinity)
            }
            .frame(width: area.width, height: area.height)
            .clipped()
            .position(x: area.midX, y: area.midY)
        }
        .allowsHitTesting(false)
    }
}

// The pattern over the palette colour: two QR symbols, dark modules only, so the colour
// shows through the light ones. Geometry comes from MirrorLayout and must fill the whole
// screen, safe areas included, for its millimetre positions to hold.
struct MirrorEmitter: View {
    let upper: QRCode.Symbol?
    let lower: QRCode.Symbol?
    // set when rendering off screen, where there is no display to ask
    var scale: CGFloat?
    var insets: MirrorLayout.Insets?
    var onSize: ((CGSize) -> Void)?
    @Environment(\.displayScale) private var displayScale

    var body: some View {
        GeometryReader { geo in
            let symbols = [upper, lower].compactMap { $0 }
            let l = MirrorLayout(size: geo.size, scale: scale ?? displayScale, modules: symbols.count == 2 && symbols[0].modules == symbols[1].modules ? symbols[0].modules : 0, insets: insets ?? ScreenControl.insets)
            ZStack {
                Color.clear
                    .onAppear { onSize?(geo.size) }
                    .onChange(of: geo.size) { _, s in onSize?(s) }
                if l.modules > 0 {
                    Path { p in
                        for (symbol, frame) in zip(symbols, l.frames) {
                            Self.add(symbol, in: frame, module: l.module, to: &p)
                        }
                    }
                    .fill(Color.black)
                }
            }
        }
    }

    // One rectangle per run of dark modules in a row, each on whole device pixels.
    static func add(_ s: QRCode.Symbol, in frame: CGRect, module: Double, to path: inout Path) {
        for row in 0..<s.modules {
            var column = 0
            while column < s.modules {
                guard s.isDark(column, row) else {
                    column += 1
                    continue
                }
                var end = column
                while end + 1 < s.modules, s.isDark(end + 1, row) { end += 1 }
                path.addRect(CGRect(x: frame.minX + Double(column) * module, y: frame.minY + Double(row) * module, width: Double(end - column + 1) * module, height: module))
                column = end + 1
            }
        }
    }
}
