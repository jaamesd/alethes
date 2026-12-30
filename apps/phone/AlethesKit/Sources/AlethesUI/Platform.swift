import AVFoundation
import QuartzCore
import SwiftUI
#if os(iOS)
import AVKit
import UIKit
#endif

// Calls back once per display refresh with the host-clock time the next frame goes on screen, as
// late as still makes that refresh: what is drawn then rests on the newest randomness there is.
final class FrameClock: NSObject {
    private var handler: ((Double, Double) -> Void)?
    #if os(iOS)
    private var link: CADisplayLink?
    // What is handed over too late shows a whole refresh later. On an idle phone 8 ms ahead misses one refresh in
    // twenty and 10 ms none, but in the hand, recording, 6.5 ms missed every one.
    private static let lead = 0.011
    private var timer: DispatchSourceTimer?
    private var pending: (target: Double, interval: Double)?
    #else
    private var timer: Timer?
    #endif

    func start(_ handler: @escaping (_ targetHostSeconds: Double, _ frameSeconds: Double) -> Void) {
        stop()
        self.handler = handler
        #if os(iOS)
        let t = DispatchSource.makeTimerSource(flags: .strict, queue: .main)
        t.setEventHandler { [weak self] in self?.fire() }
        t.resume()
        timer = t
        let l = CADisplayLink(target: self, selector: #selector(tick(_:)))
        l.add(to: .main, forMode: .common)
        link = l
        #else
        timer = Timer.scheduledTimer(withTimeInterval: 1.0 / 60, repeats: true) { [weak self] _ in
            self?.handler?(CACurrentMediaTime() + 1.0 / 60, 1.0 / 60)
        }
        #endif
    }

    func stop() {
        #if os(iOS)
        link?.invalidate()
        link = nil
        timer?.cancel()
        timer = nil
        pending = nil
        #else
        timer?.invalidate()
        timer = nil
        #endif
        handler = nil
    }

    #if os(iOS)
    @objc private func tick(_ l: CADisplayLink) {
        // a main thread that was held up still draws every refresh, in order
        fire()
        pending = (l.targetTimestamp, l.targetTimestamp - l.timestamp)
        let wait = l.targetTimestamp - CACurrentMediaTime() - Self.lead
        if wait > 0.0005 { timer?.schedule(deadline: .now() + wait, leeway: .microseconds(50)) } else { fire() }
    }

    private func fire() {
        guard let p = pending else { return }
        pending = nil
        handler?(p.target, p.interval)
        // outside the display link's own turn nothing hands the layers over by itself in time
        CATransaction.flush()
    }
    #endif
}

// Full brightness and no auto-lock while the screen is the emitter; both put back afterwards.
@MainActor
enum ScreenControl {
    #if os(iOS)
    private static var saved: CGFloat?
    // the layout must not move if the window is briefly not the key one
    private static var knownInsets: UIEdgeInsets?

    private static var screen: UIScreen? {
        UIApplication.shared.connectedScenes.compactMap { ($0 as? UIWindowScene)?.screen }.first
    }
    #endif

    static func raise() {
        #if os(iOS)
        if saved == nil {
            saved = screen?.brightness
        }
        screen?.brightness = 1
        UIApplication.shared.isIdleTimerDisabled = true
        #endif
    }

    // Lower than full while the camera films the screen itself; `restore` undoes it too.
    static func set(brightness: Double) {
        #if os(iOS)
        if saved != nil {
            screen?.brightness = CGFloat(brightness)
        }
        #endif
    }

    static func restore() {
        #if os(iOS)
        if let s = saved {
            screen?.brightness = s
        }
        saved = nil
        UIApplication.shared.isIdleTimerDisabled = false
        #endif
    }

    // The whole screen in points with the true pixels per point, so points convert to millimetres.
    static var metrics: ScreenMetrics? {
        #if os(iOS)
        guard let s = screen else { return nil }
        let found = UIApplication.shared.connectedScenes.compactMap { ($0 as? UIWindowScene)?.keyWindow?.safeAreaInsets }.first
        if let found {
            knownInsets = found
        }
        let insets = found ?? knownInsets ?? .zero
        return ScreenMetrics(widthPt: s.bounds.width, heightPt: s.bounds.height, scale: s.nativeScale, ppi: ScreenMetrics.ppi(model: DeviceInfo.machine), topInsetPt: insets.top, bottomInsetPt: insets.bottom)
        #else
        return nil
        #endif
    }

    #if os(iOS)
    private static var background = UIBackgroundTaskIdentifier.invalid
    #endif

    // Keeps the app alive long enough to post the close if it is sent to the background.
    static func beginFinishing() {
        #if os(iOS)
        guard background == .invalid else { return }
        background = UIApplication.shared.beginBackgroundTask(withName: "alethes.finish") {
            endFinishing()
        }
        #endif
    }

    static func endFinishing() {
        #if os(iOS)
        guard background != .invalid else { return }
        UIApplication.shared.endBackgroundTask(background)
        background = .invalid
        #endif
    }

    // the insets every drawing of the pattern and capture.json are laid out with
    static var insets: MirrorLayout.Insets {
        metrics.map { .init(top: $0.topInsetPt, bottom: $0.bottomInsetPt) } ?? .init()
    }

    static var refreshHz: Double? {
        #if os(iOS)
        return screen.map { Double($0.maximumFramesPerSecond) }
        #else
        return nil
        #endif
    }
}

#if os(iOS)
// Hosts the pattern's layers, laid out over the whole view on the true pixel grid.
struct PatternView: UIViewRepresentable {
    let display: PatternDisplay

    final class Host: UIView {
        var display: PatternDisplay?

        override func layoutSubviews() {
            super.layoutSubviews()
            let scale = ScreenControl.metrics.map { CGFloat($0.scale) } ?? window?.screen.nativeScale ?? 3
            display?.resize(bounds.size, scale: scale, insets: ScreenControl.insets)
        }
    }

    func makeUIView(context: Context) -> Host {
        let v = Host()
        v.display = display
        v.isUserInteractionEnabled = false
        v.layer.addSublayer(display.root)
        return v
    }

    func updateUIView(_ uiView: Host, context: Context) {}
}

struct CameraPreview: UIViewRepresentable {
    let pipeline: CapturePipeline

    // Hosts the pipeline's own layer, which was connected before the session started.
    final class PreviewView: UIView {
        var hosted: CALayer?

        override func layoutSubviews() {
            super.layoutSubviews()
            hosted?.frame = bounds
        }
    }

    func makeUIView(context: Context) -> PreviewView {
        let v = PreviewView()
        v.hosted = pipeline.previewLayer
        v.layer.addSublayer(pipeline.previewLayer)
        return v
    }

    func updateUIView(_ uiView: PreviewView, context: Context) {}
}

// Lets either volume button act as the stop control (iOS 17.2 and later).
struct VolumeButtonStop: UIViewRepresentable {
    let action: () -> Void

    func makeUIView(context: Context) -> UIView {
        let v = UIView()
        if #available(iOS 17.2, *) {
            let action = self.action
            v.addInteraction(AVCaptureEventInteraction { event in
                if event.phase == .ended {
                    action()
                }
            })
        }
        return v
    }

    func updateUIView(_ uiView: UIView, context: Context) {}
}
#endif

extension View {
    @ViewBuilder
    func cover<Content: View>(isPresented: Binding<Bool>, @ViewBuilder content: @escaping () -> Content) -> some View {
        #if os(iOS)
        fullScreenCover(isPresented: isPresented, content: content)
        #else
        sheet(isPresented: isPresented) {
            content().frame(minWidth: 420, minHeight: 640)
        }
        #endif
    }

    @ViewBuilder
    func urlEntry() -> some View {
        #if os(iOS)
        textInputAutocapitalization(.never).autocorrectionDisabled().keyboardType(.URL)
        #else
        autocorrectionDisabled()
        #endif
    }

    @ViewBuilder
    func inlineTitle() -> some View {
        #if os(iOS)
        navigationBarTitleDisplayMode(.inline)
        #else
        self
        #endif
    }

    @ViewBuilder
    func hideSystemChrome() -> some View {
        #if os(iOS)
        statusBarHidden(true).persistentSystemOverlays(.hidden)
        #else
        self
        #endif
    }
}
