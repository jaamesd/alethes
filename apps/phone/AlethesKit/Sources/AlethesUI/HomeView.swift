import AVFoundation
import AlethesKit
import SwiftUI

#if os(iOS)
// The live view before a recording. The recorder opens its own session, so this one must be stopped first.
final class Viewfinder: ObservableObject, @unchecked Sendable {
    let layer = AVCaptureVideoPreviewLayer()
    private let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "alethes.viewfinder")
    private var ready = false

    init() {
        layer.session = session
        layer.videoGravity = .resizeAspectFill
    }

    func start() async {
        guard await AVCaptureDevice.requestAccess(for: .video) else { return }
        queue.async { [self] in
            if !ready, let d = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front), let i = try? AVCaptureDeviceInput(device: d), session.canAddInput(i) {
                session.beginConfiguration()
                session.sessionPreset = .high
                session.addInput(i)
                session.commitConfiguration()
                ready = true
            }
            if ready, !session.isRunning { session.startRunning() }
        }
    }

    func stop() async {
        await withCheckedContinuation { c in
            queue.async { [self] in
                if session.isRunning { session.stopRunning() }
                c.resume()
            }
        }
    }
}

struct ViewfinderView: UIViewRepresentable {
    let layer: CALayer

    final class Host: UIView {
        var hosted: CALayer?
        override func layoutSubviews() {
            super.layoutSubviews()
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            hosted?.frame = bounds
            CATransaction.commit()
        }
    }

    func makeUIView(context: Context) -> Host {
        let v = Host()
        v.hosted = layer
        v.layer.addSublayer(layer)
        return v
    }

    func updateUIView(_ uiView: Host, context: Context) {}
}
#endif

// The camera screen: live view, one record button, the newest recording as the way into the gallery.
struct HomeView: View {
    @EnvironmentObject var settings: AppSettings
    @EnvironmentObject var store: RecordingStore
    @EnvironmentObject var monitor: WitnessMonitor
    @EnvironmentObject var uploads: UploadManager
    @StateObject private var controller = RecordController()
    #if os(iOS)
    @StateObject private var viewfinder = Viewfinder()
    @LocalState private var surroundings = Surroundings()
    #endif
    @LocalState private var recording = false
    @LocalState private var starting = false
    @LocalState private var servers = false
    @LocalState private var path = [URL]()
    @LocalState private var gallery = false
    // how far the gallery has been dragged, and whether this drag is a sideways one
    @LocalState private var pull: CGFloat = 0
    @LocalState private var sideways: Bool?
    @Environment(\.scenePhase) private var scenePhase

    private var up: Int { settings.witnessURLs.filter { u in monitor.statuses.first { $0.url == u }?.reachable == true }.count }
    private var dot: Color { up == 0 ? .red : up < settings.witnessURLs.count ? .orange : .green }

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            #if os(iOS)
            ViewfinderView(layer: viewfinder.layer).ignoresSafeArea()
            #endif
            LinearGradient(stops: [.init(color: .black.opacity(0.55), location: 0), .init(color: .clear, location: 0.18), .init(color: .clear, location: 0.6), .init(color: .black.opacity(0.75), location: 1)], startPoint: .top, endPoint: .bottom)
                .ignoresSafeArea()
                .allowsHitTesting(false)
            VStack(spacing: 0) {
                topBar
                Spacer()
                VStack(spacing: 6) {
                    Text("Move the phone to each side of your face, or turn it to a mirror.")
                        .font(.callout.weight(.medium))
                    Text("Flashes while recording: not for people with photosensitive epilepsy.")
                        .font(.caption)
                        .opacity(0.75)
                }
                .multilineTextAlignment(.center)
                .padding(.horizontal, 32)
                .padding(.bottom, 24)
                bottomBar
            }
            .foregroundStyle(.white)
            .accessibilityHidden(gallery)
            GeometryReader { geo in
                let width = geo.size.width + geo.safeAreaInsets.leading + geo.safeAreaInsets.trailing
                if gallery || pull > 0 {
                    GalleryView(path: $path) { show(false) }
                        .offset(x: gallery ? min(0, pull) : min(0, pull - width))
                        .transition(.move(edge: .leading))
                }
            }
        }
        // the gallery sits to the left of the camera and follows the finger both ways
        .simultaneousGesture(DragGesture(minimumDistance: 16).onChanged { d in
            // a recording's own page has a graph to drag and its own way back
            guard path.isEmpty || !gallery else { return }
            if sideways == nil { sideways = abs(d.translation.width) > 1.5 * abs(d.translation.height) }
            if sideways == true { pull = gallery ? min(0, d.translation.width) : max(0, d.translation.width) }
        }.onEnded { d in
            let went = sideways == true ? d.predictedEndTranslation.width : 0
            sideways = nil
            if gallery, path.isEmpty, went < -120 { show(false) } else if !gallery, went > 120 { path = []; show(true) } else { show(gallery) }
        })
        .environment(\.colorScheme, .dark)
        .sheet(isPresented: $servers) {
            ServersSheet().environmentObject(settings).environmentObject(monitor)
        }
        .cover(isPresented: $recording) {
            RecordingScreen(controller: controller) { finished(nil) }
        }
        .task {
            await store.reload(options: analysisOptions(settings, monitor))
            resumeSending()
        }
        .onAppear {
            monitor.watch(settings.witnessURLs)
            wake()
        }
        .task { await askForSenses() }
        .onChange(of: settings.recordsSound) { _, _ in Task { await askForSenses() } }
        .onChange(of: settings.recordsPlace) { _, _ in Task { await askForSenses() } }
        .onChange(of: settings.witnessURLs) { _, urls in monitor.watch(urls) }
        .onChange(of: recording) { _, _ in wake() }
        .onChange(of: gallery) { _, _ in wake() }
        .onChange(of: scenePhase) { _, phase in
            wake()
            if phase == .active { resumeSending() }
        }
        .onChange(of: settings.validatorURL) { _, _ in resumeSending() }
        .onChange(of: controller.phase) { _, p in
            if case .finished(let dir) = p {
                if settings.sendsWhenFinished { uploads.send(dir, to: settings.validatorURL) }
                finished(dir)
            }
        }
    }

    private var topBar: some View {
        HStack(spacing: 8) {
            Button { servers = true } label: {
                HStack(spacing: 7) {
                    Circle().fill(dot).frame(width: 8, height: 8)
                    Text(settings.witnessURLs.isEmpty ? "Add a notary" : "\(up) of \(settings.witnessURLs.count) notaries").font(.footnote.weight(.semibold))
                }
                .lineLimit(1)
                .fixedSize()
                .padding(.horizontal, 12)
                .frame(height: 44)
                .background(.black.opacity(0.4), in: Capsule())
            }
            .accessibilityHint("Shows server addresses")
            Spacer()
            toggle("Sound", on: settings.recordsSound, symbols: ("waveform", "waveform.slash")) { settings.recordsSound.toggle() }
            toggle("Place", on: settings.recordsPlace, symbols: ("location.fill", "location.slash.fill")) { settings.recordsPlace.toggle() }
            toggle("Actions", on: settings.asksActions, symbols: ("hand.wave.fill", "hand.wave")) { settings.asksActions.toggle() }
            toggle("LED", on: settings.led, symbols: ("bolt.fill", "bolt.slash.fill")) { settings.led.toggle() }
        }
        .padding(.horizontal, 16)
        .padding(.top, 6)
    }

    private func toggle(_ name: String, on: Bool, symbols: (String, String), action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: on ? symbols.0 : symbols.1)
                .font(.system(size: 17, weight: .semibold))
                .foregroundStyle(on ? .yellow : .white)
                .frame(width: 44, height: 44)
                .background(.black.opacity(0.4), in: Circle())
        }
        .accessibilityLabel(name)
        .accessibilityValue(on ? "On" : "Off")
    }

    private var bottomBar: some View {
        HStack {
            Button { path = []; show(true) } label: {
                Group {
                    if let r = store.recordings.first {
                        Thumbnail(dir: r.dir)
                    } else {
                        Image(systemName: "photo.on.rectangle").font(.title3).frame(maxWidth: .infinity, maxHeight: .infinity).background(.black.opacity(0.4))
                    }
                }
                .frame(width: 54, height: 54)
                .clipShape(RoundedRectangle(cornerRadius: 11))
                .overlay(RoundedRectangle(cornerRadius: 11).stroke(.white.opacity(0.7), lineWidth: 1.5))
            }
            .accessibilityLabel("Gallery")
            Spacer()
            Button(action: begin) {
                ZStack {
                    Circle().stroke(.white, lineWidth: 5).frame(width: 80, height: 80)
                    if starting { ProgressView().tint(.white) } else { Circle().fill(.red).frame(width: 64, height: 64) }
                }
            }
            .disabled(settings.witnessURLs.isEmpty || controller.isBusy || starting)
            .opacity(settings.witnessURLs.isEmpty ? 0.4 : 1)
            .accessibilityLabel("Start recording")
            Spacer()
            Color.clear.frame(width: 54, height: 54)
        }
        .padding(.horizontal, 28)
        .padding(.bottom, 18)
    }

    private func show(_ open: Bool) {
        withAnimation(.snappy(duration: 0.3)) {
            gallery = open
            pull = 0
        }
    }

    private func begin() {
        starting = true
        Task {
            #if os(iOS)
            await viewfinder.stop()
            #endif
            controller.start(settings: settings, store: store)
            recording = true
            starting = false
        }
    }

    // straight to the new recording, or back to the camera if there is none
    private func finished(_ dir: URL?) {
        guard recording else { return }
        recording = false
        Task {
            await store.reload(options: analysisOptions(settings, monitor))
            controller.reset()
            if let dir {
                path = [dir]
                show(true)
            }
        }
    }

    // every finished recording no examiner has answered for yet, oldest first; nothing to tap
    private func resumeSending() {
        guard settings.sendsWhenFinished, !store.loading else { return }
        uploads.resume(store.recordings.filter(\.closed).map(\.dir), to: settings.validatorURL)
    }

    // here, not when a recording starts: a question over the pattern would spoil it
    private func askForSenses() async {
        #if os(iOS)
        guard await AVCaptureDevice.requestAccess(for: .video) else { return }
        if settings.recordsSound { _ = await SoundLoop.allowed() }
        if settings.recordsPlace { surroundings.ask() }
        #endif
    }

    private func wake() {
        #if os(iOS)
        let wanted = scenePhase == .active && !recording && !gallery && !starting
        Task { wanted ? await viewfinder.start() : await viewfinder.stop() }
        #endif
    }
}

struct ServersSheet: View {
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            Form { ServersSection() }
                .navigationTitle("Servers")
                .inlineTitle()
                .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
        }
        .presentationDetents([.medium, .large])
    }
}
