import AVFoundation
import AlethesCore
import SwiftUI

struct AlethesProjectorApp: App {
    @StateObject private var rig = RigModel()
    var body: some Scene {
        WindowGroup("Alethes Projector", id: "wide") { RigView(rig: rig).frame(minWidth: 860, minHeight: 460).preferredColorScheme(.dark) }.defaultSize(width: 1240, height: 760)
            .windowStyle(.hiddenTitleBar)
    }
}

@MainActor final class RigModel: ObservableObject {
    enum Doing: Equatable { case nothing, looking, focusing, opening, recording(Date), saving }
    @Published var doing = Doing.nothing
    @Published var feeds: [Side: CameraFeed] = [:]
    @Published var screen: NSScreen?
    @Published var crisp: [Side: Double] = [:]
    @Published var best: [Side: Double] = [:]
    @Published var turned = 0
    @Published var note = ""
    // Where everything stands holds until something is touched or the app closes: mounts are not trusted from one day to the next.
    // In distances between the lenses: a ruler's word turns it into metres, before or after.
    private var keepers: [LightKeeper] = []
    // displays that go to sleep take the projector with them
    private var awake: NSObjectProtocol?
    private func stayAwake(_ on: Bool) {
        if on, awake == nil { awake = ProcessInfo.processInfo.beginActivity(options: [.userInitiated, .idleDisplaySleepDisabled], reason: "Recording") }
        if !on, let a = awake {
            ProcessInfo.processInfo.endActivity(a)
            awake = nil
        }
    }
    @AppStorage("swapped") var swapped = false
    static let restarts = 2
    private var quick = true
    private var delay: Double?
    private var waking = false
    @AppStorage("level") var level = 0.6
    @AppStorage("exposureTenthsMs") var exposure = 80
    @AppStorage("height") var height = 1080
    @AppStorage("fps") var fps = 60.0
    // One refresh of the projector. A frame then holds parts of two patterns; the examiner knows which part shows which.
    @AppStorage("slotMs") var slotMs = 17
    // how long before a refresh its pattern is chosen and sent
    @AppStorage("leadMs") var leadMs = 1.0
    @Published var sending = ""
    @Published var last: String?
    private var sender: Sender?
    private var projector: Projector?
    private var recorder: RigRecorder?
    private var folder: URL?
    private var taps: [(CameraFeed, Int)] = []

    static let home = FileManager.default.urls(for: .moviesDirectory, in: .userDomainMask)[0].appendingPathComponent("Boreal Rig")
    static func stamp() -> String {
        let f = DateFormatter()
        f.dateFormat = "yyyy-MM-dd HH.mm.ss"
        return f.string(from: Date())
    }

    init() {
        sender = Sender(Self.home.appendingPathComponent("Recordings")) { t in Task { @MainActor [weak self] in self?.sending = t } }
        send()
        for n in [AVCaptureDevice.wasConnectedNotification, AVCaptureDevice.wasDisconnectedNotification, NSApplication.didChangeScreenParametersNotification] {
            NotificationCenter.default.addObserver(forName: n, object: nil, queue: .main) { [weak self] _ in Task { @MainActor in self?.find() } }
        }
        DistributedNotificationCenter.default().addObserver(forName: .init("com.apple.screenIsLocked"), object: nil, queue: .main) { [weak self] _ in Task { @MainActor in self?.projector?.overLock() } }
        NSWorkspace.shared.notificationCenter.addObserver(forName: NSWorkspace.screensDidSleepNotification, object: nil, queue: .main) { [weak self] _ in Task { @MainActor in self?.slept() } }
        Task {
            print("cameras allowed: \(AVCaptureDevice.authorizationStatus(for: .video).rawValue) (0 not asked, 1 restricted, 2 refused, 3 yes)")
            fflush(stdout)
            guard await AVCaptureDevice.requestAccess(for: .video) else {
                note = "Alethes Projector may not use the cameras. Allow it in System Settings, Privacy, Camera."
                return
            }
            if let s = option("meter").flatMap(Double.init) {
                do { try await meter(seconds: s) } catch { print("\(error)") }
                NSApp.terminate(nil)
            }
            if let to = option("lab") {
                do { try await lab(to: URL(fileURLWithPath: to), only: option("only")) } catch { print("\(error)") }
                NSApp.terminate(nil)
            }
            if arguments.contains("--starts") {
                do { try await starts() } catch { print("\(error)") }
                NSApp.terminate(nil)
            }
            if arguments.contains("--rates") {
                do { try await rates(heights: [1080]) } catch { print("\(error)") }
                NSApp.terminate(nil)
            }
            find()
            if let to = option("probe") {
                do { try await probe(light(), feeds, to: URL(fileURLWithPath: to)) } catch { print("\(error)") }
                NSApp.terminate(nil)
            }
            if arguments.contains("--focus") { await startFocus() } else if option("record") == nil { await lookWhichWayUp() }
            if let s = option("record").flatMap(Double.init) {
                try? await awaitHealth(feeds)
                await record()
                if recorder == nil { print("nothing recorded \(note)") } else { try? await Task.sleep(for: .seconds(s)) }
                await stop()
                if !arguments.contains("--stay") { NSApp.terminate(nil) }
            }
        }
    }

    private func send() { Task { [sender] in await sender?.run() } }

    var ready: Bool { feeds.count == 2 && screen != nil }

    func find() {
        guard doing == .nothing else { return }
        let shown = Projector.candidates().first { Int($0.frame.height * $0.backingScaleFactor) == 1080 }
        screen = shown
        // two alike are the rig's; any other webcam is somebody's webcam
        let all = CameraFeed.all()
        var pair = Dictionary(grouping: all) { $0.modelID }.values.first { $0.count >= 2 } ?? []
        if swapped { pair.reverse() }
        let now = Dictionary(uniqueKeysWithValues: zip(Side.allCases, pair))
        if now.mapValues(\.uniqueID) == feeds.mapValues(\.device.uniqueID), now.count == feeds.count { return }
        feeds.values.forEach { $0.stop() }
        feeds = [:]
        crisp = [:]
        for (side, d) in now {
            do {
                let f = try CameraFeed(d, height: height, fps: fps)
                f.add { [weak self] image, pts in
                    guard Int(pts * 5) != Int((pts - 1 / f.fps) * 5) else { return }
                    let c = crispness(image)
                    Task { @MainActor in
                        guard let self, self.doing == .focusing else { return }
                        self.crisp[side] = c
                        self.best[side] = max(self.best[side] ?? 0, c)
                    }
                }
                f.start(exposure: exposure)
                feeds[side] = f
            } catch { note = error.localizedDescription }
        }
        Task {
            try? await Task.sleep(for: .seconds(1))
            hold()
        }
    }

    func hold() { for f in feeds.values { f.hold(exposure: exposure, gain: nil) } }

    func swap() {
        swapped.toggle()
        feeds.values.forEach { $0.stop() }
        feeds = [:]
        find()
    }

    private func light() throws -> Projector {
        if let projector {
            projector.overLock()
            return projector
        }
        guard let screen else { throw ProtoError("no projector") }
        let p = try Projector(screen, way: .init(lead: leadMs / 1000))
        projector = p
        return p
    }

    // A projector that wakes is slow. Only then is its signal started again: it goes dark for seconds by it, and ours then shows
    // a white test picture of its own to focus by.
    private func slept() { if !waking { quick = false } }

    private func sleepAndWake(_ display: CGDirectDisplayID) async {
        waking = true
        defer { waking = false }
        let p = Process()
        (p.executableURL, p.arguments) = (URL(fileURLWithPath: "/usr/bin/pmset"), ["displaysleepnow"])
        try? p.run()
        try? await Task.sleep(for: .seconds(8))
        _ = await wake(display)
        try? await Task.sleep(for: .seconds(6))
    }

    private func dark() {
        projector?.close()
        projector = nil
    }

    func focus() {
        if doing == .focusing {
            dark()
            doing = .nothing
            return
        }
        Task { await startFocus() }
    }

    private func upright() async throws {
        hold()
        try await awaitHealth(feeds)
        let unsure = standUpright(try await look(light(), feeds, level: level), feeds)
        turned += 1
        try await settleLight(light(), feeds, exposure: exposure, level: level)
        if !unsure.isEmpty { note = "The \(unsure.map(\.rawValue).sorted().joined(separator: " and ")) camera does not see the projector's picture well. Aim it there." }
    }

    // Cameras get remounted between sessions: the projector's pattern says which way up they are, on opening, never when Record is pressed: that films at once.
    private func lookWhichWayUp(stayLit: Bool = false) async {
        guard ready, doing == .nothing, let number = screen?.number, CGDisplayIsAsleep(number) == 0 else { return }
        doing = .looking
        defer {
            if !stayLit { dark() }
            doing = .nothing
        }
        hold()
        guard let look = await quicken() else { return }
        let unsure = standUpright(look, feeds)
        turned += 1
        if !unsure.isEmpty { print("which way up is unclear: \(unsure)") }
    }

    // How late the light is and where it falls. After the projector's sleep its signal is started again, twice at most.
    private func quicken() async -> Look? {
        guard let screen else { return nil }
        let display = screen.number, key = "delay.\(screen.localizedName)"
        let known = UserDefaults.standard.object(forKey: key) as? Double
        var best = known ?? .infinity, worst = 0.0, unlit = 0, last: Look?
        for n in 0...Self.restarts {
            do {
                try await awaitHealth(feeds)
                last = try await look(light(), feeds, level: level)
            } catch { print("\(error)") }
            delay = last?.late
            print("light \(delay.map { "\(Int($0 * 1000)) ms after it was asked for" } ?? "not seen"), signal started again \(n) times")
            fflush(stdout)
            if let delay {
                (best, worst) = (min(best, delay), max(worst, delay))
                UserDefaults.standard.set(best, forKey: key)
                // it comes in steps of a refresh; of a projector nobody has measured yet, only two of them less than at first is known to be quick
                if delay < best + 0.012, known != nil || worst - delay > 0.025 { quick = true }
            } else {
                unlit += 1
            }
            let asleep = delay == nil && isLocked()
            guard !quick || asleep, n < Self.restarts else { break }
            // the pattern stays up meanwhile: without it the desktop would light the room
            let old = projector
            projector = nil
            feeds.values.forEach { $0.stop() }
            // awake by its own word and still dark: only sleep helps, which nobody is kept from their work by while the Mac is locked
            let took: Bool
            if asleep, unlit == 2 { await sleepAndWake(display); took = true } else { took = await restartSignal(display) }
            if let s = Projector.candidates().first(where: { $0.number == display }) { self.screen = s }
            if let p = try? light() { p.show(pattern(false, false, level: level)) }
            old?.close()
            feeds.values.forEach { $0.start(exposure: exposure) }
            guard took else { break }
            // they tell whether they are well 1.7 s after their start
            try? await Task.sleep(for: .seconds(2))
            hold()
        }
        quick = true
        return last
    }

    private func startFocus() async {
        do {
            note = ""
            doing = .opening
            if screen == nil {
                (crisp, best) = ([:], [:])
                doing = .focusing
                return
            }
            try await upright()
            (crisp, best) = ([:], [:])
            // it stands still: as fine as anything will get
            try light().show(pattern(false, false, level: level))
            doing = .focusing
        } catch {
            note = "\(error)"
            dark()
            doing = .nothing
        }
    }

    func record() async {
        guard ready, doing == .nothing else { return }
        note = ""
        stayAwake(true)
        doing = .opening
        if let number = screen?.number { await fullRate(number) }
        let up = if let number = screen?.number { await wake(number) } else { false }
        doing = .nothing
        guard up else {
            stayAwake(false)
            note = "The projector does not wake up. Is it switched on?"
            print(note)
            return
        }
        // only a projector that has slept is looked at first: it may be slow or dark
        if !quick { await lookWhichWayUp(stayLit: true) }
        defer { if recorder == nil { stayAwake(false) } }
        doing = .opening
        do {
            hold()
            let p = try light()
            p.show(smooth(level: level))
            let to = Self.home.appendingPathComponent("Recordings/\(Self.stamp())")
            let r = try await RigRecorder(notaries: option("notaries")?.components(separatedBy: ",") ?? RigRecorder.standardNotaries, directory: to,
                                          sizes: feeds.mapValues(\.raw), turns: feeds.mapValues(\.turn), fps: feeds.values.map(\.fps).min() ?? 30, slotMs: UInt32(slotMs), level: level, device: "Alethes Projector")
            taps = feeds.map { side, f in (f, f.addFirst { image, pts in r.frame(image, pts, side) }) }
            keepers = feeds.values.map { LightKeeper($0) }
            p.drive { r.refresh($0) }
            (recorder, folder) = (r, to)
            doing = .recording(Date())
            Task {
                try? await Task.sleep(for: .seconds(Self.longest))
                if recorder === r { await stop() }
            }
        } catch {
            note = "\(error)"
            dark()
            doing = .nothing
        }
    }

    // the examiner holds every frame in memory
    static let longest = 15.0

    func stop() async {
        guard let r = recorder, case .recording = doing else { return }
        doing = .saving
        for (f, id) in taps { f.remove(id) }
        taps = []
        keepers.forEach { $0.stop() }
        keepers = []
        var capture: [String: Any] = ["slot_ms": slotMs, "projector": ["name": screen?.localizedName ?? "", "hz": projector?.hz ?? 0, "delay_ms": delay.map { ($0 * 1000).rounded() } ?? 0],
                                      "cameras": Dictionary(uniqueKeysWithValues: feeds.map { ($0.key.rawValue, Measure.describe($0.value)) })]
        dark()
        do {
            let s = try await r.close(capture: capture)
            guard s.slots > 0, !s.traces.isEmpty else {
                // nothing in it to examine, and nothing anybody could miss
                if let folder { try? FileManager.default.removeItem(at: folder) }
                throw ProtoError(s.slots == 0 ? "Nothing was recorded: the projector showed no picture. Is it switched on?" : "Nothing was recorded: the cameras sent no pictures.")
            }
            if let folder { try s.session.hex.write(to: folder.appendingPathComponent("session"), atomically: true, encoding: .utf8) }
            last = s.session.hex
            send()
            let waits = s.traces.compactMap { t in t.receipted.compactMap { $0 }.max().map { ($0 - t.pts) * 1000 } }.sorted()
            note = "Saved. \(s.traces.count) frames, \(s.slots) patterns, signed \(waits.isEmpty ? 0 : Int(waits[waits.count / 2])) ms after they were taken"
            print("\(folder?.path ?? "") session \(s.session.hex) \(note) \(s.notes) missed \(s.missedSlots) late \(s.lateSlots)")
        } catch { note = "\(error)" }
        recorder = nil
        stayAwake(false)
        doing = .nothing
    }
}

// The very frames that are recorded, not macOS's own preview: that one ignores the turn.
struct Preview: NSViewRepresentable {
    let feed: CameraFeed
    final class Screen: NSView {
        var feed: CameraFeed?
        private var id: Int?
        func watch(_ f: CameraFeed?) {
            guard f !== feed else { return }
            if let id { feed?.remove(id) }
            (feed, id) = (f, nil)
            guard let f, let l = layer as? AVSampleBufferDisplayLayer else { return }
            nonisolated(unsafe) let show = l.sampleBufferRenderer
            nonisolated(unsafe) var n = 0, refused = 0
            id = f.add { image, _ in
                n += 1
                guard n % 2 == 0 else { return }
                // a queue that failed or jammed never says it is ready again by itself
                refused = show.isReadyForMoreMediaData ? 0 : refused + 1
                if show.status == .failed || show.requiresFlushToResumeDecoding || refused > 15 {
                    show.flush()
                    refused = 0
                }
                guard show.isReadyForMoreMediaData else { return }
                var format: CMVideoFormatDescription?, sample: CMSampleBuffer?
                CMVideoFormatDescriptionCreateForImageBuffer(allocator: nil, imageBuffer: image, formatDescriptionOut: &format)
                guard let format else { return }
                var now = CMSampleTimingInfo(duration: .invalid, presentationTimeStamp: CMClockGetTime(CMClockGetHostTimeClock()), decodeTimeStamp: .invalid)
                CMSampleBufferCreateReadyWithImageBuffer(allocator: nil, imageBuffer: image, formatDescription: format, sampleTiming: &now, sampleBufferOut: &sample)
                guard let sample, let a = CMSampleBufferGetSampleAttachmentsArray(sample, createIfNecessary: true) else { return }
                CFDictionarySetValue(unsafeBitCast(CFArrayGetValueAtIndex(a, 0), to: CFMutableDictionary.self), Unmanaged.passUnretained(kCMSampleAttachmentKey_DisplayImmediately).toOpaque(), Unmanaged.passUnretained(kCFBooleanTrue).toOpaque())
                show.enqueue(sample)
            }
        }
    }
    func makeNSView(context: Context) -> Screen {
        let v = Screen(), l = AVSampleBufferDisplayLayer()
        l.videoGravity = .resizeAspect
        v.wantsLayer = true
        v.layer = l
        v.watch(feed)
        return v
    }
    func updateNSView(_ v: Screen, context: Context) { v.watch(feed) }
    static func dismantleNSView(_ v: Screen, coordinator: ()) { v.watch(nil) }
}

struct RigView: View {
    @ObservedObject var rig: RigModel

    // upright pictures leave the controls the middle, where the projector stands; wide ones share the width and leave them the foot
    var body: some View {
        Group {
            if wide {
                VStack(spacing: 16) {
                    HStack(spacing: 12) { ForEach(Side.allCases, id: \.self) { picture($0) } }
                    HStack(spacing: 20) {
                        smallButtons
                        Spacer()
                        clock(size: 26)
                        Text(status).font(.title3).multilineTextAlignment(.trailing).lineLimit(2)
                        sent
                        recordButton
                    }
                    .frame(minHeight: 44)
                }
            } else {
                HStack(spacing: 16) {
                    picture(.left)
                    controls
                    picture(.right)
                }
            }
        }
        .padding(16)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var wide: Bool { rig.feeds.values.contains { $0.width > $0.height } }

    private var controls: some View {
        VStack(spacing: 18) {
            Spacer()
            clock(size: 44)
            Text(status).font(.title3).multilineTextAlignment(.center).fixedSize(horizontal: false, vertical: true)
            recordButton
            smallButtons
            Spacer()
            if rig.feeds.count == 2, rig.doing == .nothing {
                Text("Both cameras are on their sides. Turned level, they would see nearly all of the projector's picture instead of half of it.").font(.callout).foregroundStyle(.secondary).multilineTextAlignment(.center).fixedSize(horizontal: false, vertical: true)
            }
            sent.frame(minHeight: 44)
        }
        .frame(width: 290)
    }

    private var smallButtons: some View {
        HStack(spacing: 8) {
            Button(rig.doing == .focusing ? "Done" : "Focus") { rig.focus() }.disabled(rig.feeds.count != 2 || busy)
            Button("Swap sides") { rig.swap() }.disabled(rig.feeds.count != 2 || rig.doing != .nothing)
        }
    }

    private var sent: some View {
        VStack(spacing: 6) {
            if !rig.sending.isEmpty { Text(rig.sending).foregroundStyle(.secondary) }
            if rig.sending == "Sent", let s = rig.last, let u = URL(string: "http://localhost:8791/viewer#\(s)") { Link("See result", destination: u) }
        }
    }

    @ViewBuilder private func clock(size: Double) -> some View {
        if case .recording(let since) = rig.doing {
            TimelineView(.periodic(from: since, by: 0.1)) { t in Text(String(format: "%.1f s", max(0, t.date.timeIntervalSince(since)))).font(.system(size: size, weight: .semibold).monospacedDigit()) }
        }
    }

    private var busy: Bool { rig.doing != .nothing && rig.doing != .focusing }

    private var status: String {
        switch rig.doing {
        case .looking: return "Checking the projector and the cameras"
        case .opening: return "Reaching the notaries"
        case .saving: return "Saving"
        case .focusing: return "Turn each lens until its number is highest"
        case .recording: return ""
        case .nothing:
            if !rig.note.isEmpty { return rig.note }
            if rig.feeds.count < 2 { return "Connect both cameras" }
            if rig.screen == nil { return "Connect the projector as a second display, 1920 × 1080" }
            return "Ready. Point it at anything and press Record."
        }
    }

    private func picture(_ side: Side) -> some View {
        ZStack(alignment: .bottomLeading) {
            RoundedRectangle(cornerRadius: 10).fill(.black)
            if let f = rig.feeds[side] { Preview(feed: f).clipShape(RoundedRectangle(cornerRadius: 10)) }
            HStack {
                Text(side == .left ? "Left" : "Right").bold()
                Spacer()
                if rig.doing == .focusing, let c = rig.crisp[side] {
                    VStack(alignment: .trailing) {
                        Text("\(Int(c))").font(.system(size: 64, weight: .bold).monospacedDigit()).foregroundStyle(c > 0.95 * (rig.best[side] ?? c) ? .green : .white)
                        Text("best \(Int(rig.best[side] ?? c))").font(.title2.monospacedDigit())
                    }
                }
            }
            .padding(10)
        }
        .aspectRatio(rig.feeds[side].map { Double($0.width) / Double($0.height) } ?? 9.0 / 16, contentMode: .fit)
        .layoutPriority(wide ? 1 : 0)
    }

    @ViewBuilder private var recordButton: some View {
        if case .recording = rig.doing {
            Button { Task { await rig.stop() } } label: {
                Text("Stop").frame(width: 170)
            }
            .controlSize(.extraLarge).keyboardShortcut(.space, modifiers: []).tint(.red).buttonStyle(.borderedProminent)
        } else {
            Button { Task { await rig.record() } } label: { Text("Record").frame(width: 170) }.controlSize(.extraLarge).keyboardShortcut(.space, modifiers: []).buttonStyle(.borderedProminent).tint(.red).disabled(!rig.ready || rig.doing != .nothing)
        }
    }
}
