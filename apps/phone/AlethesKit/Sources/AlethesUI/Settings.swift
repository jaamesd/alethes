import AlethesKit
import Combine
import Foundation

public enum CaptureResolution: String, CaseIterable, Identifiable, Sendable {
    case hd1080 = "1080p"
    case uhd4k = "4k"

    public var id: String { rawValue }
    public var label: String { self == .hd1080 ? "1080p" : "4K" }
}

public final class AppSettings: ObservableObject {
    public static let minSlotMs = Int(Proto.minSlotMs)
    static let timingDefaults = 2
    // notaries of the block protocol; addresses stored by a build of the first protocol are dropped once
    public static let fastNotaries = ["http://127.0.0.1:8777", "http://127.0.0.1:8778"]
    static let notaryDefaults = 2

    @Published public var witnessURLs: [String] { didSet { save() } }
    @Published public var validatorURL: String { didSet { save() } }
    // always the fastest the protocol allows
    public var slotMs: Int { Self.minSlotMs }
    public var segmentMs: Int { slotMs }
    @Published public var emitScreen: Bool { didSet { save() } }
    @Published public var emitQR: Bool { didSet { save() } }
    @Published public var emitTorch: Bool { didSet { save() } }
    @Published public var clientBeacon: Bool { didSet { save() } }
    @Published public var resolution: CaptureResolution { didSet { save() } }
    @Published public var minWitnesses: Int { didSet { save() } }
    @Published public var maxWindowMs: Int { didSet { save() } }
    // front and back camera together, where the phone can
    @Published public var bothCameras: Bool { didSet { save() } }
    // the LED while both cameras record; its own key, so an old "LED off" does not carry over
    @Published public var ledWithBoth: Bool { didSet { save() } }
    @Published public var sendWhenFinished: Bool { didSet { save() } }
    // the recording asks for things to do, which the examiner looks for afterwards
    @Published public var asksActions: Bool { didSet { save() } }
    // plays the issued sounds and keeps what an examiner needs of the room's
    @Published public var recordsSound: Bool { didSet { save() } }
    // place and air pressure
    @Published public var recordsPlace: Bool { didSet { save() } }

    private let defaults: UserDefaults
    private var loading = true

    public init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
        witnessURLs = defaults.integer(forKey: "notaryDefaults") >= Self.notaryDefaults ? defaults.stringArray(forKey: "witnessURLs") ?? Self.fastNotaries : Self.fastNotaries
        validatorURL = defaults.string(forKey: "validatorURL") ?? ""
        emitScreen = true
        emitQR = true
        emitTorch = defaults.object(forKey: "emitTorch") as? Bool ?? false
        clientBeacon = true
        // read out, encoded and hashed sooner than 4K; the reflected QR codes read as often in it
        resolution = .hd1080
        minWitnesses = 2
        maxWindowMs = 2000
        bothCameras = true
        ledWithBoth = defaults.object(forKey: "ledWithBoth") as? Bool ?? true
        sendWhenFinished = true
        asksActions = defaults.bool(forKey: "asksActions")
        recordsSound = defaults.object(forKey: "recordsSound") as? Bool ?? true
        recordsPlace = defaults.object(forKey: "recordsPlace") as? Bool ?? true
        loading = false
        clamp()
        seed(from: ProcessInfo.processInfo.environment)
    }

    // Launch environment overrides what is stored, and is then stored like any other change:
    // ALETHES_WITNESSES is a comma-separated list of URLs, ALETHES_VALIDATOR one URL.
    func seed(from env: [String: String]) {
        if let list = env["ALETHES_WITNESSES"] {
            var urls = [String]()
            for u in list.split(separator: ",").compactMap({ Self.normalize(String($0)) }) where !urls.contains(u) {
                urls.append(u)
            }
            if !urls.isEmpty, urls != witnessURLs {
                witnessURLs = urls
                AlethesLog.app.notice("witnesses set from the launch environment: \(urls.joined(separator: ", "))")
            }
        }
        if let v = env["ALETHES_VALIDATOR"].flatMap(Self.normalize), v != validatorURL {
            validatorURL = v
            AlethesLog.app.notice("validator set from the launch environment: \(v)")
        }
    }

    // slot >= 400 ms keeps every emitter under three flashes a second
    private func clamp() {
        guard !loading else { return }
        save()
    }

    private func save() {
        guard !loading else { return }
        defaults.set(witnessURLs, forKey: "witnessURLs")
        defaults.set(validatorURL, forKey: "validatorURL")
        defaults.set(Self.timingDefaults, forKey: "timingDefaults")
        defaults.set(Self.notaryDefaults, forKey: "notaryDefaults")
        defaults.set(emitTorch, forKey: "emitTorch")
        defaults.set(ledWithBoth, forKey: "ledWithBoth")
        defaults.set(asksActions, forKey: "asksActions")
        defaults.set(recordsSound, forKey: "recordsSound")
        defaults.set(recordsPlace, forKey: "recordsPlace")
    }

    public static func normalize(_ url: String) -> String? {
        var s = url.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !s.isEmpty else { return nil }
        if !s.contains("://") {
            s = "http://" + s
        }
        while s.hasSuffix("/") {
            s.removeLast()
        }
        guard let u = URL(string: s), u.host != nil, u.scheme == "http" || u.scheme == "https" else { return nil }
        return s
    }

    @discardableResult
    public func addWitness(_ url: String) -> Bool {
        guard let s = Self.normalize(url), !witnessURLs.contains(s) else { return false }
        witnessURLs.append(s)
        return true
    }

    // The LED is wanted by default when the back camera records, and only on request otherwise.
    public var led: Bool {
        get { bothCameras ? ledWithBoth : emitTorch }
        set { if bothCameras { ledWithBoth = newValue } else { emitTorch = newValue } }
    }
    public var wantsLED: Bool { bothCameras ? ledWithBoth : emitTorch }

    // one slot every refresh of a 60 Hz screen; each of the two QR codes stays for two
    public var fastSlotMs: Int { 16 }

    public var sendsWhenFinished: Bool { sendWhenFinished && Self.normalize(validatorURL) != nil }

    public func emitters(torchUsable: Bool) -> UInt8 {
        var e: UInt8 = 0
        if emitScreen { e |= Proto.emitScreen }
        if emitQR { e |= Proto.emitQR | FastRecorder.emitSteady }
        if wantsLED && torchUsable { e |= Proto.emitTorch }
        if asksActions { e |= FastRecorder.emitActions }
        return e
    }

    public func policy(trusting keys: [Hash32]) -> Policy {
        Policy(trusted: keys, minWitnesses: max(1, minWitnesses), maxWindowMs: UInt64(max(1, maxWindowMs)))
    }
}

public struct WitnessStatus: Identifiable, Equatable {
    public var id: String { url }
    public var url: String
    public var key: Hash32?
    public var reachable: Bool?
    public var rttMs: Int?
    public var tickMs: UInt64?
    public var lastTickSeq: UInt64?
    public var lastTickAt: Date?
    public var clockOffsetMs: Int64?
    public var error: String?
}

// Probes the configured witnesses while Settings is on screen and follows their tick streams.
@MainActor
public final class WitnessMonitor: ObservableObject {
    @Published public private(set) var statuses: [WitnessStatus] = []
    private var tasks: [String: Task<Void, Never>] = [:]
    private var feeds: [String: TickFeed] = [:]

    public init() {}

    public func watch(_ urls: [String]) {
        for (u, t) in tasks where !urls.contains(u) {
            t.cancel()
            feeds[u]?.stop()
            tasks[u] = nil
            feeds[u] = nil
        }
        statuses = urls.map { u in statuses.first { $0.url == u } ?? WitnessStatus(url: u) }
        for u in urls where tasks[u] == nil {
            tasks[u] = Task { [weak self] in
                await self?.probeLoop(u)
            }
        }
    }

    public func stop() {
        watch([])
    }

    public var knownKeys: [Hash32] { statuses.compactMap(\.key) }

    private func update(_ url: String, _ f: (inout WitnessStatus) -> Void) {
        guard let i = statuses.firstIndex(where: { $0.url == url }) else { return }
        f(&statuses[i])
    }

    private static let http: URLSession = {
        let c = URLSessionConfiguration.ephemeral
        c.timeoutIntervalForRequest = 3
        c.waitsForConnectivity = false
        return URLSession(configuration: c)
    }()

    // What a notary of the block protocol says about itself; nil from anything else.
    nonisolated static func fastInfo(_ url: String) async -> (key: Hash32, tickMs: UInt64, timeMs: UInt64, head: UInt64)? {
        guard let u = URL(string: url + "/v2/info"), let (data, resp) = try? await http.data(from: u), (resp as? HTTPURLResponse)?.statusCode == 200,
              let o = try? JSONSerialization.jsonObject(with: data) as? [String: Any], let key = (o["key"] as? String).flatMap({ Hash32(hex: $0) }) else { return nil }
        func n(_ k: String) -> UInt64 { (o[k] as? NSNumber)?.uint64Value ?? 0 }
        return (key, n("tick_ms"), n("time_ms"), n("head_seq"))
    }

    private func probeLoop(_ url: String) async {
        guard let client = try? WitnessClient(url: url) else {
            update(url) {
                $0.reachable = false
                $0.error = "not a valid URL"
            }
            return
        }
        let feed = TickFeed(client: client, keep: 16)
        feeds[url] = feed
        feed.onTick { [weak self] t in
            Task { @MainActor in
                self?.update(url) {
                    $0.lastTickSeq = t.body.seq
                    $0.lastTickAt = Date()
                }
            }
        }
        while !Task.isCancelled {
            let sent = Date()
            if let v2 = await Self.fastInfo(url) {
                let rtt = Date().timeIntervalSince(sent) * 1000
                update(url) {
                    $0.key = v2.key
                    $0.reachable = true
                    $0.rttMs = Int(rtt)
                    $0.tickMs = v2.tickMs
                    $0.lastTickSeq = v2.head
                    $0.lastTickAt = Date()
                    $0.clockOffsetMs = Int64(v2.timeMs) - Int64(nowMs()) + Int64(rtt / 2)
                    $0.error = nil
                }
                try? await Task.sleep(nanoseconds: 3_000_000_000)
                continue
            }
            do {
                let info = try await client.info()
                let rtt = Date().timeIntervalSince(sent) * 1000
                update(url) {
                    $0.key = info.witness
                    $0.reachable = true
                    $0.rttMs = Int(rtt)
                    $0.tickMs = info.tickMs
                    $0.clockOffsetMs = Int64(info.timeMs) - Int64(nowMs()) + Int64(rtt / 2)
                    $0.error = nil
                }
                feed.start()
            } catch {
                update(url) {
                    $0.reachable = false
                    $0.rttMs = nil
                    $0.error = (error as? WitnessError)?.description ?? error.localizedDescription
                }
            }
            try? await Task.sleep(nanoseconds: 3_000_000_000)
        }
    }
}
