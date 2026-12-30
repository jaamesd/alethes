import AlethesKit
import Foundation

public enum RecordingStatus: String, Sendable {
    case verified
    case pending
    case failed
    case unreadable

    public var label: String {
        switch self {
        case .verified: return "Verified locally"
        case .pending: return "Not fully confirmed"
        case .failed: return "Failed"
        case .unreadable: return "Unreadable"
        }
    }
}

public enum ReceiptLogState: String, Sendable {
    case missing
    case received
    case included

    public var label: String {
        switch self {
        case .missing: return "no receipt"
        case .received: return "received"
        case .included: return "included in log"
        }
    }
}

public struct RecordingSummary: Identifiable, Sendable {
    public var id: String
    public var dir: URL
    public var session: Hash32?
    public var date: Date
    public var mode: UInt8
    // from capture.json; nil for a recording made when the mode was chosen by hand
    public var situation: Situation?
    public var durationMs: UInt64
    public var segments: Int
    public var slots: Int
    public var bytes: Int
    public var closed: Bool
    public var status: RecordingStatus
    public var failed: [String]
    public var receiptsIncluded: Int
    public var receiptsTotal: Int

    // What the camera found, or failing that the mode the recording declared.
    public var situationLabel: String {
        if let situation {
            return situation.label
        }
        return mode == 0 ? "–" : "\(modeName(mode)) (declared)"
    }
}

public struct SegmentRow: Identifiable, Sendable {
    public struct ReceiptCell: Identifiable, Sendable {
        public var id: Hash32 { witness }
        public var witness: Hash32
        public var state: ReceiptLogState
        public var recvTimeMs: UInt64?
    }

    public var id: UInt32 { index }
    public var index: UInt32
    public var commit: Hash32
    public var slots: Int
    public var tStartMs: UInt64
    public var tEndMs: UInt64
    public var bytes: UInt64
    public var receipts: [ReceiptCell]
    public var windowMsMin: Int64?
    public var windowMsMax: Int64?
    public var receiptLagMax: UInt32?
}

public struct TickUse: Identifiable, Sendable {
    public var id: Hash32
    public var witness: Hash32
    public var seq: UInt64
    public var timeMs: UInt64?
    public var entropy: Hash32?
    public var anchors: [Anchor]
}

public struct SlotEntropy: Identifiable, Sendable {
    public var id: UInt32 { index }
    public var index: UInt32
    public var commitIndex: UInt32
    public var tMs: UInt64
    public var rgb: [UInt8]
    public var colorName: String
    public var qr: String
    public var qr2: String
    public var ticks: [TickUse]
    public var beacons: [Anchor]
    public var receipts: Int
    public var windowMs: Int64?
}

public struct AnchorUse: Identifiable, Sendable {
    public var id: String
    public var anchor: Anchor
    // where the prover got it: a witness tick, the phone's own fetch, or both
    public var viaTicks: [TickRef]
    public var viaClient: Bool
    public var firstSlot: UInt32?
}

public struct EntropySources: Sendable {
    public var slots: [SlotEntropy] = []
    public var anchors: [AnchorUse] = []
    public var ticksPerWitness: [(witness: Hash32, count: Int, firstSeq: UInt64, lastSeq: UInt64)] = []

    public func anchors(kind: UInt8) -> [AnchorUse] {
        anchors.filter { $0.anchor.kind == kind }.sorted { $0.anchor.index < $1.anchor.index }
    }
}

// Everything the detail screens show for one bundle, computed off the main thread.
public struct RecordingDetail: Sendable {
    public var summary: RecordingSummary
    public var manifest: Manifest
    public var sidecar: Sidecar?
    public var capture: CaptureInfo?
    public var report: Report
    public var policy: Policy
    public var trustNote: String?
    public var witnesses: [Hash32]
    public var witnessURLs: [Hash32: String]
    public var segments: [SegmentRow]
    public var entropy: EntropySources
    public var graph: GraphModel
    public var hasVideo: Bool
}

public enum BundleAnalysis {
    public struct Options: Sendable {
        public var extraTrusted: [Hash32] = []
        public var minWitnesses = 1
        public var maxWindowMs: UInt64 = 5000

        public init(extraTrusted: [Hash32] = [], minWitnesses: Int = 1, maxWindowMs: UInt64 = 5000) {
            self.extraTrusted = extraTrusted
            self.minWitnesses = minWitnesses
            self.maxWindowMs = maxWindowMs
        }
    }

    static func directorySize(_ dir: URL) -> Int {
        let fm = FileManager.default
        guard let e = fm.enumerator(at: dir, includingPropertiesForKeys: [.fileSizeKey]) else { return 0 }
        var total = 0
        for case let u as URL in e where u.lastPathComponent != VideoAssembler.fileName && u.lastPathComponent != VideoAssembler.secondaryFileName {
            total += (try? u.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
        }
        return total
    }

    static func unreadable(_ dir: URL) -> RecordingSummary {
        let date = ((try? FileManager.default.attributesOfItem(atPath: dir.path))?[.creationDate] as? Date) ?? Date()
        return RecordingSummary(id: dir.lastPathComponent, dir: dir, session: nil, date: date, mode: 0, situation: nil, durationMs: 0, segments: 0, slots: 0, bytes: directorySize(dir), closed: false, status: .unreadable, failed: [], receiptsIncluded: 0, receiptsTotal: 0)
    }

    public static func analyze(dir: URL, options: Options = Options()) -> RecordingDetail? {
        guard let m = try? Manifest.load(dir: dir) else { return nil }
        let side = Sidecar.load(dir: dir)
        var trusted = (side?.witnesses.map(\.key) ?? []) + options.extraTrusted
        var trustNote: String?
        if trusted.isEmpty {
            // an imported bundle with no record of who witnessed it: show it, but say so
            trusted = Array(Set(m.ticks.map(\.body.witness))).sorted()
            trustNote = "No notary keys are configured for this bundle; trusting the keys found inside it."
        }
        trusted = Array(Set(trusted)).sorted()
        let policy = Policy(trusted: trusted, minWitnesses: options.minWitnesses, maxWindowMs: options.maxWindowMs)
        let report = Verifier.verify(m, partsDir: dir.appendingPathComponent("parts"), policy: policy)

        var included = Set<Hash32>()
        for r in m.receipts {
            if let p = side?.inclusion[r.id.hex], trusted.contains(r.body.witness), p.verifies(for: r) {
                included.insert(r.id)
            }
        }
        let valid = m.receipts.filter { trusted.contains($0.body.witness) && $0.verify($0.body.witness) }
        var witnesses = Array(Set(valid.map(\.body.witness) + m.open.body.ticks.map(\.witness))).sorted()
        if let order = side?.witnesses.map(\.key) {
            witnesses.sort { (order.firstIndex(of: $0) ?? Int.max, $0) < (order.firstIndex(of: $1) ?? Int.max, $1) }
        }
        func cell(_ entry: Hash32, _ w: Hash32) -> SegmentRow.ReceiptCell {
            guard let r = valid.first(where: { $0.body.entry == entry && $0.body.witness == w }) else {
                return .init(witness: w, state: .missing, recvTimeMs: nil)
            }
            return .init(witness: w, state: included.contains(r.id) ? .included : .received, recvTimeMs: r.body.recvTimeMs)
        }
        let segReports = Dictionary(uniqueKeysWithValues: report.segments.map { ($0.index, $0) })
        let segments = m.commits.map { c -> SegmentRow in
            let sr = segReports[c.body.index]
            return SegmentRow(
                index: c.body.index, commit: c.id, slots: c.body.slots.count, tStartMs: c.body.tStartMs, tEndMs: c.body.tEndMs,
                bytes: c.body.parts.reduce(0) { $0 + $1.len }, receipts: witnesses.map { cell(c.id, $0) },
                windowMsMin: sr?.windowMsMin, windowMsMax: sr?.windowMsMax, receiptLagMax: sr?.receiptLagMax
            )
        }

        let first = m.commits.first?.body.tStartMs ?? m.open.body.clientTimeMs
        let last = m.commits.last?.body.tEndMs ?? first
        let status: RecordingStatus = !report.ok ? .failed : (included.count == valid.count && m.close != nil ? .verified : .pending)
        let capture = CaptureInfo.load(dir: dir)
        let summary = RecordingSummary(
            id: dir.lastPathComponent, dir: dir, session: m.open.id,
            date: Date(timeIntervalSince1970: Double(m.open.body.clientTimeMs) / 1000), mode: m.open.body.mode,
            situation: capture?.detectedSituation.flatMap(Situation.init),
            durationMs: last >= first ? last - first : 0, segments: m.commits.count, slots: m.commits.reduce(0) { $0 + $1.body.slots.count },
            bytes: directorySize(dir), closed: m.close != nil, status: status, failed: report.failed,
            receiptsIncluded: included.count, receiptsTotal: valid.count
        )
        let hasVideo = m.commits.flatMap(\.body.parts).contains { $0.kind == Proto.partVideo }
        return RecordingDetail(
            summary: summary, manifest: m, sidecar: side, capture: capture, report: report, policy: policy, trustNote: trustNote,
            witnesses: witnesses, witnessURLs: Dictionary((side?.witnesses ?? []).map { ($0.key, $0.url) }, uniquingKeysWith: { a, _ in a }),
            segments: segments, entropy: entropy(m, report), graph: GraphModel(manifest: m, sidecar: side, report: report, trusted: Set(trusted)),
            hasVideo: hasVideo
        )
    }

    public static func summarize(dir: URL, options: Options = Options()) -> RecordingSummary {
        if FastBundle.isFast(dir) {
            return analyzeFast(dir: dir, options: options).map { summary($0, dir: dir) } ?? unreadable(dir)
        }
        return analyze(dir: dir, options: options)?.summary ?? unreadable(dir)
    }

    // A recording of the block protocol, checked by that protocol's verifier.
    public static func analyzeFast(dir: URL, options: Options = Options(), fresh: Bool = false) -> FastRecordingDetail? {
        // the window limit is the block protocol's own default, not the first protocol's setting
        FastBundle.analyze(dir: dir, trusted: options.extraTrusted.map(\.hex), minNotaries: options.minWitnesses, fresh: fresh)
    }

    public static func summary(_ f: FastRecordingDetail, dir: URL) -> RecordingSummary {
        RecordingSummary(
            id: dir.lastPathComponent, dir: dir, session: Hash32(hex: f.sessionHex), date: Date(timeIntervalSince1970: Double(f.dateMs) / 1000), mode: f.mode,
            situation: CaptureInfo.load(dir: dir)?.detectedSituation.flatMap(Situation.init), durationMs: f.durationMs, segments: f.frames[0], slots: f.slots,
            bytes: directorySize(dir), closed: f.closed, status: !f.ok ? .failed : (f.whole ? .verified : .pending), failed: f.failed,
            receiptsIncluded: 0, receiptsTotal: f.receipts)
    }

    static func entropy(_ m: Manifest, _ report: Report) -> EntropySources {
        var out = EntropySources()
        let tickById = Dictionary(m.ticks.map { ($0.id, $0.body) }, uniquingKeysWith: { a, _ in a })
        let slotReports = Dictionary(report.slots.map { ($0.index, $0) }, uniquingKeysWith: { a, _ in a })
        var anchors = [String: AnchorUse]()
        var order = [String]()
        var perWitness = [Hash32: Set<UInt64>]()
        func note(_ a: Anchor, tick: TickRef?, slot: UInt32) {
            let key = "\(a.kind):\(a.source):\(a.index)"
            if anchors[key] == nil {
                anchors[key] = AnchorUse(id: key, anchor: a, viaTicks: [], viaClient: false, firstSlot: slot)
                order.append(key)
            }
            if let tick {
                if !(anchors[key]!.viaTicks.contains(tick)) {
                    anchors[key]!.viaTicks.append(tick)
                }
            } else {
                anchors[key]!.viaClient = true
            }
        }
        for c in m.commits {
            for s in c.body.slots {
                let sr = slotReports[s.index]
                let pat = Pattern(session: m.open.id, slot: s)
                var uses = [TickUse]()
                for tr in s.ticks {
                    let t = tickById[tr.id]
                    uses.append(TickUse(id: tr.id, witness: tr.witness, seq: tr.seq, timeMs: t?.timeMs, entropy: t?.entropy, anchors: t?.anchors ?? []))
                    perWitness[tr.witness, default: []].insert(tr.seq)
                    for a in t?.anchors ?? [] {
                        note(a, tick: tr, slot: s.index)
                    }
                }
                for a in s.beacons {
                    note(a, tick: nil, slot: s.index)
                }
                out.slots.append(SlotEntropy(index: s.index, commitIndex: c.body.index, tMs: s.tMs, rgb: pat.rgb, colorName: pat.colorName, qr: pat.qr, qr2: pat.qr2, ticks: uses, beacons: s.beacons, receipts: s.receipts.count, windowMs: sr?.windowMs))
            }
        }
        out.anchors = order.compactMap { anchors[$0] }
        out.ticksPerWitness = perWitness.map { (witness: $0.key, count: $0.value.count, firstSeq: $0.value.min() ?? 0, lastSeq: $0.value.max() ?? 0) }.sorted { $0.witness < $1.witness }
        return out
    }
}

// The playable files of a recording of either protocol, joined from its parts on first use.
public enum BundleVideo {
    public static func front(_ dir: URL) -> URL? {
        if FastBundle.isFast(dir) { return FastBundle.assemble(dir, second: false, name: VideoAssembler.fileName) }
        return (try? Manifest.load(dir: dir)).flatMap { VideoAssembler.assemble(bundle: dir, manifest: $0) }
    }

    public static func back(_ dir: URL) -> URL? {
        if FastBundle.isFast(dir) { return FastBundle.assemble(dir, second: true, name: VideoAssembler.secondaryFileName) }
        return (try? Manifest.load(dir: dir)).flatMap { VideoAssembler.assembleSecondary(bundle: dir, manifest: $0) }
    }
}

@MainActor
public final class RecordingStore: ObservableObject {
    @Published public private(set) var recordings: [RecordingSummary] = []
    @Published public private(set) var loading = false
    public let root: URL

    public init(root: URL? = nil) {
        // Documents, so the bundles show up in the Files app as plain directories
        self.root = root ?? FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("Recordings")
        try? FileManager.default.createDirectory(at: self.root, withIntermediateDirectories: true)
    }

    public func newBundleDir(now: Date = Date()) -> URL {
        let f = DateFormatter()
        f.dateFormat = "yyyyMMdd-HHmmss"
        f.locale = Locale(identifier: "en_US_POSIX")
        return root.appendingPathComponent("\(f.string(from: now))-\(Hash32.random().short)")
    }

    public nonisolated static func scan(root: URL, options: BundleAnalysis.Options) -> [RecordingSummary] {
        let dirs = (try? FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)) ?? []
        return dirs.filter { FileManager.default.fileExists(atPath: $0.appendingPathComponent("manifest.json").path) }
            .map { BundleAnalysis.summarize(dir: $0, options: options) }
            .sorted { $0.date > $1.date }
    }

    public func reload(options: BundleAnalysis.Options = .init()) async {
        loading = true
        let root = self.root
        recordings = await Task.detached { Self.scan(root: root, options: options) }.value
        loading = false
    }

    public func delete(_ r: RecordingSummary) {
        try? FileManager.default.removeItem(at: r.dir)
        FastBundle.forget(r.dir)
        recordings.removeAll { $0.id == r.id }
    }
}
