import AVKit
import AlethesKit
import SwiftUI

extension RecordingStatus {
    var color: Color {
        switch self {
        case .verified: return .green
        case .pending: return .orange
        case .failed, .unreadable: return .red
        }
    }

    var symbol: String {
        switch self {
        case .verified: return "checkmark.seal.fill"
        case .pending: return "clock.badge.questionmark"
        case .failed: return "xmark.octagon.fill"
        case .unreadable: return "questionmark.folder"
        }
    }
}

extension ReceiptLogState {
    var color: Color {
        switch self {
        case .missing: return .red
        case .received: return .orange
        case .included: return .green
        }
    }
}

func byteCount(_ n: Int) -> String {
    ByteCountFormatter.string(fromByteCount: Int64(n), countStyle: .file)
}

struct RecordingDetailView: View {
    @EnvironmentObject var settings: AppSettings
    @EnvironmentObject var monitor: WitnessMonitor
    @StateObject private var model: RecordingDetailModel
    @StateObject private var playback = PairPlayback()

    init(dir: URL) {
        _model = StateObject(wrappedValue: RecordingDetailModel(dir: dir))
    }

    private var options: BundleAnalysis.Options { analysisOptions(settings, monitor) }

    var body: some View {
        Group {
            if let d = model.detail {
                page(d)
            } else if let f = model.fast, let s = model.fastSummary {
                page(f, s)
            } else if model.loading {
                ProgressView("Verifying").frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                ContentUnavailableView("This recording could not be read", systemImage: "questionmark.folder")
            }
        }
        .navigationTitle("")
        .inlineTitle()
        .task {
            await model.load(options: options)
            await model.prepareVideo()
            if let front = model.videoURL {
                playback.open(front: front, back: model.backVideoURL)
            }
            // receipts still on their way when recording stopped may be in the logs by now
            if model.detail?.summary.status == .pending || model.fast != nil {
                await model.refresh(extraURLs: settings.witnessURLs, options: options)
            }
        }
        .onDisappear { playback.pause() }
    }

    private func warnings(_ s: RecordingSummary, _ note: String?) -> [String] {
        [s.closed ? nil : "Recording stopped early, so this is only part of it.", note, model.message].compactMap { $0 }
    }

    private func seconds(_ ms: UInt64) -> String { String(format: "%.1f s", Double(ms) / 1000) }

    private func page(_ d: RecordingDetail) -> some View {
        let s = d.summary
        return RecordingPage(dir: model.dir, summary: s, playback: playback, hasVideo: d.hasVideo,
                             facts: "\(seconds(s.durationMs)), \(byteCount(s.bytes)), \(s.segments) hashes, \(s.receiptsTotal) signatures",
                             checks: d.report.checks.map { PageCheck(id: $0.name, ok: $0.ok, detail: $0.detail) }, warnings: warnings(s, d.trustNote), graph: { LoopGraph(d.graph) }) {
            HStack(spacing: 18) {
                NavigationLink("Receipts") { SegmentsView(detail: d) }
                NavigationLink("Entropy") { EntropyView(detail: d) }
            }
        }
    }

    private func page(_ f: FastRecordingDetail, _ s: RecordingSummary) -> some View {
        let dir = model.dir
        let gaps = f.gaps.map { "No notary was reachable for \($0.ms.map { "\($0) ms" } ?? "part of the recording")." }
        return RecordingPage(dir: dir, summary: s, playback: playback, hasVideo: f.frames[0] > 0,
                             facts: "\(seconds(f.durationMs)), \(byteCount(s.bytes)), \(f.commits) hashes, \(f.receipts) signatures from \(f.notaries.count) notaries",
                             checks: (f.checks + model.fastOnline).map { PageCheck(id: $0.name, ok: $0.ok, detail: $0.detail) }, warnings: warnings(s, f.trustNote) + gaps, graph: { FastBundle.graph(dir) }) {
            EmptyView()
        }
    }
}

struct SegmentsView: View {
    let detail: RecordingDetail

    var body: some View {
        List {
            Section {
                ForEach(detail.witnesses, id: \.self) { w in
                    LabeledContent(w.short, value: detail.witnessURLs[w] ?? "unknown address").font(.caption.monospaced())
                }
            } header: {
                Text("Notaries")
            } footer: {
                Text("A receipt is “received” once the notary has signed it, and “included in log” once its Merkle proof against the notary's next tick verifies.")
            }
            Section("Session entries") {
                entryRow("open", detail.manifest.open.id, nil)
                if let c = detail.manifest.close {
                    entryRow("close", c.id, nil)
                }
            }
            Section("Segments") {
                ForEach(detail.segments) { r in
                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Text("#\(r.index)").font(.callout.monospacedDigit().bold())
                            Text(r.commit.short).font(.caption.monospaced()).foregroundStyle(.secondary)
                            Spacer()
                            Text(window(r)).font(.caption.monospacedDigit())
                        }
                        Text("\(r.tStartMs.clockTime) → \(r.tEndMs.clockTime) · \(r.slots) slots · \(byteCount(Int(r.bytes)))")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                        receiptLine(r.receipts)
                    }
                }
            }
        }
        .navigationTitle("Segments")
        .inlineTitle()
    }

    private func window(_ r: SegmentRow) -> String {
        guard let lo = r.windowMsMin, let hi = r.windowMsMax else { return "window unknown" }
        return lo == hi ? "window \(hi) ms" : "window \(lo)–\(hi) ms"
    }

    private func receiptLine(_ cells: [SegmentRow.ReceiptCell]) -> some View {
        HStack(spacing: 10) {
            ForEach(cells) { c in
                HStack(spacing: 3) {
                    Circle().fill(c.state.color).frame(width: 7, height: 7)
                    Text("\(c.witness.short) \(c.state.label)").font(.caption2)
                }
            }
        }
    }

    private func entryRow(_ name: String, _ id: Hash32, _ note: String?) -> some View {
        let valid = detail.manifest.receipts.filter { $0.body.entry == id && detail.policy.trusted.contains($0.body.witness) && $0.verify($0.body.witness) }
        let cells = detail.witnesses.map { w -> SegmentRow.ReceiptCell in
            guard let r = valid.first(where: { $0.body.witness == w }) else { return .init(witness: w, state: .missing, recvTimeMs: nil) }
            let proven = detail.sidecar?.inclusion[r.id.hex]?.verifies(for: r) ?? false
            return .init(witness: w, state: proven ? .included : .received, recvTimeMs: r.body.recvTimeMs)
        }
        return VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(name).font(.callout.bold())
                Text(id.short).font(.caption.monospaced()).foregroundStyle(.secondary)
            }
            receiptLine(cells)
        }
    }
}

struct EntropyView: View {
    let detail: RecordingDetail

    var body: some View {
        let e = detail.entropy
        List {
            Section {
                ForEach(e.ticksPerWitness, id: \.witness) { t in
                    VStack(alignment: .leading, spacing: 2) {
                        Text("notary \(t.witness.hex)").font(.system(size: 10, design: .monospaced)).lineLimit(1).truncationMode(.middle)
                        Text("\(t.count) ticks used, #\(t.firstSeq) to #\(t.lastSeq)").font(.caption).foregroundStyle(.secondary)
                    }
                }
            } header: {
                Text("Notary ticks")
            } footer: {
                Text("Every slot's pattern is derived from the newest tick of each live notary, plus the receipts for earlier commits.")
            }

            ForEach([Proto.anchorDrand, Proto.anchorNist, Proto.anchorBitcoin, Proto.anchorTick], id: \.self) { kind in
                let list = e.anchors(kind: kind)
                if !list.isEmpty {
                    Section(kind == Proto.anchorTick ? "Peer notary heads" : anchorKindName(kind)) {
                        ForEach(list) { a in
                            VStack(alignment: .leading, spacing: 2) {
                                HStack {
                                    Text("\(anchorIndexName(kind)) \(a.anchor.index)").font(.callout.monospacedDigit())
                                    Spacer()
                                    Text(source(a)).font(.caption2).foregroundStyle(.secondary)
                                }
                                Text(a.anchor.value.hex).font(.system(size: 10, design: .monospaced)).lineLimit(1).truncationMode(.middle).foregroundStyle(.secondary)
                                if kind != Proto.anchorTick {
                                    Text(a.anchor.source).font(.caption2).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
                                }
                            }
                        }
                    }
                }
            }

            Section("Per slot") {
                ForEach(e.slots) { s in
                    VStack(alignment: .leading, spacing: 3) {
                        HStack {
                            RoundedRectangle(cornerRadius: 3).fill(Color(rgb: s.rgb)).frame(width: 16, height: 16)
                                .overlay(RoundedRectangle(cornerRadius: 3).stroke(.secondary, lineWidth: 0.5))
                            Text("slot \(s.index)").font(.callout.monospacedDigit().bold())
                            Text("\(s.colorName) · commit #\(s.commitIndex)").font(.caption).foregroundStyle(.secondary)
                            Spacer()
                            Text(s.windowMs.map { "\($0) ms" } ?? "–").font(.caption.monospacedDigit())
                        }
                        Text("shown \(s.tMs.clockTime) · QR \(s.qr)").font(.system(size: 10, design: .monospaced)).foregroundStyle(.secondary)
                        Text("lower QR \(s.qr2)").font(.system(size: 10, design: .monospaced)).foregroundStyle(.secondary)
                        ForEach(s.ticks) { t in
                            Text("tick \(t.witness.short) #\(t.seq) at \(t.timeMs?.clockTime ?? "?") · entropy \(t.entropy?.short ?? "not in bundle") · \(t.anchors.count) anchors")
                                .font(.system(size: 10, design: .monospaced))
                        }
                        if s.receipts > 0 || !s.beacons.isEmpty {
                            Text("\(s.receipts) receipts folded in" + (s.beacons.isEmpty ? "" : " · phone beacons: " + s.beacons.map { "\(anchorKindName($0.kind)) \($0.index)" }.joined(separator: ", ")))
                                .font(.system(size: 10, design: .monospaced))
                                .foregroundStyle(.secondary)
                        }
                    }
                }
            }
        }
        .navigationTitle("Entropy sources")
        .inlineTitle()
    }

    private func source(_ a: AnchorUse) -> String {
        var parts = [String]()
        if !a.viaTicks.isEmpty {
            parts.append("in \(a.viaTicks.count) tick\(a.viaTicks.count == 1 ? "" : "s") (\(Set(a.viaTicks.map(\.witness.short)).sorted().joined(separator: ", ")))")
        }
        if a.viaClient { parts.append("fetched by phone") }
        return parts.joined(separator: " · ")
    }
}

// How the situation shown for a recording was arrived at.
public func situationNote(_ d: RecordingDetail) -> String {
    guard let s = d.summary.situation else {
        return "This recording was made with the situation chosen by hand; the camera was not asked."
    }
    let st = d.capture?.extra.situation
    let counts = st.map { "\($0.framesWithQR) of the \($0.framesChecked) camera frames checked" } ?? "the camera frames checked"
    switch s {
    case .reflected: return "The camera read this session's own QR codes in \(counts), so it was looking at the screen's reflection."
    case .direct: return "The camera did not read this session's QR codes in its first seconds (\(counts) had one), so it was not looking at the screen."
    case .unknown: return d.manifest.open.body.emitters & Proto.emitQR == 0
        ? "The QR codes were switched off, so the camera had nothing to look for."
        : "The recording was too short for the camera to tell."
    }
}
