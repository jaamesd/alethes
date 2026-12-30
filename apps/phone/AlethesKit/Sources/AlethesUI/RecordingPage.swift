import AlethesKit
import CoreTransferable
import SwiftUI

// Packs the recording when the share sheet asks for it, so there is no separate step.
struct SharedRecording: Transferable {
    let dir: URL
    let name: String

    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(exportedContentType: .init(filenameExtension: "tar") ?? .data) { r in
            let out = FileManager.default.temporaryDirectory.appendingPathComponent("\(r.name).tar")
            try? FileManager.default.removeItem(at: out)
            try Tar.write(directory: r.dir, root: r.name, to: out, excluding: [VideoAssembler.fileName, VideoAssembler.secondaryFileName, UploadRecord.fileName, FastRecorder.sidecarName])
            return SentTransferredFile(out)
        }
    }
}

struct PageCheck: Identifiable {
    let id: String
    let ok: Bool
    let detail: String

    private static let names = [
        "open": "Session opened", "chain": "Hashes chained", "ticks": "Notary ticks", "receipts": "Receipts signed", "receipts.coverage": "Every hash receipted",
        "slots.ticks": "Fresh randomness", "slots.receipts": "Receipts fed back", "slots.cadence": "Steady patterns", "timing.window": "Made in time", "parts": "Video unaltered",
        "pattern.synthetic": "Test pattern", "beacons.timestamps": "Public timestamps", "online.reached": "Notaries answered", "online.ticks": "Ticks in logs", "online.inclusion": "Receipts in logs", "online.beacons": "Public randomness",
        "evidence.ticks": "Notary logs", "evidence.inclusion": "Receipts in logs", "evidence.links": "Notaries agree",
        "capture": "Camera details unaltered", "bundle": "Nothing added",
    ]
    var name: String { Self.names[id] ?? id }
}

// One recording: when it was, both videos, how much of it is confirmed and by what, and what its time rests on. See docs/DESIGN.md.
struct RecordingPage<Links: View>: View {
    @EnvironmentObject var settings: AppSettings
    @EnvironmentObject var uploads: UploadManager
    let dir: URL
    let summary: RecordingSummary
    @ObservedObject var playback: PairPlayback
    let hasVideo: Bool
    let facts: String
    let checks: [PageCheck]
    let warnings: [String]
    let graph: @Sendable () -> LoopGraph?
    @ViewBuilder let links: Links
    @LocalState private var model: ChainModel?

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                time
                if hasVideo {
                    PairPlayer(playback: playback).clipShape(RoundedRectangle(cornerRadius: 12))
                }
                if let model, !model.all.isEmpty {
                    ChainView(model: model, timeMs: playback.timeMs, playing: playback.playing) { playback.seek($0) }
                }
                score
                claims
                VStack(alignment: .leading, spacing: 4) {
                    Text(facts)
                    if let s = model?.sources, !s.isEmpty { Text("Randomness from \(s.joined(separator: ", "))") }
                    links
                }
                .font(.caption)
                .foregroundStyle(.secondary)
            }
            .padding(.horizontal, 14)
            .padding(.bottom, 20)
        }
        .task { await uploads.refreshReport(for: dir, from: settings.validatorURL) }
        .task(id: lagMs) { model = await Task.detached { [graph, lagMs] in graph().map { ChainModel($0, lagMs: lagMs) } }.value }
        .toolbar {
            ToolbarItem(placement: .primaryAction) {
                ShareLink(item: SharedRecording(dir: dir, name: "alethes-\(summary.id)"), preview: SharePreview("Alethes recording"))
            }
        }
    }

    // screen to camera, as the examiner measured it
    private var lagMs: Double? {
        guard case .number(let ms)? = uploads.report(for: dir)?.report?["frame_bounds"]?["display_latency_ms"], ms > 0 else { return nil }
        return ms
    }

    private var time: some View {
        let at = (model?.start ?? summary.date).addingTimeInterval(playback.timeMs / 1000)
        let parts = at.formatted(.dateTime.hour().minute().second().secondFraction(.fractional(1))).split(whereSeparator: \.isWhitespace)
        return VStack(alignment: .leading, spacing: 0) {
            Text(summary.date.formatted(.dateTime.weekday(.wide).month(.wide).day().year())).font(.subheadline).foregroundStyle(.secondary)
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                Text(parts.first.map(String.init) ?? "").font(.system(size: 52, weight: .bold)).monospacedDigit()
                if parts.count > 1 { Text(parts[1]).font(.title3.weight(.semibold)).foregroundStyle(.secondary) }
            }
            .lineLimit(1)
            .minimumScaleFactor(0.7)
            if let ms = model?.typicalMs {
                Text("Proven to within \(ms < 1000 ? "\(Int(ms.rounded())) milliseconds" : String(format: "%.1f seconds", ms / 1000))").font(.subheadline).foregroundStyle(.secondary)
            }
        }
    }

    @ViewBuilder
    private var score: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                ScoreLine(r: summary).font(.title2.bold())
                if let s = uploads.score(for: dir), !s.against {
                    Text("\(s.confirmed) of \(s.applicable) checks").font(.subheadline).foregroundStyle(.secondary)
                }
            }
            switch uploads.state(for: dir) {
            case .sending(_, let fraction)? where fraction > 0:
                ProgressView(value: fraction)
            case .failed(let why)?:
                Text(why).font(.footnote).foregroundStyle(.orange)
            case nil where AppSettings.normalize(settings.validatorURL) != nil:
                Button("Send to examiner") { uploads.send(dir, to: settings.validatorURL) }.font(.footnote.weight(.semibold))
            default:
                EmptyView()
            }
            ForEach(warnings, id: \.self) { line("exclamationmark", .orange, $0) }
        }
    }

    // the same three claims as the web viewer, in the examiner's own words
    @ViewBuilder
    private var claims: some View {
        let found = findings, broken = checks.filter { !$0.ok }
        claim("Time") {
            if broken.isEmpty {
                line("checkmark", .green, "Every hash, signature and receipt checks out.")
            } else {
                ForEach(broken) { line("xmark", .red, "\($0.name): \($0.detail)") }
            }
        }
        if !found.isEmpty {
            claim("Agreement") { lines(found, ["qr", "screen_colour", "light_on_face", "led", "motion", "own_reflection"]) }
            claim("Face") { lines(found, ["solid_face", "living_skin", "asked_actions"]) }
        }
    }

    private struct Finding: Identifiable {
        let id: String
        let result: String
        let text: String
    }

    private var findings: [Finding] {
        (uploads.report(for: dir)?.report?["content"]?["signals"]?.children ?? []).compactMap { _, s in
            guard let name = s["name"]?.string, let text = s["detail"]?.string else { return nil }
            return Finding(id: name, result: s["result"]?.string ?? "", text: text)
        }
    }

    private func claim(_ title: String, @ViewBuilder _ content: () -> some View) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title).font(.subheadline.weight(.semibold))
            content()
        }
    }

    @ViewBuilder
    private func lines(_ found: [Finding], _ names: [String]) -> some View {
        let some = names.compactMap { n in found.first { $0.id == n } }
        ForEach(some) { f in
            switch f.result {
            case "supports": line("checkmark", .green, f.text)
            case "contradicts": line("xmark", .red, f.text)
            default: line("minus", .secondary, f.text)
            }
        }
        if some.isEmpty, names.first == "solid_face" { line("minus", .secondary, "Not checked.") }
    }

    private func line(_ symbol: String, _ color: Color, _ text: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 7) {
            Image(systemName: symbol).font(.caption.weight(.bold)).foregroundStyle(color).frame(width: 13)
                .accessibilityLabel(["checkmark": "Confirmed", "xmark": "Contradicted", "minus": "Not confirmed"][symbol] ?? "Warning")
            Text(text).foregroundStyle(symbol == "minus" ? .secondary : .primary)
        }
        .font(.footnote)
    }
}
