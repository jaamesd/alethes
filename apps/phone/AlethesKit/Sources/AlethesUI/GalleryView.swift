import AVFoundation
import AlethesKit
import SwiftUI

// A still from about a second in, made once and kept in Caches.
struct Thumbnail: View {
    let dir: URL
    @LocalState private var image: CGImage?

    var body: some View {
        // the clear base keeps the grid's shape whatever the picture's
        Color(white: 0.14)
            .overlay {
                if let image {
                    Image(decorative: image, scale: 1).resizable().scaledToFill()
                }
            }
            .clipped()
            .task(id: dir) { image = await Self.load(dir) }
    }

    private static func load(_ dir: URL) async -> CGImage? {
        let cache = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0].appendingPathComponent("thumb-\(dir.lastPathComponent).jpg")
        return await Task.detached(priority: .utility) { () -> CGImage? in
            if let src = CGImageSourceCreateWithURL(cache as CFURL, nil), let made = CGImageSourceCreateImageAtIndex(src, 0, nil) { return made }
            guard let movie = BundleVideo.front(dir) else { return nil }
            let g = AVAssetImageGenerator(asset: AVURLAsset(url: movie))
            g.appliesPreferredTrackTransform = true
            g.maximumSize = CGSize(width: 480, height: 640)
            g.requestedTimeToleranceBefore = .positiveInfinity
            g.requestedTimeToleranceAfter = .positiveInfinity
            guard let made = try? await g.image(at: CMTime(value: 1, timescale: 1)).image else { return nil }
            if let out = CGImageDestinationCreateWithURL(cache as CFURL, "public.jpeg" as CFString, 1, nil) {
                CGImageDestinationAddImage(out, made, nil)
                CGImageDestinationFinalize(out)
            }
            return made
        }.value
    }
}

struct GalleryView: View {
    @EnvironmentObject var settings: AppSettings
    @EnvironmentObject var store: RecordingStore
    @EnvironmentObject var monitor: WitnessMonitor
    @EnvironmentObject var uploads: UploadManager
    @Binding var path: [URL]
    let close: () -> Void

    var body: some View {
        NavigationStack(path: $path) {
            ScrollView {
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 160), spacing: 12, alignment: .top)], spacing: 18) {
                    ForEach(store.recordings) { r in
                        NavigationLink(value: r.dir) { tile(r) }
                            .buttonStyle(.plain)
                            .contextMenu {
                                Button("Delete", systemImage: "trash", role: .destructive) { store.delete(r) }
                            }
                    }
                }
                .padding(16)
            }
            .overlay {
                if store.recordings.isEmpty {
                    ContentUnavailableView(store.loading ? "Loading" : "No recordings yet", systemImage: "photo.on.rectangle")
                }
            }
            .navigationTitle("Gallery")
            .navigationDestination(for: URL.self) { RecordingDetailView(dir: $0) }
            .toolbar { ToolbarItem(placement: .cancellationAction) { Button("Camera", systemImage: "camera", action: close) } }
            .refreshable { await store.reload(options: analysisOptions(settings, monitor)) }
            .task {
                await store.reload(options: analysisOptions(settings, monitor))
                await uploads.refreshScores(store.recordings.map(\.dir), from: settings.validatorURL)
            }
        }
        .preferredColorScheme(.dark)
    }

    private func tile(_ r: RecordingSummary) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Thumbnail(dir: r.dir)
                .aspectRatio(3 / 4, contentMode: .fit)
                .overlay(alignment: .bottomTrailing) {
                    Text(Duration.milliseconds(Int64(r.durationMs)).formatted(.time(pattern: .minuteSecond)))
                        .font(.caption.monospacedDigit().weight(.semibold))
                        .padding(.horizontal, 7)
                        .padding(.vertical, 3)
                        .background(.black.opacity(0.6), in: Capsule())
                        .foregroundStyle(.white)
                        .padding(8)
                }
                .clipShape(RoundedRectangle(cornerRadius: 14))
            VStack(alignment: .leading, spacing: 1) {
                Text(r.date.formatted(date: .omitted, time: .standard)).font(.title3.weight(.semibold)).monospacedDigit()
                Text(r.date.formatted(.dateTime.weekday(.abbreviated).month(.abbreviated).day())).font(.caption).foregroundStyle(.secondary)
            }
            ScoreLine(r: r).font(.caption.weight(.medium))
            if case .sending(_, let f)? = uploads.state(for: r.dir) {
                ProgressView(value: f)
            }
        }
        .accessibilityElement(children: .combine)
    }
}

// How much of a recording the examiner confirmed, or how far it is from being examined.
struct ScoreLine: View {
    @EnvironmentObject var uploads: UploadManager
    let r: RecordingSummary

    var body: some View {
        let (text, color) = look
        Text(text).foregroundStyle(color).lineLimit(1)
    }

    private var look: (String, Color) {
        switch uploads.state(for: r.dir) {
        case .examined?:
            guard let s = uploads.score(for: r.dir) else { return ("Examined", .secondary) }
            return (s.words, s.against ? .red : .primary)
        case .waiting?: return ("Queued", .secondary)
        case .sending(_, let f)?: return (f > 0 ? "Sending \(Int(f * 100))%" : "Connecting", .secondary)
        case .examining?: return ("Being examined", .secondary)
        case .retrying?: return ("Waiting for the examiner", .secondary)
        case .failed?: return ("Refused by the examiner", .orange)
        case nil: return r.status == .verified ? ("Signed, not examined", .secondary) : (r.status.label, r.status.color)
        }
    }
}
