import AlethesKit
import Foundation

@MainActor
public final class RecordingDetailModel: ObservableObject {
    @Published public private(set) var detail: RecordingDetail?
    // set instead of `detail` for a recording of the block protocol
    @Published public private(set) var fast: FastRecordingDetail?
    @Published public private(set) var fastSummary: RecordingSummary?
    @Published public private(set) var fastOnline: [FastCheck] = []
    @Published public private(set) var loading = true
    @Published public private(set) var activity: String?
    @Published public private(set) var message: String?
    @Published public private(set) var videoURL: URL?
    @Published public private(set) var backVideoURL: URL?
    public let dir: URL

    public init(dir: URL) {
        self.dir = dir
    }

    public func load(options: BundleAnalysis.Options) async {
        let dir = self.dir
        if FastBundle.isFast(dir) {
            fast = await Task.detached { BundleAnalysis.analyzeFast(dir: dir, options: options) }.value
            fastSummary = fast.map { BundleAnalysis.summary($0, dir: dir) }
        } else {
            detail = await Task.detached { BundleAnalysis.analyze(dir: dir, options: options) }.value
        }
        loading = false
    }

    public var summary: RecordingSummary? { detail?.summary ?? fastSummary }

    // Asks the witnesses for anything this bundle is still missing, then verifies it again.
    public func refresh(extraURLs: [String], options: BundleAnalysis.Options) async {
        guard activity == nil else { return }
        activity = "Checking the notary logs"
        defer { activity = nil }
        let dir = self.dir
        if fast != nil {
            // asked for by hand: read every part again as well
            if let again = await Task.detached(operation: { BundleAnalysis.analyzeFast(dir: dir, options: options, fresh: true) }).value {
                fast = again
                fastSummary = BundleAnalysis.summary(again, dir: dir)
            }
            fastOnline = await FastBundle.online(dir, urls: extraURLs)
            message = fastOnline.isEmpty ? "The notaries could not be asked." : nil
            return
        }
        let urls = Array(Set((detail?.sidecar?.witnesses.map(\.url) ?? []) + extraURLs))
        let wanted = Set(detail?.witnesses ?? [])
        let result = await Task.detached { () -> LogSync.Result in
            var clients = [WitnessClient]()
            var unreachable = [String]()
            for u in urls {
                guard let c = try? WitnessClient(url: u), (try? await c.info()) != nil else {
                    unreachable.append(u)
                    continue
                }
                // only witnesses this session actually used are asked about it
                if wanted.isEmpty || wanted.contains(c.key), !clients.contains(where: { $0.key == c.key }) {
                    clients.append(c)
                }
            }
            var r = await LogSync.refresh(dir: dir, witnesses: clients)
            if clients.isEmpty {
                r.errors.append("no notary of this recording is reachable")
            }
            return r
        }.value
        await load(options: options)
        message = result.errors.isEmpty ? nil : result.errors.prefix(2).joined(separator: "; ")
    }

    public func prepareVideo() async {
        let dir = self.dir
        if let f = fast, videoURL == nil, f.frames[0] > 0 {
            async let front = Task.detached { BundleVideo.front(dir) }.value
            async let back = Task.detached { f.frames[1] > 0 ? BundleVideo.back(dir) : nil }.value
            backVideoURL = await back
            videoURL = await front
            if videoURL == nil {
                message = "The video parts are missing from this recording."
            }
            return
        }
        guard videoURL == nil, let d = detail, d.hasVideo else { return }
        let m = d.manifest
        async let front = Task.detached { VideoAssembler.assemble(bundle: dir, manifest: m) }.value
        async let back = Task.detached { VideoAssembler.assembleSecondary(bundle: dir, manifest: m) }.value
        backVideoURL = await back
        videoURL = await front
        if videoURL == nil {
            message = "The video parts are missing from this bundle."
        }
    }
}
