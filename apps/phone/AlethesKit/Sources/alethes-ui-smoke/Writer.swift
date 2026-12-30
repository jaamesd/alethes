import AVFoundation
import AlethesKit
import AlethesUI
import CoreVideo
import Foundation

func solidFrame(width: Int, height: Int, rgb: [UInt8], pts: CMTime) -> CMSampleBuffer? {
    var pb: CVPixelBuffer?
    let attrs = [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary] as CFDictionary
    guard CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_32BGRA, attrs, &pb) == kCVReturnSuccess, let pb else { return nil }
    CVPixelBufferLockBaseAddress(pb, [])
    if let base = CVPixelBufferGetBaseAddress(pb) {
        let rowBytes = CVPixelBufferGetBytesPerRow(pb)
        var row = [UInt8](repeating: 255, count: rowBytes)
        for x in 0..<width {
            row[x * 4] = rgb[2]
            row[x * 4 + 1] = rgb[1]
            row[x * 4 + 2] = rgb[0]
        }
        for y in 0..<height {
            memcpy(base + y * rowBytes, row, rowBytes)
        }
    }
    CVPixelBufferUnlockBaseAddress(pb, [])
    var fmt: CMVideoFormatDescription?
    CMVideoFormatDescriptionCreateForImageBuffer(allocator: nil, imageBuffer: pb, formatDescriptionOut: &fmt)
    guard let fmt else { return nil }
    var timing = CMSampleTimingInfo(duration: CMTime(value: 1, timescale: 30), presentationTimeStamp: pts, decodeTimeStamp: .invalid)
    var sb: CMSampleBuffer?
    CMSampleBufferCreateReadyWithImageBuffer(allocator: nil, imageBuffer: pb, formatDescription: fmt, sampleTiming: &timing, sampleBufferOut: &sb)
    return sb
}

// 16-bit mono PCM at 44.1 kHz, the shape of what the microphone output delivers.
func toneBuffer(firstFrame: Int, frames: Int, epoch: Double) -> CMSampleBuffer? {
    var asbd = AudioStreamBasicDescription(
        mSampleRate: 44100, mFormatID: kAudioFormatLinearPCM, mFormatFlags: kLinearPCMFormatFlagIsSignedInteger | kLinearPCMFormatFlagIsPacked,
        mBytesPerPacket: 2, mFramesPerPacket: 1, mBytesPerFrame: 2, mChannelsPerFrame: 1, mBitsPerChannel: 16, mReserved: 0
    )
    var fmt: CMAudioFormatDescription?
    CMAudioFormatDescriptionCreate(allocator: nil, asbd: &asbd, layoutSize: 0, layout: nil, magicCookieSize: 0, magicCookie: nil, extensions: nil, formatDescriptionOut: &fmt)
    var samples = [Int16](repeating: 0, count: frames)
    for i in 0..<frames {
        samples[i] = Int16(3000 * sin(Double(firstFrame + i) * 2 * .pi * 440 / 44100))
    }
    var block: CMBlockBuffer?
    CMBlockBufferCreateWithMemoryBlock(allocator: nil, memoryBlock: nil, blockLength: frames * 2, blockAllocator: nil, customBlockSource: nil, offsetToData: 0, dataLength: frames * 2, flags: kCMBlockBufferAssureMemoryNowFlag, blockBufferOut: &block)
    guard let fmt, let block else { return nil }
    samples.withUnsafeBytes { _ = CMBlockBufferReplaceDataBytes(with: $0.baseAddress!, blockBuffer: block, offsetIntoDestination: 0, dataLength: frames * 2) }
    var sb: CMSampleBuffer?
    let pts = CMTime(seconds: epoch + Double(firstFrame) / 44100, preferredTimescale: 44100 * 8)
    CMAudioSampleBufferCreateReadyWithPacketDescriptions(allocator: nil, dataBuffer: block, formatDescription: fmt, sampleCount: frames, presentationTimeStamp: pts, packetDescriptions: nil, sampleBufferOut: &sb)
    return sb
}

// Records a synthetic "screen" (solid frames in the slot colour) through the same SegmentWriter and
// SessionEngine path the app uses, against real witnesses, so the bundle can be checked by the
// reference verifier. Stands in for the camera, which a Mac build does not have.
// With `back`, a second stream stands in for the back camera: smaller, half a frame out of
// phase, and optionally handed over `backLag` seconds late, as a slow second encoder would.
func runWriterSmoke(witnesses urls: [String], out: URL, seconds: Int, audio: Bool, width: Int, height: Int, codec: SegmentWriter.Codec?, back: Bool = false, backLag: Double = 0, slotMs: Int = 400, segmentMs: Int = 400) async throws {
    let seg = Double(segmentMs) / 1000
    var clients = [WitnessClient]()
    for u in urls {
        let c = try WitnessClient(url: u)
        try await c.info()
        clients.append(c)
    }
    try? FileManager.default.removeItem(at: out)
    let engine = try SessionEngine(
        config: .init(mode: Proto.modeMirror, emitters: Proto.emitScreen, slotMs: UInt32(slotMs), segmentMs: UInt32(segmentMs), device: "alethes-ui-smoke/0.1"),
        witnesses: clients, dir: out
    )
    let feeds = clients.map { c -> TickFeed in
        let f = TickFeed(client: c)
        f.onTick { engine.ingest($0) }
        f.onBackfill { engine.ingest($0, live: false) }
        f.start()
        return f
    }
    try await engine.open()
    let clock = ClockMap()
    let motion = MotionRecorder()
    let sink = SegmentSink(engine: engine, clock: clock, motion: motion)
    // the app's own recorder: it builds the SegmentWriter from the first frame it is given
    let writer = CaptureRecorder(sink: sink, segmentSeconds: seg, fps: 30, audio: audio)
    writer.forcedCodec = codec
    writer.active = true
    var audioFrames = 0
    var held = [(at: Double, frame: CMSampleBuffer)]()

    let start = ClockMap.hostNow
    var rgb: [UInt8] = [0, 0, 0]
    // as in the app: the cuts fall in the middle of a slot
    var nextSlot = start - Double(slotMs) / 2000
    for frame in 0..<(seconds * 30) {
        let due = start + Double(frame) / 30
        let wait = due - ClockMap.hostNow
        if wait > 0 {
            try await Task.sleep(nanoseconds: UInt64(wait * 1e9))
        }
        if due >= nextSlot, let p = try engine.nextSlot(tMs: clock.unixMs(hostSeconds: max(nextSlot, due - 1.0 / 30))) {
            rgb = p.rgb
            nextSlot += Double(slotMs) / 1000
        }
        motion.add(IMUSample(t: due, rotation: (0, 0, 0), acceleration: (0, 0, 0), gravity: (0, 0, -1), attitude: (0, 0, 0, 1)))
        if let sb = solidFrame(width: width, height: height, rgb: rgb, pts: CMTime(seconds: due, preferredTimescale: 90000)) {
            writer.video(sb)
        }
        if back, let sb = solidFrame(width: 720, height: 1280, rgb: rgb.map { 255 - $0 }, pts: CMTime(seconds: due + 1.0 / 60, preferredTimescale: 90000)) {
            held.append((due + backLag, sb))
        }
        while let first = held.first, first.at <= due {
            writer.secondary(first.frame)
            held.removeFirst()
        }
        while audio, Double(audioFrames) / 44100 < Double(frame + 1) / 30 {
            if let ab = toneBuffer(firstFrame: audioFrames, frames: 1024, epoch: start) {
                writer.audio(ab)
            }
            audioFrames += 1024
        }
    }
    for h in held {
        // no faster than an encoder that is behind would deliver them
        try await Task.sleep(nanoseconds: 12_000_000)
        writer.secondary(h.frame)
    }
    await writer.finish()
    let m = try await engine.close()
    for f in feeds {
        f.stop()
    }

    var info = CaptureInfo(deviceModel: DeviceInfo.machine)
    info.frame = .init(width: writer.width, height: writer.height, fps: 30, codec: writer.codec.rawValue)
    info.ptsToWallMs = clock.offsetMs
    info.extra.app = "alethes-ui-smoke/0.1"
    info.extra.audio = audio
    info.extra.firstVideoPtsSeconds = writer.firstPTS
    info.extra.firstVideoWallMs = writer.firstPTS.map { clock.unixMs(hostSeconds: $0) }
    info.extra.notes = ["synthetic frames, no camera"]
    try info.save(dir: out)

    print("writer: \(writer.width)x\(writer.height) \(writer.codec.rawValue), first PTS \(writer.firstPTS ?? -1) s, dropped \(writer.droppedFrames), error \(writer.lastError ?? "none")")
    for s in sink.log {
        print("  \(s)")
    }
    print("wrote \(out.path) (\(m.commits.count) commits, \(m.receipts.count) receipts)")
    let report = Verifier.verify(m, partsDir: out.appendingPathComponent("parts"), policy: Policy(trusted: clients.map(\.key), minWitnesses: clients.count))
    print(report.text)

    if let movie = VideoAssembler.assemble(bundle: out, manifest: m) {
        let asset = AVURLAsset(url: movie)
        let duration = try await asset.load(.duration).seconds
        let tracks = try await asset.loadTracks(withMediaType: .video)
        let size = try await tracks.first?.load(.naturalSize) ?? .zero
        let range = try await tracks.first?.load(.timeRange)
        let sound = try await asset.loadTracks(withMediaType: .audio)
        if audio {
            let d = try await sound.first?.load(.timeRange).duration.seconds ?? 0
            print(String(format: "audio tracks: %d, %.2f s", sound.count, d))
            if sound.isEmpty { exit(1) }
        }
        print(String(format: "playable: %@, %.2f s, %dx%d, track starts at %.3f s", movie.lastPathComponent, duration, Int(size.width), Int(size.height), range?.start.seconds ?? -1))
    } else {
        print("playable: could not assemble a movie")
    }
    var failed = try await checkCuts(bundle: out, manifest: m, writer: writer, frames: seconds * 30, seg: seg)
    if back {
        failed += try await checkSecondCamera(bundle: out, manifest: m, sink: sink, writer: writer, seconds: seconds, lag: backLag, seg: seg)
    }
    if failed > 0 {
        exit(1)
    }
    if !report.ok {
        exit(1)
    }
}

// Decodes every frame of one file with AVAssetReader; nil if it cannot be opened on its own.
func decodeFrames(_ url: URL) async -> (frames: Int, width: Int, height: Int, first: Double, last: Double)? {
    let asset = AVURLAsset(url: url)
    guard let track = try? await asset.loadTracks(withMediaType: .video).first, let reader = try? AVAssetReader(asset: asset) else { return nil }
    let output = AVAssetReaderTrackOutput(track: track, outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
    reader.add(output)
    guard reader.startReading() else { return nil }
    var n = 0, w = 0, h = 0
    var first = Double.infinity, last = -Double.infinity
    while let sb = output.copyNextSampleBuffer() {
        guard let pb = CMSampleBufferGetImageBuffer(sb) else { continue }
        n += 1
        w = CVPixelBufferGetWidth(pb)
        h = CVPixelBufferGetHeight(pb)
        let t = CMSampleBufferGetPresentationTimeStamp(sb).seconds
        first = min(first, t)
        last = max(last, t)
    }
    return reader.status == .completed && n > 0 ? (n, w, h, first, last) : nil
}

// Every first-camera segment must stand on a keyframe of its own and hold exactly its share
// of the frames: the init segment plus one segment, alone in a file, decodes in full.
func checkCuts(bundle: URL, manifest m: Manifest, writer: CaptureRecorder, frames: Int, seg: Double) async throws -> Int {
    var failures = 0
    func expect(_ ok: Bool, _ what: String) {
        print("  \(ok ? "ok  " : "FAIL") \(what)")
        if !ok { failures += 1 }
    }
    let zoomed = CaptureInfo.Camera.changes([(9.0, 2590), (9.9, 2587.123), (11.5, 2597.89), (12.0, 2600)], from: 10) ?? []
    expect(zoomed == [[0, 2587.12], [1.5, 2597.89], [2, 2600]] && CaptureInfo.Camera.changes([], from: 10) == nil, "the focal length is told from the first frame on: \(zoomed)")
    let parts = m.commits.flatMap(\.body.parts)
    let dir = bundle.appendingPathComponent("parts")
    guard let initName = parts.first(where: { $0.kind == Proto.partInit }).flatMap({ m.parts[$0.hash.hex] }) else {
        expect(false, "no init segment")
        return failures
    }
    let head = try Data(contentsOf: dir.appendingPathComponent(initName))
    let probe = bundle.appendingPathComponent("probe.mp4")
    defer { try? FileManager.default.removeItem(at: probe) }
    var counts = [Int]()
    var alone = 0
    for p in parts where p.kind == Proto.partVideo {
        guard let name = m.parts[p.hash.hex] else { continue }
        try (head + Data(contentsOf: dir.appendingPathComponent(name))).write(to: probe)
        if let d = await decodeFrames(probe) {
            alone += 1
            counts.append(d.frames)
        } else {
            counts.append(0)
        }
    }
    let per = Int((seg * 30).rounded())
    // sound runs a little past the last picture, so the last segment or two may hold no frames
    let video = counts.filter { $0 > 0 }
    let full = video.dropLast().allSatisfy { $0 <= per } && video.dropLast().reduce(0) { $0 + per - $1 } <= writer.droppedFrames
    // an encoder still starting on a busy Mac may turn one frame away; none may go missing uncounted
    expect(alone == video.count && full && video.reduce(0, +) + writer.droppedFrames == frames && writer.droppedFrames <= 1, "first camera cut every \(Int(seg * 1000)) ms on a keyframe: \(video.count) segments decode on their own with \(per) frames each (last \(video.last ?? 0)), \(video.reduce(0, +)) of \(frames) frames, \(writer.droppedFrames) dropped")
    return failures
}

func checkSecondCamera(bundle: URL, manifest m: Manifest, sink: SegmentSink, writer: CaptureRecorder, seconds: Int, lag: Double, seg: Double) async throws -> Int {
    var failures = 0
    let cuts = Int((Double(seconds) / seg).rounded(.down))
    func expect(_ ok: Bool, _ what: String) {
        print("  \(ok ? "ok  " : "FAIL") \(what)")
        if !ok { failures += 1 }
    }
    let st = sink.secondary
    let kinds = m.commits.map { c in c.body.parts.map(\.kind) }
    let second = m.commits.flatMap { c in c.body.parts.filter { $0.kind == Proto.partVideo2 }.map { (c.body.index, $0) } }
    let first = m.commits.flatMap(\.body.parts).filter { $0.kind == Proto.partVideo }
    print("second camera: \(writer.secondaryWidth)x\(writer.secondaryHeight), \(st.fragments) fragments, \(st.committed) committed, \(st.late) late; parts by commit \(kinds.map { $0.map(String.init).joined() }.joined(separator: " "))")
    // nothing emitted is left on disk uncommitted, and no commit waited for the second camera
    let onDisk = (try? FileManager.default.contentsOfDirectory(atPath: bundle.appendingPathComponent("parts").path).filter { $0.hasPrefix("back_") }.count) ?? -1
    expect(st.fragments == st.committed && second.count == st.committed && onDisk == st.committed && st.fragments >= cuts, "every second-camera fragment is committed: \(st.fragments) emitted, \(second.count) in commits, \(onDisk) files")
    expect(m.commits.filter { c in c.body.parts.contains { $0.kind == Proto.partVideo } }.count == first.count && first.count >= cuts, "every cut has its first-camera part: \(first.count)")
    if lag > 0 {
        expect(st.late > 0 && kinds.contains { $0.filter { $0 == Proto.partVideo2 }.count == 0 && $0.contains(Proto.partVideo) }, "a slow second camera never holds a commit back: \(st.late) fragments went into a later commit")
    } else {
        expect(st.late == 0 && kinds.dropLast().allSatisfy { $0.filter { $0 == Proto.partVideo2 }.count == 1 }, "in step, every second-camera fragment rides in its own commit (\(st.late) late)")
    }
    // both cameras cut at the same boundaries, counted from the first camera's first frame
    var worst = 0.0
    var frames = 0
    var opened = 0
    let lead = writer.secondaryLeadSeconds
    let origin = writer.firstPTS ?? 0
    let phase = (writer.secondaryFirstPTS ?? 0) - origin
    // a fragment's first frame is the first one at or after its boundary, which runs `lead` ahead
    for (i, start) in st.starts.enumerated() where i > 0 {
        let n = ((Double(i) * seg - lead - phase) * 30 - 1e-6).rounded(.up)
        worst = max(worst, abs(start - (origin + phase + n / 30)))
    }
    for (i, (_, p)) in second.enumerated() {
        guard let name = m.parts[p.hash.hex] else { continue }
        let url = bundle.appendingPathComponent("parts").appendingPathComponent(name)
        let data = try Data(contentsOf: url)
        let boxes = MP4.topLevelBoxes(data)
        guard boxes.first == "ftyp", boxes.contains("moov"), boxes.contains("moof"), boxes.contains("mdat"), let d = await decodeFrames(url) else {
            expect(false, "\(name) cannot be opened on its own (boxes \(boxes))")
            continue
        }
        opened += 1
        frames += d.frames
        if i == second.count / 2 {
            print("  middle part \(name) alone: boxes \(boxes.joined(separator: " ")), \(d.frames) frames decoded, \(d.width)x\(d.height), its own clock \(String(format: "%.3f..%.3f", d.first, d.last)) s")
        }
    }
    expect(opened == second.count && frames >= seconds * 30 - 2 && writer.secondaryDroppedFrames == 0, "each of the \(second.count) second-camera parts opens and decodes on its own: \(frames) frames in all")
    expect(worst < 0.002 && abs(phase - 1.0 / 60) < 0.001 && st.starts.count == second.count, "second-camera fragments start on the frame at the shared boundary less the \(Int(lead * 1000)) ms lead, to within \(String(format: "%.1f", worst * 1000)) ms; the two streams are \(String(format: "%.1f", phase * 1000)) ms out of phase")
    if let movie = VideoAssembler.assembleSecondary(bundle: bundle, manifest: m), let d = await decodeFrames(movie) {
        let boxes = MP4.topLevelBoxes(try Data(contentsOf: movie))
        expect(boxes.filter { $0 == "moov" }.count == 1 && boxes.filter { $0 == "moof" }.count == second.count && d.frames == frames, "\(movie.lastPathComponent): one init, \(second.count) fragments, \(d.frames) frames, \(String(format: "%.2f", d.last - d.first + 1.0 / 30)) s")
    } else {
        expect(false, "the second camera's parts do not join into a playable file")
    }
    return failures
}
