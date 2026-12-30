import Foundation
import os

// What to put on screen from the moment a slot starts until the next one does.
public struct Drawing: Sendable {
    public let slot: UInt64
    public let upperRGB: [UInt8]
    public let lowerRGB: [UInt8]
    public let torchLevel: Double
    // texts as displayed; the lower one is nil during slot 0 unless it is held
    public let upperQR: String?
    public let lowerQR: String?
    // the symbol that shows the slot's own text: 0 upper, 1 lower
    public let changedSymbol: UInt8
    // false while no notary is live: the pattern is still chained, but not dated
    public let anchored: Bool
    // what the person is asked to do from this slot on, a place in `Pattern.actions`; nil if nothing changes
    public let action: Int?
    // the slot's own seed, and that of the slot whose colours it holds
    let seed: Hash32
    let colourSeed: Hash32

    // what the slot's sound is made from
    public var soundSeed: [UInt8] { seed.bytes }

    public var name: Hash32 { seed }

    // For a projector. Worked out only when asked for: most prepared slots are replaced before they are shown.
    public func field() -> Field { Field(seed: seed, colourSeed: colourSeed) }
}

// One frame's way through the recorder, in seconds on the host clock.
public struct FrameTrace: Sendable {
    public let commit: UInt64
    public let camera: Camera
    public let pts: Double
    public let bytes: Int
    public let submitted: Double
    public let encoded: Double
    public var hashed = 0.0
    public var queued = 0.0
    // by notary, in the order they were given
    public var sent: [Double?]
    public var receipted: [Double?]
    public let slots: Int
}

public struct SessionSummary: Sendable {
    public var directory: URL
    public var session: Hash32
    public var commits = 0
    public var slots = 0
    // refreshes at which a slot was due but its pattern was not ready
    public var missedSlots = 0
    // slots that started at least half a slot later than they should have
    public var lateSlots = 0
    public var unanchoredSlots = 0
    // session blocks without a receipt, by notary URL
    public var unreceipted: [String: Int] = [:]
    public var notes: [String] = []
    public var traces: [FrameTrace] = []
    // commits that carry motion only, sent between frames
    public var motionCommits = 0
    // seconds from the oldest sample of such a commit to its last receipt
    public var motionLatency: [Double] = []
}

// The recorder. Each clock runs alone:
//   slotDue        display callback; takes a pattern prepared beforehand
//   frameEncoded   encoder callback; only queues
//   chain queue    slot ids, next pattern, commits; microseconds per event
//   hash queues    one per camera, so a large frame never delays a pattern
//   notary links   their own queues for sending and for receiving
// Nothing on the first two ever waits for the others; `close` is the only call that waits.
public final class FastSession: @unchecked Sendable {
    public struct Config: Sendable {
        public var mode = Proto.modeUndeclared
        public var emitters = Proto.emitScreen | Proto.emitQR
        public var slotMs: UInt32 = 33
        // how often a commit is sent: the primary camera's frame interval
        public var segmentMs: UInt32 = 33
        public var device = "alethes-fast"
        public var notaries: [NotaryEndpoint]
        public var directory: URL
        // a notary silent for this long is left out of new slots
        public var staleAfterMs: UInt64 = 2500
        public var maxReceiptAgeMs: UInt64 = 1000
        // Motion older than this is committed between frames instead of waiting for the next one;
        // 0 sends it only with frames. Every such commit costs a signature and two receipts.
        public var imuBatchMs = 20.0
        // Notaries that have to sign from the first block on, as far as that many are given. An examiner
        // that wants two rejects the whole recording if the second one joins after the opening.
        public var minNotaries = 2
        // fetch drand and Arbitrum block hashes directly
        public var ownBeacons = true

        public init(notaries: [NotaryEndpoint], directory: URL) {
            self.notaries = notaries
            self.directory = directory
        }
    }

    public let config: Config
    public let timeline = Timeline()
    public private(set) var id = Hash32.zero
    public var publicKey: Hash32 { key.publicKey }

    private let key = Keypair()
    private let chain = DispatchQueue(label: "alethes.fast.chain", qos: .userInteractive)
    private let hashing = Camera.allCases.map { DispatchQueue(label: "alethes.fast.hash.\($0)", qos: .userInteractive) }
    private let disk = DispatchQueue(label: "alethes.fast.disk", qos: .utility)
    private var links: [NotaryLink] = []
    private var beacons: BeaconFetcher?

    // MARK: the display's side, under one short lock

    private struct Prepared {
        let seq: UInt64
        let mixed: [Link]
        let own: Pattern
        let drawing: Drawing
        let changesUpper: Bool
        let changesLower: Bool
    }
    private struct Gate {
        var prepared: Prepared?
        // slots handed out so far, which is the number of the next one
        var taken: UInt64 = 0
        var last: Double?
        var upperSince = -Double.infinity
        var lowerSince = -Double.infinity
        var missed = 0
        var late = 0
        var closed = false
    }
    private let gate = OSAllocatedUnfairLock(initialState: Gate())
    // told of every pattern as soon as it is worked out, so that drawing it need not wait until it is due; must not block
    // In an object: a bare closure kept in the lock gains a wrapper at every reading, until the stack is full.
    private final class Told: Sendable {
        let of: @Sendable (Drawing) -> Void
        init(_ of: @escaping @Sendable (Drawing) -> Void) { self.of = of }
    }
    private let onPrepared = OSAllocatedUnfairLock<Told?>(initialState: nil)
    private let imu = OSAllocatedUnfairLock(initialState: [IMUSample]())
    private let infos = OSAllocatedUnfairLock(initialState: [Data]())

    // MARK: the chain's side, confined to `chain`

    private struct NotaryState {
        struct Tick {
            let id: Hash32
            let seq: UInt64
            let timeMs: UInt64
            let heard: Double
        }
        var tick: Tick?
        // the newest tick that a receipt held at the time was recent for
        var datedTick: Tick?
        typealias Held = (order: Int, id: Hash32, entry: Hash32, at: Double, timeMs: UInt64)
        var receipt: Held?
        // Receipts naming a tick that is not published yet. They are mixed in only once it is: a
        // notary that crashes before publishing never will, and no verifier could check the slot.
        var early: [(tick: Hash32, held: Held)] = []
        var answered = Set<Hash32>()
        // blocks receipted a second time, after the notary lost the first receipt
        var reissued = 0

        // The tick for a slot starting now. A notary that just came back ticks before it has
        // receipted anything new, and that pair would not count as recent: until it has, the tick
        // before the outage stays in use, which widens the measured window but keeps it a true one.
        func usable(now: Double, staleAfterMs: UInt64) -> Hash32? {
            for t in [datedTick, tick] { if let t, (now - t.heard) * 1000 < Double(staleAfterMs) { return t.id } }
            return nil
        }

        mutating func hold(_ r: Held) {
            if receipt.map({ $0.order <= r.order }) ?? true { receipt = r }
        }

        mutating func pair(maxAgeMs: UInt64) {
            if let tick, let receipt, tick.timeMs <= receipt.timeMs + maxAgeMs { datedTick = tick }
        }
    }
    private var notaries: [NotaryState] = []
    private var newestBeacon: [String: (seq: UInt64, id: Hash32)] = [:]
    private var beaconStore: [Hash32: Block] = [:]
    private var tickStore: [Hash32: Signed] = [:]
    private var tickAge: [Hash32] = []
    private var wantedTicks = Set<Hash32>()
    private var receipts: [Signed] = []
    private var receiptIds = Set<Hash32>()
    private var blocks: [Signed] = []
    private var order: [Hash32: Int] = [:]
    private var slots: [Signed] = []
    private var starts: [Double] = []
    // slots before this index are linked by a commit
    private var linkedSlots = 0
    private var prevSeed = Hash32.zero
    private var held: (upper: Pattern, lower: Pattern)?
    private var lastQR: String?, heldText: String?
    private var files: [String: String] = [:]
    private var traces: [FrameTrace] = []
    // position in `traces` by commit seq: motion commits have none
    private var traceAt: [Int: Int] = [:]
    private var motion: [Int: (oldest: Double, waiting: Int)] = [:]
    private var motionLatency: [Double] = []
    private var motionCommits = 0
    private var filming = false
    private var refusals: [Int: (count: Int, first: String)] = [:]
    private var isClosed = false

    // seconds the rest are waited for once enough notaries have answered
    private static let grace = 0.5
    // ticks kept beyond those something links, for receipts still on their way
    private static let sparedTicks = 4000
    // seconds to look for ticks that were missed, and how many are asked for at once
    private static let fetchFor = 5.0
    private static let fetchRun: UInt64 = 200

    private init(_ config: Config) {
        self.config = config
    }

    // MARK: open

    // Returns once `minNotaries` have receipted the open block, and throws if they do not. Any beyond
    // that are kept and catch up on their own later, if their key is known.
    public static func open(_ config: Config, patience: Double = 6) async throws -> FastSession {
        guard !config.notaries.isEmpty else { throw ProtoError("at least one notary is required") }
        try FileManager.default.createDirectory(at: config.directory.appendingPathComponent("parts"), withIntermediateDirectories: true)
        let s = FastSession(config)
        do {
            try await s.start(patience: patience)
        } catch {
            s.stopSources()
            throw error
        }
        return s
    }

    private func start(patience: Double) async throws {
        let keys = await withTaskGroup(of: (Int, Hash32?).self) { group in
            for (i, e) in config.notaries.enumerated() {
                group.addTask {
                    if let k = e.key { return (i, k) }
                    return (i, try? await HTTP.key(e))
                }
            }
            return await group.reduce(into: [Int: Hash32]()) { $0[$1.0] = $1.1 }
        }
        // without its key nothing a notary says can be checked, so it cannot take part
        let usable = config.notaries.enumerated().compactMap { i, e in keys[i].map { (e, $0) } }
        guard !usable.isEmpty else { throw ProtoError("no notary could be reached") }
        links = usable.enumerated().map { i, use in
            NotaryLink(endpoint: use.0, key: use.1, events: .init(
                tick: { [weak self] t, b in self?.chain.async { self?.tick(i, t, b) } },
                receipt: { [weak self] r, entry, at in self?.chain.async { self?.receipt(i, r, entry, at) } },
                sent: { [weak self] id, at in self?.chain.async { self?.sent(i, id, at) } },
                refused: { [weak self] id, why in self?.chain.async { self?.refused(i, id, why) } },
                connected: { _ in }))
        }
        notaries = Array(repeating: NotaryState(), count: links.count)
        links.forEach { $0.start() }
        if config.ownBeacons {
            beacons = BeaconFetcher { [weak self] b in self?.chain.async { self?.beacon(b) } }
        }
        let deadline = Timeline.now + patience
        let needed = min(max(1, config.minNotaries), config.notaries.count)
        guard links.count >= needed else { throw ProtoError(silent(needed) { _ in true }) }
        try await wait(until: deadline) { [self] in notaries.filter { $0.tick != nil }.count >= needed }
        try await wait(until: min(deadline, Timeline.now + Self.grace)) { [self] in notaries.allSatisfy { $0.tick != nil } }
        try chain.sync { guard notaries.filter({ $0.tick != nil }).count >= needed else { throw ProtoError(silent(needed) { notaries[$0].tick != nil }) } }
        try chain.sync {
            let ticks = notaries.compactMap { $0.tick?.id }
            guard !ticks.isEmpty else { throw ProtoError("no notary delivered a tick") }
            let open = Block.open(author: key.publicKey, timeMs: nowMs(), ticks: ticks, data: OpenData(
                version: Proto.sessionVersion, mode: config.mode, emitters: config.emitters, slotMs: config.slotMs, segmentMs: config.segmentMs,
                nonce: .random(), device: config.device))
            wantedTicks.formUnion(ticks)
            append(open)
            id = blocks[0].id
            prevSeed = id
        }
        // its own time: a slow first tick must not leave none for the answer
        try await wait(until: Timeline.now + patience) { [self] in notaries.filter { $0.receipt != nil }.count >= needed }
        try await wait(until: Timeline.now + Self.grace) { [self] in notaries.allSatisfy { $0.receipt != nil } }
        try chain.sync {
            guard notaries.filter({ $0.receipt != nil }).count >= needed else {
                throw ProtoError(refusals.values.first.map { "a notary refused the session: \($0.first)" } ?? silent(needed) { notaries[$0].receipt != nil })
            }
            prepare()
        }
    }

    // which notaries are missing, for the person who wanted to record
    private func silent(_ needed: Int, _ answered: (Int) -> Bool) -> String {
        let heard = Set(links.indices.filter(answered).map { links[$0].endpoint.url })
        let missing = config.notaries.map(\.url).filter { !heard.contains($0) }.map(\.absoluteString).joined(separator: ", ")
        return "\(missing) did not answer in time, and \(needed == 1 ? "a notary has" : "\(needed) notaries have") to sign from the start"
    }

    private func wait(until deadline: Double, _ done: @escaping @Sendable () -> Bool) async throws {
        while !(await onChain(done)), Timeline.now < deadline { try await Task.sleep(for: .milliseconds(2)) }
    }

    private func onChain<T: Sendable>(_ body: @escaping @Sendable () -> T) async -> T {
        await withCheckedContinuation { c in chain.async { c.resume(returning: body()) } }
    }

    public func whenPrepared(_ f: (@Sendable (Drawing) -> Void)?) {
        let told = f.map(Told.init)
        onPrepared.withLock { $0 = told }
    }

    // MARK: display callback

    // Call on every display refresh with the time that refresh reaches the glass
    // (`CADisplayLink.targetTimestamp`, seconds on the host clock, the clock of `frameEncoded`'s
    // pts). Returns what to draw when a new slot starts, nil to leave the screen alone.
    public func slotDue(at t: Double) -> Drawing? {
        let slot = Double(config.slotMs) / 1000
        let taken = gate.withLock { g -> Prepared? in
            if g.closed { return nil }
            // half a millisecond forgives the jitter of refresh timestamps
            if let last = g.last, t - last < slot - 0.0005 { return nil }
            guard let p = g.prepared else {
                g.missed += g.last == nil ? 0 : 1
                return nil
            }
            // no light may change faster than FLASH_MS, whatever the refresh rate does to slots
            let hold = Double(Pattern.flashMs) / 1000 - 0.0005
            if p.changesUpper, t - g.upperSince < hold { return nil }
            if p.changesLower, t - g.lowerSince < hold { return nil }
            if let last = g.last, t - last > slot * 1.5 { g.late += 1 }
            if p.changesUpper { g.upperSince = t }
            // the lower half's first colour lasts half an epoch by rule, so slot 0 starts no hold for it
            if p.changesLower, p.seq > 0 { g.lowerSince = t }
            g.last = t
            g.taken += 1
            g.prepared = nil
            return p
        }
        guard let taken else { return nil }
        chain.async { [self] in slotStarted(taken, at: t) }
        return taken.drawing
    }

    private func slotStarted(_ p: Prepared, at t: Double) {
        let slot = Signed(.slot(author: key.publicKey, seq: p.seq, timeMs: timeline.wallMs(t), prev: slots.last?.id ?? id, mixed: p.mixed))
        slots.append(slot)
        starts.append(t)
        for l in p.mixed {
            if l.rel == Rel.tick { wantedTicks.insert(l.id) }
        }
        prevSeed = p.own.seed
        held = (p.changesUpper ? p.own : held!.upper, p.changesLower ? p.own : held!.lower)
        lastQR = p.own.qr
        // only from a pattern that was shown: most prepared ones never are
        if p.changesLower { heldText = p.drawing.lowerQR }
        prepare()
    }

    // Rebuilds the next slot's pattern from the newest state. A slot's time is not part of its
    // seed, so all of this can happen before the slot starts.
    private func prepare() {
        let held = notaries.compactMap(\.receipt)
        guard !held.isEmpty else { return }
        let now = Timeline.now
        let seq = UInt64(slots.count)
        var mixed = [Link]()
        for n in notaries {
            if let t = n.usable(now: now, staleAfterMs: config.staleAfterMs) { mixed.append(Link(Rel.tick, t)) }
        }
        let anchored = !mixed.isEmpty
        let fresh = held.contains { (now - $0.at) * 1000 <= Double(config.maxReceiptAgeMs) }
        mixed += held.map { Link(Rel.receipt, $0.id) }
        // with every notary gone nobody can sign for the newest block, so it is named as it is:
        // patterns keep depending on what was just filmed
        let receipted = held.max { $0.order < $1.order }!.entry
        mixed.append(Link(Rel.latest, anchored || fresh ? receipted : blocks.last!.id))
        mixed += newestBeacon.values.map { Link(Rel.beacon, $0.id) }
        mixed.sort { ($0.rel, $0.id) < ($1.rel, $1.id) }

        let own = Pattern(session: id, seq: seq, seed: Pattern.seed(prev: prevSeed, seq: seq, mixed: mixed))
        let changesUpper = Pattern.epoch(seq, slotMs: config.slotMs) == seq
        let changesLower = Pattern.epoch2(seq, slotMs: config.slotMs) == seq
        let shown = own.shown(upper: changesUpper ? own : self.held!.upper, lower: changesLower ? own : self.held!.lower)
        let steady = config.emitters & Proto.emitSteady != 0
        let drawing = Drawing(
            slot: seq, upperRGB: shown.upperRGB, lowerRGB: shown.lowerRGB, torchLevel: shown.torchLevel,
            upperQR: steady || own.symbol == 0 ? own.qr : lastQR,
            lowerQR: steady ? (changesLower ? Pattern.heldText(session: id, seq: seq, seed: own.seed) : heldText) : own.symbol == 1 ? own.qr : lastQR,
            changedSymbol: steady ? 0 : own.symbol, anchored: anchored,
            action: config.emitters & Proto.emitActions != 0 && Pattern.asks(seq, slotMs: config.slotMs) ? Pattern.action(own.seed) : nil,
            seed: own.seed, colourSeed: changesUpper ? own.seed : self.held!.upper.seed)
        let p = Prepared(seq: seq, mixed: mixed, own: own, drawing: drawing, changesUpper: changesUpper, changesLower: changesLower)
        // a slot taken a moment ago may still be queued behind this call: its number is spent
        gate.withLock { if $0.taken == seq { $0.prepared = p } }
        onPrepared.withLock { $0 }?.of(drawing)
    }

    // MARK: encoder callback

    public func frameEncoded(_ f: EncodedFrame) {
        hashing[f.camera.rawValue].async { [self] in
            let raw = Link(f.camera.videoRel, H(f.bytes), len: UInt64(f.bytes.count))
            let head = f.initSegment.map { Link(f.camera.initRel, H($0), len: UInt64($0.count)) }
            let hashed = Timeline.now
            chain.async { [self] in commit(f, raw, head, hashed: hashed) }
        }
    }

    // For an encoder other than `CameraEncoder`: `bytes` must be one moof+mdat, `initSegment` goes
    // with a camera's first frame, `pts` is seconds on the host clock.
    public func frameEncoded(bytes: Data, pts: Double, camera: Camera, duration: Double = 1.0 / 30, initSegment: Data? = nil) {
        timeline.start(at: pts)
        let now = Timeline.now
        frameEncoded(EncodedFrame(camera: camera, pts: pts, duration: duration, initSegment: initSegment, bytes: bytes,
                                  isKey: initSegment != nil, submittedAt: now, encodedAt: now))
    }

    // Any thread, any batch size, in time order.
    public func imuSamples(_ samples: [IMUSample]) {
        let oldest = imu.withLock { s -> Double? in
            s += samples
            return s.first?.t
        }
        guard config.imuBatchMs > 0, let oldest, let newest = samples.last?.t,
              // the sample now arriving stands for one more period, so a batch closes on time, not one late
              (newest - oldest) * 1000 >= config.imuBatchMs - 10.5 else { return }
        chain.async { [self] in commitMotion() }
    }

    // Sound, place and air pressure (`InfoBlock`): any thread. Goes into the next commit with a primary frame.
    public func info(_ blocks: [Data]) {
        infos.withLock { $0 += blocks }
    }

    private func takeInfos(_ seq: Int) -> [(link: Link, name: String, data: Data)] {
        let all = infos.withLock { i -> [Data] in
            defer { i.removeAll() }
            return i
        }
        return all.enumerated().map { k, d in (Link(Rel.info, H(d), len: UInt64(d.count)), String(format: "info_%06d_%d.bin", seq, k), d) }
    }

    // What came in after the last frame.
    private func commitInfos() {
        guard filming else { return }
        let seq = blocks.count, parts = takeInfos(seq)
        guard !parts.isEmpty else { return }
        for p in parts { files[p.link.id.hex] = p.name }
        let now = nowMs()
        append(.commit(author: key.publicKey, seq: UInt64(seq), timeMs: now, prev: blocks.last!.id, session: id, slots: [], raw: parts.map(\.link), tStartMs: now))
        store(parts.map { ($0.name, $0.data) })
    }

    private func takeMotion(from origin: Double) -> [IMUSample] {
        imu.withLock { s in
            defer { s.removeAll(keepingCapacity: true) }
            return s
        }.filter { $0.t >= origin }
    }

    // The film's first commit has to be the one with its first frame: its time is the file's zero.
    private func commitMotion() {
        guard !isClosed, filming, let origin = timeline.origin else { return }
        let samples = takeMotion(from: origin)
        guard let first = samples.first else { return }
        let seq = blocks.count
        let data = IMUSample.part(samples, origin: origin)
        let link = Link(Rel.imu, H(data), len: UInt64(data.count))
        let name = String(format: "imu_%06d.bin", seq)
        files[link.id.hex] = name
        let start = timeline.wallMs(first.t)
        append(.commit(
            author: key.publicKey, seq: UInt64(seq), timeMs: max(start, timeline.wallMs(Timeline.now)),
            prev: blocks.last!.id, session: id, slots: [], raw: [link], tStartMs: start))
        motionCommits += 1
        motion[seq] = (first.t, links.count)
        store([(name, data)])
    }

    private func store(_ parts: [(String, Data)]) {
        let directory = config.directory.appendingPathComponent("parts")
        disk.async { [self] in
            for (name, data) in parts {
                do { try data.write(to: directory.appendingPathComponent(name)) } catch { diskError = "\(name): \(error.localizedDescription)" }
            }
        }
    }

    private func commit(_ f: EncodedFrame, _ video: Link, _ head: Link?, hashed: Double) {
        guard !isClosed else { return }
        let seq = UInt64(blocks.count)
        var raw = [video]
        var write: [(String, Data)] = []
        func part(_ link: Link, _ name: String, _ data: Data) {
            files[link.id.hex] = name
            write.append((name, data))
        }
        let number = String(format: "%06d", Int(seq))
        part(video, (f.camera == .primary ? "seg_" : "seg2_") + number + ".m4s", f.bytes)
        if let head, let data = f.initSegment {
            raw.append(head)
            part(head, f.camera == .primary ? "init.mp4" : "init2.mp4", data)
        }
        var linked = linkedSlots..<linkedSlots
        if f.camera == .primary {
            // only slots that were on screen when this frame was taken: its pixels must show them
            var end = linkedSlots
            while end < slots.count, starts[end] <= f.pts { end += 1 }
            linked = linkedSlots..<end
            linkedSlots = end
            let origin = timeline.origin ?? f.pts
            let samples = takeMotion(from: origin)
            filming = true
            if !samples.isEmpty {
                let data = IMUSample.part(samples, origin: origin)
                let link = Link(Rel.imu, H(data), len: UInt64(data.count))
                raw.append(link)
                part(link, "imu_" + number + ".bin", data)
            }
            for p in takeInfos(Int(seq)) {
                raw.append(p.link)
                part(p.link, p.name, p.data)
            }
        }
        let start = timeline.wallMs(f.pts)
        let block = Block.commit(
            author: key.publicKey, seq: seq, timeMs: max(start, timeline.wallMs(Timeline.now)),
            prev: blocks.last!.id, session: id, slots: slots[linked].map(\.id), raw: raw, tStartMs: start)
        append(block)
        traceAt[Int(seq)] = traces.count
        traces.append(FrameTrace(
            commit: seq, camera: f.camera, pts: f.pts, bytes: f.bytes.count, submitted: f.submittedAt, encoded: f.encodedAt,
            hashed: hashed, queued: Timeline.now, sent: Array(repeating: nil, count: links.count),
            receipted: Array(repeating: nil, count: links.count), slots: linked.count))
        store(write)
    }

    // confined to `disk`
    private var diskError: String?

    // Returns what the notaries were told of it by.
    @discardableResult private func append(_ block: Block) -> Hash32 {
        let (s, entry) = Signed.telling(block, with: key)
        order[entry.id] = blocks.count
        blocks.append(s)
        let text = entry.json
        for l in links { l.send(entry, text) }
        return entry.id
    }

    // MARK: what arrives

    private func tick(_ n: Int, _ t: Signed, _ announced: [Signed]) {
        for b in announced { beaconStore[b.id] = b.block }
        // Two lines bring them, so one can come twice, or after a later one: a receipt may still name it.
        guard tickStore[t.id] == nil else { return }
        let newest = notaries[n].tick.map { $0.seq < t.block.seq } ?? true
        if newest { notaries[n].tick = .init(id: t.id, seq: t.block.seq, timeMs: t.block.timeMs, heard: Timeline.now) }
        for e in notaries[n].early where e.tick == t.id { notaries[n].hold(e.held) }
        notaries[n].early.removeAll { $0.tick == t.id }
        notaries[n].pair(maxAgeMs: config.maxReceiptAgeMs)
        tickStore[t.id] = t
        tickAge.append(t.id)
        if tickAge.count > 2 * Self.sparedTicks {
            for old in tickAge.prefix(Self.sparedTicks) where !wantedTicks.contains(old) { tickStore[old] = nil }
            tickAge.removeFirst(Self.sparedTicks)
        }
        if newest { prepare() }
    }

    private func receipt(_ n: Int, _ r: Signed, _ entry: Hash32, _ at: Double) {
        guard let at0 = order[entry], receiptIds.insert(r.id).inserted else { return }
        receipts.append(r)
        let tick = r.block.link(Rel.tick)!
        wantedTicks.insert(tick)
        if !notaries[n].answered.insert(entry).inserted { notaries[n].reissued += 1 }
        if let i = traceAt[at0], traces[i].receipted[n] == nil { traces[i].receipted[n] = at }
        if let m = motion[at0] {
            motion[at0] = m.waiting > 1 ? (m.oldest, m.waiting - 1) : nil
            if m.waiting == 1 { motionLatency.append(at - m.oldest) }
        }
        let held: NotaryState.Held = (at0, r.id, blocks[at0].id, at, r.block.timeMs)
        if tickStore[tick] != nil { notaries[n].hold(held) } else { notaries[n].early.append((tick, held)) }
        notaries[n].pair(maxAgeMs: config.maxReceiptAgeMs)
        prepare()
    }

    private func sent(_ n: Int, _ id: Hash32, _ at: Double) {
        if let i = order[id].flatMap({ traceAt[$0] }), traces[i].sent[n] == nil { traces[i].sent[n] = at }
    }

    private func refused(_ n: Int, _ id: Hash32, _ why: String) {
        refusals[n] = ((refusals[n]?.count ?? 0) + 1, refusals[n]?.first ?? "\(id.short): \(why)")
    }

    private func beacon(_ b: Block) {
        guard let d = b.beaconData, newestBeacon[d.source].map({ $0.seq < b.seq }) ?? true else { return }
        let id = b.id
        beaconStore[id] = b
        newestBeacon[d.source] = (b.seq, id)
        prepare()
    }

    // MARK: close

    private func stopSources() {
        links.forEach { $0.stop() }
        beacons?.stop()
    }

    // Finish the encoders first. Waits up to `patience` seconds for receipts still on their way, then writes the bundle; with every
    // notary gone it is still written, without the missing receipts. What there is after `drain` seconds is written before waiting on:
    // a notary with a stuck disk answers late, and by then the app may be gone.
    public func close(drain: Double = 3, patience: Double = 30, capture: [String: Any] = [:]) async throws -> SessionSummary {
        let info = try JSONSerialization.data(withJSONObject: capture.merging(captureInfo()) { $1 }, options: [.prettyPrinted, .sortedKeys])
        return try await close(drain: drain, patience: patience) { _ in info }
    }

    // `capture` makes capture.json from what is known of the recording once its last frame is hashed. It is signed as it is written,
    // so nothing may change the file afterwards.
    public func close(drain: Double = 3, patience: Double = 30, capture: @Sendable (SessionSummary) async throws -> Data) async throws -> SessionSummary {
        gate.withLock { $0.closed = true }
        for q in hashing { await withCheckedContinuation { c in q.async { c.resume() } } }
        // what the examiner is told about the cameras and the screen is signed with the rest
        let recorded = await onChain { [self] in counted(SessionSummary(directory: config.directory, session: id)) }
        let info: Data, untold: String?
        do {
            (info, untold) = (try await capture(recorded), nil)
        } catch {
            // a number that cannot be written down must not cost the recording
            info = try JSONSerialization.data(withJSONObject: captureInfo(), options: [.prettyPrinted, .sortedKeys])
            untold = "the cameras and the screen could not be described: \(error)"
        }
        self.info([Verifier.capturePart + info])
        let closeEntry: Hash32 = await onChain { [self] in
            commitInfos()
            isClosed = true
            // slots that went up after the last primary frame were never committed
            slots.removeLast(slots.count - linkedSlots)
            return append(.close(author: key.publicKey, seq: UInt64(blocks.count), timeMs: nowMs(), prev: blocks.last!.id, session: id))
        }
        let soon = Timeline.now + drain, last = Timeline.now + max(drain, patience)
        var kept = false
        while Timeline.now < last {
            var left = 0
            for l in links { left += await l.unsettled() }
            if left == 0 { break }
            if !kept, Timeline.now >= soon {
                try write(await onChain { [self] in manifest(closeEntry) }, info)
                kept = true
            }
            try await Task.sleep(for: .milliseconds(5))
        }
        var summary = SessionSummary(directory: config.directory, session: id)
        for l in links { summary.unreceipted[l.endpoint.url.absoluteString] = await l.unsettled() }
        let missing = await onChain { [self] in
            links.map { l in Dictionary(receipts.filter { $0.block.author == l.key && tickStore[$0.block.link(Rel.tick)!] == nil }.map { ($0.block.link(Rel.tick)!, $0.block.seq) }, uniquingKeysWith: { a, _ in a }) }
        }
        if missing.contains(where: { !$0.isEmpty }) {
            if !kept { try write(await onChain { [self] in manifest(closeEntry) }, info) }
            await withTaskGroup(of: Void.self) { g in
                for (l, m) in zip(links, missing) where !m.isEmpty { g.addTask { await self.fetchTicks(l, m) } }
            }
        }
        stopSources()

        let manifest: Manifest = await onChain { [self] in manifest(closeEntry) }
        let found: SessionSummary = await onChain { [self, summary] in
            var s = counted(summary)
            if manifest.head != blocks.last!.id { s.notes.append("no notary accepted the close") }
            s.notes += refusals.sorted { $0.key < $1.key }.map { "\(links[$0.key].endpoint.url): \($0.value.count) refused, first \($0.value.first)" }
            let lost = wantedTicks.filter { tickStore[$0] == nil }.count
            if lost > 0 { s.notes.append("\(lost) ticks were named but never published; receipts under them are left out") }
            for (n, l) in zip(notaries, links) where n.reissued > 0 {
                s.notes.append("\(l.endpoint.url) lost \(n.reissued) receipts it had given and issued new ones")
            }
            return s
        }
        summary = found
        if let untold { summary.notes.append(untold) }
        let failure: String? = await withCheckedContinuation { c in disk.async { [self] in c.resume(returning: diskError) } }
        if let failure { summary.notes.append("a part was not written: \(failure)") }
        try write(manifest, info)
        return summary
    }

    // On the chain queue. Slots that went up after the last primary frame are not part of the recording.
    private func counted(_ summary: SessionSummary) -> SessionSummary {
        var s = summary
        let shown = slots.prefix(linkedSlots)
        s.commits = traces.count + motionCommits
        s.motionCommits = motionCommits
        s.motionLatency = motionLatency
        s.slots = shown.count
        s.unanchoredSlots = shown.reduce(0) { $0 + ($1.block.link(Rel.tick) == nil ? 1 : 0) }
        s.traces = traces
        (s.missedSlots, s.lateSlots) = gate.withLock { ($0.missed, $0.late) }
        return s
    }

    private func write(_ m: Manifest, _ info: Data) throws {
        try m.save(to: config.directory)
        try info.write(to: config.directory.appendingPathComponent("capture.json"))
    }

    // The recording as far as it is confirmed now.
    private func manifest(_ closeEntry: Hash32) -> Manifest {
        let closed = receipts.contains { $0.block.link(Rel.entry) == closeEntry }
        let own = closed ? blocks : Array(blocks.dropLast())
        // a receipt under a tick that was never published proves nothing
        let good = receipts.filter { tickStore[$0.block.link(Rel.tick)!] != nil }
        // of the slots that are left: closing takes away those no frame shows
        var carried = Set(slots.flatMap { $0.block.links(Rel.beacon) })
        for t in wantedTicks.compactMap({ tickStore[$0] }) { carried.formUnion(t.block.links(Rel.beacon)) }
        // a timestamp service's answer is read against the tick it covers, so that tick comes too
        let covered = carried.compactMap { beaconStore[$0]?.link(Rel.tick) }.filter { tickStore[$0] != nil }
        let ticks = wantedTicks.union(covered).compactMap { tickStore[$0] }
        let all = own + slots + good + ticks + carried.compactMap { beaconStore[$0].map { Signed($0) } }
        return Manifest(head: own.last!.id, blocks: all, files: files)
    }

    // File time zero on both clocks: wall_ms = file_ms + pts_to_wall_ms, host_s = file_s + pts_origin_s.
    private func captureInfo() -> [String: Any] {
        guard let origin = timeline.origin else { return [:] }
        return ["pts_to_wall_ms": origin * 1000 + timeline.wallOffsetMs, "pts_origin_s": origin]
    }

    // Ticks that went by while the connection was down are not sent again, but receipts name them, and their numbers. Asked for by number:
    // by id a notary knows only those of the last minutes. A tick just being sealed is published a moment later, so what is not there yet is asked for again.
    private func fetchTicks(_ l: NotaryLink, _ wanted: [Hash32: UInt64]) async {
        let last = Timeline.now + Self.fetchFor
        var wanted = wanted
        while !wanted.isEmpty, Timeline.now < last, !Task.isCancelled {
            var runs = [ClosedRange<UInt64>]()
            for n in Set(wanted.values).sorted() {
                if let r = runs.last, n - r.lowerBound < Self.fetchRun { runs[runs.count - 1] = r.lowerBound...n } else { runs.append(n...n) }
            }
            for r in runs where Timeline.now < last {
                let got = (try? await HTTP.ticks(l.endpoint, r, timeout: max(0.2, min(2, last - Timeline.now)))) ?? []
                let good = got.filter { wanted[$0.id] != nil && $0.block.author == l.key && $0.problem() == nil }
                for t in good { wanted[t.id] = nil }
                await onChain { [self] in for t in good { tickStore[t.id] = t } }
            }
            if !wanted.isEmpty { try? await Task.sleep(for: .milliseconds(50)) }
        }
    }

    // Joins a camera's parts into one playable file, in commit order.
    public static func joinVideo(bundle: URL, camera: Camera, to out: URL) throws {
        let m = try Manifest(directory: bundle)
        var data = Data()
        for c in m.blocks.map(\.block).filter({ $0.isKind(.commit) }).sorted(by: { $0.seq < $1.seq }) {
            for rel in [camera.initRel, camera.videoRel] {
                if let id = c.link(rel), let name = m.files[id.hex] { data += try Data(contentsOf: bundle.appendingPathComponent("parts/\(name)")) }
            }
        }
        try data.write(to: out)
    }
}
