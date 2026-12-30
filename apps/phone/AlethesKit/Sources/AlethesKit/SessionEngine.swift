import Foundation

public struct PendingSlot: Sendable {
    public let slot: Slot
    public let pattern: Pattern
    // the screen colour while this slot is up: its own, or the one being held from an earlier slot
    public let rgb: [UInt8]
    public let colourSlot: UInt32
}

public enum EngineError: Error, CustomStringConvertible {
    case config(String)
    case noTicks
    case openRefused(String)
    case notOpen
    case stalled

    public var description: String {
        switch self {
        case .config(let m): return m
        case .noTicks: return "no witness delivered a tick"
        case .openRefused(let m): return "no witness accepted the session: \(m)"
        case .notOpen: return "session is not open"
        case .stalled: return "no witness has been live for several segments"
        }
    }
}

// Session state machine shared by the reference client and the app. Slot and commit calls are
// synchronous and never wait on the network: posting runs on one ordered queue per witness.
public final class SessionEngine: @unchecked Sendable {
    public struct Config: Sendable {
        public var mode: UInt8
        public var emitters: UInt8
        public var slotMs: UInt32
        public var segmentMs: UInt32
        public var device: String
        // a witness silent for this long is left out of new slots (STALE_AFTER in the reference client)
        // revision 1 of the protocol forbids slots under 400 ms; lowered only to exercise faster ones
        public var minSlotMs: UInt32 = Proto.minSlotMs
        // the screen colour never changes faster than this, however short the slots
        public var colourHoldMs: UInt32 = SessionClock.minColourHoldMs
        public var staleTickMs: UInt64 = 2500
        public var retryMinMs: UInt64 = 200
        public var retryMaxMs: UInt64 = 2000
        public var now: @Sendable () -> UInt64 = { nowMs() }

        public init(mode: UInt8, emitters: UInt8, slotMs: UInt32 = 400, segmentMs: UInt32 = 400, device: String) {
            self.mode = mode
            self.emitters = emitters
            self.slotMs = slotMs
            self.segmentMs = segmentMs
            self.device = device
        }
    }

    public enum WitnessStatus: Equatable, Sendable {
        case ok
        case unreachable(String)
        case refused(String)
    }

    public enum ReceiptState: String, Sendable {
        case pending, received, included
    }

    public struct WitnessSnapshot: Sendable {
        public var key: Hash32
        public var label: String
        public var status: WitnessStatus
        public var received: Int
        public var included: Int
        public var pending: Int
        public var tickSeq: UInt64?
        public var tickAgeMs: UInt64?
        public var lastWindowMs: Int64?
        public var lastRttMs: Int?
    }

    public struct Snapshot: Sendable {
        public var session: Hash32?
        public var commits: Int
        public var slots: Int
        public var deferredParts: Int
        public var witnesses: [WitnessSnapshot]
        public var lastWindowMs: Int64?
        public var closed: Bool
    }

    private final class W {
        let transport: WitnessTransport
        let key: Hash32
        var newest: Signed<Tick>?
        var newestArrivalMs: UInt64 = 0
        var tickById: [Hash32: Signed<Tick>] = [:]
        var nextToPost = 0
        var newestReceipt: (id: Hash32, order: Int)?
        // receipts whose tick has not arrived yet, by that tick's id
        var awaitingTick: [Hash32: (id: Hash32, order: Int)] = [:]
        var receipts: [Hash32: Signed<Receipt>] = [:]
        var included = Set<Hash32>()
        var checking = Set<Hash32>()
        var status = WitnessStatus.ok
        var lastWindowMs: Int64?
        var lastRttMs: Int?
        var poster: Task<Void, Never>?
        var kick: AsyncStream<Void>.Continuation?

        init(_ t: WitnessTransport) {
            transport = t
            key = t.key
        }
    }

    public static let partsPerCut = 5
    public let config: Config
    public let dir: URL
    public var onChange: (@Sendable () -> Void)?

    private let lock = Lock()
    private let saveQueue = DispatchQueue(label: "alethes.engine.save")
    private var saveScheduled = false
    private let ws: [W]
    private let key = Keypair()
    private var open: Signed<SessionOpen>?
    private var sid: Hash32?
    private var entries: [Entry] = []
    private var commits: [Signed<Commit>] = []
    private var close: Signed<SessionClose>?
    private var receipts: [Signed<Receipt>] = []
    private var parts: [String: String] = [:]
    private var pending: [Slot] = []
    // derived ahead of time and not on screen yet: a commit must not take these
    private var undisplayed = Set<UInt32>()
    private var held: (slot: UInt32, rgb: [UInt8])?
    private var deferred: [Part] = []
    private var slotIndex: UInt32 = 0
    private var prev = Hash32.zero
    private var lastEndMs: UInt64 = 0
    private var beacon: Anchor?
    private var lastWindowMs: Int64?
    private var sidecar = Sidecar()
    private var closing = false
    private var closed = false

    public init(config: Config, witnesses: [WitnessTransport], dir: URL) throws {
        guard !witnesses.isEmpty else { throw EngineError.config("at least one witness is required") }
        guard witnesses.count <= Proto.maxTicksPerSlot else { throw EngineError.config("at most \(Proto.maxTicksPerSlot) witnesses") }
        guard Set(witnesses.map(\.key)).count == witnesses.count else { throw EngineError.config("the same witness is listed twice") }
        guard config.slotMs >= config.minSlotMs, config.slotMs > 0 else { throw EngineError.config("slot_ms must be at least \(config.minSlotMs)") }
        guard config.segmentMs >= config.slotMs else { throw EngineError.config("a segment cannot be shorter than a slot") }
        guard config.segmentMs / config.slotMs <= UInt32(Proto.maxSlotsPerCommit) / 2 else { throw EngineError.config("too many slots per segment") }
        guard config.mode == Proto.modeFace || config.mode == Proto.modeMirror else { throw EngineError.config("unknown mode") }
        var cfg = config
        while cfg.device.utf8.count > Proto.maxDeviceBytes {
            cfg.device.removeLast()
        }
        self.config = cfg
        self.dir = dir
        ws = witnesses.map(W.init)
        sidecar.witnesses = witnesses.map { Sidecar.WitnessNote(key: $0.key, url: $0.label) }
        try FileManager.default.createDirectory(at: dir.appendingPathComponent("parts"), withIntermediateDirectories: true)
    }

    deinit {
        for w in ws {
            w.poster?.cancel()
            w.kick?.finish()
        }
    }

    public var sessionId: Hash32? {
        lock.lock()
        defer { lock.unlock() }
        return sid
    }

    public var sessionPublicKey: Hash32 { key.publicKey }

    // MARK: ticks and beacons

    // `live` is false for ticks fetched after the fact: they are kept for the bundle but do not
    // make the witness count as live.
    public func ingest(_ t: Signed<Tick>, live: Bool = true) {
        guard let w = ws.first(where: { $0.key == t.body.witness }), t.verify(w.key) else { return }
        lock.lock()
        let id = t.id
        w.tickById[id] = t
        promote(w, tick: id)
        if w.newest.map({ $0.body.seq < t.body.seq }) ?? true {
            w.newest = t
            w.newestArrivalMs = live ? config.now() : 0
        }
        let due = w.receipts.values.filter { $0.body.tickSeq < t.body.seq && !w.included.contains($0.id) && !w.checking.contains($0.id) }
        for r in due {
            w.checking.insert(r.id)
        }
        lock.unlock()
        for r in due {
            checkInclusion(w, r)
        }
    }

    public func setBeacon(_ a: Anchor?) {
        lock.lock()
        beacon = a
        lock.unlock()
    }

    private func checkInclusion(_ w: W, _ r: Signed<Receipt>) {
        Task { [weak self] in
            let proof = try? await w.transport.inclusion(of: r)
            guard let self else { return }
            let ok = proof.map { $0.verifies(for: r) } ?? false
            self.lock.lock()
            w.checking.remove(r.id)
            if ok, let proof {
                w.included.insert(r.id)
                self.sidecar.inclusion[r.id.hex] = proof
            }
            self.lock.unlock()
            if ok, let proof {
                AlethesLog.witness.debug("receipt \(r.id.short) from \(w.transport.label) is leaf \(proof.index) of \(proof.count) in tick #\(proof.tick.body.seq)")
                self.changed()
            }
        }
    }

    // MARK: open

    public func open(tickWaitMs: UInt64 = 3000, receiptWaitMs: UInt64 = 5000) async throws {
        var waited: UInt64 = 0
        while true {
            lock.lock()
            let have = currentTicks().count
            lock.unlock()
            if have == ws.count || (have > 0 && waited >= tickWaitMs) { break }
            if waited >= tickWaitMs { throw EngineError.noTicks }
            try await Task.sleep(nanoseconds: 20_000_000)
            waited += 20
        }

        lock.lock()
        let body = SessionOpen(
            sessionPk: key.publicKey, mode: config.mode, emitters: config.emitters, slotMs: config.slotMs, segmentMs: config.segmentMs,
            nonce: .random(), clientTimeMs: config.now(), device: config.device, ticks: currentTicks()
        )
        let signed = Signed(signing: body, with: key)
        open = signed
        sid = signed.id
        prev = signed.id
        lastEndMs = body.clientTimeMs
        entries = [.open(signed)]
        for w in ws {
            startPoster(w)
        }
        lock.unlock()
        AlethesLog.session.notice("open \(signed.id.hex) mode \(body.mode) emitters \(body.emitters) slot \(body.slotMs) ms segment \(body.segmentMs) ms, ticks from \(body.ticks.count) of \(ws.count) witnesses")
        saveNow()

        waited = 0
        while true {
            lock.lock()
            let got = ws.filter { $0.receipts[signed.id] != nil }.count
            let live = ws.filter { $0.status == .ok && $0.receipts[signed.id] == nil }.count
            let why = ws.map { w -> String in
                switch w.status {
                case .ok: return "\(w.transport.label): no answer"
                case .unreachable(let m), .refused(let m): return "\(w.transport.label): \(m)"
                }
            }
            lock.unlock()
            if got > 0 && (live == 0 || waited >= min(receiptWaitMs, 1500)) { break }
            if waited >= receiptWaitMs {
                AlethesLog.session.error("open was not accepted by any witness: \(why.joined(separator: "; "))")
                throw EngineError.openRefused(why.joined(separator: "; "))
            }
            try await Task.sleep(nanoseconds: 10_000_000)
            waited += 10
        }
    }

    // MARK: slots

    // lock held. Only witnesses whose stream is live: old entropy would just widen the window.
    private func currentTicks() -> [TickRef] {
        let now = config.now()
        return ws.compactMap { w -> TickRef? in
            if case .refused = w.status { return nil }
            guard let t = w.newest, now < w.newestArrivalMs || now - w.newestArrivalMs < config.staleTickMs else { return nil }
            return t.tickRef
        }
    }

    // lock held. Newest receipt from each witness; the verifier counts the recent ones (k-of-n).
    private func currentReceipts() -> [Hash32] {
        ws.compactMap { $0.newestReceipt?.id }
    }

    // lock held
    private func makeSlot(tMs: UInt64) -> Slot? {
        let ticks = currentTicks()
        guard !ticks.isEmpty else { return nil }
        let s = Slot(index: slotIndex, tMs: tMs, ticks: ticks, receipts: currentReceipts(), beacons: beacon.map { [$0] } ?? [])
        slotIndex += 1
        return s
    }

    // The pattern depends on everything but t_ms, so it can be shown first and timed afterwards.
    // Returns nil while no witness is live: keep showing the previous pattern and ask again.
    public func nextSlot(tMs: UInt64? = nil) throws -> PendingSlot? {
        lock.lock()
        defer { lock.unlock() }
        return try derive(tMs: tMs ?? config.now(), displayed: true)
    }

    // The same, a moment before the slot is due, so its symbols can be drawn ahead of time.
    // The slot joins no commit until `slotDisplayed` says when it went on screen; prepared
    // slots must be displayed in order.
    public func prepareSlot() throws -> PendingSlot? {
        lock.lock()
        defer { lock.unlock() }
        return try derive(tMs: config.now(), displayed: false)
    }

    // lock held
    private func derive(tMs: UInt64, displayed: Bool) throws -> PendingSlot? {
        guard let sid, !closing else { throw EngineError.notOpen }
        guard let s = makeSlot(tMs: tMs) else { return nil }
        pending.append(s)
        if !displayed {
            undisplayed.insert(s.index)
        }
        let pattern = Pattern(session: sid, slot: s)
        let every = SessionClock.slotsPerColour(slotSeconds: Double(config.slotMs), holdSeconds: Double(max(config.colourHoldMs, SessionClock.minColourHoldMs)))
        if held == nil || s.index % every == 0 {
            held = (s.index, pattern.rgb)
        }
        return PendingSlot(slot: s, pattern: pattern, rgb: held?.rgb ?? pattern.rgb, colourSlot: held?.slot ?? s.index)
    }

    public func slotDisplayed(index: UInt32, tMs: UInt64) {
        lock.lock()
        if let i = pending.firstIndex(where: { $0.index == index }) {
            pending[i].tMs = tMs
        }
        undisplayed.remove(index)
        lock.unlock()
    }

    // MARK: parts and commits

    // The hash is taken over exactly the bytes written.
    public func writePart(kind: UInt8, name: String, data: Data) throws -> Part {
        precondition(!name.contains("/") && !name.contains(".."), "part names are plain file names")
        try data.write(to: dir.appendingPathComponent("parts").appendingPathComponent(name), options: .atomic)
        let part = Part(kind: kind, hash: H(data), len: UInt64(data.count))
        lock.lock()
        parts[part.hash.hex] = name
        lock.unlock()
        return part
    }

    // Slots shown before `cutMs` go into this commit. With none, the parts wait for the next
    // commit, because a commit without slots is not bound to any challenge. Returns nil then.
    @discardableResult
    public func commit(parts new: [Part], tStartMs: UInt64, tEndMs: UInt64, cutMs: UInt64? = nil, force: Bool = false) throws -> Signed<Commit>? {
        lock.lock()
        guard let sid, !closed else {
            lock.unlock()
            throw EngineError.notOpen
        }
        let all = deferred + new
        // slots that are not on screen yet wait, and so do the ones after them
        var shown = pending.prefix { !undisplayed.contains($0.index) }.count
        var take = pending.prefix(shown).prefix { cutMs == nil || $0.tMs < cutMs! }.prefix(Proto.maxSlotsPerCommit).count
        if take == 0 {
            // room for the next cut's own parts: init, two videos, motion, and a late second video
            let room = all.count + Self.partsPerCut <= Proto.maxPartsPerCommit
            if force, shown == 0 {
                if pending.isEmpty, let s = makeSlot(tMs: config.now()) {
                    pending.append(s)
                }
                // a forced commit may take a slot that was derived but never reached the screen
                if let first = pending.first {
                    undisplayed.remove(first.index)
                    shown = 1
                }
            }
            if (room && !force) || shown == 0 {
                deferred = all
                lock.unlock()
                changed()
                AlethesLog.session.notice("\(all.count) part(s) held for the next commit: no slot was shown before the cut")
                // out of room and still no slot: every witness has been silent for several segments
                if !room && !force {
                    AlethesLog.session.error("stalled: no live witness for several segments")
                    throw EngineError.stalled
                }
                return nil
            }
            take = 1
        }
        let slots = Array(pending.prefix(take))
        pending.removeFirst(take)
        let start = deferred.isEmpty ? tStartMs : min(tStartMs, lastEndMs)
        deferred = []
        let body = Commit(session: sid, index: UInt32(commits.count), prev: prev, tStartMs: start, tEndMs: tEndMs, parts: all, slots: slots)
        let signed = Signed(signing: body, with: key)
        commits.append(signed)
        prev = signed.id
        lastEndMs = tEndMs
        entries.append(.commit(signed))
        let kicks = ws.compactMap(\.kick)
        lock.unlock()
        for k in kicks {
            k.yield()
        }
        AlethesLog.session.info("commit \(body.index) \(signed.id.short): \(all.count) parts, \(all.reduce(0) { $0 + $1.len }) bytes, slots \(slots.first.map { "\($0.index)" } ?? "-")..\(slots.last.map { "\($0.index)" } ?? "-"), queued for \(kicks.count) witnesses")
        changed()
        return signed
    }

    // MARK: posting

    // lock held
    private func startPoster(_ w: W) {
        let (stream, cont) = AsyncStream<Void>.makeStream(bufferingPolicy: .bufferingNewest(1))
        w.kick = cont
        cont.yield()
        w.poster = Task { [weak self] in
            for await _ in stream {
                guard let self else { return }
                if await !self.drain(w) { return }
            }
        }
    }

    // Posts this witness's backlog in order. Returns false once the witness is out of the session.
    private func drain(_ w: W) async -> Bool {
        var backoff = config.retryMinMs
        while !Task.isCancelled {
            lock.lock()
            let entry = w.nextToPost < entries.count ? entries[w.nextToPost] : nil
            let order = w.nextToPost - 1
            lock.unlock()
            guard let entry else { return true }
            let sent = Date()
            do {
                let r = try await w.transport.post(entry)
                guard r.body.witness == w.key, r.body.entry == entry.id, r.verify(w.key) else {
                    throw WitnessError.badResponse("receipt does not verify")
                }
                let rtt = Int(Date().timeIntervalSince(sent) * 1000)
                // the next entry goes out at once; the tick this receipt names is awaited apart
                let tick = record(w, r, order: order, rttMs: rtt)
                if !tick {
                    Task { [weak self] in
                        await self?.awaitTick(w, r)
                    }
                }
                AlethesLog.witness.info("receipt for \(entry.logName) from \(w.transport.label): \(rtt) ms, after tick #\(r.body.tickSeq)\(tick ? "" : ", tick not here yet")")
                backoff = config.retryMinMs
            } catch let e as WitnessError where e.isRefusal {
                AlethesLog.witness.error("\(w.transport.label) refused \(entry.logName): \(e); it is out of this session")
                setStatus(w, .refused("\(e)"))
                return false
            } catch {
                if Task.isCancelled { return false }
                AlethesLog.witness.error("posting \(entry.logName) to \(w.transport.label) failed: \(error); retrying in \(backoff) ms")
                setStatus(w, .unreachable(error.localizedDescription))
                try? await Task.sleep(nanoseconds: backoff * 1_000_000)
                backoff = min(backoff * 2, config.retryMaxMs)
            }
        }
        return false
    }

    private func setStatus(_ w: W, _ s: WitnessStatus) {
        lock.lock()
        let was = w.status
        w.status = s
        lock.unlock()
        if was != s {
            changed()
        }
    }

    // lock held. A receipt becomes usable for slots once the tick it names is here.
    private func promote(_ w: W, tick: Hash32) {
        guard let p = w.awaitingTick.removeValue(forKey: tick) else { return }
        if w.newestReceipt.map({ $0.order < p.order }) ?? true {
            w.newestReceipt = p
        }
    }

    // The tick stream usually brings the tick within its interval; if not, it is fetched.
    private func awaitTick(_ w: W, _ r: Signed<Receipt>) async {
        let patience = UInt64(max(100, min(600, config.slotMs)))
        try? await Task.sleep(nanoseconds: patience * 1_000_000)
        lock.lock()
        let waiting = w.awaitingTick[r.body.tickId] != nil
        lock.unlock()
        guard waiting, await resolveTick(w, r) else { return }
        lock.lock()
        promote(w, tick: r.body.tickId)
        lock.unlock()
    }

    // A receipt is only usable if the tick it names travels with the bundle.
    private func resolveTick(_ w: W, _ r: Signed<Receipt>) async -> Bool {
        for attempt in 0..<3 {
            lock.lock()
            let have = w.tickById[r.body.tickId] != nil
            lock.unlock()
            if have { return true }
            if let t = try? await w.transport.tick(seq: r.body.tickSeq), t.id == r.body.tickId, t.body.witness == w.key, t.verify(w.key) {
                lock.lock()
                w.tickById[t.id] = t
                lock.unlock()
                return true
            }
            try? await Task.sleep(nanoseconds: UInt64(50 * (attempt + 1)) * 1_000_000)
        }
        return false
    }

    // Returns whether the receipt's tick is already here.
    @discardableResult
    private func record(_ w: W, _ r: Signed<Receipt>, order: Int, rttMs: Int) -> Bool {
        lock.lock()
        w.status = .ok
        w.lastRttMs = rttMs
        w.receipts[r.body.entry] = r
        receipts.append(r)
        w.nextToPost += 1
        let tickKnown = w.tickById[r.body.tickId] != nil
        if tickKnown {
            if w.newestReceipt.map({ $0.order < order }) ?? true {
                w.newestReceipt = (r.id, order)
            }
        } else {
            w.awaitingTick[r.body.tickId] = (r.id, order)
        }
        if order >= 0, order < commits.count {
            let times = commits[order].body.slots.flatMap(\.ticks).filter { $0.witness == w.key }.compactMap { w.tickById[$0.id]?.body.timeMs }
            if let oldest = times.min() {
                let win = Int64(r.body.recvTimeMs) - Int64(oldest)
                w.lastWindowMs = win
                lastWindowMs = win
            }
        }
        lock.unlock()
        changed()
        return tickKnown
    }

    // MARK: close

    // Drains the posting queues, waits for inclusion proofs, writes the final bundle.
    @discardableResult
    public func close(drainMs: UInt64 = 4000, inclusionMs: UInt64 = 3000) async throws -> Manifest {
        lock.lock()
        guard let sid else {
            lock.unlock()
            throw EngineError.notOpen
        }
        closing = true
        let leftover = !deferred.isEmpty
        let end = max(lastEndMs, config.now())
        let start = lastEndMs
        lock.unlock()
        if leftover {
            _ = try? commit(parts: [], tStartMs: start, tEndMs: end, force: true)
        }

        lock.lock()
        closed = true
        pending = []
        undisplayed = []
        let cl = Signed(signing: SessionClose(session: sid, count: UInt32(commits.count), last: prev), with: key)
        close = cl
        entries.append(.close(cl))
        let kicks = ws.compactMap(\.kick)
        lock.unlock()
        for k in kicks {
            k.yield()
        }

        await wait(upTo: drainMs) { [self] in
            ws.allSatisfy { w in
                if case .refused = w.status { return true }
                return w.nextToPost >= entries.count
            }
        }
        lock.lock()
        for w in ws {
            w.poster?.cancel()
            w.kick?.finish()
        }
        let unresolved = ws.flatMap { w in w.receipts.values.filter { w.tickById[$0.body.tickId] == nil }.map { (w, $0) } }
        lock.unlock()
        for (w, r) in unresolved {
            _ = await resolveTick(w, r)
        }

        await wait(upTo: inclusionMs) { [self] in
            ws.allSatisfy { w in w.receipts.values.allSatisfy { w.included.contains($0.id) } }
        }

        lock.lock()
        sidecar.closedMs = config.now()
        if !deferred.isEmpty {
            sidecar.notes.append("\(deferred.count) trailing part(s) were recorded with no live witness and are not committed")
        }
        let dropped = commits.count - witnessedCommits()
        if dropped > 0 {
            sidecar.notes.append("\(dropped) trailing commit(s) reached no witness and are not in the manifest")
        }
        for w in ws {
            switch w.status {
            case .ok: break
            case .unreachable(let m): sidecar.notes.append("\(w.transport.label) was unreachable at close: \(m)")
            case .refused(let m): sidecar.notes.append("\(w.transport.label) refused an entry: \(m)")
            }
        }
        let notes = sidecar.notes
        let summary = ws.map { "\($0.transport.label) \($0.receipts.count) receipts, \($0.included.count) in log" }.joined(separator: "; ")
        lock.unlock()
        saveNow()
        changed()
        let m = manifest()
        AlethesLog.session.notice("closed \(sid.short): \(m.commits.count) commits in the manifest, close \(m.close == nil ? "not receipted" : "receipted"); \(summary)")
        for n in notes {
            AlethesLog.session.error("close note: \(n)")
        }
        return m
    }

    private func wait(upTo ms: UInt64, until done: @escaping () -> Bool) async {
        var waited: UInt64 = 0
        while waited < ms {
            lock.lock()
            let ok = done()
            lock.unlock()
            if ok { return }
            try? await Task.sleep(nanoseconds: 20_000_000)
            waited += 20
        }
    }

    // MARK: bundle

    // lock held. Commits form a witnessed prefix because every witness is posted to in order.
    private func witnessedCommits() -> Int {
        var n = 0
        for c in commits {
            let id = c.id
            guard ws.contains(where: { $0.receipts[id] != nil }) else { break }
            n += 1
        }
        return n
    }

    // What is safe to put on disk right now: entries no witness has receipted yet are left out,
    // so a bundle cut off by a crash still verifies as far as it goes.
    public func manifest() -> Manifest {
        lock.lock()
        defer { lock.unlock() }
        guard let open else {
            preconditionFailure("manifest requested before open")
        }
        let n = witnessedCommits()
        let kept = Array(commits.prefix(n))
        var keptIds = Set(kept.map(\.id))
        keptIds.insert(open.id)
        var cl: Signed<SessionClose>?
        if let c = close, n == commits.count, ws.contains(where: { $0.receipts[c.id] != nil }) {
            cl = c
            keptIds.insert(c.id)
        }
        let rs = receipts.filter { keptIds.contains($0.body.entry) }
        var wanted = Set<Hash32>(open.body.ticks.map(\.id))
        for c in kept {
            for s in c.body.slots {
                wanted.formUnion(s.ticks.map(\.id))
            }
        }
        wanted.formUnion(rs.map(\.body.tickId))
        var ticks = [Signed<Tick>]()
        for w in ws {
            ticks.append(contentsOf: wanted.compactMap { w.tickById[$0] }.sorted { $0.body.seq < $1.body.seq })
        }
        return Manifest(open: open, commits: kept, close: cl, receipts: rs, ticks: ticks, parts: parts)
    }

    private func changed() {
        scheduleSave()
        onChange?()
    }

    private func scheduleSave() {
        lock.lock()
        let go = !saveScheduled && open != nil
        if go {
            saveScheduled = true
        }
        lock.unlock()
        guard go else { return }
        saveQueue.async { [weak self] in
            guard let self else { return }
            self.lock.lock()
            self.saveScheduled = false
            self.lock.unlock()
            self.write()
        }
    }

    // Blocks until everything recorded so far is on disk.
    public func flush() {
        saveNow()
    }

    private func saveNow() {
        saveQueue.sync {
            write()
        }
    }

    // save queue only
    private func write() {
        let m = manifest()
        lock.lock()
        let side = sidecar
        lock.unlock()
        try? m.save(dir: dir)
        try? side.save(dir: dir)
    }

    // MARK: status

    public func receiptState(entry: Hash32, witness: Hash32) -> ReceiptState {
        lock.lock()
        defer { lock.unlock() }
        guard let w = ws.first(where: { $0.key == witness }), let r = w.receipts[entry] else { return .pending }
        return w.included.contains(r.id) ? .included : .received
    }

    public var snapshot: Snapshot {
        lock.lock()
        defer { lock.unlock() }
        let now = config.now()
        return Snapshot(
            session: sid,
            commits: commits.count,
            slots: Int(slotIndex),
            deferredParts: deferred.count,
            witnesses: ws.map { w in
                WitnessSnapshot(
                    key: w.key, label: w.transport.label, status: w.status,
                    received: w.receipts.count, included: w.included.count, pending: max(0, entries.count - w.nextToPost),
                    tickSeq: w.newest?.body.seq, tickAgeMs: w.newest == nil ? nil : now &- min(now, w.newestArrivalMs),
                    lastWindowMs: w.lastWindowMs, lastRttMs: w.lastRttMs
                )
            },
            lastWindowMs: lastWindowMs,
            closed: closed
        )
    }
}
