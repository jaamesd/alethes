import Foundation

// In-process witness with the reference server's acceptance rules. For tests and offline demos.
public final class LocalWitness: WitnessTransport, @unchecked Sendable {
    public let label: String
    private let keypair: Keypair
    private let lock = Lock()
    private var ticks: [Signed<Tick>] = []
    private var pendingLeaves: [Hash32] = []
    private var leaves: [UInt64: [Hash32]] = [:]
    private var stored: [Hash32: (entry: Entry, receipt: Signed<Receipt>, leaf: Int)] = [:]
    private var sessions: [Hash32: (pk: Hash32, next: UInt32, last: Hash32, closed: Bool)] = [:]
    private var onTick: [(Signed<Tick>) -> Void] = []
    private var timer: Task<Void, Never>?

    // fault injection
    public var postDelayMs: UInt64 = 0
    public var down = false
    public var clock: @Sendable () -> UInt64 = { nowMs() }

    public init(label: String, seed: [UInt8]? = nil) {
        self.label = label
        keypair = seed.flatMap(Keypair.init(seed:)) ?? Keypair()
        emitTick()
    }

    deinit {
        timer?.cancel()
    }

    public var key: Hash32 { keypair.publicKey }

    public var head: Signed<Tick> {
        lock.lock()
        defer { lock.unlock() }
        return ticks[ticks.count - 1]
    }

    public func subscribe(_ h: @escaping (Signed<Tick>) -> Void) {
        lock.lock()
        onTick.append(h)
        let t = ticks[ticks.count - 1]
        lock.unlock()
        h(t)
    }

    public func start(tickMs: UInt64) {
        timer = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: tickMs * 1_000_000)
                self?.emitTick()
            }
        }
    }

    public func stop() {
        timer?.cancel()
        timer = nil
    }

    @discardableResult
    public func emitTick(anchors: [Anchor] = []) -> Signed<Tick> {
        lock.lock()
        let seq = UInt64(ticks.count)
        let floor = ticks.last.map { $0.body.timeMs + 1 } ?? 0
        let batch = pendingLeaves
        pendingLeaves = []
        let tick = Tick(
            witness: key, seq: seq, timeMs: max(clock(), floor), prev: ticks.last?.id ?? .zero, entropy: .random(),
            anchors: anchors, root: Merkle.root(batch), count: UInt32(batch.count)
        )
        let signed = Signed(signing: tick, with: keypair)
        if !batch.isEmpty {
            leaves[seq] = batch
        }
        ticks.append(signed)
        let hs = down ? [] : onTick
        lock.unlock()
        for h in hs {
            h(signed)
        }
        return signed
    }

    private func refuse(_ code: Int, _ msg: String) -> WitnessError {
        .http(code, msg)
    }

    public func post(_ entry: Entry) async throws -> Signed<Receipt> {
        if postDelayMs > 0 {
            try await Task.sleep(nanoseconds: postDelayMs * 1_000_000)
        }
        if down {
            throw URLError(.cannotConnectToHost)
        }
        let recv = clock()
        lock.lock()
        defer { lock.unlock() }
        let id = entry.id
        if let s = stored[id] {
            return s.receipt
        }
        let session = entry.session
        switch entry {
        case .open(let o):
            let b = o.body
            if b.version != Proto.version || b.ticks.count > 16 || b.device.utf8.count > 256 {
                throw refuse(400, "malformed open")
            }
            if !o.verify(b.sessionPk) {
                throw refuse(400, "bad signature")
            }
            sessions[id] = (b.sessionPk, 0, id, false)
        case .commit(let c):
            let b = c.body
            guard let s = sessions[session] else { throw refuse(404, "unknown session") }
            if b.slots.count > 64 || b.parts.count > 16 || b.slots.contains(where: { $0.ticks.count > 16 || $0.receipts.count > 16 || $0.beacons.count > 8 }) {
                throw refuse(400, "commit too large")
            }
            if !c.verify(s.pk) {
                throw refuse(400, "bad signature")
            }
            if s.closed {
                throw refuse(409, "session is closed")
            }
            if b.index != s.next || b.prev != s.last {
                throw refuse(409, "expected index \(s.next) extending \(s.last.short)")
            }
            sessions[session] = (s.pk, s.next + 1, id, false)
        case .close(let c):
            let b = c.body
            guard let s = sessions[session] else { throw refuse(404, "unknown session") }
            if !c.verify(s.pk) {
                throw refuse(400, "bad signature")
            }
            if s.closed || b.count != s.next || b.last != s.last {
                throw refuse(409, "close does not match the session head")
            }
            sessions[session] = (s.pk, s.next, s.last, true)
        }
        let h = ticks[ticks.count - 1]
        let receipt = Signed(signing: Receipt(witness: key, entry: id, recvTimeMs: max(recv, h.body.timeMs), tickSeq: h.body.seq, tickId: h.id), with: keypair)
        stored[id] = (entry, receipt, pendingLeaves.count)
        pendingLeaves.append(receipt.id)
        return receipt
    }

    public func tick(seq: UInt64) async throws -> Signed<Tick> {
        if down {
            throw URLError(.cannotConnectToHost)
        }
        lock.lock()
        defer { lock.unlock() }
        guard seq < UInt64(ticks.count) else { throw WitnessError.badResponse("witness has no tick \(seq)") }
        return ticks[Int(seq)]
    }

    public func inclusion(of receipt: Signed<Receipt>) async throws -> InclusionProof? {
        if down {
            throw URLError(.cannotConnectToHost)
        }
        lock.lock()
        defer { lock.unlock() }
        guard let s = stored[receipt.body.entry], s.receipt.id == receipt.id else {
            throw WitnessError.http(404, "unknown entry")
        }
        let seq = receipt.body.tickSeq + 1
        guard seq < UInt64(ticks.count), let batch = leaves[seq] else { return nil }
        return InclusionProof(tick: ticks[Int(seq)], index: UInt64(s.leaf), count: UInt64(batch.count), proof: Merkle.proof(batch, index: s.leaf))
    }

    public var entryCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return stored.count
    }
}
