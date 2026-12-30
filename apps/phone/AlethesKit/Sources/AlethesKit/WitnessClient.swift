import Foundation

public struct WitnessInfo: Codable, Sendable {
    public var proto: String
    public var witness: Hash32
    public var tickMs: UInt64
    public var headSeq: UInt64?
    public var timeMs: UInt64
    public var peers: [String]
    public var beacons: Bool
    public var sessions: Int?

    enum CodingKeys: String, CodingKey {
        case proto = "protocol"
        case witness, peers, beacons, sessions
        case tickMs = "tick_ms"
        case headSeq = "head_seq"
        case timeMs = "time_ms"
    }
}

public enum WitnessError: Error, CustomStringConvertible {
    case http(Int, String)
    case badResponse(String)
    case keyMismatch
    case notConnected

    public var description: String {
        switch self {
        case .http(let code, let msg): return "\(code) \(msg)"
        case .badResponse(let msg): return msg
        case .keyMismatch: return "witness key changed since first contact"
        case .notConnected: return "witness key is not known yet"
        }
    }

    // the witness looked at the entry and said no; retrying cannot help
    public var isRefusal: Bool {
        if case .http(let code, _) = self { return (400..<500).contains(code) }
        return false
    }
}

public struct EntryView: Sendable {
    public var id: Hash32
    public var entry: Entry
    public var receipt: Signed<Receipt>
    // present and already verified once the following tick exists
    public var inclusion: InclusionProof?
}

public struct SessionView: Sendable {
    public var session: Hash32
    public var closed: Bool
    public var commits: UInt32
    public var entries: [EntryView]
}

// What the session engine needs from a witness, independent of HTTP.
public protocol WitnessTransport: Sendable {
    var key: Hash32 { get }
    var label: String { get }
    func post(_ entry: Entry) async throws -> Signed<Receipt>
    func tick(seq: UInt64) async throws -> Signed<Tick>
    // nil until the witness has published the tick that includes the receipt
    func inclusion(of receipt: Signed<Receipt>) async throws -> InclusionProof?
}

public final class WitnessClient: @unchecked Sendable {
    public let base: URL
    private let http: URLSession
    private let lock = Lock()
    private var pinned: Hash32?

    public init(url: String, expecting key: Hash32? = nil, session: URLSession? = nil) throws {
        var s = url.trimmingCharacters(in: .whitespacesAndNewlines)
        while s.hasSuffix("/") {
            s.removeLast()
        }
        guard let u = URL(string: s), u.scheme == "http" || u.scheme == "https", u.host != nil else {
            throw WitnessError.badResponse("not an http(s) URL: \(url)")
        }
        base = u
        pinned = key
        if let session {
            http = session
        } else {
            let cfg = URLSessionConfiguration.ephemeral
            cfg.timeoutIntervalForRequest = 5
            cfg.waitsForConnectivity = false
            cfg.httpCookieStorage = nil
            cfg.urlCache = nil
            http = URLSession(configuration: cfg)
        }
    }

    public var urlString: String { base.absoluteString }

    public var pinnedKey: Hash32? {
        lock.lock()
        defer { lock.unlock() }
        return pinned
    }

    private func endpoint(_ path: String) -> URL {
        URL(string: base.absoluteString + path)!
    }

    func get(_ path: String, timeout: TimeInterval = 5) async throws -> Data {
        var req = URLRequest(url: endpoint(path))
        req.timeoutInterval = timeout
        let (data, resp) = try await http.data(for: req)
        try Self.check(resp, data)
        return data
    }

    private static func check(_ resp: URLResponse, _ data: Data) throws {
        guard let h = resp as? HTTPURLResponse else { throw WitnessError.badResponse("no HTTP response") }
        guard (200..<300).contains(h.statusCode) else {
            let msg = (try? JSONSerialization.jsonObject(with: data) as? [String: Any])?["error"] as? String
            throw WitnessError.http(h.statusCode, msg ?? "refused")
        }
    }

    // Pins the key at first contact; a different key later is an error, not an update.
    @discardableResult
    public func info() async throws -> WitnessInfo {
        let info = try AlethesJSON.decode(WitnessInfo.self, from: try await get("/v1/info"))
        lock.lock()
        defer { lock.unlock() }
        if let p = pinned, p != info.witness {
            throw WitnessError.keyMismatch
        }
        pinned = info.witness
        return info
    }

    private func requireKey() throws -> Hash32 {
        guard let k = pinnedKey else { throw WitnessError.notConnected }
        return k
    }

    private func accept(_ t: Signed<Tick>) throws -> Signed<Tick> {
        let k = try requireKey()
        guard t.body.witness == k, t.verify(k) else {
            throw WitnessError.badResponse("tick \(t.body.seq) does not verify under the witness key")
        }
        return t
    }

    public func head() async throws -> Signed<Tick> {
        try accept(try AlethesJSON.decode(Signed<Tick>.self, from: try await get("/v1/head")))
    }

    public func ticks(from: UInt64? = nil, limit: Int = 100) async throws -> [Signed<Tick>] {
        let q = from.map { "from=\($0)&limit=\(limit)" } ?? "limit=\(limit)"
        let list = try AlethesJSON.decode([Signed<Tick>].self, from: try await get("/v1/ticks?\(q)"))
        return try list.map(accept)
    }

    public func beacons() async throws -> [Anchor] {
        try AlethesJSON.decode([Anchor].self, from: try await get("/v1/beacons"))
    }

    public func peers() async throws -> [String] {
        try AlethesJSON.decode([String].self, from: try await get("/v1/peers"))
    }

    // One verified tick per element. Ends when the connection drops; TickFeed reconnects.
    public func stream() -> AsyncThrowingStream<Signed<Tick>, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    let key = try self.requireKey()
                    var req = URLRequest(url: self.endpoint("/v1/stream"))
                    req.setValue("text/event-stream", forHTTPHeaderField: "Accept")
                    req.timeoutInterval = 10
                    let (bytes, resp) = try await self.http.bytes(for: req)
                    guard let h = resp as? HTTPURLResponse, h.statusCode == 200 else {
                        throw WitnessError.badResponse("stream refused")
                    }
                    // each event is a single data: line, so blank-line framing is not needed
                    for try await line in bytes.lines {
                        guard line.hasPrefix("data:") else { continue }
                        let payload = line.dropFirst(5).trimmingCharacters(in: .whitespaces)
                        guard let t = try? AlethesJSON.decode(Signed<Tick>.self, from: Data(payload.utf8)) else { continue }
                        guard t.body.witness == key, t.verify(key) else { continue }
                        continuation.yield(t)
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    public func post(_ entry: Entry) async throws -> Signed<Receipt> {
        let key = try requireKey()
        var req = URLRequest(url: endpoint("/v1/entry"))
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try AlethesJSON.encode(entry)
        req.timeoutInterval = 3
        let (data, resp) = try await http.data(for: req)
        try Self.check(resp, data)
        let r = try AlethesJSON.decode(Signed<Receipt>.self, from: data)
        guard r.body.witness == key, r.body.entry == entry.id, r.verify(key) else {
            throw WitnessError.badResponse("witness returned a receipt that does not verify")
        }
        return r
    }

    private struct RawInclusion: Decodable {
        let tick_seq: UInt64
        let index: UInt64
        let count: UInt64
        let proof: [Hash32]
    }

    private struct RawEntryView: Decodable {
        let id: Hash32
        let entry: Entry
        let receipt: Signed<Receipt>
        let inclusion: RawInclusion?
    }

    private struct RawSessionView: Decodable {
        let session: Hash32
        let closed: Bool
        let commits: UInt32
        let entries: [RawEntryView]
    }

    private func resolve(_ raw: RawEntryView, tickCache: inout [UInt64: Signed<Tick>]) async throws -> EntryView {
        let key = try requireKey()
        guard raw.entry.id == raw.id, raw.receipt.body.entry == raw.id, raw.receipt.body.witness == key, raw.receipt.verify(key) else {
            throw WitnessError.badResponse("entry \(raw.id.short) came back with a receipt that does not verify")
        }
        var proof: InclusionProof?
        if let inc = raw.inclusion {
            guard inc.tick_seq == raw.receipt.body.tickSeq + 1 else {
                throw WitnessError.badResponse("inclusion for \(raw.id.short) names the wrong tick")
            }
            var tick = tickCache[inc.tick_seq]
            if tick == nil {
                tick = try await self.tick(seq: inc.tick_seq)
                tickCache[inc.tick_seq] = tick
            }
            let p = InclusionProof(tick: tick!, index: inc.index, count: inc.count, proof: inc.proof)
            guard p.verifies(for: raw.receipt) else {
                throw WitnessError.badResponse("inclusion proof for \(raw.id.short) does not verify")
            }
            proof = p
        }
        return EntryView(id: raw.id, entry: raw.entry, receipt: raw.receipt, inclusion: proof)
    }

    public func entry(_ id: Hash32) async throws -> EntryView {
        let raw = try AlethesJSON.decode(RawEntryView.self, from: try await get("/v1/entry/\(id.hex)"))
        guard raw.id == id else { throw WitnessError.badResponse("witness answered for a different entry") }
        var cache = [UInt64: Signed<Tick>]()
        return try await resolve(raw, tickCache: &cache)
    }

    public func session(_ id: Hash32) async throws -> SessionView {
        let raw = try AlethesJSON.decode(RawSessionView.self, from: try await get("/v1/session/\(id.hex)"))
        var cache = [UInt64: Signed<Tick>]()
        var entries = [EntryView]()
        for e in raw.entries {
            entries.append(try await resolve(e, tickCache: &cache))
        }
        return SessionView(session: raw.session, closed: raw.closed, commits: raw.commits, entries: entries)
    }

    public func tick(seq: UInt64) async throws -> Signed<Tick> {
        guard let t = try await ticks(from: seq, limit: 1).first, t.body.seq == seq else {
            throw WitnessError.badResponse("witness has no tick \(seq)")
        }
        return t
    }
}

extension WitnessClient: WitnessTransport {
    public var key: Hash32 { pinnedKey ?? .zero }
    public var label: String { urlString }

    public func inclusion(of receipt: Signed<Receipt>) async throws -> InclusionProof? {
        let view = try await entry(receipt.body.entry)
        guard view.receipt.id == receipt.id else {
            throw WitnessError.badResponse("witness logged a different receipt for \(receipt.body.entry.short)")
        }
        return view.inclusion
    }
}

// Keeps a witness's tick stream alive and remembers what it delivered.
public final class TickFeed: @unchecked Sendable {
    public let client: WitnessClient
    private let lock = Lock()
    private var store: [Signed<Tick>] = []
    private var task: Task<Void, Never>?
    private var handlers: [(Signed<Tick>) -> Void] = []
    private var backfill: [(Signed<Tick>) -> Void] = []
    public var staleAfterMs: UInt64 = 2500
    private var lastArrival: Date?
    private var lastError: String?
    private let keep: Int

    public init(client: WitnessClient, keep: Int = 4000) {
        self.client = client
        self.keep = keep
    }

    deinit {
        task?.cancel()
    }

    public func onTick(_ h: @escaping (Signed<Tick>) -> Void) {
        lock.lock()
        handlers.append(h)
        lock.unlock()
    }

    // Ticks fetched to fill a gap after a reconnect; useful for the record, not for new slots.
    public func onBackfill(_ h: @escaping (Signed<Tick>) -> Void) {
        lock.lock()
        backfill.append(h)
        lock.unlock()
    }

    public var newest: Signed<Tick>? {
        lock.lock()
        defer { lock.unlock() }
        return store.last
    }

    public var all: [Signed<Tick>] {
        lock.lock()
        defer { lock.unlock() }
        return store
    }

    public var status: (lastArrival: Date?, error: String?) {
        lock.lock()
        defer { lock.unlock() }
        return (lastArrival, lastError)
    }

    // Backfilled ticks are stored but not announced as fresh: they are already old.
    private func accept(_ t: Signed<Tick>, live: Bool) {
        lock.lock()
        guard store.last.map({ $0.body.seq < t.body.seq }) ?? true else {
            lock.unlock()
            return
        }
        store.append(t)
        if store.count > keep {
            store.removeFirst(store.count - keep)
        }
        if live {
            lastArrival = Date()
        }
        lastError = nil
        let hs = live ? handlers : backfill
        lock.unlock()
        for h in hs {
            h(t)
        }
    }

    private func note(_ error: Error) {
        lock.lock()
        lastError = "\(error)"
        lock.unlock()
    }

    public func start() {
        lock.lock()
        defer { lock.unlock() }
        guard task == nil else { return }
        task = Task { [weak self] in
            var backoff: UInt64 = 200
            while !Task.isCancelled {
                guard let self else { return }
                do {
                    if self.client.pinnedKey == nil {
                        try await self.client.info()
                    }
                    // fill the gap a dropped stream left before following the head again
                    if let from = self.newest.map({ $0.body.seq + 1 }) {
                        for t in try await self.client.ticks(from: from, limit: 1000) {
                            self.accept(t, live: false)
                        }
                    }
                    if await self.follow() {
                        backoff = 200
                    }
                } catch {
                    self.note(error)
                }
                try? await Task.sleep(nanoseconds: backoff * 1_000_000)
                backoff = min(backoff * 2, 2000)
            }
        }
    }

    private final class Heard: @unchecked Sendable {
        let lock = Lock()
        var last = Date()
        var any = false
        var done = false
    }

    // Reads the stream until it ends or goes quiet. A silent stream is dropped and reopened
    // rather than trusted: a stalled connection otherwise keeps serving old entropy.
    private func follow() async -> Bool {
        let heard = Heard()
        let reader = Task { [weak self] in
            defer { heard.lock.sync { heard.done = true } }
            guard let self else { return }
            do {
                for try await t in self.client.stream() {
                    heard.lock.sync {
                        heard.last = Date()
                        heard.any = true
                    }
                    self.accept(t, live: true)
                }
            } catch {
                self.note(error)
            }
        }
        while true {
            try? await Task.sleep(nanoseconds: 100_000_000)
            let (quiet, done) = heard.lock.sync { (Date().timeIntervalSince(heard.last) * 1000, heard.done) }
            if done { break }
            if Task.isCancelled || quiet >= Double(staleAfterMs) {
                reader.cancel()
                break
            }
        }
        await reader.value
        return heard.lock.sync { heard.any }
    }

    public func stop() {
        lock.lock()
        task?.cancel()
        task = nil
        lock.unlock()
    }

    public func waitForTick(timeoutMs: UInt64) async -> Signed<Tick>? {
        let deadline = Date().addingTimeInterval(Double(timeoutMs) / 1000)
        while Date() < deadline {
            if let t = newest { return t }
            try? await Task.sleep(nanoseconds: 25_000_000)
        }
        return newest
    }
}

public enum Beacons {
    // Sends nothing but the chain hash; the response is public randomness.
    public static func fetchDrand(session: URLSession = .shared, chain: String = Proto.drandQuicknet, round: UInt64? = nil) async -> Anchor? {
        let which = round.map(String.init) ?? "latest"
        guard let url = URL(string: "https://api.drand.sh/\(chain)/public/\(which)") else { return nil }
        var req = URLRequest(url: url)
        req.timeoutInterval = 5
        req.setValue("alethes-client", forHTTPHeaderField: "User-Agent")
        guard let (data, resp) = try? await session.data(for: req),
              (resp as? HTTPURLResponse)?.statusCode == 200,
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let r = (obj["round"] as? NSNumber)?.uint64Value,
              let rand = (obj["randomness"] as? String).flatMap(Hex.decode)
        else { return nil }
        return Anchor(kind: Proto.anchorDrand, source: chain, index: r, value: HexBytes(rand))
    }
}
