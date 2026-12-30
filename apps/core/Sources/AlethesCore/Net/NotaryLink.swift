import Foundation

public struct NotaryEndpoint: Sendable, Hashable {
    public var url: URL
    // Known in advance, it is pinned and saves a round trip; otherwise it is learned from /v2/info.
    public var key: Hash32?

    public init(url: URL, key: Hash32? = nil) {
        self.url = url
        self.key = key
    }

    func path(_ p: String) -> URL { URL(string: url.absoluteString.trimmingCharacters(in: ["/"]) + p)! }
}

enum HTTP {
    static let session: URLSession = {
        let c = URLSessionConfiguration.ephemeral
        c.timeoutIntervalForRequest = 5
        c.httpAdditionalHeaders = ["User-Agent": "boreal/2"]
        return URLSession(configuration: c)
    }()

    static func json(_ url: URL) async throws -> Any {
        let (data, response) = try await session.data(from: url)
        let code = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard code == 200 else { throw ProtoError("\(url.absoluteString) answered \(code)") }
        return try JSONSerialization.jsonObject(with: data)
    }

    enum Answer { case value(Any), refused, silent }

    // Silence and server errors are asked again; only an answer can count against a recording.
    static func ask(_ url: URL, tries: Int = 3, timeout: Double = 30) async -> Answer {
        var request = URLRequest(url: url)
        request.timeoutInterval = timeout
        for k in 0..<tries {
            if k > 0 { try? await Task.sleep(for: .seconds(Double(k))) }
            guard let (data, response) = try? await session.data(for: request), let code = (response as? HTTPURLResponse)?.statusCode, code < 500 else { continue }
            guard code == 200, let v = try? JSONSerialization.jsonObject(with: data) else { return .refused }
            return .value(v)
        }
        return .silent
    }

    static func key(_ e: NotaryEndpoint) async throws -> Hash32 {
        let info = try await json(e.path("/v2/info")) as? [String: Any]
        guard let k = (info?["key"] as? String).flatMap({ Hash32(hex: $0) }) else { throw ProtoError("\(e.url) did not return a notary key") }
        return k
    }

    // The ticks with these numbers, as far as they are published; not checked.
    static func ticks(_ e: NotaryEndpoint, _ r: ClosedRange<UInt64>, timeout: Double) async throws -> [Signed] {
        var request = URLRequest(url: e.path("/v2/ticks?from=\(r.lowerBound)&limit=\(r.count)"))
        request.timeoutInterval = timeout
        let (data, response) = try await session.data(for: request)
        guard (response as? HTTPURLResponse)?.statusCode == 200, let list = try JSONSerialization.jsonObject(with: data) as? [Any] else { throw ProtoError("\(e.url) gave no ticks") }
        return try list.map { try Wire.signed($0) }
    }
}

// One notary over one WebSocket: blocks go out as they are handed over, ticks and receipts come
// in. Sending and receiving run on separate queues, so checking what arrives never delays a send.
final class NotaryLink: NSObject, URLSessionWebSocketDelegate, @unchecked Sendable {
    struct Events {
        var tick: @Sendable (Signed, [Signed]) -> Void
        var receipt: @Sendable (Signed, Hash32, Double) -> Void
        var sent: @Sendable (Hash32, Double) -> Void
        var refused: @Sendable (Hash32, String) -> Void
        var connected: @Sendable (Bool) -> Void
    }

    static let retryAfter = 0.2
    // While somebody is connected a notary ticks many times a second. One that says nothing for this long is behind a
    // connection that has got stuck, and a new one is there sooner than the old one recovers.
    static let quietAfter = 0.5
    // but a new one gets this long to open
    static let openAfter = 2.0
    // below the 1024 replies a notary will hold for a client before dropping it
    static let maxInFlight = 512
    // A notary that crashed can lose the last blocks it receipted, and refuses all that follow them.
    // This many answered blocks go out again after a reconnect: for a block it still has, a
    // notary returns the same receipt.
    static let resentTail = 64

    let endpoint: NotaryEndpoint
    let key: Hash32
    private let events: Events
    private let sendQueue: DispatchQueue
    private let receiveQueue: DispatchQueue
    private var session: URLSession!

    // everything below is confined to `sendQueue`
    private struct Item {
        let block: Signed
        // for the first send only; a resend encodes the block again
        var text: String?
        // answered on some connection
        var answered = false
        // nothing to send or wait for now; a reconnect can reopen an answered block
        var settled = false
    }
    private var items: [Item] = []
    private var position: [Hash32: Int] = [:]
    private var firstUnsettled = 0
    private var next = 0
    private var inFlight = 0
    private var task: URLSessionWebSocketTask?
    private var isOpen = false
    // Where the notary last asked to go on from, until it receipts something from there on: asking
    // again before that means going back does not help.
    private var rewound: Int?
    // While answered blocks go out again: up to where they had been answered before. A connection that drops on
    // the way goes on from where it got to.
    private var again: Int?
    private var stopped = false
    private var heard = 0.0
    private var watchdog: DispatchSourceTimer?

    init(endpoint: NotaryEndpoint, key: Hash32, events: Events) {
        self.endpoint = endpoint
        self.key = key
        self.events = events
        let name = endpoint.url.absoluteString
        sendQueue = DispatchQueue(label: "alethes.fast.send.\(name)", qos: .userInteractive)
        receiveQueue = DispatchQueue(label: "alethes.fast.receive.\(name)", qos: .userInteractive)
        super.init()
        let c = URLSessionConfiguration.ephemeral
        c.timeoutIntervalForRequest = 3
        c.timeoutIntervalForResource = .infinity
        c.networkServiceType = .responsiveData
        c.httpAdditionalHeaders = ["User-Agent": "boreal/2"]
        let delegates = OperationQueue()
        delegates.maxConcurrentOperationCount = 1
        delegates.qualityOfService = .userInteractive
        delegates.underlyingQueue = receiveQueue
        session = URLSession(configuration: c, delegate: self, delegateQueue: delegates)
    }

    func start() {
        sendQueue.async { [self] in
            connect()
            let t = DispatchSource.makeTimerSource(queue: sendQueue)
            t.schedule(deadline: .now() + 0.1, repeating: 0.1)
            t.setEventHandler { [weak self] in
                guard let self, let task, Timeline.now - heard > (isOpen ? Self.quietAfter : Self.openAfter) else { return }
                drop(task, retryAfter: 0)
            }
            t.resume()
            watchdog = t
        }
    }

    // The session keeps this object alive until it is stopped.
    func stop() {
        sendQueue.async { [self] in
            stopped = true
            watchdog?.cancel()
            task?.cancel(with: .normalClosure, reason: nil)
            task = nil
            session.finishTasksAndInvalidate()
        }
    }

    // It is sent, and re-sent after a reconnect, until the notary answers.
    func send(_ block: Signed, _ text: String) {
        sendQueue.async { [self] in
            position[block.id] = items.count
            items.append(Item(block: block, text: text))
            pump()
        }
    }

    func unsettled() async -> Int {
        await withCheckedContinuation { done in
            sendQueue.async { [self] in done.resume(returning: items[firstUnsettled...].reduce(0) { $0 + ($1.answered ? 0 : 1) }) }
        }
    }

    // MARK: sending, on sendQueue

    private func connect() {
        guard !stopped else { return }
        var parts = URLComponents(url: endpoint.path("/v2/live"), resolvingAgainstBaseURL: false)!
        parts.scheme = parts.scheme == "https" ? "wss" : "ws"
        let t = session.webSocketTask(with: parts.url!)
        t.priority = URLSessionTask.highPriority
        task = t
        isOpen = false
        heard = Timeline.now
        t.resume()
        receive(t)
    }

    private func drop(_ t: URLSessionWebSocketTask, retryAfter: Double = NotaryLink.retryAfter) {
        guard t === task else { return }
        t.cancel()
        task = nil
        if isOpen { events.connected(false) }
        isOpen = false
        sendQueue.asyncAfter(deadline: .now() + retryAfter) { [self] in connect() }
    }

    private func pump() {
        guard isOpen, let task else { return }
        while next < items.count, inFlight < Self.maxInFlight {
            let item = items[next]
            next += 1
            if item.settled { continue }
            items[next - 1].text = nil
            inFlight += 1
            let text = item.text ?? String(decoding: Wire.encode(item.block), as: UTF8.self)
            // not waited for: the task writes messages in the order of these calls
            task.send(.string(text)) { [weak self] error in
                let at = Timeline.now
                guard let self else { return }
                if error == nil { events.sent(item.block.id, at) } else { sendQueue.async { self.drop(task) } }
            }
        }
    }

    private func settle(_ id: Hash32) {
        guard let at = position[id], !items[at].settled else { return }
        items[at].settled = true
        items[at].answered = true
        inFlight = max(0, inFlight - 1)
        while firstUnsettled < items.count, items[firstUnsettled].settled { firstUnsettled += 1 }
        pump()
    }

    private func reopen(from start: Int) {
        for i in start..<firstUnsettled { items[i].settled = false }
        firstUnsettled = start
    }

    // `next` is the place in the chain of the block the notary wants, if it said so.
    private func refuse(_ id: Hash32, _ status: UInt64, _ why: String, _ next: UInt64?, _ t: URLSessionWebSocketTask) {
        guard t === task else { return }
        // On an honest chain it no longer has earlier blocks, or has forgotten the session: it gets them
        // again. One that wants a later block than this has another in its place, which nothing can mend.
        if status == 409 || status == 404, rewound == nil, let own = position[id], let next, next <= UInt64(own) {
            rewound = Int(next)
            again = max(again ?? 0, firstUnsettled)
            reopen(from: min(Int(next), firstUnsettled))
            return drop(t)
        }
        events.refused(id, "\(status) \(why)")
        settle(id)
    }

    // MARK: receiving, on receiveQueue

    func urlSession(_: URLSession, webSocketTask t: URLSessionWebSocketTask, didOpenWithProtocol _: String?) {
        sendQueue.async { [self] in
            guard t === task else { return }
            isOpen = true
            heard = Timeline.now
            if firstUnsettled >= again ?? 0, !items.isEmpty {
                again = firstUnsettled
                reopen(from: max(0, firstUnsettled - Self.resentTail))
            }
            next = firstUnsettled
            inFlight = 0
            events.connected(true)
            pump()
        }
    }

    func urlSession(_: URLSession, task t: URLSessionTask, didCompleteWithError _: Error?) {
        guard let t = t as? URLSessionWebSocketTask else { return }
        sendQueue.async { self.drop(t) }
    }

    private func receive(_ t: URLSessionWebSocketTask) {
        t.receive { [weak self] result in
            guard let self else { return }
            guard case .success(let message) = result else { return sendQueue.async { self.drop(t) } }
            let at = Timeline.now
            receive(t)
            if case .string(let text) = message { handle(Data(text.utf8), at, t) }
        }
    }

    private func handle(_ data: Data, _ at: Double, _ t: URLSessionWebSocketTask) {
        sendQueue.async { if self.task === t { self.heard = at } }
        guard let m = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return }
        if let any = m["tick"] {
            guard let s = try? Wire.signed(any), s.block.isKind(.tick), s.block.author == key, s.problem() == nil else { return }
            let beacons = (m["blocks"] as? [Any] ?? []).compactMap { try? Wire.signed($0) }.filter { $0.block.isKind(.beacon) }
            events.tick(s, beacons)
        } else if let any = m["receipt"] {
            // matched to a block by the entry it names, never by arrival order
            guard let s = try? Wire.signed(any), s.block.isKind(.receipt), s.block.author == key, s.problem() == nil,
                  let entry = s.block.link(Rel.entry) else { return }
            events.receipt(s, entry, at)
            sendQueue.async { [self] in
                // what an earlier connection was told says nothing about what the notary still has
                guard t === task else { return }
                if let i = position[entry], let from = rewound, i >= from { rewound = nil }
                settle(entry)
            }
        } else if let e = m["error"] as? [String: Any], let id = (e["id"] as? String).flatMap({ Hash32(hex: $0) }) {
            let status = Wire.unsigned(e["status"]) ?? 400
            // a refusal is final; a notary in trouble is asked again
            if status >= 500 { return sendQueue.async { self.drop(t) } }
            let why = e["message"] as? String ?? "refused"
            let next = Wire.unsigned(e["next"])
            sendQueue.async { self.refuse(id, status, why, next, t) }
        }
    }
}
