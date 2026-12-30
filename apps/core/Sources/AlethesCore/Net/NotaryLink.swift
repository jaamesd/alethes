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

// One notary over two WebSockets: blocks go out on one of them as they are handed over, ticks and
// receipts come in on both. A packet lost on the air holds up everything behind it on its line for as
// long as TCP waits before it tries again, which can be half a second after the air is back. The other
// line knows nothing of that, so what is overdue goes out there. Sending and receiving run on
// separate queues, so checking what arrives never delays a send.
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
    // An answer is overdue after twice the usual time and this, and after twice as long each time nothing comes of it.
    static let overdueAfter = 0.04
    // the line that brings few ticks still says often enough that it is alive
    static let spareEveryMs = 100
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
        let entry: Entry
        let text: String
        // answered on some connection
        var answered = false
        // nothing to send or wait for now; a reconnect can reopen an answered block
        var settled = false
        var sentAt = 0.0
        var sends = 0
    }
    private final class Line {
        let query: String
        var task: URLSessionWebSocketTask?
        var isOpen = false
        var heard = 0.0
        init(_ query: String) { self.query = query }
    }
    private let lines = [Line(""), Line("?every=\(NotaryLink.spareEveryMs)")]
    // the one that blocks go out on
    private var using = 0
    // how long an answer usually takes, and how much more patience there is while none comes
    private var usual = 0.1
    private var patience = 1.0
    private var items: [Item] = []
    private var position: [Hash32: Int] = [:]
    private var firstUnsettled = 0
    private var next = 0
    private var inFlight = 0
    // Where the notary last asked to go on from, until it receipts something from there on: asking
    // again before that means going back does not help.
    private var rewound: Int?
    // While answered blocks go out again: up to where they had been answered before. A connection that drops on
    // the way goes on from where it got to.
    private var again: Int?
    private var stopped = false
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
            lines.forEach(connect)
            let t = DispatchSource.makeTimerSource(queue: sendQueue)
            t.schedule(deadline: .now() + 0.01, repeating: 0.01, leeway: .milliseconds(2))
            t.setEventHandler { [weak self] in self?.look() }
            t.resume()
            watchdog = t
        }
    }

    // The session keeps this object alive until it is stopped.
    func stop() {
        sendQueue.async { [self] in
            stopped = true
            watchdog?.cancel()
            for line in lines { line.task?.cancel(with: .normalClosure, reason: nil); line.task = nil }
            session.finishTasksAndInvalidate()
        }
    }

    // It is sent, and re-sent after a reconnect, until the notary answers.
    func send(_ entry: Entry, _ text: String) {
        sendQueue.async { [self] in
            position[entry.id] = items.count
            items.append(Item(entry: entry, text: text))
            pump()
        }
    }

    func unsettled() async -> Int {
        await withCheckedContinuation { done in
            sendQueue.async { [self] in done.resume(returning: items[firstUnsettled...].reduce(0) { $0 + ($1.answered ? 0 : 1) }) }
        }
    }

    // MARK: sending, on sendQueue

    private func connect(_ line: Line) {
        guard !stopped else { return }
        var parts = URLComponents(url: endpoint.path("/v2/live" + line.query), resolvingAgainstBaseURL: false)!
        parts.scheme = parts.scheme == "https" ? "wss" : "ws"
        let t = session.webSocketTask(with: parts.url!)
        t.priority = URLSessionTask.highPriority
        line.task = t
        line.isOpen = false
        line.heard = Timeline.now
        t.resume()
        receive(t)
    }

    private func line(of t: URLSessionWebSocketTask) -> Int? { lines.firstIndex { $0.task === t } }

    private func drop(_ t: URLSessionWebSocketTask, retryAfter: Double = NotaryLink.retryAfter) {
        guard let k = line(of: t) else { return }
        t.cancel()
        let was = lines[k]
        was.task = nil
        if was.isOpen {
            was.isOpen = false
            if lines[1 - k].isOpen { if k == using { use(1 - k) } } else { events.connected(false) }
        }
        sendQueue.asyncAfter(deadline: .now() + retryAfter) { [self] in connect(was) }
    }

    // everything unanswered goes out on this line, and so does what follows
    private func use(_ k: Int) {
        using = k
        next = firstUnsettled
        inFlight = 0
        pump()
    }

    private func look() {
        let now = Timeline.now
        for line in lines {
            if let t = line.task, now - line.heard > (line.isOpen ? Self.quietAfter : Self.openAfter) { drop(t, retryAfter: 0) }
        }
        guard lines[1 - using].isOpen, firstUnsettled < next, now - items[firstUnsettled].sentAt > patience * (2 * usual + Self.overdueAfter) else { return }
        patience *= 2
        use(1 - using)
    }

    private func pump() {
        guard lines[using].isOpen, let task = lines[using].task else { return }
        while next < items.count, inFlight < Self.maxInFlight {
            if items[next].settled { next += 1; continue }
            items[next].sentAt = Timeline.now
            items[next].sends += 1
            let item = items[next]
            next += 1
            inFlight += 1
            // not waited for: the task writes messages in the order of these calls
            task.send(.string(item.text)) { [weak self] error in
                let at = Timeline.now
                guard let self else { return }
                if error == nil { events.sent(item.entry.id, at) } else { sendQueue.async { self.drop(task) } }
            }
        }
    }

    private func settle(_ id: Hash32, _ at: Double? = nil) {
        guard let i = position[id], !items[i].settled else { return }
        // of one that went out twice nobody knows which was answered
        if let at, items[i].sends == 1 { usual += (at - items[i].sentAt - usual) / 16 }
        patience = 1
        items[i].settled = true
        items[i].answered = true
        inFlight = max(0, inFlight - 1)
        while firstUnsettled < items.count, items[firstUnsettled].settled { firstUnsettled += 1 }
        next = max(next, firstUnsettled)
        pump()
    }

    private func reopen(from start: Int) {
        for i in start..<firstUnsettled { items[i].settled = false }
        firstUnsettled = start
    }

    // `next` is the place in the chain of the block the notary wants, if it said so.
    private func refuse(_ id: Hash32, _ status: UInt64, _ why: String, _ next: UInt64?, _ t: URLSessionWebSocketTask) {
        guard line(of: t) == using else { return }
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
            guard let k = line(of: t) else { return }
            lines[k].isOpen = true
            lines[k].heard = Timeline.now
            // it has nothing to do until the other gets stuck
            guard !lines[1 - k].isOpen else { return }
            if firstUnsettled >= again ?? 0, !items.isEmpty {
                again = firstUnsettled
                reopen(from: max(0, firstUnsettled - Self.resentTail))
            }
            events.connected(true)
            use(k)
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
        sendQueue.async { if let k = self.line(of: t) { self.lines[k].heard = at } }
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
                guard line(of: t) != nil else { return }
                if let i = position[entry], let from = rewound, i >= from { rewound = nil }
                settle(entry, at)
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
