import AlethesKit
import Foundation
import Network
#if canImport(UIKit)
import UIKit
#endif

public indirect enum JSONValue: Sendable, Equatable {
    case null
    case bool(Bool)
    case number(Double)
    case string(String)
    case array([JSONValue])
    case object([(key: String, value: JSONValue)])

    public static func == (a: JSONValue, b: JSONValue) -> Bool { a.text == b.text }

    public init(any: Any) {
        switch any {
        case let n as NSNumber:
            // JSONSerialization hands booleans back as NSNumber too
            self = CFGetTypeID(n) == CFBooleanGetTypeID() ? .bool(n.boolValue) : .number(n.doubleValue)
        case let s as String: self = .string(s)
        case let a as [Any]: self = .array(a.map(JSONValue.init(any:)))
        case let d as [String: Any]: self = .object(d.keys.sorted().map { (key: $0, value: JSONValue(any: d[$0]!)) })
        default: self = .null
        }
    }

    public init?(data: Data) {
        guard let any = try? JSONSerialization.jsonObject(with: data, options: [.fragmentsAllowed]) else { return nil }
        self.init(any: any)
    }

    public subscript(key: String) -> JSONValue? {
        if case .object(let o) = self { return o.first { $0.key == key }?.value }
        return nil
    }

    public var string: String? {
        if case .string(let s) = self { return s }
        return nil
    }

    public var isContainer: Bool {
        switch self {
        case .array, .object: return true
        default: return false
        }
    }

    public var children: [(key: String, value: JSONValue)] {
        switch self {
        case .array(let a): return a.enumerated().map { (key: "[\($0.offset)]", value: $0.element) }
        case .object(let o): return o
        default: return []
        }
    }

    public var text: String {
        switch self {
        case .null: return "null"
        case .bool(let b): return b ? "true" : "false"
        case .number(let n): return n == n.rounded() && abs(n) < 1e15 ? String(Int64(n)) : String(n)
        case .string(let s): return s
        case .array(let a): return "[\(a.count) item\(a.count == 1 ? "" : "s")]"
        case .object(let o): return "{\(o.count) field\(o.count == 1 ? "" : "s")}"
        }
    }
}

public struct ValidationState: Sendable {
    public var status: String
    public var report: JSONValue?
    public var raw: JSONValue
}

public enum ValidatorError: Error, CustomStringConvertible {
    case badURL
    case http(String, Int, String)
    case timedOut
    case stalled(String, Double)
    case short(String, Int, Int)

    public var description: String {
        switch self {
        case .badURL: return "The examiner's address is not valid."
        case .http(let what, let code, let body): return "\(what) failed with HTTP \(code)\(body.isEmpty ? "" : ": \(body)")"
        case .timedOut: return "The examiner did not finish in time."
        case .stalled(let what, let seconds): return "\(what) made no progress for \(Int(seconds)) s."
        case .short(let what, let got, let want): return "\(what): the examiner stored \(got) of \(want) bytes."
        }
    }
}

// Which files an examiner has confirmed storing, kept next to the bundle so a later attempt
// sends only what is missing, and so the recordings list can say how far a recording got.
// How many of the checks that applied to a recording confirmed it; see docs/DESIGN.md.
public struct Score: Codable, Sendable, Equatable {
    public var confirmed: Int
    public var applicable: Int
    public var against: Bool
    public var why: String?
    public var percent: Int?

    init?(_ v: JSONValue?) {
        guard let v, case .number(let c)? = v["confirmed"], case .number(let a)? = v["applicable"] else { return nil }
        confirmed = Int(c)
        applicable = Int(a)
        against = v["against"] == .bool(true)
        why = v["why"]?.string
        if case .number(let p)? = v["percent"] { percent = Int(p) }
    }

    public var words: String { against ? "Looks fake" : percent.map { "\($0)% validated" } ?? "Only the time was checked" }
}

public struct UploadRecord: Codable, Sendable, Equatable {
    public var validator: String
    // waiting, sending, examining, examined, failed (to be tried again) or refused
    public var status: String
    // served path -> bytes the examiner acknowledged
    public var stored: [String: Int]
    public var message: String?
    public var verdict: String?
    public var score: Score?
    public var session: String?
    public var updatedMs: UInt64
    // when every file had reached the examiner
    public var uploadedMs: UInt64?

    public static let fileName = "upload.json"

    public init(validator: String, status: String = "waiting", stored: [String: Int] = [:]) {
        self.validator = validator
        self.status = status
        self.stored = stored
        updatedMs = nowMs()
    }

    public static func load(dir: URL) -> UploadRecord? {
        (try? Data(contentsOf: dir.appendingPathComponent(fileName))).flatMap { try? JSONDecoder().decode(UploadRecord.self, from: $0) }
    }

    public func save(dir: URL) {
        let e = JSONEncoder()
        e.outputFormatting = [.prettyPrinted, .sortedKeys]
        try? e.encode(self).write(to: dir.appendingPathComponent(Self.fileName), options: .atomic)
    }
}

// Watches one upload: when its bytes last moved, and how many have gone.
final class UploadProgress: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
    private let lock = NSLock()
    private var moved = Date()
    private var sent: Int64 = 0
    private var expected: Int64 = -1
    private let report: @Sendable (Int64) -> Void

    init(report: @escaping @Sendable (Int64) -> Void) {
        self.report = report
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didSendBodyData bytesSent: Int64, totalBytesSent: Int64, totalBytesExpectedToSend: Int64) {
        lock.lock()
        moved = Date()
        sent = totalBytesSent
        expected = totalBytesExpectedToSend
        lock.unlock()
        report(totalBytesSent)
    }

    var state: (idle: Double, complete: Bool) {
        lock.lock()
        defer { lock.unlock() }
        return (Date().timeIntervalSince(moved), expected >= 0 && sent >= expected)
    }
}

// Sends one file as the body of a request through a session that, on a phone, goes on while
// the app is suspended. Such a session speaks only through its delegate.
final class FileSender: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    static let shared = FileSender()

    private struct Job {
        var body = Data()
        var sent: Int64 = 0
        var expected: Int64 = -1
        // goes up whenever bytes move
        var moves = 0
        var report: @Sendable (Int64) -> Void
        var done: CheckedContinuation<(Data, URLResponse), Error>?
    }

    private let lock = NSLock()
    private var jobs: [Int: Job] = [:]
    private var swept = false
    private lazy var session: URLSession = {
        #if os(iOS)
        let c = URLSessionConfiguration.background(withIdentifier: (Bundle.main.bundleIdentifier ?? "dev.boreal.app") + ".upload")
        c.isDiscretionary = false
        // nothing here needs the app woken; it reads the outcome when it is next in front
        c.sessionSendsLaunchEvents = false
        #else
        let c = URLSessionConfiguration.ephemeral
        #endif
        c.timeoutIntervalForRequest = 120
        c.timeoutIntervalForResource = 3600
        c.waitsForConnectivity = false
        return URLSession(configuration: c, delegate: self, delegateQueue: nil)
    }()

    // An upload left running by an earlier launch has nobody waiting for it.
    private func sweep() async {
        let first = lock.withLock { () -> Bool in
            defer { swept = true }
            return !swept
        }
        guard first else { return }
        for t in await session.allTasks {
            t.cancel()
        }
    }

    func state(_ id: Int) -> (moves: Int, complete: Bool)? {
        lock.withLock { jobs[id].map { ($0.moves, $0.expected >= 0 && $0.sent >= $0.expected) } }
    }

    // `started` is given the task's number, for `state`.
    func send(_ request: URLRequest, file: URL, started: @escaping @Sendable (Int) -> Void, moved: @escaping @Sendable (Int64) -> Void) async throws -> (Data, URLResponse) {
        await sweep()
        let task = session.uploadTask(with: request, fromFile: file)
        let id = task.taskIdentifier
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { done in
                lock.withLock { jobs[id] = Job(report: moved, done: done) }
                started(id)
                task.resume()
            }
        } onCancel: {
            task.cancel()
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didSendBodyData bytesSent: Int64, totalBytesSent: Int64, totalBytesExpectedToSend: Int64) {
        let report = lock.withLock { () -> (@Sendable (Int64) -> Void)? in
            jobs[task.taskIdentifier]?.sent = totalBytesSent
            jobs[task.taskIdentifier]?.expected = totalBytesExpectedToSend
            jobs[task.taskIdentifier]?.moves += 1
            return jobs[task.taskIdentifier]?.report
        }
        report?(totalBytesSent)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        lock.withLock { jobs[dataTask.taskIdentifier]?.body.append(data) }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        guard let job = lock.withLock({ jobs.removeValue(forKey: task.taskIdentifier) }) else { return }
        if let error {
            job.done?.resume(throwing: (error as? URLError)?.code == .cancelled ? CancellationError() : error)
        } else if let r = task.response {
            job.done?.resume(returning: (job.body, r))
        } else {
            job.done?.resume(throwing: URLError(.badServerResponse))
        }
    }
}

// What sending a recording needs to know of it, whichever protocol made it.
public struct BundleFiles: Sendable {
    public var session: Hash32
    // names under parts/
    public var parts: [String]

    public init(_ m: Manifest) {
        session = m.open.id
        parts = Set(m.parts.values).sorted()
    }

    public init(session: Hash32, parts: [String]) {
        self.session = session
        self.parts = parts
    }

    public static func load(dir: URL) -> BundleFiles? {
        if FastBundle.isFast(dir) {
            return FastBundle.files(dir).flatMap { f in Hash32(hex: f.sessionHex).map { BundleFiles(session: $0, parts: f.parts) } }
        }
        return (try? Manifest.load(dir: dir)).map(BundleFiles.init)
    }
}

// Uploads a bundle to an examiner (a validation server) and polls for its report.
public struct ValidatorClient: Sendable {
    public let base: String
    private let http: URLSession
    // an upload whose bytes stop moving for this long is abandoned and tried again
    public var stallSeconds = 10.0
    // once every byte has gone, the examiner has this long to answer
    public var answerSeconds = 30.0
    public var attempts = 3
    // the examiner unpacks a whole recording before it answers
    public var unpackSeconds = 180.0
    // where the one-file form of a recording is written before it is sent
    nonisolated(unsafe) public static var tarDirectory: URL = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0].appendingPathComponent("boreal-upload")
    private static let noTar = NSLock()
    nonisolated(unsafe) private static var noTarAt = Set<String>()

    public init?(url: String, session: URLSession? = nil) {
        guard let s = AppSettings.normalize(url) else { return nil }
        base = s
        if let session {
            http = session
        } else {
            // the watchdog decides what a stall is; the session's own timeout only backs it up
            let c = URLSessionConfiguration.ephemeral
            c.timeoutIntervalForRequest = 60
            c.waitsForConnectivity = false
            http = URLSession(configuration: c)
        }
    }

    func url(_ session: Hash32, _ tail: String) throws -> URL {
        let escaped = tail.split(separator: "/").map { $0.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? String($0) }.joined(separator: "/")
        guard let u = URL(string: "\(base)/v1/bundle/\(session.hex)/\(escaped)") else { throw ValidatorError.badURL }
        return u
    }

    func listURL() throws -> URL {
        guard let u = URL(string: "\(base)/v1/bundles") else { throw ValidatorError.badURL }
        return u
    }

    private func check(_ what: String, _ data: Data, _ resp: URLResponse) throws {
        let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
        guard (200..<300).contains(code) else {
            throw ValidatorError.http(what, code, String(decoding: data.prefix(300), as: UTF8.self))
        }
    }

    // One attempt at one file. Returns the number of bytes the examiner says it stored.
    private func put(_ session: Hash32, _ tail: String, file: URL, bytes: Int, moved: @escaping @Sendable (Int64) -> Void) async throws -> Int {
        var req = URLRequest(url: try url(session, tail))
        req.httpMethod = "PUT"
        req.setValue("application/octet-stream", forHTTPHeaderField: "Content-Type")
        let watch = UploadProgress(report: moved)
        let http = self.http
        let stall = stallSeconds, answer = answerSeconds
        let request = req
        return try await withThrowingTaskGroup(of: Int?.self) { group in
            group.addTask {
                let (data, resp) = try await http.upload(for: request, fromFile: file, delegate: watch)
                try check("PUT \(tail)", data, resp)
                // older examiners answer without a byte count; take their word for the rest
                let stored = JSONValue(data: data)?["bytes"].flatMap { v -> Int? in
                    if case .number(let n) = v { return Int(n) }
                    return nil
                }
                return stored ?? bytes
            }
            group.addTask {
                while true {
                    try await Task.sleep(nanoseconds: 250_000_000)
                    let s = watch.state
                    if s.idle > (s.complete ? answer : stall) {
                        throw ValidatorError.stalled("PUT \(tail)", s.complete ? answer : stall)
                    }
                }
            }
            defer { group.cancelAll() }
            while let r = try await group.next() {
                if let r { return r }
            }
            throw ValidatorError.timedOut
        }
    }

    public struct UploadPlan: Sendable {
        public var files: [(tail: String, file: URL, bytes: Int)]
        public var totalBytes: Int { files.reduce(0) { $0 + $1.bytes } }
    }

    // manifest.json and capture.json first, then every part file the manifest names that is present on disk
    public static func plan(bundle dir: URL, manifest m: Manifest) -> UploadPlan { plan(bundle: dir, files: BundleFiles(m)) }

    public static func plan(bundle dir: URL, files m: BundleFiles) -> UploadPlan {
        var files: [(String, URL, Int)] = []
        func size(_ u: URL) -> Int? { (try? FileManager.default.attributesOfItem(atPath: u.path))?[.size] as? Int }
        let mf = dir.appendingPathComponent("manifest.json")
        files.append(("manifest.json", mf, size(mf) ?? 0))
        let cap = dir.appendingPathComponent(CaptureInfo.fileName)
        if let s = size(cap) {
            files.append((CaptureInfo.fileName, cap, s))
        }
        for name in m.parts where !name.contains("/") && !name.contains("..") {
            let u = dir.appendingPathComponent("parts").appendingPathComponent(name)
            if let s = size(u) {
                files.append(("parts/\(name)", u, s))
            }
        }
        return UploadPlan(files: files)
    }

    // What the examiner says it already holds for this session, as served path -> bytes. Only
    // an examiner that offers the listing answers; from any other, nil.
    public func stored(_ session: Hash32) async -> [String: Int]? {
        guard let u = try? url(session, "files") else { return nil }
        var req = URLRequest(url: u)
        req.timeoutInterval = 10
        guard let (data, resp) = try? await http.data(for: req), (resp as? HTTPURLResponse)?.statusCode == 200, case .object(let o)? = JSONValue(data: data)?["files"] else { return nil }
        var out = [String: Int]()
        for (k, v) in o {
            if case .number(let n) = v { out[k] = Int(n) }
        }
        return out
    }

    // One attempt at the whole recording as one file. Returns what the examiner answered.
    private func putTar(_ session: Hash32, file: URL, moved: @escaping @Sendable (Int64) -> Void) async throws -> (code: Int, body: Data) {
        var req = URLRequest(url: try url(session, "bundle.tar"))
        req.httpMethod = "PUT"
        req.setValue("application/x-tar", forHTTPHeaderField: "Content-Type")
        let request = req
        let stall = stallSeconds, answer = unpackSeconds
        let task = NSLock()
        nonisolated(unsafe) var id: Int?
        return try await withThrowingTaskGroup(of: (Int, Data)?.self) { group in
            group.addTask {
                let (data, resp) = try await FileSender.shared.send(request, file: file, started: { n in task.withLock { id = n } }, moved: moved)
                return ((resp as? HTTPURLResponse)?.statusCode ?? 0, data)
            }
            group.addTask {
                // Time is counted in this loop's own short steps, so the stretch the app spent
                // suspended, while the system went on sending, is not taken for a stall.
                var idle = 0.0, last = -1, then = Date()
                while true {
                    try await Task.sleep(nanoseconds: 250_000_000)
                    let now = Date()
                    idle += min(1, now.timeIntervalSince(then))
                    then = now
                    guard let n = task.withLock({ id }), let s = FileSender.shared.state(n) else { continue }
                    if s.moves != last {
                        last = s.moves
                        idle = 0
                    }
                    if idle > (s.complete ? answer : stall) {
                        throw ValidatorError.stalled("PUT bundle.tar", s.complete ? answer : stall)
                    }
                }
            }
            defer { group.cancelAll() }
            while let r = try await group.next() {
                if let r { return r }
            }
            throw ValidatorError.timedOut
        }
    }

    // Sends the manifest, capture.json and every part as one tar, written once and deleted when
    // the examiner has it. False if this examiner does not take a recording that way.
    public func uploadTar(bundle dir: URL, files m: BundleFiles, progress: @escaping @Sendable (String, Double) -> Void) async throws -> Bool {
        if Self.noTar.withLock({ Self.noTarAt.contains(base) }) { return false }
        let plan = Self.plan(bundle: dir, files: m)
        let fm = FileManager.default
        let folder = Self.tarDirectory
        try fm.createDirectory(at: folder, withIntermediateDirectories: true)
        let tar = folder.appendingPathComponent("\(m.session.hex).tar")
        // recordings go one at a time, so anything else here was left by an upload that never finished
        for old in (try? fm.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? [] where old.lastPathComponent != tar.lastPathComponent {
            try? fm.removeItem(at: old)
        }
        let want = Tar.size(of: plan.files.map(\.bytes))
        // the same size is not enough: what the notaries added since the last try can take as many bytes as what it replaced
        func written(_ u: URL) -> Date { (try? fm.attributesOfItem(atPath: u.path))?[.modificationDate] as? Date ?? .distantPast }
        let changed = plan.files.filter { !$0.tail.hasPrefix("parts/") }.map { written($0.file) }.max() ?? .distantPast
        if ((try? fm.attributesOfItem(atPath: tar.path))?[.size] as? Int) != want || written(tar) <= changed {
            progress("packing", 0)
            let part = tar.appendingPathExtension("part")
            let entries = plan.files.map { (name: $0.tail, file: $0.file) }
            try await Task.detached { try Tar.write(entries: entries, to: part) }.value
            try? fm.removeItem(at: tar)
            try fm.moveItem(at: part, to: tar)
            guard ((try? fm.attributesOfItem(atPath: tar.path))?[.size] as? Int) == want else { throw ValidatorError.short("packing", 0, want) }
        }
        // one try: the caller comes back by itself, and the tar is still here for it
        try Task.checkCancellation()
        progress("bundle.tar", 0)
        let (code, body) = try await putTar(m.session, file: tar) { sent in
            progress("bundle.tar", min(1, Double(sent) / Double(want)))
        }
        if [400, 404, 405, 413, 501].contains(code) {
            AlethesLog.app.notice("the examiner at \(base) answered HTTP \(code) to a tar (\(String(decoding: body.prefix(120), as: UTF8.self))); sending file by file")
            // no such route is remembered; a tar it would not take says nothing about the next one
            if [404, 405, 501].contains(code) {
                Self.noTar.withLock { _ = Self.noTarAt.insert(base) }
            }
            try? fm.removeItem(at: tar)
            return false
        }
        guard (200..<300).contains(code) else { throw ValidatorError.http("PUT bundle.tar", code, String(decoding: body.prefix(300), as: UTF8.self)) }
        if case .number(let n)? = JSONValue(data: body)?["files"], Int(n) != plan.files.count {
            throw ValidatorError.short("PUT bundle.tar (files)", Int(n), plan.files.count)
        }
        try? fm.removeItem(at: tar)
        progress("uploaded", 1)
        AlethesLog.app.notice("upload to \(base): \(plan.files.count) files in one tar of \(want) bytes")
        return true
    }

    public struct UploadResult: Sendable, Equatable {
        public var sent: [String] = []
        public var skipped: [String] = []
        public var retries = 0
        public var stored: [String: Int] = [:]
    }

    // Sends what the examiner does not have yet. `have` is what earlier attempts were told was
    // stored; the manifest and capture.json are small and may have changed, so they always go.
    // `stored` is called after each file with everything confirmed so far.
    @discardableResult
    public func upload(bundle dir: URL, manifest m: Manifest, have: [String: Int] = [:], progress: @escaping @Sendable (String, Double) -> Void, stored: (@Sendable ([String: Int]) -> Void)? = nil) async throws -> UploadResult {
        try await upload(bundle: dir, files: BundleFiles(m), have: have, progress: progress, stored: stored)
    }

    @discardableResult
    public func upload(bundle dir: URL, files m: BundleFiles, have: [String: Int] = [:], progress: @escaping @Sendable (String, Double) -> Void, stored: (@Sendable ([String: Int]) -> Void)? = nil) async throws -> UploadResult {
        let plan = Self.plan(bundle: dir, files: m)
        var known = have
        for (k, v) in await self.stored(m.session) ?? [:] {
            known[k] = v
        }
        var result = UploadResult()
        result.stored = known
        let total = Double(max(plan.totalBytes, 1))
        var done = 0
        for f in plan.files {
            try Task.checkCancellation()
            if f.tail.hasPrefix("parts/"), known[f.tail] == f.bytes {
                result.skipped.append(f.tail)
                done += f.bytes
                continue
            }
            let before = done
            var attempt = 1
            while true {
                progress(attempt == 1 ? f.tail : "\(f.tail), attempt \(attempt)", Double(before) / total)
                do {
                    let got = try await put(m.session, f.tail, file: f.file, bytes: f.bytes) { sent in
                        progress(f.tail, min(1, (Double(before) + Double(sent)) / total))
                    }
                    guard got == f.bytes else { throw ValidatorError.short("PUT \(f.tail)", got, f.bytes) }
                    break
                } catch is CancellationError {
                    throw CancellationError()
                } catch {
                    AlethesLog.app.error("upload \(f.tail), attempt \(attempt) of \(attempts): \(describe(error))")
                    if attempt >= attempts { throw error }
                    attempt += 1
                    result.retries += 1
                    try await Task.sleep(nanoseconds: UInt64(attempt) * 500_000_000)
                }
            }
            done += f.bytes
            result.sent.append(f.tail)
            result.stored[f.tail] = f.bytes
            stored?(result.stored)
        }
        progress("uploaded", 1)
        AlethesLog.app.notice("upload to \(base): \(result.sent.count) file(s) sent, \(result.skipped.count) already there, \(result.retries) retried")
        return result
    }

    private func state(_ what: String, _ data: Data) throws -> ValidationState {
        guard let v = JSONValue(data: data) else { throw ValidatorError.http(what, 200, "the response is not JSON") }
        return ValidationState(status: v["status"]?.string ?? "unknown", report: v["report"], raw: v)
    }

    public func validate(_ session: Hash32) async throws -> ValidationState {
        var req = URLRequest(url: try url(session, "validate"))
        req.httpMethod = "POST"
        req.timeoutInterval = 30
        let (data, resp) = try await http.data(for: req)
        try check("POST validate", data, resp)
        return try state("POST validate", data)
    }

    public func report(_ session: Hash32) async throws -> ValidationState {
        var req = URLRequest(url: try url(session, "report"))
        req.timeoutInterval = 30
        let (data, resp) = try await http.data(for: req)
        try check("GET report", data, resp)
        return try state("GET report", data)
    }

    public func scores() async throws -> [String: Score] {
        var req = URLRequest(url: try listURL())
        req.timeoutInterval = 30
        let (data, resp) = try await http.data(for: req)
        try check("GET bundles", data, resp)
        guard let list = JSONValue(data: data) else { return [:] }
        return Dictionary(list.children.compactMap { _, b in b["session"]?.string.flatMap { s in Score(b["score"]).map { (s, $0) } } }, uniquingKeysWith: { a, _ in a })
    }

    // Asks for the examination and waits for its report.
    public func examine(_ session: Hash32, pollSeconds: Double = 1.5, timeoutSeconds: Double = 600, progress: @escaping @Sendable (String, Double) -> Void) async throws -> ValidationState {
        var s = try await validate(session)
        let deadline = Date().addingTimeInterval(timeoutSeconds)
        // anything other than queued or running is final, whatever the server calls it
        while s.status == "queued" || s.status == "running" {
            if Date() > deadline { throw ValidatorError.timedOut }
            progress("examiner: \(s.status)", 1)
            try await Task.sleep(nanoseconds: UInt64(pollSeconds * 1e9))
            s = try await report(session)
        }
        return s
    }

    public func run(bundle dir: URL, manifest m: Manifest, have: [String: Int] = [:], pollSeconds: Double = 1.5, timeoutSeconds: Double = 600, progress: @escaping @Sendable (String, Double) -> Void, stored: (@Sendable ([String: Int]) -> Void)? = nil) async throws -> ValidationState {
        try await upload(bundle: dir, manifest: m, have: have, progress: progress, stored: stored)
        return try await examine(m.open.id, pollSeconds: pollSeconds, timeoutSeconds: timeoutSeconds, progress: progress)
    }
}

// Sends recordings to the examiner one at a time and keeps trying by itself: after a failure
// it waits 2, 4, 8 ... 60 s, and tries at once when the network comes back or the app is opened.
// What happened to each recording is kept in memory for the screen and in upload.json for the next launch.
@MainActor
public final class UploadManager: ObservableObject {
    public enum State: Equatable {
        case waiting
        case sending(String, Double)
        case examining
        case examined(String?)
        // not through yet; it will be tried again without being asked
        case retrying(String)
        // the examiner refused the recording itself
        case failed(String)

        public var label: String {
            switch self {
            case .waiting: return "Queued"
            case .sending(_, let f): return f > 0 ? "Sending \(Int(f * 100))%" : "Connecting to the examiner"
            case .examining: return "Being examined"
            case .examined(let v): return v.map { "Examined: \($0)" } ?? "Examined"
            case .retrying: return "Waiting for the examiner"
            case .failed: return "Refused by the examiner"
            }
        }
    }

    private struct Job {
        var dir: URL
        var validator: String
    }

    private enum Outcome {
        case done
        case later
        case refused
    }

    @Published public private(set) var states: [String: State] = [:]
    @Published public private(set) var reports: [String: ValidationState] = [:]
    @Published private var scores: [String: Score] = [:]
    private var queue: [Job] = []
    private var worker: Task<Void, Never>?
    private var failures: [String: Int] = [:]
    private var tarFailures: [String: Int] = [:]
    static let tarTries = 3
    private var resting: [String: (job: Job, timer: Task<Void, Never>)] = [:]
    private let path = NWPathMonitor()
    public var pollSeconds = 1.5
    public var stallSeconds = 10.0
    public var firstDelaySeconds = 2.0
    public var maxDelaySeconds = 60.0
    #if canImport(UIKit)
    private var background = UIBackgroundTaskIdentifier.invalid
    #endif

    public init() {
        nonisolated(unsafe) var was: NWPath.Status?
        path.pathUpdateHandler = { [weak self] p in
            let came = p.status == .satisfied && was != .satisfied
            was = p.status
            guard came else { return }
            Task { @MainActor in
                self?.kick()
            }
        }
        path.start(queue: DispatchQueue(label: "dev.boreal.upload.path", qos: .utility))
    }

    deinit {
        path.cancel()
    }

    private static func key(_ dir: URL) -> String { dir.standardizedFileURL.lastPathComponent }

    // What is known about a recording: this launch's state, or what an earlier one left behind.
    public func state(for dir: URL) -> State? {
        if let s = states[Self.key(dir)] { return s }
        guard let r = UploadRecord.load(dir: dir) else { return nil }
        switch r.status {
        case "examined": return .examined(r.verdict)
        case "refused": return .failed(r.message ?? "refused")
        // an earlier launch did not get through; this one tries again when asked to resume
        default: return .retrying(r.message ?? "interrupted")
        }
    }

    public func report(for dir: URL) -> ValidationState? { reports[Self.key(dir)] }

    // The findings of an earlier launch are asked for again when a recording is opened; its verdict may have changed too.
    public func refreshReport(for dir: URL, from validator: String) async {
        let k = Self.key(dir)
        guard case .examined? = state(for: dir), let client = ValidatorClient(url: validator), let m = BundleFiles.load(dir: dir),
              let now = try? await client.report(m.session), let v = now.report?["verdict"]?.string else { return }
        reports[k] = now
        states[k] = .examined(v)
        keep(Score(now.report?["score"]), for: dir)
    }

    public func score(for dir: URL) -> Score? { scores[Self.key(dir)] }

    private func keep(_ score: Score?, for dir: URL) {
        guard let score, scores[Self.key(dir)] != score else { return }
        scores[Self.key(dir)] = score
        if var r = UploadRecord.load(dir: dir) {
            r.score = score
            r.save(dir: dir)
        }
    }

    // Scores of recordings examined before, all in one question: the examiner may have looked at them again since.
    public func refreshScores(_ dirs: [URL], from validator: String) async {
        for dir in dirs { if let s = UploadRecord.load(dir: dir)?.score { scores[Self.key(dir)] = s } }
        guard let client = ValidatorClient(url: validator), let known = try? await client.scores() else { return }
        let sessions = await Task.detached { dirs.compactMap { d in (UploadRecord.load(dir: d)?.session ?? BundleFiles.load(dir: d)?.session.hex).map { (d, $0) } } }.value
        for (dir, session) in sessions { keep(known[session], for: dir) }
    }

    // Queues a recording, ahead of those already queued. One that is waiting for its next try goes now, to this address.
    public func send(_ dir: URL, to validator: String) {
        let k = Self.key(dir)
        switch states[k] {
        case .waiting?, .sending?, .examining?: return
        default: break
        }
        guard AppSettings.normalize(validator) != nil else { return }
        resting.removeValue(forKey: k)?.timer.cancel()
        states[k] = .waiting
        queue.insert(Job(dir: dir, validator: validator), at: 0)
        if worker == nil {
            hold()
            worker = Task { [weak self] in
                await self?.drain()
            }
        }
    }

    // Queues, newest first, every recording given that no examiner has examined or refused yet,
    // and tries again now whatever was waiting for its next try.
    public func resume(_ dirs: [URL], to validator: String) {
        for dir in dirs.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
            switch UploadRecord.load(dir: dir)?.status {
            case "examined"?, "refused"?: continue
            default: send(dir, to: validator)
            }
        }
        kick()
    }

    // Tries now everything that was waiting for its next try.
    public func kick() {
        for k in resting.keys.sorted() {
            if let job = resting[k]?.job {
                send(job.dir, to: job.validator)
            }
        }
    }

    // nothing is being sent and nothing is waiting for another try
    public var idle: Bool { worker == nil && resting.isEmpty }

    private func hold() {
        #if canImport(UIKit)
        guard background == .invalid else { return }
        background = UIApplication.shared.beginBackgroundTask(withName: "alethes upload") { [weak self] in
            Task { @MainActor in
                self?.release()
            }
        }
        #endif
    }

    private func release() {
        #if canImport(UIKit)
        guard background != .invalid else { return }
        UIApplication.shared.endBackgroundTask(background)
        background = .invalid
        #endif
    }

    private func drain() async {
        while !queue.isEmpty {
            let job = queue.removeFirst()
            let k = Self.key(job.dir)
            switch await run(job.dir, job.validator) {
            case .done, .refused:
                failures[k] = nil
                tarFailures[k] = nil
            case .later:
                let n = (failures[k] ?? 0) + 1
                failures[k] = n
                let delay = min(maxDelaySeconds, firstDelaySeconds * pow(2, Double(min(n, 16) - 1)))
                AlethesLog.app.notice("sending \(k): try \(n) did not get through; the next is in \(Int(delay)) s")
                let timer = Task { [weak self] in
                    try? await Task.sleep(nanoseconds: UInt64(delay * 1e9))
                    guard !Task.isCancelled else { return }
                    self?.send(job.dir, to: job.validator)
                }
                resting[k] = (job, timer)
            }
        }
        worker = nil
        release()
    }

    // 4xx means the examiner will not take this recording, except the codes that say "not here" or "not now".
    static func refusal(_ error: Error) -> Bool {
        guard case ValidatorError.http(_, let code, _) = error else { return false }
        // 409 is the examiner still busy with an earlier copy
        return (400..<500).contains(code) && ![404, 405, 408, 409, 429].contains(code)
    }

    private func run(_ dir: URL, _ validator: String) async -> Outcome {
        let k = Self.key(dir)
        guard var client = ValidatorClient(url: validator), let m = BundleFiles.load(dir: dir) else {
            states[k] = .failed("This recording cannot be read.")
            return .refused
        }
        client.stallSeconds = stallSeconds
        var record = UploadRecord.load(dir: dir).flatMap { $0.validator == client.base ? $0 : nil } ?? UploadRecord(validator: client.base)
        // while its notaries are near, the recording gets what it takes to be checked without them; the examiner does it if this fails
        if record.uploadedMs == nil {
            states[k] = .sending("starting", 0)
            let kept = await FastBundle.collect(dir)
            AlethesLog.app.notice("what the notaries know of \(k): \(kept ? "kept" : "not to be had now")")
        }
        let files = ValidatorClient.plan(bundle: dir, files: m).files
        let changed = ((try? FileManager.default.attributesOfItem(atPath: dir.appendingPathComponent("manifest.json").path))?[.modificationDate] as? Date)?.timeIntervalSince1970 ?? .infinity
        // an earlier try got every file across and failed later: do not send them twice
        let there = record.uploadedMs.map { Double($0) / 1000 >= changed } ?? false && files.allSatisfy { record.stored[$0.tail] == $0.bytes }
        record.status = "sending"
        record.message = nil
        record.save(dir: dir)
        let note: @Sendable (String, Double) -> Void = { [weak self] what, f in
            Task { @MainActor in
                if case .sending? = self?.states[k] {
                    self?.states[k] = .sending(what, f)
                }
            }
        }
        func settle(_ result: ValidationState) {
            let verdict = result.report?["verdict"]?.string ?? result.report?["status"]?.string
            record.status = "examined"
            record.verdict = verdict
            record.score = Score(result.report?["score"])
            record.session = m.session.hex
            record.updatedMs = nowMs()
            record.save(dir: dir)
            if let score = record.score { scores[k] = score }
            reports[k] = result
            states[k] = .examined(verdict)
            AlethesLog.app.notice("examined \(k): \(verdict ?? result.status)")
        }
        // it may have been judged already, sent by a try that was cut off or some other way
        states[k] = .sending("asking", 0)
        if let known = try? await client.report(m.session), let v = known.report?["verdict"]?.string, v != "error" {
            settle(known)
            return .done
        }
        let sending = record
        func upload(have: [String: Int]) async throws -> ValidatorClient.UploadResult {
            states[k] = .sending("starting", 0)
            var whole = false
            // a tar that keeps breaking after it has started gives way to single files, which keep what got across
            if (tarFailures[k] ?? 0) < Self.tarTries {
                let moved = Lock()
                nonisolated(unsafe) var began = false
                do {
                    whole = try await client.uploadTar(bundle: dir, files: m) { what, f in
                        if what == "bundle.tar", f > 0 {
                            moved.lock()
                            began = true
                            moved.unlock()
                        }
                        note(what, f)
                    }
                } catch {
                    moved.lock()
                    let started = began
                    moved.unlock()
                    if started, !(error is CancellationError) {
                        tarFailures[k, default: 0] += 1
                    }
                    throw error
                }
            }
            if whole {
                var sent = ValidatorClient.UploadResult()
                sent.sent = files.map(\.tail)
                sent.stored = Dictionary(files.map { ($0.tail, $0.bytes) }, uniquingKeysWith: { $1 })
                return sent
            }
            return try await client.upload(bundle: dir, files: m, have: have, progress: note) { stored in
                var r = sending
                r.stored = stored
                r.save(dir: dir)
            }
        }
        do {
            var sent = ValidatorClient.UploadResult()
            if !there {
                record.uploadedMs = nil
                sent = try await upload(have: record.stored)
                record.stored = sent.stored
                record.uploadedMs = nowMs()
            }
            record.status = "examining"
            record.save(dir: dir)
            states[k] = .examining
            var result: ValidationState
            do {
                result = try await client.examine(m.session, pollSeconds: pollSeconds, progress: { _, _ in })
            } catch ValidatorError.http(_, let code, _) where (there || !sent.skipped.isEmpty) && (400..<500).contains(code) {
                // the examiner no longer has what it once confirmed: send everything again
                AlethesLog.app.error("the examiner answered HTTP \(code) about files it had confirmed; sending them all")
                record.uploadedMs = nil
                record.stored = [:]
                record.save(dir: dir)
                sent = try await upload(have: [:])
                record.stored = sent.stored
                record.uploadedMs = nowMs()
                record.save(dir: dir)
                states[k] = .examining
                result = try await client.examine(m.session, pollSeconds: pollSeconds, progress: { _, _ in })
            }
            settle(result)
            return .done
        } catch {
            let why = error is CancellationError ? "Sending was cancelled." : describe(error)
            let refused = Self.refusal(error)
            record.status = refused ? "refused" : "failed"
            record.message = why
            record.updatedMs = nowMs()
            // what was confirmed before the failure is kept for the next try
            if record.uploadedMs == nil, let partial = UploadRecord.load(dir: dir)?.stored {
                record.stored = partial
            }
            record.save(dir: dir)
            states[k] = refused ? .failed(why) : .retrying(why)
            AlethesLog.app.error("sending \(k) \(refused ? "was refused" : "did not get through"): \(why)")
            return refused ? .refused : .later
        }
    }
}
