import Foundation

// Public randomness the recorder fetches itself, so patterns keep an outside input when every
// notary is gone. Each source runs in a task of its own and only ever reports through `found`.
final class BeaconFetcher: @unchecked Sendable {
    static let drandChain = "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971"
    static let drandOrigins = ["https://api.drand.sh", "https://drand.cloudflare.com"]
    static let arbitrum = URL(string: "https://arb1.arbitrum.io/rpc")!
    static let maxBackoff = 60.0

    private let session: URLSession
    private var tasks: [Task<Void, Never>] = []

    init(found: @escaping @Sendable (Block) -> Void) {
        let c = URLSessionConfiguration.ephemeral
        c.timeoutIntervalForRequest = 4
        // says nothing about who is asking
        c.httpAdditionalHeaders = ["User-Agent": "beacon-client/1"]
        c.httpCookieStorage = nil
        c.urlCache = nil
        session = URLSession(configuration: c)
        let s = session
        tasks = [
            Self.poll(every: 3, found) { try await Self.drand(s) },
            Self.poll(every: 1, found) { try await Self.newestArbitrum(s) },
        ]
    }

    func stop() {
        tasks.forEach { $0.cancel() }
        // a task that is moving on to another origin would crash on a session that is already closed
        Task.detached { [tasks, session] in
            for t in tasks { await t.value }
            session.invalidateAndCancel()
        }
    }

    private static func poll(every: Double, _ found: @escaping @Sendable (Block) -> Void, _ fetch: @escaping @Sendable () async throws -> Block) -> Task<Void, Never> {
        Task.detached(priority: .utility) {
            var last: UInt64?
            var wait = every
            while !Task.isCancelled {
                do {
                    let b = try await fetch()
                    if last.map({ b.seq > $0 }) ?? true {
                        last = b.seq
                        found(b)
                    }
                    wait = every
                } catch {
                    wait = min(wait * 2, maxBackoff)
                }
                try? await Task.sleep(for: .seconds(wait))
            }
        }
    }

    private static func object(_ s: URLSession, _ r: URLRequest) async throws -> [String: Any] {
        let (data, response) = try await s.data(for: r)
        guard (response as? HTTPURLResponse)?.statusCode == 200, let o = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw ProtoError("beacon refused")
        }
        return o
    }

    private static func block(_ source: String, _ seq: UInt64?, _ hex: String?) throws -> Block {
        guard let seq, let value = hex.flatMap(Hex.decode), value.count == 32 else { throw ProtoError("malformed \(source) beacon") }
        return .beacon(source: source, seq: seq, value: value)
    }

    static func drand(_ s: URLSession) async throws -> Block {
        var failure: Error = ProtoError("no drand origin")
        for origin in drandOrigins {
            try Task.checkCancellation()
            do {
                let v = try await object(s, URLRequest(url: URL(string: "\(origin)/\(drandChain)/public/latest")!))
                return try block("drand/\(drandChain)", Wire.unsigned(v["round"]), v["randomness"] as? String)
            } catch { failure = error }
        }
        throw failure
    }

    static func newestArbitrum(_ s: URLSession) async throws -> Block {
        var r = URLRequest(url: arbitrum)
        r.httpMethod = "POST"
        r.setValue("application/json", forHTTPHeaderField: "Content-Type")
        r.httpBody = Data(#"{"jsonrpc":"2.0","id":1,"method":"eth_getBlockByNumber","params":["latest",false]}"#.utf8)
        let v = try await object(s, r)["result"] as? [String: Any]
        let number = (v?["number"] as? String).flatMap { UInt64($0.dropFirst(2), radix: 16) }
        return try block("arbitrum", number, (v?["hash"] as? String).map { String($0.dropFirst(2)) })
    }
}
