import Foundation

// A recording's objects and what each was made from, whichever protocol made it. An edge runs
// from a thing to what was made with it; times are ms from the start of the recording.
public struct LoopGraph: Sendable {
    public enum Kind: String, Sendable, CaseIterable {
        case open, tick, receipt, commit, slot, beacon, close
    }

    public struct Node: Sendable {
        public var id: String
        public var kind: Kind
        // who made it: a notary's name, or what it is
        public var lane: String
        public var t: Double
        public var label: String
        public var rgb: [UInt8]?
        // the lower half's colour, where a pattern has two
        public var rgb2: [UInt8]?
        public var colour: String?
        public var value: String?
        // for a hash, the film it covers
        public var film: ClosedRange<Double>?

        public init(id: String, kind: Kind, lane: String, t: Double, label: String, rgb: [UInt8]? = nil, rgb2: [UInt8]? = nil, colour: String? = nil, value: String? = nil, film: ClosedRange<Double>? = nil) {
            self.id = id
            self.kind = kind
            self.lane = lane
            self.t = t
            self.label = label
            self.rgb = rgb
            self.rgb2 = rgb2
            self.colour = colour
            self.value = value
            self.film = film
        }
    }

    public var nodes: [Node]
    public var edges: [(from: String, to: String)]
    public var endMs: Double
    // the wall clock at the graph's zero
    public var t0: Double

    public init(nodes: [Node], edges: [(from: String, to: String)], endMs: Double, t0: Double) {
        self.t0 = t0
        self.nodes = nodes
        self.edges = edges
        self.endMs = endMs
    }

    public init(_ g: GraphModel) {
        let t0 = Double(g.t0)
        self.t0 = t0
        // lanes are named "ticks <key>" and "receipts <key>"; a notary is called by its letter here
        var letters = [String: String]()
        func lane(_ title: String) -> String {
            guard let key = ["ticks ", "receipts "].first(where: title.hasPrefix).map({ String(title.dropFirst($0.count)) }) else { return title }
            if letters[key] == nil { letters[key] = "Notary \(String(UnicodeScalar(UInt8(65 + min(letters.count, 25)))))" }
            return letters[key] ?? title
        }
        nodes = g.nodes.map { n in
            let kind: Kind
            switch n.kind {
            case .beacon: kind = .beacon
            case .tick: kind = .tick
            case .slot: kind = .slot
            case .open: kind = .open
            case .commit: kind = .commit
            case .close: kind = .close
            case .receipt: kind = .receipt
            }
            return Node(id: n.id, kind: kind, lane: lane(g.lanes[n.lane].title), t: Double(n.timeMs) - t0, label: n.title, rgb: n.rgb,
                        colour: n.details.first { $0.0 == "colour" }?.1, value: n.details.first { $0.0 == "value" || $0.0 == "randomness" }?.1)
        }
        edges = g.edges.map { (g.nodes[$0.from].id, g.nodes[$0.to].id) }
        endMs = Double(g.durationMs)
        // in the block-less protocol each hash covers the film since the one before
        var last = 0.0
        for i in nodes.indices.filter({ nodes[$0].kind == .commit }).sorted(by: { nodes[$0].t < nodes[$1].t }) {
            nodes[i].film = last...max(last, nodes[i].t)
            last = nodes[i].t
        }
    }

    public func count(_ kind: Kind) -> Int { nodes.filter { $0.kind == kind }.count }
}

// The graph's links by position, made once.
public final class LoopIndex: @unchecked Sendable {
    public let graph: LoopGraph
    // by time
    let order: [Int]
    let into: [[Int]]
    let out: [[Int]]
    let slots: [Int]

    public init(_ g: LoopGraph) {
        graph = g
        let at = Dictionary(g.nodes.enumerated().map { ($1.id, $0) }, uniquingKeysWith: { a, _ in a })
        var i = [[Int]](repeating: [], count: g.nodes.count), o = i
        for e in g.edges {
            guard let a = at[e.from], let b = at[e.to], a != b else { continue }
            i[b].append(a)
            o[a].append(b)
        }
        into = i
        out = o
        order = g.nodes.indices.sorted { g.nodes[$0].t < g.nodes[$1].t }
        slots = order.filter { g.nodes[$0].kind == .slot }
    }

    func from(_ n: Int, _ kind: LoopGraph.Kind) -> [Int] { into[n].filter { graph.nodes[$0].kind == kind } }

    // Public randomness a pattern took in: named by it directly in the block protocol, through the notaries' ticks before that.
    func supply(_ q: Int) -> [Int] {
        let direct = from(q, .beacon)
        if !direct.isEmpty { return direct }
        var seen = Set(from(q, .tick)), todo = Array(seen), got = [Int]()
        let floor = graph.nodes[q].t - 4000
        while let n = todo.popLast() {
            for k in into[n] where graph.nodes[k].t >= floor && seen.insert(k).inserted {
                todo.append(k)
                if graph.nodes[k].kind == .beacon { got.append(k) }
            }
        }
        return got
    }
}
