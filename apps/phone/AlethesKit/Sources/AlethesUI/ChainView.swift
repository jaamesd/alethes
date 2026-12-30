import SwiftUI

// What bounds the time of one frame: randomness nobody knew before, the pattern made from it,
// the frame that filmed the pattern, the frame's hash, the first signature on that hash.
public struct Chain: Sendable {
    // ms from the start of the recording, in that order
    public var at: [Double]
    public var from: String
    public var by: String
    public var sources: [String]
    public var rgb: [UInt8]?
    public var rgb2: [UInt8]?

    public var hops: [Double] { zip(at.dropFirst(), at).map { $0 - $1 } }
    public var total: Double { at[4] - at[0] }
    public static let names = ["to show", "to film", "to hash", "to sign"]
}

public final class ChainModel: @unchecked Sendable {
    private let index: LoopIndex
    // one per stretch of film, by time
    private let hashes: [(node: Int, film: ClosedRange<Double>)]
    // where the video starts and ends in the graph's time
    public let startMs: Double
    public let endMs: Double
    public let start: Date
    public private(set) var all: [Chain?] = []
    public private(set) var typicalMs: Double?

    // What is on screen takes this long to be in the camera's picture; the examiner measures it from
    // the codes it reads, and without its word the usual figure is taken.
    public static let usualLagMs = 40.0
    private let lagMs: Double

    public init(_ g: LoopGraph, lagMs: Double? = nil) {
        self.lagMs = lagMs ?? Self.usualLagMs
        index = LoopIndex(g)
        hashes = g.nodes.enumerated().compactMap { i, n in n.film.map { (i, $0) } }.sorted { $0.film.lowerBound < $1.film.lowerBound }
        startMs = hashes.first?.film.lowerBound ?? 0
        endMs = max(startMs + 1, hashes.last?.film.upperBound ?? g.endMs)
        start = Date(timeIntervalSince1970: (g.t0 + startMs) / 1000)
        // every frame where each has its own hash, otherwise an even sample
        let steps = 240.0
        all = perFrame ? hashes.map { chain(at: $0.film.lowerBound) } : hashes.isEmpty ? [] : (0..<Int(steps)).map { chain(at: startMs + (Double($0) + 0.5) / steps * (endMs - startMs)) }
        let totals = all.compactMap { $0?.total }.sorted()
        typicalMs = totals.isEmpty ? nil : totals[totals.count / 2]
    }

    private var perFrame: Bool { (endMs - startMs) / Double(max(1, hashes.count)) < 100 }

    public func chain(at asked: Double) -> Chain? {
        guard !hashes.isEmpty, let first = index.slots.first else { return nil }
        let n = index.graph.nodes
        // times are rounded to a millisecond
        let own = hashes.first { asked + 1 < $0.film.upperBound } ?? hashes[hashes.count - 1]
        let hash = own.node, t = perFrame ? own.film.lowerBound : asked
        // the pattern this frame can show, not the one drawn at the same instant
        let seen = perFrame ? t - lagMs : t
        let q = index.slots.last { n[$0].t <= seen } ?? first
        guard let tick = index.from(q, .tick).max(by: { n[$0].t < n[$1].t }),
              let signed = index.out[hash].filter({ n[$0].kind == .receipt }).min(by: { n[$0].t < n[$1].t }) else { return nil }
        var at = [n[tick].t, n[q].t, t, n[hash].t, n[signed].t]
        for i in 1..<5 { at[i] = min(at[4], max(at[i - 1], at[i])) }
        let sources = index.supply(q).map { Self.source(n[$0].label) }
        return Chain(at: at, from: n[tick].lane, by: n[signed].lane, sources: Array(NSOrderedSet(array: sources)) as? [String] ?? [], rgb: n[q].rgb, rgb2: n[q].rgb2)
    }

    // every public source any pattern took in
    public var sources: [String] {
        Set(index.graph.nodes.filter { $0.kind == .beacon }.map { Self.source($0.label) }).sorted()
    }

    static func source(_ label: String) -> String {
        for (key, name) in [("digicert", "DigiCert"), ("globalsign", "GlobalSign"), ("freetsa", "FreeTSA"), ("opentimestamps", "OpenTimestamps"), ("roughtime", "Roughtime")] where label.lowercased().contains(key) { return name }
        let name = label.replacingOccurrences(of: #"( [\d.]+|/.*)$"#, with: "", options: .regularExpression)
        return name.prefix(1).uppercased() + name.dropFirst()
    }
}

// The chain for the frame on screen, and what the uncertainty was made of all the way through. Drag to move through the video.
struct ChainView: View {
    let model: ChainModel
    let timeMs: Double
    var playing = false
    var seek: (Double) -> Void = { _ in }

    static let colours: [Color] = [.purple, .yellow, .teal, .blue]

    var body: some View {
        // numbers that change thirty times a second cannot be read
        let shown = playing ? (timeMs / 150).rounded(.down) * 150 : timeMs
        VStack(alignment: .leading, spacing: 10) {
            if let c = model.chain(at: model.startMs + shown) { hops(c) }
            chart.frame(height: 56)
        }
    }

    private func hops(_ c: Chain) -> some View {
        let worst = c.hops.max() ?? 0
        let stops = [("Random", c.from), ("Pattern", c.sources.first ?? ""), ("Frame", ""), ("Hash", ""), ("Signed", c.by)]
        return HStack(alignment: .top, spacing: 0) {
            ForEach(0..<5, id: \.self) { i in
                VStack(spacing: 3) {
                    mark(i, c).frame(width: 15, height: 15).padding(.top, 17)
                    Text(stops[i].0).font(.caption2.weight(.semibold))
                    Text(stops[i].1.replacingOccurrences(of: "Notary ", with: "by ")).font(.system(size: 9)).foregroundStyle(.secondary)
                }
                .lineLimit(1)
                .fixedSize()
                .frame(width: 40)
                if i < 4 {
                    let big = c.hops[i] == worst
                    VStack(spacing: 2) {
                        Text("\(Int(c.hops[i].rounded())) ms").font(.system(size: big ? 13 : 11, weight: big ? .bold : .medium)).monospacedDigit().frame(height: 16, alignment: .bottom)
                        Arrow(width: big ? 4 : 2).foregroundStyle(Self.colours[i]).frame(height: 15)
                        Text(Chain.names[i]).font(.system(size: 9)).foregroundStyle(.secondary).padding(.top, 2)
                    }
                    .lineLimit(1)
                    .minimumScaleFactor(0.7)
                    .frame(maxWidth: .infinity)
                }
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(zip(Chain.names, c.hops).map { "\(Int($1.rounded())) milliseconds \($0)" }.joined(separator: ", "))
    }

    @ViewBuilder
    private func mark(_ i: Int, _ c: Chain) -> some View {
        if i == 0 || i == 4 {
            Circle().fill(.secondary)
        } else if i == 1, let a = c.rgb {
            VStack(spacing: 0) {
                Color(rgb: a)
                Color(rgb: c.rgb2 ?? a)
            }
            .clipShape(RoundedRectangle(cornerRadius: 4))
        } else {
            RoundedRectangle(cornerRadius: 4).fill(.secondary)
        }
    }

    private var chart: some View {
        GeometryReader { geo in
            Canvas { ctx, size in
                let totals = model.all.compactMap { $0?.total }.sorted()
                guard !totals.isEmpty else { return }
                let most = max(150, totals[Int(Double(totals.count - 1) * 0.985)]) * 1.1, step = size.width / CGFloat(model.all.count)
                for (i, c) in model.all.enumerated() {
                    guard let c else { continue }
                    var y = size.height
                    for (k, hop) in c.hops.enumerated() {
                        let tall = min(y, CGFloat(hop / most) * size.height)
                        y -= tall
                        ctx.fill(Path(CGRect(x: CGFloat(i) * step, y: y, width: step + 0.5, height: tall)), with: .color(Self.colours[k]))
                    }
                }
                let mark = [50.0, 100, 200, 500, 1000].last { $0 < most * 0.8 } ?? 50, y = size.height * (1 - CGFloat(mark / most))
                ctx.stroke(Path { $0.move(to: CGPoint(x: 0, y: y)); $0.addLine(to: CGPoint(x: size.width, y: y)) }, with: .color(.primary.opacity(0.4)), style: StrokeStyle(lineWidth: 0.7, dash: [3, 4]))
                ctx.draw(Text("\(Int(mark)) ms").font(.system(size: 9, weight: .medium)), at: CGPoint(x: size.width - 2, y: y - 2), anchor: .bottomTrailing)
                let x = CGFloat(min(1, max(0, timeMs / (model.endMs - model.startMs)))) * size.width
                ctx.fill(Path(CGRect(x: x - 1, y: 0, width: 2, height: size.height)), with: .color(.primary))
            }
            .contentShape(Rectangle())
            .gesture(DragGesture(minimumDistance: 0).onChanged { seek(Double(max(0, min(1, $0.location.x / geo.size.width))) * (model.endMs - model.startMs)) })
        }
        .accessibilityLabel("Uncertainty through the recording, typically \(Int(model.typicalMs ?? 0)) milliseconds")
    }
}

private struct Arrow: Shape {
    let width: CGFloat

    func path(in r: CGRect) -> Path {
        let head = width * 2 + 3, y = r.midY
        var p = Path(CGRect(x: r.minX + 5, y: y - width / 2, width: max(0, r.width - 9 - head), height: width))
        p.move(to: CGPoint(x: r.maxX - 4, y: y))
        p.addLine(to: CGPoint(x: r.maxX - 4 - head, y: y - head * 0.6))
        p.addLine(to: CGPoint(x: r.maxX - 4 - head, y: y + head * 0.6))
        p.closeSubpath()
        return p
    }
}
