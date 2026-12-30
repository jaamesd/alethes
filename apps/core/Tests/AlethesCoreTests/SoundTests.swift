import Foundation
import Testing
@testable import AlethesCore

@Suite struct Sound {
    @Test func theIssuedSoundIsTheProtocols() {
        let x = IssuedSound.samples(seed: Array(0...31))
        #expect(x.count == 9600)
        for (t, v) in [(0, 0), (100, 0.014397), (1000, -0.018953), (4800, 0.116128), (9000, 0.376108), (9599, -0.000011)] as [(Int, Float)] {
            #expect(abs(x[t] - v) < 2e-6, "sample \(t): \(x[t]), not \(v)")
        }
    }

    // a tone's level in what is kept, as a share of its level in the room
    private func kept(_ f: Double, part: UInt8) -> Double {
        var r = RoomSound(start: 1000, mains: 60), out = [Data]()
        let x = (0..<96000).map { Float(0.01 * sin(2 * .pi * f * Double($0) / 48000)) }
        for i in stride(from: 0, to: x.count, by: 1024) { out += r.push(Array(x[i..<min(x.count, i + 1024)])) }
        out += r.finish()
        let s = out.filter { $0[4] == part }.flatMap { d in d.dropFirst(20).withUnsafeBytes { Array($0.bindMemory(to: Int16.self)) } }
        let mid = s[(s.count / 3)..<(2 * s.count / 3)], gain = Double(part == 0 ? RoomSound.humGain : RoomSound.echoGain)
        return (mid.reduce(0) { $0 + Double($1) * Double($1) } / Double(mid.count) * 2).squareRoot() / 32767 / gain / 0.01
    }

    @Test func onlyTheHumAndTheHighBandAreKept() {
        for f in [60.0, 61, 120, 960] { #expect(abs(kept(f, part: 0) - 1) < 0.02, "\(f) Hz") }
        for f in [16000.0, 19000] { #expect(abs(kept(f, part: 1) - 1) < 0.02, "\(f) Hz") }
        for f in [90.0, 147, 330, 1100, 2000, 2950, 3000, 5940] { #expect(kept(f, part: 0) < 0.002, "\(f) Hz") }
        for f in [120.0, 1000, 4000, 8000, 14000] { #expect(kept(f, part: 1) < 0.002, "\(f) Hz") }
    }

    @Test func nothingMovesInTime() {
        var r = RoomSound(start: 5000, mains: 60), out = [Data]()
        var x = [Float](repeating: 0, count: 48000)
        let s = IssuedSound.samples(seed: Array(0...31))
        for t in 0..<9600 { x[20000 + t] = s[t] * 0.5 / RoomSound.echoGain }
        out = r.push(x) + r.finish()
        let high = out.filter { $0[4] == 1 }
        #expect(high.count == 5)
        let y = high.flatMap { d in d.dropFirst(20).withUnsafeBytes { Array($0.bindMemory(to: Int16.self)) } }
        #expect(y.count == 48000)
        #expect(abs(Double(y[24800]) / 32767 - Double(s[4800]) * 0.5) < 0.01 && abs(Double(y[29000]) / 32767 - Double(s[9000]) * 0.5) < 0.02)
        let times = high.map { d in Double(bitPattern: d[12..<20].withUnsafeBytes { UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self)) }) }
        #expect(times == [5000, 5200, 5400, 5600, 5800])
    }
}
