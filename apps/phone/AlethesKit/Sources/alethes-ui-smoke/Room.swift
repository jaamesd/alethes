import AVFoundation
import AlethesCore

// What a recording would keep of a sound file, as one sound file per part.
func keepRoom(_ file: URL, out: URL) throws {
    let f = try AVAudioFile(forReading: file, commonFormat: .pcmFormatFloat32, interleaved: false)
    guard f.fileFormat.sampleRate == IssuedSound.rate, let b = AVAudioPCMBuffer(pcmFormat: f.processingFormat, frameCapacity: AVAudioFrameCount(f.length)) else { print("needs 48 kHz"); exit(2) }
    try f.read(into: b)
    let x = Array(UnsafeBufferPointer(start: b.floatChannelData![0], count: Int(b.frameLength)))
    let clock = Date()
    var r = RoomSound(start: 0, mains: 60), blocks = [Data]()
    for i in stride(from: 0, to: x.count, by: 4800) { blocks += r.push(Array(x[i..<min(x.count, i + 4800)])) }
    blocks += r.finish()
    let filter = Date().timeIntervalSince(clock), again = Date()
    for i in UInt8(0)..<20 { _ = IssuedSound.samples(seed: [UInt8](repeating: i, count: 32)) }
    print(String(format: "%.1f s of sound filtered in %.0f ms, %d bytes kept a second; an issued sound made in %.2f ms", Double(x.count) / 48000, filter * 1000, blocks.reduce(0) { $0 + $1.count } * 48000 / x.count, Date().timeIntervalSince(again) * 50))
    for (part, name, rate) in [(UInt8(0), "hum", RoomSound.humRate), (1, "high", IssuedSound.rate)] {
        let s = blocks.filter { $0[4] == part }.flatMap { d in d.dropFirst(20).withUnsafeBytes { Array($0.bindMemory(to: Int16.self)) } }
        let to = AVAudioPCMBuffer(pcmFormat: AVAudioFormat(standardFormatWithSampleRate: rate, channels: 1)!, frameCapacity: AVAudioFrameCount(s.count))!
        to.frameLength = AVAudioFrameCount(s.count)
        for i in s.indices { to.floatChannelData![0][i] = Float(s[i]) / 32767 }
        try AVAudioFile(forWriting: out.appendingPathComponent(name + ".wav"), settings: to.format.settings).write(from: to)
    }
}
