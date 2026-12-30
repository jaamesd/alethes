#if os(iOS)
import AVFoundation
import AlethesCore
import AlethesKit

// Plays each moment's issued sound and keeps the two parts of the room's sound an examiner can use
// (docs/PROTOCOL.md, "Sound and place"). Everything else the microphone hears is dropped here.
final class SoundLoop: @unchecked Sendable {
    // under the voice, over a quiet room
    static let level: Float = 0.25
    // from picking the newest slot to its sound leaving the speaker: time to make it and hand it over
    private static let lead = 0.05

    private let engine = AVAudioEngine(), player = AVAudioPlayerNode()
    private let work = DispatchQueue(label: "alethes.sound", qos: .userInitiated)
    private let lock = NSLock()
    private var newest: (slot: UInt64, seed: [UInt8])?
    private var last: UInt64?
    private var timer: DispatchSourceTimer?
    private var room: RoomSound?
    // the end of the sound taken so far, on the host clock
    private var heardTo = 0.0
    private var kept: (@Sendable ([Data]) -> Void)?
    private var wallMs: (@Sendable (Double) -> Double)?
    private var next = 0.0
    private(set) var played = 0
    private(set) var restarts = 0
    private var triedAt = -Double.infinity

    static func allowed() async -> Bool { await AVAudioApplication.requestRecordPermission() }

    // Before the recording: starting the audio hardware takes a while.
    // The earpiece and the front microphone face what the screen faces, so the echo off a mirror reaches them. The loudspeaker, in the
    // bottom edge, is for when words must be heard at arm's length.
    func prepare(aloud: Bool) throws {
        let s = AVAudioSession.sharedInstance()
        try s.setCategory(.playAndRecord, mode: .measurement, options: aloud ? [.defaultToSpeaker, .duckOthers] : [.duckOthers])
        try s.setPreferredSampleRate(IssuedSound.rate)
        try s.setPreferredIOBufferDuration(0.01)
        try s.setAllowHapticsAndSystemSoundsDuringRecording(true)
        engine.attach(player)
        try run()
    }

    private func run() throws {
        let s = AVAudioSession.sharedInstance()
        try s.setActive(true)
        if let mic = s.availableInputs?.first(where: { $0.portType == .builtInMic }), let front = mic.dataSources?.first(where: { $0.orientation == .front }) {
            try? mic.setPreferredDataSource(front)
            try? s.setPreferredInput(mic)
        }
        let input = engine.inputNode.outputFormat(forBus: 0)
        guard input.sampleRate == IssuedSound.rate, input.channelCount > 0, let mono = AVAudioFormat(standardFormatWithSampleRate: IssuedSound.rate, channels: 1) else {
            throw FastError("the microphone does not run at 48 kHz")
        }
        engine.connect(player, to: engine.mainMixerNode, format: mono)
        engine.inputNode.installTap(onBus: 0, bufferSize: 4800, format: input) { [weak self] b, t in self?.heard(b, t) }
        engine.prepare()
        try engine.start()
        player.play()
    }

    // Which way the sound went out and came in, and how loud: an echo can only be asked for where it could be heard.
    var route: CaptureInfo.Extra.Sound {
        let s = AVAudioSession.sharedInstance(), r = s.currentRoute
        return .init(output: r.outputs.map(\.portType.rawValue).joined(separator: "+"), microphone: r.inputs.map { $0.selectedDataSource?.dataSourceName ?? $0.portName }.joined(separator: "+"),
                     volume: (Double(s.outputVolume) * 100).rounded() / 100, level: Double(Self.level))
    }

    func begin(wallMs: @escaping @Sendable (Double) -> Double, kept: @escaping @Sendable ([Data]) -> Void) {
        work.async { [self] in
            self.wallMs = wallMs
            self.kept = kept
            let t = DispatchSource.makeTimerSource(queue: work)
            next = FastRecorder.hostNow + 0.1
            t.schedule(deadline: .now() + 0.1 - Self.lead, repeating: IssuedSound.seconds, leeway: .milliseconds(1))
            t.setEventHandler { [weak self] in self?.play() }
            t.resume()
            timer = t
        }
    }

    // From the drawing thread, as each slot goes up.
    func slot(_ n: UInt64, _ seed: [UInt8]) { lock.withLock { newest = (n, seed) } }

    // An alarm, a call or a plug put in stops the engine, while the player goes on saying that it plays.
    private func again() {
        guard FastRecorder.hostNow - triedAt > 1 else { return }
        triedAt = FastRecorder.hostNow
        player.stop()
        engine.stop()
        engine.inputNode.removeTap(onBus: 0)
        do {
            try run()
            restarts += 1
        } catch {
            AlethesLog.app.error("the sound could not be started again: \(describe(error))")
        }
    }

    private func play() {
        guard engine.isRunning else { return again() }
        let s = AVAudioSession.sharedInstance(), now = FastRecorder.hostNow
        while next < now + 0.01 { next += IssuedSound.seconds }
        guard let (slot, seed) = lock.withLock({ newest }), slot != last, let wallMs,
              let b = AVAudioPCMBuffer(pcmFormat: player.outputFormat(forBus: 0), frameCapacity: AVAudioFrameCount(IssuedSound.count)) else { return }
        last = slot
        let x = IssuedSound.samples(seed: seed)
        b.frameLength = AVAudioFrameCount(x.count)
        for i in x.indices { b.floatChannelData![0][i] = x[i] * Self.level }
        let at = max(next, FastRecorder.hostNow + 0.005)
        player.scheduleBuffer(b, at: AVAudioTime(hostTime: AVAudioTime.hostTime(forSeconds: at)))
        next = at + IssuedSound.seconds
        played += 1
        kept?([InfoBlock.played(slot: slot, timeMs: wallMs(at + s.outputLatency))])
    }

    private func heard(_ b: AVAudioPCMBuffer, _ t: AVAudioTime) {
        guard t.isHostTimeValid, let p = b.floatChannelData?[0] else { return }
        let x = Array(UnsafeBufferPointer(start: p, count: Int(b.frameLength)))
        let at = AVAudioTime.seconds(forHostTime: t.hostTime) - AVAudioSession.sharedInstance().inputLatency
        work.async { [self] in
            guard let wallMs, let kept else { return }
            // after a break the sound starts anew, at its own time
            if let r = room, abs(at - heardTo) > 0.02 {
                var r = r
                kept(r.finish())
                room = nil
            }
            if room == nil { room = RoomSound(start: wallMs(at), mains: Self.mains) }
            heardTo = at + Double(x.count) / IssuedSound.rate
            kept(room!.push(x))
        }
    }

    // Returns once all that was heard has been handed on.
    func stop() async {
        await withCheckedContinuation { c in
            work.async { [self] in
                timer?.cancel()
                timer = nil
                if var r = room { kept?(r.finish()) }
                (room, kept, wallMs) = (nil, nil, nil)
                c.resume()
            }
        }
        engine.inputNode.removeTap(onBus: 0)
        player.stop()
        engine.stop()
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }

    // The mains' frequency where the phone is set to be. Japan has both and is left at 50.
    static var mains: Double {
        let sixty: Set = ["US", "CA", "MX", "BR", "CO", "VE", "EC", "PE", "KR", "TW", "PH", "SA", "CU", "DO", "GT", "HN", "NI", "SV", "CR", "PA", "PR", "BS", "BZ", "GY", "SR", "TT", "LR", "GU", "VI", "KY", "BM", "AW"]
        return sixty.contains(Locale.current.region?.identifier ?? "US") ? 60 : 50
    }
}
#endif
