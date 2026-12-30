#if os(iOS)
import AVFoundation
import UIKit

// Says out loud what the person is asked to do. A mirror turns text round and text would spoil the colour
// between the codes, so in front of one the voice is all there is.
@MainActor
final class Prompter {
    private let voice = AVSpeechSynthesizer()
    private var shared = false
    private let tap = UIImpactFeedbackGenerator(style: .medium)

    // The first words of a new synthesizer take a moment, so silent ones go first.
    // With `shared`, the microphone's session is already up, and stays the one that decides.
    func prepare(shared: Bool) {
        self.shared = shared
        if !shared {
            // heard with the ring switch on silent too
            try? AVAudioSession.sharedInstance().setCategory(.playback, options: [.duckOthers])
            try? AVAudioSession.sharedInstance().setActive(true)
        }
        let first = AVSpeechUtterance(string: "ready")
        first.volume = 0
        voice.speak(first)
        tap.prepare()
    }

    func say(_ words: String) {
        voice.stopSpeaking(at: .immediate)
        voice.speak(AVSpeechUtterance(string: words))
        tap.impactOccurred()
        tap.prepare()
    }

    func stop() {
        voice.stopSpeaking(at: .immediate)
        if !shared { try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation) }
    }
}
#endif
