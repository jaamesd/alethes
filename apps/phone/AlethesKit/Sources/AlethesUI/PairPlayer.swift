import AVKit
import SwiftUI

// One or two camera videos under a single play button and clock.
@MainActor
final class PairPlayback: ObservableObject {
    @Published private(set) var players: [AVPlayer] = []
    @Published private(set) var playing = false
    @Published private(set) var timeMs = 0.0
    private var clock: Clock?

    // the player must be told before its observer goes away
    private final class Clock {
        let player: AVPlayer, token: Any
        init(_ player: AVPlayer, _ token: Any) { (self.player, self.token) = (player, token) }
        deinit { player.removeTimeObserver(token) }
    }
    private var ended: NSObjectProtocol?

    func open(front: URL, back: URL?) {
        guard players.isEmpty else { return }
        players = [front, back].compactMap { $0 }.map {
            let p = AVPlayer(url: $0)
            // needed to start both at one host time
            p.automaticallyWaitsToMinimizeStalling = false
            p.actionAtItemEnd = .pause
            return p
        }
        clock = Clock(players[0], players[0].addPeriodicTimeObserver(forInterval: CMTime(value: 1, timescale: 30), queue: .main) { [weak self] t in
            MainActor.assumeIsolated { self?.timeMs = t.seconds * 1000 }
        })
        ended = NotificationCenter.default.addObserver(forName: AVPlayerItem.didPlayToEndTimeNotification, object: players[0].currentItem, queue: .main) { [weak self] _ in
            Task { @MainActor in self?.rewind() }
        }
    }

    func seek(_ ms: Double) {
        pause()
        let t = CMTime(seconds: ms / 1000, preferredTimescale: 600)
        players.forEach { $0.seek(to: t, toleranceBefore: .zero, toleranceAfter: .zero) }
    }

    func toggle() {
        playing ? pause() : play()
    }

    private func play() {
        guard let first = players.first else { return }
        let t = first.currentTime()
        let start = CMTimeAdd(CMClockGetTime(CMClockGetHostTimeClock()), CMTime(value: 150, timescale: 1000))
        players.forEach { $0.setRate(1, time: t, atHostTime: start) }
        playing = true
    }

    func pause() {
        players.forEach { $0.pause() }
        playing = false
    }

    private func rewind() {
        pause()
        players.forEach { $0.seek(to: .zero, toleranceBefore: .zero, toleranceAfter: .zero) }
    }

    deinit {
        if let ended { NotificationCenter.default.removeObserver(ended) }
    }
}

struct PairPlayer: View {
    @ObservedObject var playback: PairPlayback

    var body: some View {
        ZStack {
            HStack(spacing: 2) {
                if playback.players.isEmpty {
                    ProgressView().frame(maxWidth: .infinity, maxHeight: .infinity)
                }
                ForEach(Array(playback.players.enumerated()), id: \.offset) { _, p in
                    VideoPlayer(player: p)
                        .allowsHitTesting(false)
                }
            }
            if !playback.players.isEmpty, !playback.playing {
                Image(systemName: "play.fill")
                    .font(.title)
                    .foregroundStyle(.white)
                    .frame(width: 64, height: 64)
                    .background(.black.opacity(0.55), in: Circle())
            }
        }
        .frame(height: 360)
        .clipped()
        .overlay(alignment: .bottom) {
            if playback.players.count > 1 {
                HStack {
                    ForEach(["Front", "Back"], id: \.self) {
                        Text($0)
                            .font(.caption.bold())
                            .padding(.horizontal, 10)
                            .padding(.vertical, 4)
                            .background(.black.opacity(0.55), in: Capsule())
                            .foregroundStyle(.white)
                            .frame(maxWidth: .infinity)
                    }
                }
                .padding(.bottom, 14)
            }
        }
        .background(.black)
        .contentShape(Rectangle())
        .onTapGesture { playback.toggle() }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(playback.playing ? "Pause video" : "Play video")
        .accessibilityAddTraits(.isButton)
        .accessibilityAction { playback.toggle() }
    }
}
