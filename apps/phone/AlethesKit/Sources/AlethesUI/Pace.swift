import Foundation

// iOS takes an app off the fast cores while its work is light, as filming is, and the cameras' and the encoder's own work slows with it:
// a frame then reaches its hash 4 ms later. One thread busy half of the time keeps them on; more than half gets in the way.
final class Pace: @unchecked Sendable {
    private static let period = 0.008
    private let lock = NSLock()
    private var run = 0

    func start() {
        #if os(iOS)
        let mine = lock.withLock { run += 1; return run }
        let t = Thread { [weak self] in
            var x = 1.0
            while let self, self.lock.withLock({ self.run == mine }) {
                // a hot phone slows down by itself, and this would only add to it
                if ProcessInfo.processInfo.thermalState.rawValue >= ProcessInfo.ThermalState.serious.rawValue {
                    Thread.sleep(forTimeInterval: 0.5)
                    continue
                }
                let until = DispatchTime.now().uptimeNanoseconds + UInt64(Self.period / 2 * 1e9)
                while DispatchTime.now().uptimeNanoseconds < until { for _ in 0..<2000 { x = (x * 1.0000001).squareRoot() + 0.5 } }
                // never true; without it the sum would be left out
                if x == 0 { print(x) }
                Thread.sleep(forTimeInterval: Self.period / 2)
            }
        }
        t.name = "alethes.pace"
        t.qualityOfService = .userInteractive
        t.start()
        #endif
    }

    func stop() { lock.withLock { run += 1 } }
}
