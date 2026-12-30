#if os(iOS)
import AlethesCore
import CoreLocation
import CoreMotion

// Where the phone is, by satellite, and the air pressure there.
@MainActor
final class Surroundings: NSObject, @preconcurrency CLLocationManagerDelegate {
    private let manager = CLLocationManager(), altimeter = CMAltimeter()
    private var hPa: Double?
    private var told = -Double.infinity
    private var began = Date.distantFuture
    private var kept: (@Sendable ([Data]) -> Void)?
    private static let every = 3.0

    override init() {
        super.init()
        manager.delegate = self
        manager.desiredAccuracy = kCLLocationAccuracyBest
    }

    func ask() {
        if manager.authorizationStatus == .notDetermined { manager.requestWhenInUseAuthorization() }
    }

    func start(kept: @escaping @Sendable ([Data]) -> Void) {
        self.kept = kept
        began = Date()
        told = -.infinity
        hPa = nil
        if CMAltimeter.isRelativeAltitudeAvailable() {
            altimeter.startRelativeAltitudeUpdates(to: .main) { [weak self] d, _ in
                guard let d else { return }
                MainActor.assumeIsolated { self?.pressure(d.pressure.doubleValue * 10) }
            }
        }
        if [.authorizedWhenInUse, .authorizedAlways].contains(manager.authorizationStatus) { manager.startUpdatingLocation() }
    }

    func stop() {
        kept = nil
        manager.stopUpdatingLocation()
        altimeter.stopRelativeAltitudeUpdates()
    }

    private func pressure(_ v: Double) {
        let first = hPa == nil
        hPa = v
        // told alone until a place comes with it
        if first { kept?([InfoBlock.place(timeMs: Date().timeIntervalSince1970 * 1000, at: nil, errorM: nil, heightM: nil, heightErrorM: nil, simulated: nil, hPa: v)]) }
    }

    func locationManager(_ manager: CLLocationManager, didUpdateLocations all: [CLLocation]) {
        // one from before the recording says where the phone was, not where it is
        guard let l = all.last, l.horizontalAccuracy >= 0, l.timestamp >= began, FastRecorder.hostNow - told >= Self.every else { return }
        told = FastRecorder.hostNow
        let high = l.verticalAccuracy > 0
        kept?([InfoBlock.place(timeMs: l.timestamp.timeIntervalSince1970 * 1000, at: (l.coordinate.latitude, l.coordinate.longitude), errorM: l.horizontalAccuracy,
                               heightM: high ? l.altitude : nil, heightErrorM: high ? l.verticalAccuracy : nil, simulated: l.sourceInformation?.isSimulatedBySoftware, hPa: hPa)])
    }

    func locationManager(_ manager: CLLocationManager, didFailWithError error: Error) {}
}
#endif
