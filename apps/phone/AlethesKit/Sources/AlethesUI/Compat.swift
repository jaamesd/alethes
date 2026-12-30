import AlethesKit
import Foundation
import SwiftUI

// `@State` is a macro in the 27 SDKs and its plugin ships only with Xcode. Naming the wrapper
// type through an alias keeps this target building with the Command Line Tools as well.
typealias LocalState<T> = SwiftUI.State<T>

public enum DeviceInfo {
    public static var machine: String {
        // a simulator reports the Mac's architecture; the model it stands for is in its environment
        if let sim = ProcessInfo.processInfo.environment["SIMULATOR_MODEL_IDENTIFIER"] { return sim }
        var size = 0
        sysctlbyname("hw.machine", nil, &size, nil, 0)
        var buf = [CChar](repeating: 0, count: max(size, 1))
        sysctlbyname("hw.machine", &buf, &size, nil, 0)
        return String(cString: buf)
    }

    // Hardware model and OS version only: never the device's name, which is often the owner's.
    public static var deviceString: String {
        let v = ProcessInfo.processInfo.operatingSystemVersion
        #if os(iOS)
        let os = "iOS"
        #else
        let os = "macOS"
        #endif
        return "alethes-app/0.1 (\(machine); \(os) \(v.majorVersion).\(v.minorVersion))"
    }
}

extension Color {
    init(rgb: [UInt8]) {
        self.init(.sRGB, red: Double(rgb[0]) / 255, green: Double(rgb[1]) / 255, blue: Double(rgb[2]) / 255, opacity: 1)
    }
}

extension UInt64 {
    var clockTime: String {
        let d = Date(timeIntervalSince1970: Double(self) / 1000)
        let f = DateFormatter()
        f.dateFormat = "HH:mm:ss.SSS"
        return f.string(from: d)
    }
}

public func modeName(_ mode: UInt8) -> String {
    switch mode {
    case Proto.modeFace: return "Direct"
    case Proto.modeMirror: return "Reflected"
    default: return "Mode \(mode)"
    }
}

public func anchorKindName(_ kind: UInt8) -> String {
    switch kind {
    case Proto.anchorTick: return "peer witness"
    case Proto.anchorDrand: return "drand"
    case Proto.anchorNist: return "NIST beacon"
    case Proto.anchorBitcoin: return "Bitcoin"
    default: return "kind \(kind)"
    }
}

public func anchorIndexName(_ kind: UInt8) -> String {
    switch kind {
    case Proto.anchorTick: return "seq"
    case Proto.anchorDrand: return "round"
    case Proto.anchorNist: return "pulse"
    case Proto.anchorBitcoin: return "height"
    default: return "index"
    }
}
