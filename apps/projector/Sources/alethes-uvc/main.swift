import CUVC
import Foundation

// alethes-uvc 0x214110413cc03d              every setting of a camera, by its AVFoundation id
// alethes-uvc 0x214110413cc03d exposure=80  sets one
let a = CommandLine.arguments
guard a.count > 1, let id = UInt64(a[1].replacingOccurrences(of: "0x", with: ""), radix: 16) else {
    print("alethes-uvc CAMERA_ID [name=value ...]")
    exit(2)
}
guard let c = uvc_open(UInt32(id >> 32), UInt16(id >> 16 & 0xFFFF), UInt16(id & 0xFFFF)) else {
    print("no such camera")
    exit(1)
}
let all = (0..<Int(UVC_CONTROLS.rawValue)).map { uvc_control(rawValue: UInt32($0)) }
for s in a.dropFirst(2) {
    let p = s.split(separator: "=")
    guard p.count == 2, let v = Int32(p[1]), let k = all.first(where: { String(cString: uvc_name($0)) == p[0] }) else { continue }
    print("\(s): \(uvc_set(c, k, v))")
}
for k in all {
    let v = [UVC_NOW, UVC_MIN, UVC_MAX, UVC_STEP, UVC_DEFAULT].map { w -> String in
        var x: Int32 = 0
        return uvc_get(c, k, w, &x) == 0 ? "\(x)" : "-"
    }
    print("\(String(cString: uvc_name(k)).padding(toLength: 14, withPad: " ", startingAt: 0)) now \(v[0]) min \(v[1]) max \(v[2]) step \(v[3]) default \(v[4])")
}
