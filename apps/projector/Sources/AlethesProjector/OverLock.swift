import AppKit
import IOKit.pwr_mgt

// While a Mac is locked its lock screen covers every display. Nothing here unlocks anything: one window, on the projector alone, is put in front of it.
// macOS offers no public way, so this asks the window server directly and does without when it says no.
@MainActor func showOverLock(_ window: NSWindow) -> Bool {
    typealias Connection = @convention(c) () -> Int32
    typealias Create = @convention(c) (Int32, Int32, Int32) -> Int32
    typealias Level = @convention(c) (Int32, Int32, Int32) -> Int32
    typealias Show = @convention(c) (Int32, CFArray) -> Int32
    typealias Add = @convention(c) (Int32, Int32, CFArray, Int32) -> Int32
    guard window.windowNumber > 0, let lib = dlopen("/System/Library/PrivateFrameworks/SkyLight.framework/SkyLight", RTLD_NOW),
          let a = dlsym(lib, "SLSMainConnectionID"), let b = dlsym(lib, "SLSSpaceCreate"), let c = dlsym(lib, "SLSSpaceSetAbsoluteLevel"),
          let d = dlsym(lib, "SLSShowSpaces"), let e = dlsym(lib, "SLSSpaceAddWindowsAndRemoveFromSpaces") else { return false }
    let me = unsafeBitCast(a, to: Connection.self)(), space = unsafeBitCast(b, to: Create.self)(me, 1, 0)
    guard space != 0 else { return false }
    let level = unsafeBitCast(c, to: Level.self)(me, space, 400), shown = unsafeBitCast(d, to: Show.self)(me, [space] as CFArray)
    let added = unsafeBitCast(e, to: Add.self)(me, space, [window.windowNumber] as CFArray, 7)
    return level == 0 && shown == 0 && added == 0
}

func isLocked() -> Bool {
    (CGSessionCopyCurrentDictionary() as? [String: Any])?["CGSSessionScreenIsLocked"] as? Bool ?? false
}

// Wakes the displays as a key press would, without unlocking anything. False when this one stays dark.
@MainActor func wake(_ display: CGDirectDisplayID) async -> Bool {
    guard CGDisplayIsAsleep(display) != 0 else { return true }
    var id = IOPMAssertionID(0)
    IOPMAssertionDeclareUserActivity("Recording" as CFString, kIOPMUserActiveLocal, &id)
    for _ in 0..<60 {
        try? await Task.sleep(for: .milliseconds(100))
        guard CGDisplayIsAsleep(display) == 0 else { continue }
        // a projector needs a moment to find its picture again
        try? await Task.sleep(for: .seconds(4))
        return true
    }
    return false
}
