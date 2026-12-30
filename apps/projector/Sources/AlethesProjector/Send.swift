import AlethesCore
import Foundation

// Recordings go to the examiner by themselves, and again until they arrive.
actor Sender {
    // defaults write dev.boreal.rig examiners -array http://HOST:8788
    static let servers = UserDefaults.standard.stringArray(forKey: "examiners") ?? ["http://127.0.0.1:8788"]
    private let folder: URL
    private let tell: @Sendable (String) -> Void
    private var going = false

    init(_ folder: URL, tell: @escaping @Sendable (String) -> Void) {
        self.folder = folder
        self.tell = tell
    }

    private func waiting() -> [URL] {
        ((try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []).filter { d in
            let at = { (n: String) in FileManager.default.fileExists(atPath: d.appendingPathComponent(n).path) }
            return at("session") && !at("sent")
        }.sorted { $0.lastPathComponent > $1.lastPathComponent }
    }

    func run() async {
        guard !going else { return }
        going = true
        defer { going = false }
        while let next = waiting().first {
            do {
                tell("Sending")
                try await send(next)
                try Data().write(to: next.appendingPathComponent("sent"))
                tell("Sent")
            } catch {
                tell("Not sent yet, trying again")
                try? await Task.sleep(for: .seconds(8))
            }
        }
    }

    private func server() async throws -> String {
        for s in Self.servers {
            var r = URLRequest(url: URL(string: s + "/v1/info")!)
            r.timeoutInterval = 3
            if let (_, a) = try? await URLSession.shared.data(for: r), (a as? HTTPURLResponse)?.statusCode == 200 { return s }
        }
        throw ProtoError("the examiner does not answer")
    }

    private func send(_ d: URL) async throws {
        let sid = try String(contentsOf: d.appendingPathComponent("session"), encoding: .utf8)
        let base = try await server() + "/v1/bundle/" + sid
        let tar = d.appendingPathComponent("bundle.tar")
        defer { try? FileManager.default.removeItem(at: tar) }
        try tool("/usr/bin/tar", ["--no-xattrs", "-C", d.path, "-cf", tar.path, "manifest.json", "capture.json", "parts"], ["COPYFILE_DISABLE": "1"])
        for (method, path, file) in [("PUT", "/bundle.tar", tar), ("POST", "/validate", nil)] as [(String, String, URL?)] {
            var r = URLRequest(url: URL(string: base + path)!)
            r.httpMethod = method
            r.timeoutInterval = 120
            let (_, a) = if let file { try await URLSession.shared.upload(for: r, fromFile: file) } else { try await URLSession.shared.data(for: r) }
            guard let code = (a as? HTTPURLResponse)?.statusCode, code < 300 else { throw ProtoError("the examiner refused the recording") }
        }
    }
}

@discardableResult
func tool(_ path: String, _ arguments: [String], _ more: [String: String] = [:]) throws -> String {
    let p = Process(), out = Pipe()
    p.executableURL = URL(fileURLWithPath: path)
    p.arguments = arguments
    p.environment = ProcessInfo.processInfo.environment.merging(more) { $1 }
    p.standardOutput = out
    p.standardError = out
    try p.run()
    let said = String(decoding: out.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
    p.waitUntilExit()
    guard p.terminationStatus == 0 else { throw ProtoError(said.split(separator: "\n").last.map(String.init) ?? "\(path) failed") }
    return said
}

// calibrate.py travels with the app; the Python it needs is one of those build.sh wrote down.
func calibrate(_ measurement: URL, baseline: Double, to out: URL) throws -> Double {
    guard let script = Bundle.main.url(forResource: "calibrate", withExtension: "py"), let list = Bundle.main.url(forResource: "pythons", withExtension: "txt"),
          let python = try String(contentsOf: list, encoding: .utf8).split(separator: "\n").map({ NSString(string: String($0)).expandingTildeInPath }).first(where: { FileManager.default.isExecutableFile(atPath: $0) })
    else { throw ProtoError("no Python with OpenCV found for the calibration") }
    try tool(python, [script.path, measurement.path, "\(baseline)", out.path])
    return ((json(out.path) as? [String: Any])?["quality"] as? [String: Any])?["px"] as? Double ?? .nan
}
