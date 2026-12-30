import Foundation

// Minimal ustar writer: regular files only, enough to hand a bundle directory to another tool.
public enum Tar {
    public enum TarError: Error {
        case nameTooLong(String)
    }

    static func header(name: String, size: Int, mtime: Int) throws -> [UInt8] {
        var h = [UInt8](repeating: 0, count: 512)
        func put(_ s: String, _ at: Int, _ len: Int) {
            let b = Array(s.utf8.prefix(len))
            h.replaceSubrange(at..<at + b.count, with: b)
        }
        var file = name
        var prefix = ""
        if file.utf8.count > 100 {
            guard let cut = file.lastIndex(of: "/") else { throw TarError.nameTooLong(name) }
            prefix = String(file[..<cut])
            file = String(file[file.index(after: cut)...])
            guard file.utf8.count <= 100, prefix.utf8.count <= 155 else { throw TarError.nameTooLong(name) }
        }
        func octal(_ v: Int, _ width: Int) -> String {
            let s = String(v, radix: 8)
            return String(repeating: "0", count: max(0, width - 1 - s.count)) + s
        }
        put(file, 0, 100)
        put(octal(0o644, 8), 100, 7)
        put(octal(0, 8), 108, 7)
        put(octal(0, 8), 116, 7)
        put(octal(size, 12), 124, 11)
        put(octal(mtime, 12), 136, 11)
        put("        ", 148, 8)
        put("0", 156, 1)
        put("ustar", 257, 5)
        put("00", 263, 2)
        put(prefix, 345, 155)
        let sum = h.reduce(0) { $0 + Int($1) }
        put(octal(sum, 7), 148, 6)
        h[154] = 0
        h[155] = 32
        return h
    }

    // The length of the archive `write(entries:to:)` makes of files of these sizes.
    public static func size(of sizes: [Int]) -> Int {
        sizes.reduce(1024) { $0 + 512 + ($1 + 511) / 512 * 512 }
    }

    // Archives the named files in the order given, one at a time, so memory holds one file at most.
    public static func write(entries: [(name: String, file: URL)], to out: URL) throws {
        let fm = FileManager.default
        fm.createFile(atPath: out.path, contents: nil)
        let handle = try FileHandle(forWritingTo: out)
        defer { try? handle.close() }
        for e in entries {
            let data = try Data(contentsOf: e.file, options: .mappedIfSafe)
            let mtime = ((try? fm.attributesOfItem(atPath: e.file.path)[.modificationDate]) as? Date)?.timeIntervalSince1970 ?? 0
            try handle.write(contentsOf: Data(try header(name: e.name, size: data.count, mtime: Int(mtime))))
            try handle.write(contentsOf: data)
            let pad = (512 - data.count % 512) % 512
            if pad > 0 {
                try handle.write(contentsOf: Data(count: pad))
            }
        }
        try handle.write(contentsOf: Data(count: 1024))
    }

    // Archives every regular file under `directory`, with paths prefixed by `root`.
    public static func write(directory: URL, root: String, to out: URL, excluding: Set<String> = []) throws {
        let fm = FileManager.default
        fm.createFile(atPath: out.path, contents: nil)
        let handle = try FileHandle(forWritingTo: out)
        defer { try? handle.close() }
        let base = directory.standardizedFileURL.path
        var files = [String]()
        if let e = fm.enumerator(atPath: base) {
            for case let rel as String in e {
                var isDir: ObjCBool = false
                if fm.fileExists(atPath: base + "/" + rel, isDirectory: &isDir), !isDir.boolValue, !excluding.contains(rel) {
                    files.append(rel)
                }
            }
        }
        for rel in files.sorted() {
            let data = try Data(contentsOf: URL(fileURLWithPath: base + "/" + rel))
            let mtime = ((try? fm.attributesOfItem(atPath: base + "/" + rel)[.modificationDate]) as? Date)?.timeIntervalSince1970 ?? 0
            try handle.write(contentsOf: Data(try header(name: root + "/" + rel, size: data.count, mtime: Int(mtime))))
            try handle.write(contentsOf: data)
            let pad = (512 - data.count % 512) % 512
            if pad > 0 {
                try handle.write(contentsOf: Data(count: pad))
            }
        }
        try handle.write(contentsOf: Data(count: 1024))
    }
}
