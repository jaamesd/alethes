import CoreMedia
import Foundation

// One moof+mdat per frame. `init` followed by every fragment in order is a playable file.
struct FragmentedMP4 {
    static let timescale: UInt32 = 90000
    private var sequence: UInt32 = 0

    static func ticks(_ seconds: Double) -> UInt64 { UInt64(max(0, (seconds * Double(timescale)).rounded())) }

    private struct Box {
        var b = [UInt8]()
        mutating func u8(_ v: UInt8) { b.append(v) }
        mutating func u16(_ v: UInt16) { withUnsafeBytes(of: v.bigEndian) { b.append(contentsOf: $0) } }
        mutating func u32(_ v: UInt32) { withUnsafeBytes(of: v.bigEndian) { b.append(contentsOf: $0) } }
        mutating func u64(_ v: UInt64) { withUnsafeBytes(of: v.bigEndian) { b.append(contentsOf: $0) } }
        mutating func zero(_ n: Int) { b.append(contentsOf: repeatElement(0, count: n)) }
        mutating func str(_ s: String) { b.append(contentsOf: s.utf8) }

        mutating func box(_ type: String, _ body: (inout Box) -> Void) {
            let at = b.count
            u32(0)
            str(type)
            body(&self)
            let size = UInt32(b.count - at)
            withUnsafeBytes(of: size.bigEndian) { b.replaceSubrange(at..<at + 4, with: $0) }
        }

        mutating func full(_ type: String, _ version: UInt8, _ flags: UInt32, _ body: (inout Box) -> Void) {
            box(type) {
                $0.u32(UInt32(version) << 24 | flags)
                body(&$0)
            }
        }

        // how a player has to turn the picture, clockwise and in quarters, to show it upright
        mutating func matrix(turned degrees: Int = 0, width w: UInt32 = 0, height h: UInt32 = 0) {
            let one: UInt32 = 0x10000, minus: UInt32 = 0xFFFF_0000
            let m: [UInt32] = switch degrees {
            case 90: [0, one, 0, minus, 0, 0, h << 16, 0]
            case 180: [minus, 0, 0, 0, minus, 0, w << 16, h << 16]
            case 270: [0, minus, 0, one, 0, 0, 0, w << 16]
            default: [one, 0, 0, 0, one, 0, 0, 0]
            }
            for v in m + [0x4000_0000] { u32(v) }
        }
    }

    static func initSegment(_ format: CMFormatDescription, turned degrees: Int = 0) throws -> Data {
        let atoms = CMFormatDescriptionGetExtension(format, extensionKey: kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms) as? [String: Any]
        let hevc = CMFormatDescriptionGetMediaSubType(format) != kCMVideoCodecType_H264
        guard let config = atoms?[hevc ? "hvcC" : "avcC"] as? Data else { throw ProtoError("the encoder gave no parameter sets") }
        let size = CMVideoFormatDescriptionGetDimensions(format)
        let (w, h) = (UInt32(size.width), UInt32(size.height))
        var o = Box()
        o.box("ftyp") {
            $0.str("iso6")
            $0.u32(0)
            for b in ["iso6", "mp41", hevc ? "hvc1" : "avc1"] { $0.str(b) }
        }
        o.box("moov") {
            $0.full("mvhd", 0, 0) {
                $0.zero(8)
                $0.u32(timescale)
                $0.u32(0)
                $0.u32(0x10000)
                $0.u16(0x100)
                $0.zero(10)
                $0.matrix()
                $0.zero(24)
                $0.u32(2)
            }
            $0.box("trak") {
                $0.full("tkhd", 0, 3) {
                    $0.zero(8)
                    $0.u32(1)
                    $0.zero(4 + 4 + 8 + 8)
                    $0.matrix(turned: degrees, width: w, height: h)
                    $0.u32(w << 16)
                    $0.u32(h << 16)
                }
                $0.box("mdia") {
                    $0.full("mdhd", 0, 0) {
                        $0.zero(8)
                        $0.u32(timescale)
                        $0.u32(0)
                        $0.u16(0x55c4)
                        $0.u16(0)
                    }
                    $0.full("hdlr", 0, 0) {
                        $0.zero(4)
                        $0.str("vide")
                        $0.zero(12)
                        $0.str("video")
                        $0.u8(0)
                    }
                    $0.box("minf") {
                        $0.full("vmhd", 0, 1) { $0.zero(8) }
                        $0.box("dinf") { $0.full("dref", 0, 0) { $0.u32(1); $0.full("url ", 0, 1) { _ in } } }
                        $0.box("stbl") {
                            $0.full("stsd", 0, 0) {
                                $0.u32(1)
                                $0.box(hevc ? "hvc1" : "avc1") {
                                    $0.zero(6)
                                    $0.u16(1)
                                    $0.zero(16)
                                    $0.u16(UInt16(w))
                                    $0.u16(UInt16(h))
                                    $0.u32(0x48_0000)
                                    $0.u32(0x48_0000)
                                    $0.u32(0)
                                    $0.u16(1)
                                    $0.zero(32)
                                    $0.u16(24)
                                    $0.u16(0xffff)
                                    $0.box(hevc ? "hvcC" : "avcC") { $0.b.append(contentsOf: config) }
                                }
                            }
                            $0.full("stts", 0, 0) { $0.u32(0) }
                            $0.full("stsc", 0, 0) { $0.u32(0) }
                            $0.full("stsz", 0, 0) { $0.zero(8) }
                            $0.full("stco", 0, 0) { $0.u32(0) }
                        }
                    }
                }
            }
            $0.box("mvex") {
                $0.full("trex", 0, 0) {
                    $0.u32(1)
                    $0.u32(1)
                    $0.zero(12)
                }
            }
        }
        return Data(o.b)
    }

    // `duration` is nominal: the real one is known only when the next frame arrives, and nothing
    // waits for that. Each fragment carries its own decode time, so no error builds up.
    mutating func fragment(payload: CMBlockBuffer, time: UInt64, duration: UInt32, isKey: Bool) throws -> Data {
        sequence += 1
        let size = CMBlockBufferGetDataLength(payload)
        var o = Box()
        o.box("moof") {
            $0.full("mfhd", 0, 0) { $0.u32(sequence) }
            $0.box("traf") {
                $0.full("tfhd", 0, 0x20000) { $0.u32(1) }
                $0.full("tfdt", 1, 0) { $0.u64(time) }
                // data offset, then one sample with duration, size and flags
                $0.full("trun", 0, 0x701) {
                    $0.u32(1)
                    $0.u32(Self.moofSize + 8)
                    $0.u32(duration)
                    $0.u32(UInt32(size))
                    $0.u32(isKey ? 0x0200_0000 : 0x0101_0000)
                }
            }
        }
        precondition(o.b.count == Int(Self.moofSize))
        o.u32(UInt32(size + 8))
        o.str("mdat")
        let head = o.b.count
        var out = Data(count: head + size)
        let status = out.withUnsafeMutableBytes { p -> OSStatus in
            p.copyBytes(from: o.b)
            return CMBlockBufferCopyDataBytes(payload, atOffset: 0, dataLength: size, destination: p.baseAddress! + head)
        }
        guard status == kCMBlockBufferNoErr else { throw ProtoError("copying a frame failed: \(status)") }
        return out
    }

    private static let moofSize: UInt32 = 8 + 16 + 8 + 16 + 20 + 32
}
