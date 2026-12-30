import Foundation

// RFC 6962 tree over receipt ids
public enum Merkle {
    static func leaf(_ id: Hash32) -> Hash32 { H([UInt8(0)] + id.bytes) }
    static func node(_ l: Hash32, _ r: Hash32) -> Hash32 { H([UInt8(1)] + l.bytes + r.bytes) }

    static func split(_ n: Int) -> Int {
        var k = 1
        while k * 2 < n { k *= 2 }
        return k
    }

    public static func root(_ leaves: [Hash32]) -> Hash32 { root(leaves[...]) }

    static func root(_ leaves: ArraySlice<Hash32>) -> Hash32 {
        switch leaves.count {
        case 0: return .zero
        case 1: return leaf(leaves.first!)
        default:
            let k = leaves.startIndex + split(leaves.count)
            return node(root(leaves[..<k]), root(leaves[k...]))
        }
    }

    public static func proof(_ leaves: [Hash32], index: Int) -> [Hash32] { proof(leaves[...], index) }

    static func proof(_ leaves: ArraySlice<Hash32>, _ index: Int) -> [Hash32] {
        if leaves.count <= 1 { return [] }
        let k = split(leaves.count)
        let (l, r) = (leaves.prefix(k), leaves.dropFirst(k))
        return index < k ? proof(l, index) + [root(r)] : proof(r, index - k) + [root(l)]
    }

    static func rootFromPath(_ leafHash: Hash32, _ index: Int, _ n: Int, _ path: ArraySlice<Hash32>) -> Hash32? {
        if n == 1 { return path.isEmpty ? leafHash : nil }
        guard let last = path.last else { return nil }
        let k = split(n)
        if index < k { return rootFromPath(leafHash, index, k, path.dropLast()).map { node($0, last) } }
        return rootFromPath(leafHash, index - k, n - k, path.dropLast()).map { node(last, $0) }
    }

    public static func verify(id: Hash32, index: Int, count n: Int, path: [Hash32], root expected: Hash32) -> Bool {
        n > 0 && index >= 0 && index < n && rootFromPath(leaf(id), index, n, path[...]) == expected
    }
}
