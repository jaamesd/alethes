import Foundation

// RFC 6962 tree over receipt ids
public enum Merkle {
    static func leaf(_ id: Hash32) -> Hash32 {
        H([UInt8(0)] + id.bytes)
    }

    static func node(_ l: Hash32, _ r: Hash32) -> Hash32 {
        H([UInt8(1)] + l.bytes + r.bytes)
    }

    static func split(_ n: Int) -> Int {
        var k = 1
        while k * 2 < n {
            k *= 2
        }
        return k
    }

    public static func root(_ leaves: [Hash32]) -> Hash32 {
        root(leaves[...])
    }

    static func root(_ leaves: ArraySlice<Hash32>) -> Hash32 {
        switch leaves.count {
        case 0: return .zero
        case 1: return leaf(leaves[leaves.startIndex])
        default:
            let k = leaves.startIndex + split(leaves.count)
            return node(root(leaves[..<k]), root(leaves[k...]))
        }
    }

    public static func proof(_ leaves: [Hash32], index: Int) -> [Hash32] {
        proof(leaves[...], index: index)
    }

    static func proof(_ leaves: ArraySlice<Hash32>, index: Int) -> [Hash32] {
        let n = leaves.count
        if n <= 1 { return [] }
        let k = split(n)
        let mid = leaves.startIndex + k
        if index < k {
            return proof(leaves[..<mid], index: index) + [root(leaves[mid...])]
        }
        return proof(leaves[mid...], index: index - k) + [root(leaves[..<mid])]
    }

    static func rootFromPath(_ leafHash: Hash32, index: Int, n: Int, path: ArraySlice<Hash32>) -> Hash32? {
        if n == 1 {
            return path.isEmpty ? leafHash : nil
        }
        guard let last = path.last else { return nil }
        let rest = path.dropLast()
        let k = split(n)
        if index < k {
            guard let l = rootFromPath(leafHash, index: index, n: k, path: rest) else { return nil }
            return node(l, last)
        }
        guard let r = rootFromPath(leafHash, index: index - k, n: n - k, path: rest) else { return nil }
        return node(last, r)
    }

    public static func verify(id: Hash32, index: Int, count n: Int, path: [Hash32], root expected: Hash32) -> Bool {
        if n <= 0 || index < 0 || index >= n { return false }
        return rootFromPath(leaf(id), index: index, n: n, path: path[...]) == expected
    }
}
