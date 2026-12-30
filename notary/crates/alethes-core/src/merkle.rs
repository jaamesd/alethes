//! RFC 6962 Merkle tree over receipt ids.
use crate::enc::h;
use crate::types::Hash32;

fn leaf(id: &Hash32) -> Hash32 {
    let mut buf = vec![0u8];
    buf.extend_from_slice(&id.0);
    h(&buf)
}

fn node(l: &Hash32, r: &Hash32) -> Hash32 {
    let mut buf = vec![1u8];
    buf.extend_from_slice(&l.0);
    buf.extend_from_slice(&r.0);
    h(&buf)
}

fn split(n: usize) -> usize {
    let mut k = 1;
    while k * 2 < n {
        k *= 2;
    }
    k
}

pub fn root(leaves: &[Hash32]) -> Hash32 {
    match leaves.len() {
        0 => Hash32::ZERO,
        1 => leaf(&leaves[0]),
        n => {
            let k = split(n);
            node(&root(&leaves[..k]), &root(&leaves[k..]))
        }
    }
}

pub fn proof(leaves: &[Hash32], index: usize) -> Vec<Hash32> {
    let n = leaves.len();
    if n <= 1 {
        return vec![];
    }
    let k = split(n);
    if index < k {
        let mut p = proof(&leaves[..k], index);
        p.push(root(&leaves[k..]));
        p
    } else {
        let mut p = proof(&leaves[k..], index - k);
        p.push(root(&leaves[..k]));
        p
    }
}

fn root_from_path(leaf_hash: Hash32, index: usize, n: usize, path: &[Hash32]) -> Option<Hash32> {
    if n == 1 {
        return path.is_empty().then_some(leaf_hash);
    }
    let (last, rest) = path.split_last()?;
    let k = split(n);
    if index < k {
        Some(node(&root_from_path(leaf_hash, index, k, rest)?, last))
    } else {
        Some(node(
            last,
            &root_from_path(leaf_hash, index - k, n - k, rest)?,
        ))
    }
}

pub fn verify(id: &Hash32, index: usize, n: usize, path: &[Hash32], expected: &Hash32) -> bool {
    if n == 0 || index >= n {
        return false;
    }
    root_from_path(leaf(id), index, n, path).as_ref() == Some(expected)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proofs_verify_for_every_size() {
        for n in 1..20usize {
            let leaves: Vec<Hash32> = (0..n).map(|i| h(&[i as u8])).collect();
            let r = root(&leaves);
            for i in 0..n {
                let p = proof(&leaves, i);
                assert!(verify(&leaves[i], i, n, &p, &r));
                assert!(!verify(&h(b"x"), i, n, &p, &r));
            }
        }
    }
}
