"""Places on or near the person carried by the body of bodyfit.py: from any instant to the body at rest, and back."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Ro


class Body:
    def __init__(self, path):
        b = np.load(path, allow_pickle=True)
        self.turn, self.move, self.rest = b["turn"].astype(float), b["move"].astype(float), b["rest"].astype(float)
        self.w, self.b, self.faces, self.names = b["weights"].astype(float), b["bones"].astype(int), b["faces"], [str(a) for a in b["names"]]
        self.tree, self.posed = cKDTree(self.rest), {}
        eyes = [k for k, a in enumerate(self.names) if a.startswith(("eye", "tongue"))]  # inside the head: nothing filmed lies nearest to them
        self.skin = np.flatnonzero(~np.isin(self.b[np.arange(len(self.b)), self.w.argmax(1)], eyes))
        self.tree = cKDTree(self.rest[self.skin])

    def at(self, i):
        """The body's surface at instant i"""
        if i not in self.posed:
            T, m = self.turn[i][self.b], self.move[i][self.b]
            x = np.einsum("vk,vkij,vj->vi", self.w, T, self.rest) + np.einsum("vk,vki->vi", self.w, m)
            if len(self.posed) > 40:
                self.posed.clear()
            self.posed[i] = x, cKDTree(x[self.skin])
        return self.posed[i]

    def share(self, tree, x, k=6):
        """How much each bone has of these places, (m, bones), and how far they are from the surface"""
        d, j = tree.query(x, k, workers=-1)
        g = 1 / (d + 0.004) ** 2
        g /= g.sum(1, keepdims=True)
        W = np.zeros((len(x), len(self.names)))
        v = self.skin[j]
        np.add.at(W, (np.arange(len(x))[:, None, None], self.b[v]), self.w[v] * g[..., None])
        return W, d[:, 0]

    def back(self, x, i):
        """From instant i to rest"""
        W, d = self.share(self.at(i)[1], x)
        A, m = np.einsum("nb,bij->nij", W, self.turn[i]), W @ self.move[i]
        return np.linalg.solve(A, (x - m)[..., None])[..., 0], d

    def forth(self, W, x, i):
        """From rest to instant i, given the shares found at rest: places, and the turn there as a quaternion (w, x, y, z)"""
        A = np.einsum("nb,bij->nij", W, self.turn[i])
        u, _, vt = np.linalg.svd(A)
        u[:, :, 2] *= np.sign(np.linalg.det(u @ vt))[:, None]
        return np.einsum("nij,nj->ni", A, x) + W @ self.move[i], Ro.from_matrix(u @ vt).as_quat()[:, [3, 0, 1, 2]]
