"""Pure-PyTorch stand-in for the parts of spconv that LHM++ uses (SubMConv3d, stride 1, odd kernel)."""
import itertools
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn


class SparseConvTensor:
    def __init__(self, features, indices, spatial_shape, batch_size, cache=None):
        self.features, self.indices = features, indices
        self.spatial_shape, self.batch_size = spatial_shape, batch_size
        self.cache = {} if cache is None else cache

    def replace_feature(self, f):
        return SparseConvTensor(f, self.indices, self.spatial_shape, self.batch_size, self.cache)

    def neighbours(self, k):
        """For each of the k^3 offsets: (offset, rows that have that neighbour, the neighbour's row)."""
        if k not in self.cache:
            ix = self.indices.cpu().numpy().astype(np.int64)
            size = ix.max(0) + 1 + 2 * k
            mul = np.array([size[1] * size[2] * size[3], size[2] * size[3], size[3], 1])
            key = (ix + [0, k, k, k]) @ mul
            order = np.argsort(key)
            srt = key[order]
            assert (np.diff(srt) > 0).all(), "duplicate voxels"
            out = []
            for o in itertools.product(range(k), repeat=3):
                q = (ix + [0, k, k, k] + np.array([0, *o]) - [0, k // 2, k // 2, k // 2]) @ mul
                p = np.searchsorted(srt, q).clip(max=len(srt) - 1)
                hit = srt[p] == q
                dev = self.features.device
                out.append((o, torch.from_numpy(np.nonzero(hit)[0]).to(dev), torch.from_numpy(order[p[hit]]).to(dev)))
            self.cache[k] = out
        return self.cache[k]


class SubMConv3d(nn.Module):
    # weight layout as in spconv 2.x: (out, k, k, k, in); offsets follow the index columns, no flip
    def __init__(self, in_channels, out_channels, kernel_size=3, bias=True, indice_key=None, **kw):
        super().__init__()
        self.k = kernel_size
        self.weight = nn.Parameter(torch.empty(out_channels, *[kernel_size] * 3, in_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, x):
        f = x.features
        out = f.new_zeros(f.shape[0], self.weight.shape[0])
        for (a, b, c), row, nbr in x.neighbours(self.k):
            if len(row):
                out.index_add_(0, row, f[nbr] @ self.weight[:, a, b, c].T.to(f.dtype))
        return x.replace_feature(out if self.bias is None else out + self.bias)


modules = SimpleNamespace(is_spconv_module=lambda m: isinstance(m, SubMConv3d))
