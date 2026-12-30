"""segment_csr in plain PyTorch."""
import torch


def segment_csr(src, indptr, reduce="sum"):
    n = indptr[1:] - indptr[:-1]
    seg = torch.repeat_interleave(torch.arange(len(n), device=src.device), n)
    out = src.new_zeros(len(n), *src.shape[1:])
    if reduce in ("sum", "mean"):
        out.index_add_(0, seg, src)
        return out / n.view(-1, *[1] * (src.dim() - 1)).to(src.dtype) if reduce == "mean" else out
    ix = seg.view(-1, *[1] * (src.dim() - 1)).expand_as(src)
    return out.scatter_reduce_(0, ix, src, {"max": "amax", "min": "amin"}[reduce], include_self=False)
