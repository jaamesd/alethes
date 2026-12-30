"""flash_attn_varlen_qkvpacked_func on torch's scaled_dot_product_attention, one block of points at a time."""
import torch
import torch.nn.functional as F


def flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen, dropout_p=0.0, softmax_scale=None):
    q, k, v = qkv.float().permute(1, 2, 0, 3)  # each (heads, points, dim)
    cu = cu_seqlens.tolist()
    return torch.cat(
        [
            F.scaled_dot_product_attention(q[None, :, a:b], k[None, :, a:b], v[None, :, a:b], scale=softmax_scale)[0]
            for a, b in zip(cu[:-1], cu[1:])
        ],
        1,
    ).transpose(0, 1)
