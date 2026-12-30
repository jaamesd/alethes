import torch.nn.functional as F


def unbind(x, dim):
    return x.unbind(dim)


def memory_efficient_attention(q, k, v, attn_bias=None):
    assert attn_bias is None
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2)
