import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .. import state


@dataclass
class AttnMetadata:
    slot_mapping: torch.Tensor
    query_start_loc: torch.Tensor
    cu_seqlens_k: torch.Tensor
    block_table: torch.Tensor
    num_seqs: int
    max_query_len: int
    max_seq_len: int
    query_start_loc_cpu: list[int]
    seq_lens_cpu: list[int]


def torch_ref_attention(q, k_cache, v_cache, meta, scale):
    out = torch.empty_like(q)
    H, Hkv, bs = q.shape[1], k_cache.shape[2], k_cache.shape[1]
    qsl, seq_len = meta.query_start_loc_cpu, meta.seq_lens_cpu

    for i in range(meta.num_seqs):
        s, e, kv_len = qsl[i], qsl[i + 1], seq_len[i]
        q_len = e - s

        blocks = meta.block_table[i, :math.ceil(kv_len / bs)].long()
        k = k_cache[blocks].flatten(0, 1)[:kv_len]
        v = v_cache[blocks].flatten(0, 1)[:kv_len]

        k = k.transpose(0, 1).repeat_interleave(H // Hkv, 0)
        v = v.transpose(0, 1).repeat_interleave(H // Hkv, 0)

        key_positions = torch.arange(kv_len, device=q.device)
        query_positions = torch.arange(kv_len - q_len, kv_len, device=q.device)
        mask = key_positions[None, :] <= query_positions[:, None]

        o = F.scaled_dot_product_attention(
            q[s:e].transpose(0, 1), k, v, attn_mask=mask, scale=scale
        )
        out[s:e] = o.transpose(0, 1)

    return out


def flash_attention(q, k_cache, v_cache, meta, scale):
    if state.flash_attn_varlen_func is None:
        raise RuntimeError("flash_attn is not available")

    cu_seqlens_k = torch.tensor(
        [0, *torch.cumsum(torch.tensor(meta.seq_lens_cpu), dim=0).tolist()],
        dtype=torch.int32,
        device=q.device,
    )
    return state.flash_attn_varlen_func(
        q,
        k_cache,
        v_cache,
        cu_seqlens_q=meta.query_start_loc,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=meta.max_query_len,
        max_seqlen_k=max(meta.seq_lens_cpu),
        softmax_scale=scale,
        causal=True,
        block_table=meta.block_table,
    )


def triton_attention(q, k_cache, v_cache, meta, scale):
    if state.tk is None:
        raise RuntimeError("triton/tinykernels is not available")
    return state.tk.paged_attention(q, k_cache, v_cache, meta, scale)


ATTN_BACKENDS = {
    "torch": torch_ref_attention,
    "flash_attn": flash_attention,
    "triton": triton_attention,
}
