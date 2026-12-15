"""
tinykernels: optional fused Triton kernels for mini-vllm.
"""
import functools
from types import SimpleNamespace

import torch
import triton
import triton.language as tl

_PREFILL_CONFIGS = [
    triton.Config({"BLOCK_M": m, "BLOCK_N": n}, num_warps=w, num_stages=s)
    for m in (64, 128) for n in (32, 64) for w in (4, 8) for s in (2, 3)
]
_DECODE_CONFIGS = [  # BLOCK_M is fixed for decoding
    triton.Config({"BLOCK_N": n}, num_warps=w, num_stages=s)
    for n in (32, 64, 128) for w in (4, 8) for s in (2, 3)
]


@triton.jit
def _rms_rstd(sum_sq, n, eps):
    """1 / rms(x) from x's sum of squares over its n elements."""
    return tl.rsqrt(sum_sq / n + eps)


@triton.autotune(
    configs=[triton.Config({}, num_warps=w) for w in (1, 2, 4, 8, 16)],
    key=["N", "HAS_RESIDUAL"],
    restore_value=["res_ptr"],
)
@triton.jit
def _rmsnorm_kernel(
    x_ptr,      # [N x E]
    res_ptr,    # [N x E]
    w_ptr,      # [E]
    out_ptr,
    x_stride,
    res_stride,
    out_stride,
    N,
    eps,
    HAS_RESIDUAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program per row; the whole row lives in registers.
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < N

    x = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0)

    if HAS_RESIDUAL:
        r = tl.load(res_ptr + row * res_stride + cols, mask=mask, other=0.0)
        x = (x.to(tl.float32) + r.to(tl.float32)).to(r.dtype)
        tl.store(res_ptr + row * res_stride + cols, x, mask=mask)

    xf = x.to(tl.float32)
    rstd = _rms_rstd(tl.sum(xf * xf, axis=0), N, eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(
        out_ptr + row * out_stride + cols,
        (xf * rstd * w).to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
):
    """
    RMSNorm with optional fused residual addition.

    If residual is None:
        out = rmsnorm(x) * weight

    If residual is provided:
        residual += x
        out = rmsnorm(residual) * weight
    """
    shape = x.shape
    N = shape[-1]
    x2 = x.reshape(-1, N)
    out = torch.empty_like(x2)
    r2 = residual.view(-1, N) if residual is not None else x2

    BLOCK = triton.next_power_of_2(N)
    _rmsnorm_kernel[(x2.shape[0],)](
        x2,
        r2,
        weight,
        out,
        x2.stride(0),
        r2.stride(0),
        out.stride(0),
        N,
        eps,
        HAS_RESIDUAL=residual is not None,
        BLOCK=BLOCK,
    )

    return out.view(shape)


@triton.jit
def _norm_rope_heads(
    x_ptr,       # [T x H x D]
    tok_stride,
    head_stride,
    w_ptr,
    cos,
    sin,
    t,
    n_heads,
    eps,
    cache_ptr,
    slot,
    cache_stride,
    HAS_NORM: tl.constexpr,
    HP: tl.constexpr,
    HALF: tl.constexpr,
    WRITE: tl.constexpr = False,
):
    heads = tl.arange(0, HP)[:, None]
    d = tl.arange(0, HALF)[None, :]
    mask = heads < n_heads
    base = x_ptr + t * tok_stride + heads * head_stride

    x1 = tl.load(base + d, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(base + HALF + d, mask=mask, other=0.0).to(tl.float32)

    if HAS_NORM:
        ss = tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)
        rstd = _rms_rstd(ss, 2 * HALF, eps)[:, None]
        w1 = tl.load(w_ptr + d).to(tl.float32)
        w2 = tl.load(w_ptr + HALF + d).to(tl.float32)
        x1 = (x1 * rstd * w1).to(x_ptr.dtype.element_ty).to(tl.float32)
        x2 = (x2 * rstd * w2).to(x_ptr.dtype.element_ty).to(tl.float32)

    o1 = (x1 * cos - x2 * sin).to(x_ptr.dtype.element_ty)
    o2 = (x2 * cos + x1 * sin).to(x_ptr.dtype.element_ty)
    tl.store(base + d, o1, mask=mask)
    tl.store(base + HALF + d, o2, mask=mask)

    if WRITE:
        cache_start = cache_ptr + slot * cache_stride + heads * (2 * HALF)
        tl.store(cache_start + d, o1, mask=mask)
        tl.store(cache_start + HALF + d, o2, mask=mask)


@triton.autotune(
    configs=[triton.Config({}, num_warps=w) for w in (1, 2, 4, 8)],
    key=["n_q_heads", "n_k_heads", "HALF", "HAS_NORM"],
    restore_value=["q_ptr", "k_ptr"],
)
@triton.jit
def _qk_norm_rope_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    qw_ptr,
    kw_ptr,
    v_ptr,
    k_cache_ptr,
    v_cache_ptr,
    slot_ptr,
    q_tok_stride,
    q_head_stride,
    k_tok_stride,
    k_head_stride,
    v_tok_stride,
    v_head_stride,
    cache_stride,
    cs_stride,
    n_q_heads,
    n_k_heads,
    eps,
    HAS_NORM: tl.constexpr,
    QP: tl.constexpr,
    KP: tl.constexpr,
    HALF: tl.constexpr,
    WRITE_KV: tl.constexpr = False,
):
    t = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, HALF)[None, :]
    cos = tl.load(cos_ptr + t * cs_stride + d)
    sin = tl.load(sin_ptr + t * cs_stride + d)

    slot = t
    if WRITE_KV:
        slot = tl.load(slot_ptr + t).to(tl.int64)

    _norm_rope_heads(
        q_ptr, q_tok_stride, q_head_stride, qw_ptr,
        cos, sin, t, n_q_heads, eps, k_cache_ptr, slot, cache_stride, HAS_NORM, QP, HALF,
    )
    _norm_rope_heads(
        k_ptr, k_tok_stride, k_head_stride, kw_ptr,
        cos, sin, t, n_k_heads, eps, k_cache_ptr, slot, cache_stride, HAS_NORM, KP, HALF,
        WRITE=WRITE_KV,
    )

    if WRITE_KV:
        heads = tl.arange(0, KP)[:, None]
        head_dim_offset = tl.arange(0, 2 * HALF)[None, :]
        mask = heads < n_k_heads
        vals = tl.load(v_ptr + t * v_tok_stride + heads * v_head_stride + head_dim_offset, mask=mask)
        tl.store(v_cache_ptr + slot * cache_stride + heads * (2 * HALF) + head_dim_offset, vals, mask=mask)


def qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_weight: torch.Tensor | None = None,
    k_weight: torch.Tensor | None = None,
    eps: float = 1e-6,
    v: torch.Tensor | None = None,
    k_cache: torch.Tensor | None = None,
    v_cache: torch.Tensor | None = None,
    slot_mapping: torch.Tensor | None = None,
):
    """
    In-place RoPE on q [T, H, D] and k [T, Hkv, D] with optional per-head RMSNorm
    and fused KV cache writes when slot_mapping is provided.
    """
    T, H, D = q.shape
    assert D % 2 == 0 and triton.next_power_of_2(D // 2) == D // 2, "head_dim/2 must be a power of 2"
    assert q.stride(-1) == 1 and k.stride(-1) == 1 and cos.stride(-1) == 1 and sin.stride(-1) == 1
    has_norm = q_weight is not None
    write_kv = slot_mapping is not None
    if write_kv:
        assert v.stride(-1) == 1 and k_cache.is_contiguous() and v_cache.is_contiguous()

    _qk_norm_rope_kernel[(T,)](
        q,
        k,
        cos,
        sin,
        q_weight if has_norm else q,
        k_weight if has_norm else k,
        v if write_kv else q,
        k_cache if write_kv else q,
        v_cache if write_kv else q,
        slot_mapping if write_kv else q,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0) if write_kv else 0,
        v.stride(1) if write_kv else 0,
        k.shape[1] * D,
        cos.stride(0),
        H,
        k.shape[1],
        eps,
        HAS_NORM=has_norm,
        QP=triton.next_power_of_2(H),
        KP=triton.next_power_of_2(k.shape[1]),
        HALF=D // 2,
        WRITE_KV=write_kv,
    )

    return q, k


@triton.autotune(
    configs=[triton.Config({"BLOCK": b}, num_warps=w) for b in (512, 1024, 2048) for w in (2, 4, 8)],
    key=["N"],
)
@triton.jit
def _silu_mul_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    a_stride,
    b_stride,
    out_stride,
    N,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    a = tl.load(a_ptr + row * a_stride + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + row * b_stride + cols, mask=mask, other=0.0).to(tl.float32)
    s = (a * tl.sigmoid(a)).to(out_ptr.dtype.element_ty).to(tl.float32)
    tl.store(out_ptr + row * out_stride + cols, (s * b).to(out_ptr.dtype.element_ty), mask=mask)


def silu_and_mul(gate: torch.Tensor, up: torch.Tensor):
    """silu(gate) * up in one pass instead of three kernels and two temporaries."""
    shape = gate.shape
    N = shape[-1]
    a, b = gate.reshape(-1, N), up.reshape(-1, N)
    out = torch.empty_like(a)
    grid = lambda META: (a.shape[0], triton.cdiv(N, META["BLOCK"]))
    _silu_mul_kernel[grid](a, b, out, a.stride(0), b.stride(0), out.stride(0), N)
    return out.view(shape)


@triton.jit
def _attn_kv_tile(
    acc,
    m_i,
    l_i,
    q,
    q_pos,
    start,
    k_cache_ptr,
    v_cache_ptr,
    bt_row_ptr,
    kc_page_stride,
    kc_tok_stride,
    kv_head_off,
    kv_hi,
    scale_log2,
    offs_n,
    offs_d,
    PAGE: tl.constexpr,
    MASKED: tl.constexpr,
):
    """Core FlashAttention tile step with paged KV cache gather."""
    kv_pos = start + offs_n

    if MASKED:
        kv_mask = kv_pos < kv_hi
        page = tl.load(bt_row_ptr + kv_pos // PAGE, mask=kv_mask, other=0)
    else:
        page = tl.load(bt_row_ptr + kv_pos // PAGE)

    kv_off = page.to(tl.int64) * kc_page_stride + (kv_pos % PAGE) * kc_tok_stride + kv_head_off

    if MASKED:
        k = tl.load(k_cache_ptr + kv_off[:, None] + offs_d[None, :], mask=kv_mask[:, None], other=0.0)
        v = tl.load(v_cache_ptr + kv_off[:, None] + offs_d[None, :], mask=kv_mask[:, None], other=0.0)
    else:
        k = tl.load(k_cache_ptr + kv_off[:, None] + offs_d[None, :])
        v = tl.load(v_cache_ptr + kv_off[:, None] + offs_d[None, :])

    s = tl.dot(q, tl.trans(k)) * scale_log2

    if MASKED:
        s = tl.where((kv_pos[None, :] <= q_pos[:, None]) & kv_mask[None, :], s, float("-inf"))

    m_new = tl.maximum(m_i, tl.max(s, 1))
    p = tl.math.exp2(s - m_new[:, None])
    alpha = tl.math.exp2(m_i - m_new)
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)

    return acc, m_new, l_i


@triton.jit
def _find_request(qsl_ptr, block, num_seqs, BLOCK_Q: tl.constexpr):
    """Binary search to find which request owns q_block of the flattened prefill grid."""
    lo = 0
    hi = num_seqs
    while lo < hi:
        mid = (lo + hi) // 2
        if tl.load(qsl_ptr + mid) // BLOCK_Q + mid <= block:
            lo = mid + 1
        else:
            hi = mid
    return lo - 1


@triton.jit(do_not_specialize=["num_seqs"])
def _paged_attn_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    out_ptr,
    part_ptr,
    lse_ptr,
    qsl_ptr,
    cu_k_ptr,
    bt_ptr,
    num_seqs,
    q_tok_stride,
    q_head_stride,
    o_tok_stride,
    o_head_stride,
    kc_page_stride,
    kc_tok_stride,
    kc_head_stride,
    bt_stride,
    p_tok_stride,
    p_head_stride,
    p_split_stride,
    l_tok_stride,
    l_head_stride,
    scale_log2,
    PAGE: tl.constexpr,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    IS_DECODE: tl.constexpr,
):
    BLOCK_Q: tl.constexpr = BLOCK_M // GROUP

    if IS_DECODE:
        b = tl.program_id(0)
        tile = 0
    else:
        b = _find_request(qsl_ptr, tl.program_id(0), num_seqs, BLOCK_Q)
        tile = tl.program_id(0) - (tl.load(qsl_ptr + b) // BLOCK_Q + b)

    kvh = tl.program_id(1)
    split = tl.program_id(2)

    q_start = tl.load(qsl_ptr + b)
    q_len = tl.load(qsl_ptr + b + 1) - q_start
    kv_len = tl.load(cu_k_ptr + b + 1) - tl.load(cu_k_ptr + b)

    if IS_DECODE:
        skip = q_len != 1
    else:
        skip = (q_len < 2) | (tile * BLOCK_Q >= q_len)

    if skip:
        return

    r = tl.arange(0, BLOCK_M)
    q_idx = tile * BLOCK_Q + r // GROUP
    head = kvh * GROUP + r % GROUP
    row_mask = (r < BLOCK_Q * GROUP) & (q_idx < q_len)
    offs_d = tl.arange(0, D)

    q_off = (
        (q_start + q_idx).to(tl.int64)[:, None] * q_tok_stride
        + head[:, None] * q_head_stride
    )
    q = tl.load(q_ptr + q_off + offs_d[None, :], mask=row_mask[:, None], other=0.0)

    q_pos = kv_len - q_len + q_idx
    max_q = tl.minimum((tile + 1) * BLOCK_Q - 1, q_len - 1)
    kv_end = kv_len - q_len + max_q + 1

    chunk = tl.cdiv(tl.cdiv(kv_end, NUM_SPLITS), BLOCK_N) * BLOCK_N
    kv_lo = split * chunk
    kv_hi = tl.minimum(kv_lo + chunk, kv_end)

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    bt_row_ptr = bt_ptr + b * bt_stride
    kv_head_off = kvh * kc_head_stride

    min_q = tile * BLOCK_Q
    all_visible = kv_len - q_len + min_q + 1
    mid = tl.maximum(kv_lo, tl.minimum(kv_hi, (all_visible // BLOCK_N) * BLOCK_N))

    for start in range(kv_lo, mid, BLOCK_N):
        acc, m_i, l_i = _attn_kv_tile(
            acc, m_i, l_i, q, q_pos, start,
            k_cache_ptr, v_cache_ptr, bt_row_ptr,
            kc_page_stride, kc_tok_stride, kv_head_off, kv_hi, scale_log2,
            offs_n, offs_d, PAGE, MASKED=False,
        )

    for start in range(mid, kv_hi, BLOCK_N):
        acc, m_i, l_i = _attn_kv_tile(
            acc, m_i, l_i, q, q_pos, start,
            k_cache_ptr, v_cache_ptr, bt_row_ptr,
            kc_page_stride, kc_tok_stride, kv_head_off, kv_hi, scale_log2,
            offs_n, offs_d, PAGE, MASKED=True,
        )

    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    acc = acc / l_safe[:, None]

    if NUM_SPLITS == 1:
        o_off = (q_start + q_idx).to(tl.int64)[:, None] * o_tok_stride + head[:, None] * o_head_stride
        tl.store(
            out_ptr + o_off + offs_d[None, :],
            acc.to(out_ptr.dtype.element_ty),
            mask=row_mask[:, None],
        )
    else:
        req = b.to(tl.int64)
        p_off = req * p_tok_stride + head[:, None] * p_head_stride + split * p_split_stride
        tl.store(part_ptr + p_off + offs_d[None, :], acc, mask=row_mask[:, None])
        lse = tl.where(l_i == 0.0, float("-inf"), m_i + tl.math.log2(l_safe))
        tl.store(lse_ptr + req * l_tok_stride + head * l_head_stride + split, lse, mask=row_mask)


@triton.jit
def _combine_splits_kernel(
    part_ptr,
    lse_ptr,
    out_ptr,
    qsl_ptr,
    p_tok_stride,
    p_head_stride,
    p_split_stride,
    l_tok_stride,
    l_head_stride,
    o_tok_stride,
    o_head_stride,
    NUM_SPLITS: tl.constexpr,
    D: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    s = tl.arange(0, NUM_SPLITS)
    d = tl.arange(0, D)

    t = tl.load(qsl_ptr + b)
    if tl.load(qsl_ptr + b + 1) - t != 1:
        return

    lse = tl.load(lse_ptr + b * l_tok_stride + h * l_head_stride + s)
    w = tl.math.exp2(lse - tl.max(lse, 0))
    w = w / tl.sum(w, 0)

    o = tl.load(part_ptr + b * p_tok_stride + h * p_head_stride + s[:, None] * p_split_stride + d[None, :])
    out = tl.sum(o * w[:, None], 0)
    tl.store(out_ptr + t.to(tl.int64) * o_tok_stride + h * o_head_stride + d, out.to(out_ptr.dtype.element_ty))


_paged_attn_prefill = triton.autotune(
    configs=_PREFILL_CONFIGS, key=["GROUP", "D", "PAGE"]
)(_paged_attn_kernel)
_paged_attn_decode = triton.autotune(
    configs=_DECODE_CONFIGS, key=["GROUP", "D", "PAGE", "NUM_SPLITS", "BLOCK_M"]
)(_paged_attn_kernel)


@functools.lru_cache
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _num_splits(programs: int, max_seq_len: int, device_index: int) -> int:
    want = triton.cdiv(2 * _num_sms(device_index), programs)
    splits = min(want, max(1, max_seq_len // 256), 16)
    return 1 if splits <= 1 else triton.next_power_of_2(splits)


def paged_attention(q, k_cache, v_cache, meta, scale, num_splits: int | None = None):
    """Split-KV decode + prefill paged FlashAttention backend."""
    out = torch.empty_like(q)
    _launch_attention(q, k_cache, v_cache, out, meta, scale, True, num_splits)
    if meta.max_query_len > 1:
        _launch_attention(q, k_cache, v_cache, out, meta, scale, False, None)
    return out


def _launch_attention(q, k_cache, v_cache, out, meta, scale, decode: bool, num_splits: int | None):
    T, H, D = q.shape
    page, Hkv = k_cache.shape[1], k_cache.shape[2]
    group = H // Hkv
    B = meta.num_seqs
    assert group <= 64, "a prefill tile (BLOCK_M >= 64 rows) must hold at least one token's heads"

    decode_block_m = max(16, triton.next_power_of_2(group))

    if num_splits is not None:
        splits = num_splits
    else:
        splits = _num_splits(B * Hkv, meta.max_seq_len, q.device.index) if decode else 1

    if splits > 1:
        part = torch.empty(B, H, splits, D, dtype=torch.float32, device=q.device)
        lse = torch.empty(B, H, splits, dtype=torch.float32, device=q.device)
    else:
        part = lse = out

    args = (
        q,
        k_cache,
        v_cache,
        out,
        part,
        lse,
        meta.query_start_loc,
        meta.cu_seqlens_k,
        meta.block_table,
        B,
        q.stride(0),
        q.stride(1),
        out.stride(0),
        out.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        meta.block_table.stride(0),
        part.stride(0),
        part.stride(1),
        part.stride(2) if splits > 1 else 0,
        lse.stride(0),
        lse.stride(1),
        scale * 1.4426950408889634,  # log2(e)
    )

    if decode:
        _paged_attn_decode[(B, Hkv, splits)](
            *args,
            PAGE=page,
            GROUP=group,
            D=D,
            BLOCK_M=decode_block_m,
            NUM_SPLITS=splits,
            IS_DECODE=True,
        )
    else:
        grid = lambda META: (T // (META["BLOCK_M"] // group) + B, Hkv, 1)
        _paged_attn_prefill[grid](
            *args,
            PAGE=page,
            GROUP=group,
            D=D,
            NUM_SPLITS=1,
            IS_DECODE=False,
        )

    if splits > 1:
        _combine_splits_kernel[(B, H)](
            part,
            lse,
            out,
            meta.query_start_loc,
            part.stride(0),
            part.stride(1),
            part.stride(2),
            lse.stride(0),
            lse.stride(1),
            out.stride(0),
            out.stride(1),
            NUM_SPLITS=splits,
            D=D,
            num_warps=4,
        )


@torch.inference_mode()
def autotune_prefill_attention(H: int, Hkv: int, D: int, page: int, dtype, num_tokens: int):
    """Run one synthetic prefill so the autotuner selects a prefill config ahead of CUDA graphs."""
    n_pages = -(-num_tokens // page)
    dev = "cuda"
    k_cache = torch.randn(n_pages + 1, page, Hkv, D, device=dev, dtype=dtype)
    v_cache = torch.randn_like(k_cache)
    q = torch.randn(num_tokens, H, D, device=dev, dtype=dtype)
    lens = torch.tensor([0, num_tokens], dtype=torch.int32, device=dev)
    meta = SimpleNamespace(
        query_start_loc=lens,
        cu_seqlens_k=lens,
        block_table=torch.arange(1, n_pages + 1, dtype=torch.int32, device=dev)[None],
        num_seqs=1,
        max_query_len=num_tokens,
        max_seq_len=num_tokens,
    )
    paged_attention(q, k_cache, v_cache, meta, D ** -0.5)
    return _paged_attn_prefill.best_config


@torch.inference_mode()
def autotune_decode_attention(H: int, Hkv: int, D: int, page: int, dtype, max_seq_len: int):
    """Run synthetic decodes for all split counts so autotune caches configs before CUDA graph capture."""
    B, ctx = 4, min(max_seq_len, 1024)
    n_pages = -(-ctx // page)
    dev = "cuda"
    k_cache = torch.randn(B * n_pages + 1, page, Hkv, D, device=dev, dtype=dtype)
    v_cache = torch.randn_like(k_cache)
    q = torch.randn(B, H, D, device=dev, dtype=dtype)
    meta = SimpleNamespace(
        query_start_loc=torch.arange(B + 1, dtype=torch.int32, device=dev),
        cu_seqlens_k=torch.arange(0, (B + 1) * ctx, ctx, dtype=torch.int32, device=dev),
        block_table=(torch.arange(B * n_pages, dtype=torch.int32, device=dev) + 1).view(B, n_pages),
        num_seqs=B,
        max_query_len=1,
        max_seq_len=ctx,
    )

    for splits in (1, 2, 4, 8, 16):
        paged_attention(q, k_cache, v_cache, meta, D ** -0.5, num_splits=splits)


def moe_align_block_size(topk_ids: torch.Tensor, block_m: int, num_experts: int):
    """PyTorch reference for grouping token-expert assignments by expert and padding to block_m."""
    flat = topk_ids.flatten()
    flat = torch.where(flat < 0, num_experts, flat)
    num_buckets = num_experts + 1
    numel = flat.numel()
    max_padded = triton.cdiv(numel + num_buckets * (block_m - 1), block_m) * block_m

    counts = torch.zeros(num_buckets, dtype=torch.int64, device=flat.device)
    counts.scatter_add_(0, flat, torch.ones_like(flat))
    padded = (counts + block_m - 1) // block_m * block_m
    padded_end = padded.cumsum(0)
    padded_start = padded_end - padded
    count_start = counts.cumsum(0) - counts

    order = torch.argsort(flat, stable=True)
    experts_sorted = flat[order]
    rank = torch.arange(numel, device=flat.device) - count_start[experts_sorted]
    dest = padded_start[experts_sorted] + rank

    sorted_ids = torch.full((max_padded,), numel, dtype=torch.int32, device=flat.device)
    sorted_ids[dest] = order.to(torch.int32)

    block_starts = torch.arange(0, max_padded, block_m, device=flat.device)
    expert_ids = torch.searchsorted(padded_end, block_starts, right=True)
    expert_ids = torch.where(expert_ids >= num_experts, -1, expert_ids).to(torch.int32)
    return sorted_ids, expert_ids, padded_end[-1:].to(torch.int32)


@triton.jit
def _moe_align_place(
    ids_ptr,
    sorted_ptr,
    expert_ids_ptr,
    total_ptr,
    counts,
    before,
    pid,
    numel,
    num_experts,
    BLOCK_M: tl.constexpr,
    NUM_BINS: tl.constexpr,
    SLICE: tl.constexpr,
    PLACE_BLOCK: tl.constexpr,
    TILES: tl.constexpr,
):
    bins = tl.arange(0, NUM_BINS)
    SPARE: tl.constexpr = NUM_BINS - 1

    padded = (counts + BLOCK_M - 1) // BLOCK_M * BLOCK_M
    end = tl.cumsum(padded, 0)
    bucket_start = end - padded

    if pid == 0:
        used = tl.sum(padded, 0)
        tl.store(total_ptr, used)

        r = tl.arange(0, BLOCK_M)
        rows = (bucket_start + counts)[:, None] + r[None, :]
        tl.store(
            sorted_ptr + rows,
            numel,
            mask=r[None, :] < (padded - counts)[:, None],
        )

        end_tile = tl.where(bins <= num_experts, end // BLOCK_M, TILES - 1)
        expert = tl.cumsum(tl.histogram(end_tile, TILES), 0)
        t = tl.arange(0, TILES)
        tl.store(expert_ids_ptr + t, tl.where(expert >= num_experts, -1, expert), mask=t < used // BLOCK_M)

    seen = bucket_start + before
    poffs = tl.arange(0, PLACE_BLOCK)
    my_start = pid * SLICE

    for start in range(my_start, tl.minimum(my_start + SLICE, numel), PLACE_BLOCK):
        o = start + poffs
        mask = o < numel

        e = tl.load(ids_ptr + o, mask=mask, other=0).to(tl.int32)
        e = tl.where(e < 0, num_experts, e)
        e = tl.where(o < numel, e, SPARE)

        earlier_same = (e[:, None] == e[None, :]) & (poffs[None, :] < poffs[:, None])
        dest = tl.gather(seen, e, 0) + tl.sum(earlier_same.to(tl.int32), 1)
        tl.store(sorted_ptr + dest, o, mask=o < numel)
        seen += tl.histogram(e, NUM_BINS)


@triton.jit
def _moe_align_kernel(
    ids_ptr,
    sorted_ptr,
    expert_ids_ptr,
    total_ptr,
    numel,
    num_experts,
    BLOCK_M: tl.constexpr,
    NUM_BINS: tl.constexpr,
    SLICE: tl.constexpr,
    PLACE_BLOCK: tl.constexpr,
    TILES: tl.constexpr,
):
    pid = tl.program_id(0)
    my_start = pid * SLICE
    bins = tl.arange(0, NUM_BINS)
    offs = tl.arange(0, SLICE)
    SPARE: tl.constexpr = NUM_BINS - 1

    counts = tl.zeros([NUM_BINS], dtype=tl.int32)
    before = tl.zeros([NUM_BINS], dtype=tl.int32)

    for start in range(0, numel, SLICE):
        o = start + offs
        mask = o < numel
        e = tl.load(ids_ptr + o, mask=mask, other=0.0).to(tl.int32)
        e = tl.where(e < 0, num_experts, e)
        h = tl.histogram(tl.where(mask, e, SPARE), NUM_BINS)
        counts += h
        before += tl.where(start < my_start, h, 0)
    counts = tl.where(bins == SPARE, 0, counts)

    _moe_align_place(
        ids_ptr, sorted_ptr, expert_ids_ptr, total_ptr, counts, before, pid, numel,
        num_experts, BLOCK_M, NUM_BINS, SLICE, PLACE_BLOCK, TILES,
    )


@triton.jit
def _moe_slice_count_kernel(
    ids_ptr,
    hist_ptr,
    numel,
    num_experts,
    NUM_BINS: tl.constexpr,
    SLICE: tl.constexpr,
):
    pid = tl.program_id(0)
    o = pid * SLICE + tl.arange(0, SLICE)
    e = tl.load(ids_ptr + o, mask=o < numel, other=0).to(tl.int32)
    e = tl.where(e < 0, num_experts, e)
    h = tl.histogram(tl.where(o < numel, e, NUM_BINS - 1), NUM_BINS)
    tl.store(hist_ptr + pid * NUM_BINS + tl.arange(0, NUM_BINS), h)


@triton.jit
def _moe_align_from_counts_kernel(
    ids_ptr,
    sorted_ptr,
    expert_ids_ptr,
    total_ptr,
    hist_ptr,
    num_programs,
    numel,
    num_experts,
    BLOCK_M: tl.constexpr,
    NUM_BINS: tl.constexpr,
    SLICE: tl.constexpr,
    PLACE_BLOCK: tl.constexpr,
    TILES: tl.constexpr,
    PROGRAMS_P2: tl.constexpr,
):
    pid = tl.program_id(0)
    bins = tl.arange(0, NUM_BINS)
    p = tl.arange(0, PROGRAMS_P2)[:, None]
    hist = tl.load(hist_ptr + p * NUM_BINS + bins[None, :], mask=p < num_programs, other=0)
    counts = tl.where(bins == NUM_BINS - 1, 0, tl.sum(hist, 0))
    before = tl.sum(tl.where(p < pid, hist, 0), 0)

    _moe_align_place(
        ids_ptr, sorted_ptr, expert_ids_ptr, total_ptr, counts, before, pid, numel,
        num_experts, BLOCK_M, NUM_BINS, SLICE, PLACE_BLOCK, TILES,
    )


def moe_align_block_size_triton(topk_ids: torch.Tensor, block_m: int, num_experts: int):
    """Fused Triton MoE block-size alignment."""
    numel = topk_ids.numel()
    num_buckets = num_experts + 1
    max_padded = triton.cdiv(numel + num_buckets * (block_m - 1), block_m) * block_m
    dev = topk_ids.device

    sorted_ids = torch.empty(max_padded, dtype=torch.int32, device=dev)
    expert_ids = torch.empty(max_padded // block_m, dtype=torch.int32, device=dev)
    total = torch.empty(1, dtype=torch.int32, device=dev)

    num_bins = triton.next_power_of_2(num_experts + 2)
    tiles = triton.next_power_of_2(max_padded // block_m + 1)

    if numel < 256:
        slice_ = min(
            512,
            max(64, triton.next_power_of_2(numel // 16)),
            max(16, triton.next_power_of_2(numel)),
        )
        _moe_align_kernel[(triton.cdiv(numel, slice_),)](
            topk_ids, sorted_ids, expert_ids, total, numel, num_experts,
            BLOCK_M=block_m, NUM_BINS=num_bins, SLICE=slice_,
            PLACE_BLOCK=min(32, slice_), TILES=tiles, num_warps=4,
        )
        return sorted_ids, expert_ids, total

    slice_ = max(32, triton.next_power_of_2(triton.cdiv(numel, 64)))
    programs = triton.cdiv(numel, slice_)
    hist = torch.empty(programs, num_bins, dtype=torch.int32, device=dev)
    _moe_slice_count_kernel[(programs,)](
        topk_ids, hist, numel, num_experts,
        NUM_BINS=num_bins, SLICE=slice_, num_warps=4,
    )
    _moe_align_from_counts_kernel[(programs,)](
        topk_ids, sorted_ids, expert_ids, total, hist, programs, numel, num_experts,
        BLOCK_M=block_m, NUM_BINS=num_bins, SLICE=slice_,
        PLACE_BLOCK=32, TILES=tiles, PROGRAMS_P2=triton.next_power_of_2(programs), num_warps=4,
    )
    return sorted_ids, expert_ids, total


@triton.jit
def _moe_route_kernel(
    logits_ptr,
    expert_map_ptr,
    weights_ptr,
    ids_ptr,
    E,
    stride,
    TOP_K: tl.constexpr,
    RENORM: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_E)
    koffs = tl.arange(0, BLOCK_K)

    x = tl.load(logits_ptr + row * stride + offs, mask=offs < E, other=float("-inf")).to(tl.float32)
    p = tl.exp(x - tl.max(x, 0))

    w = tl.zeros([BLOCK_K], dtype=tl.float32)
    ids = tl.zeros([BLOCK_K], dtype=tl.int32)
    q = p
    for k in tl.static_range(TOP_K):
        i = tl.argmax(q, 0)
        w = tl.where(koffs == k, tl.max(q, 0), w)
        ids = tl.where(koffs == k, i, ids)
        q = tl.where(offs == i, -1.0, q)

    w = w / (tl.sum(w, 0) if RENORM else tl.sum(p, 0))
    ids = tl.load(expert_map_ptr + ids).to(tl.int32)
    tl.store(weights_ptr + row * TOP_K + koffs, w, mask=koffs < TOP_K)
    tl.store(ids_ptr + row * TOP_K + koffs, ids, mask=koffs < TOP_K)


def moe_route(logits: torch.Tensor, top_k: int, renormalize: bool, expert_map: torch.Tensor):
    """Fused softmax + top-k expert routing."""
    T, E = logits.shape
    weights = torch.empty(T, top_k, dtype=torch.float32, device=logits.device)
    ids = torch.empty(T, top_k, dtype=torch.int32, device=logits.device)
    _moe_route_kernel[(T,)](
        logits, expert_map, weights, ids, E, logits.stride(0),
        TOP_K=top_k, RENORM=renormalize,
        BLOCK_E=triton.next_power_of_2(E),
        BLOCK_K=triton.next_power_of_2(top_k),
        num_warps=4,
    )
    return weights, ids


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w, num_stages=s)
        for bn in (64, 128) for bk in (32, 64) for w in (4, 8) for s in (2, 3, 4)
    ],
    key=["N", "K", "BLOCK_M"],
)
@triton.jit
def _fused_moe_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_post_padded_ptr,
    N,
    K,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_be,
    stride_bn,
    stride_bk,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    TOP_K: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_m = tl.num_programs(0) // num_pid_n

    num_pid_in_group = GROUP_M * num_pid_n
    first_m = (pid // num_pid_in_group) * GROUP_M
    group_size = tl.minimum(num_pid_m - first_m, GROUP_M)
    pid_m = first_m + (pid % num_pid_in_group) % group_size
    pid_n = (pid % num_pid_in_group) // group_size

    if pid_m * BLOCK_M >= tl.load(num_post_padded_ptr):
        return

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_token = tl.load(sorted_token_ids_ptr + offs_m)
    token_mask = offs_token < num_valid_tokens
    expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)

    c_ptrs = c_ptr + offs_token[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = token_mask[:, None] & (offs_n[None, :] < N)

    if expert < 0:
        tl.store(c_ptrs, tl.zeros((BLOCK_M, BLOCK_N), dtype=c_ptr.dtype.element_ty), mask=c_mask)
        return

    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + (offs_token[:, None] // TOP_K) * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + expert * stride_be + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_rem = K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=token_mask[:, None] & (offs_k[None, :] < k_rem), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_rem) & (offs_n[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    if MUL_ROUTED_WEIGHT:
        w = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0.0)
        acc = acc * w[:, None]

    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=c_mask)


def _moe_gemm(
    a, w, c, topk_weights, sorted_ids, expert_ids, num_post_padded,
    top_k: int, mul_weight: bool, block_m: int,
):
    N, K = w.shape[1], w.shape[2]
    grid = lambda META: (triton.cdiv(sorted_ids.numel(), block_m) * triton.cdiv(N, META["BLOCK_N"]),)
    _fused_moe_kernel[grid](
        a, w, c, topk_weights, sorted_ids, expert_ids, num_post_padded,
        N, K, topk_weights.numel(),
        a.stride(0), a.stride(1), w.stride(0), w.stride(1), w.stride(2),
        c.stride(0), c.stride(1),
        BLOCK_M=block_m, GROUP_M=8, TOP_K=top_k, MUL_ROUTED_WEIGHT=mul_weight,
    )


def fused_moe(x, w13, w2, topk_weights, topk_ids, sum_topk=True):
    """Fused grouped-GEMM MoE layer."""
    T, H = x.shape
    E, two_i, _ = w13.shape
    top_k = topk_ids.shape[1]

    block_m = 16 if T * top_k <= 4 * E else 64
    sorted_ids, expert_ids, num_post_padded = moe_align_block_size_triton(topk_ids, block_m, E)
    topk_weights = topk_weights.to(torch.float32).flatten()

    inter = torch.empty(T * top_k, two_i, dtype=x.dtype, device=x.device)
    _moe_gemm(x, w13, inter, topk_weights, sorted_ids, expert_ids, num_post_padded, top_k, False, block_m)

    act = silu_and_mul(inter[:, :two_i // 2], inter[:, two_i // 2:])

    out = torch.empty(T * top_k, H, dtype=x.dtype, device=x.device)
    _moe_gemm(act, w2, out, topk_weights, sorted_ids, expert_ids, num_post_padded, 1, True, block_m)

    return out.view(T, top_k, H).sum(1) if sum_topk else out


@torch.inference_mode()
def autotune_fused_moe(w13: torch.Tensor, w2: torch.Tensor, top_k: int, max_num_tokens: int):
    """Autotune fused MoE GEMMs for decode and prefill tile heights."""
    E, H = w13.shape[0], w13.shape[2]
    for T in (1, max_num_tokens):
        x = torch.randn(T, H, device=w13.device, dtype=w13.dtype)
        ids = torch.randint(0, E, (T, top_k), device=w13.device)
        weights = torch.rand(T, top_k, device=w13.device)
        fused_moe(x, w13, w2, weights, ids)


@triton.jit(do_not_specialize=["seed"])
def _sample_topk_kernel(
    vals_ptr,
    idx_ptr,
    out_ptr,
    temp_ptr,
    topk_ptr,
    topp_ptr,
    vals_stride,
    idx_stride,
    temp_stride,
    topk_stride,
    topp_stride,
    K,
    seed,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)

    v = tl.load(vals_ptr + row * vals_stride + offs, mask=offs < K, other=float("-inf")).to(tl.float32)

    t = tl.load(temp_ptr + row * temp_stride)
    k = tl.load(topk_ptr + row * topk_stride)
    p = tl.load(topp_ptr + row * topp_stride)

    v = v / t
    v = tl.where(offs < k, v, float("-inf"))

    probs = tl.exp(v - tl.max(v, 0))
    probs = probs / tl.sum(probs, 0)
    before = tl.cumsum(probs, 0) - probs
    v = tl.where(before > p, float("-inf"), v)

    u = tl.rand(seed, (row * BLOCK + offs).to(tl.int32))
    u = tl.minimum(tl.maximum(u, 1e-10), 1.0 - 1e-7)
    choice = tl.argmax(v - tl.log(-tl.log(u)), 0)

    tl.store(out_ptr + row, tl.load(idx_ptr + row * idx_stride + choice))


def sample_from_topk(
    vals: torch.Tensor,
    idx: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
):
    """Fused temperature + top-k + top-p + Gumbel-max sampling over pre-selected top-k candidates."""
    B, K = vals.shape
    out = torch.empty(B, dtype=torch.int64, device=vals.device)
    seed = int(torch.randint(0, 2**31 - 1, (1,)))
    _sample_topk_kernel[(B,)](
        vals, idx, out, temperature, top_k, top_p,
        vals.stride(0), idx.stride(0),
        temperature.stride(0), top_k.stride(0), top_p.stride(0),
        K, seed,
        BLOCK=max(16, triton.next_power_of_2(K)),
        num_warps=1,
    )
    return out
