import numpy as np
import torch

from .. import state
from ..config import SamplingParams


def _to_device(data, device: torch.device, dtype=None) -> torch.Tensor:
    """Copy host data to target device, using pinned non-blocking transfer on CUDA."""
    t = torch.as_tensor(data, dtype=dtype)
    if device.type == "cuda":
        return t.pin_memory().to(device, non_blocking=True)
    return t.to(device)


def apply_repetition_penalty(logits: torch.Tensor, params: list[SamplingParams], token_ids: list[list[int]]):
    """Apply in-place Ollama/llama.cpp-style repetition penalty over recent tokens."""
    rows, windows = [], []
    for i, (p, ids) in enumerate(zip(params, token_ids)):
        if p.repetition_penalty != 1.0 and p.repeat_last_n != 0 and ids:
            rows.append(i)
            windows.append(ids if p.repeat_last_n < 0 else ids[-p.repeat_last_n:])

    if not rows:
        return logits

    dev = logits.device
    n = max(len(w) for w in windows)
    ids = _to_device(np.array([w + [w[0]] * (n - len(w)) for w in windows], dtype=np.int64), dev)
    penalty = _to_device([params[i].repetition_penalty for i in rows], dev, torch.float32)[:, None]
    row_idx = _to_device(rows, dev, torch.long)[:, None]

    seen = logits[row_idx, ids]
    logits[row_idx, ids] = torch.where(seen > 0, seen / penalty, seen * penalty).to(logits.dtype)
    return logits


def sample(
    logits: torch.Tensor,
    params: list[SamplingParams],
    token_ids: list[list[int]] | None = None,
) -> torch.Tensor:
    """Batched sampling returning a [B] device tensor of token IDs without host sync."""
    if token_ids is not None:
        if any(p.return_logprobs for p in params):
            logits = logits.clone()
        logits = apply_repetition_penalty(logits, params, token_ids)

    if all(p.temperature == 0 for p in params):
        return logits.argmax(dim=-1)

    dev = logits.device
    V = logits.shape[-1]
    ks = [1 if p.temperature == 0 else (p.top_k if p.top_k > 0 else V) for p in params]
    K = max(ks)

    settings = _to_device(
        [[p.temperature or 1.0, k, p.top_p, p.temperature == 0] for p, k in zip(params, ks)],
        dev,
        torch.float32,
    )
    temp, top_k, top_p, is_greedy = settings.unbind(1)
    is_greedy = is_greedy.bool()

    if K == V and bool((top_p[~is_greedy] >= 1).all()):
        noisy = logits.float() / temp[:, None]
        noisy -= torch.empty_like(noisy).exponential_().log()
        return torch.where(is_greedy, logits.argmax(-1), noisy.argmax(-1))

    if K < V:
        sorted_logits, idx = logits.topk(K, dim=-1)
    else:
        sorted_logits, idx = logits.sort(-1, descending=True)

    if state.TRITON_KERNELS and state.tk is not None and logits.is_cuda and K <= 1024:
        sampled = state.tk.sample_from_topk(sorted_logits, idx, temp, top_k, top_p)
        return torch.where(is_greedy, idx[:, 0], sampled)

    sorted_logits = sorted_logits.float() / temp[:, None]
    ranks = torch.arange(K, device=dev)[None, :]
    sorted_logits = sorted_logits.masked_fill(ranks >= top_k[:, None], float("-inf"))

    probs = sorted_logits.softmax(-1)
    drop = probs.cumsum(-1) - probs > top_p[:, None]
    sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))

    gumbel = -torch.empty_like(sorted_logits).exponential_().log()
    choice = (sorted_logits + gumbel).argmax(-1, keepdim=True)
    sampled = idx.gather(-1, choice).squeeze(-1)

    return torch.where(is_greedy, idx[:, 0], sampled)
