import copy

import torch
import torch.distributed as dist

from . import state


def shard_config(cfg, tp: int, rank: int, expert_parallel: bool = False):
    H, Hkv, I = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.intermediate_size
    assert H % tp == 0 and Hkv % tp == 0 and I % tp == 0, (
        f"heads {H}, kv heads {Hkv}, intermediate {I} must all divide by tensor parallel size {tp}"
    )

    cfg = copy.deepcopy(cfg)
    cfg.head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // H
    cfg.num_attention_heads, cfg.num_key_value_heads, cfg.intermediate_size = (
        H // tp,
        Hkv // tp,
        I // tp,
    )

    E = getattr(cfg, "num_experts", 0) or 0
    if E and expert_parallel:
        assert E % tp == 0, f"{E} experts must divide by tensor parallel size {tp}"
        cfg.local_experts = (rank * E // tp, E // tp)
    elif E:
        assert cfg.moe_intermediate_size % tp == 0, (
            f"moe_intermediate_size {cfg.moe_intermediate_size} must divide by tensor parallel size {tp}"
        )
        cfg.moe_intermediate_size //= tp

    return cfg


def load_shard(fh, key: str, rank: int, tp: int) -> torch.Tensor:
    if tp == 1:
        return fh.get_tensor(key)

    sl = fh.get_slice(key)
    shape = sl.get_shape()

    if any(part in key for part in state.COLUMN_PARALLEL):
        n = shape[0] // tp
        return sl[rank * n:(rank + 1) * n]

    if any(part in key for part in state.ROW_PARALLEL):
        if key.endswith("bias"):
            tensor = sl[:]
            return tensor if rank == 0 else torch.zeros_like(tensor)

        n = shape[1] // tp
        return sl[:, rank * n:(rank + 1) * n]

    return sl[:]


def tp_all_reduce(x: torch.Tensor) -> torch.Tensor:
    if state.TP_SIZE > 1:
        if callable(state.TP_P2P) and hasattr(state.TP_P2P, "fits") and state.TP_P2P.fits(x):
            return state.TP_P2P(x)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(x)
    return x
