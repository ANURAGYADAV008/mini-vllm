import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import state
from ..layers.norm import RMSNorm
from ..layers.rotary import rotary


class Attention(nn.Module):
    def __init__(self, cfg, layer_idx: int):
        super().__init__()
        self.H = cfg.num_attention_heads
        self.Hkv = cfg.num_key_value_heads
        self.D = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.H
        self.eps = cfg.rms_norm_eps

        qkv_bias = getattr(cfg, "attention_bias", False) or cfg.model_type == "qwen2"
        self.q_proj = nn.Linear(cfg.hidden_size, self.H * self.D, bias=qkv_bias)
        self.k_proj = nn.Linear(cfg.hidden_size, self.Hkv * self.D, bias=qkv_bias)
        self.v_proj = nn.Linear(cfg.hidden_size, self.Hkv * self.D, bias=qkv_bias)
        self.o_proj = nn.Linear(self.H * self.D, cfg.hidden_size, bias=False)

        self.qk_norm = cfg.model_type in ("qwen3", "qwen3_moe")
        if self.qk_norm:
            self.q_norm = RMSNorm(self.D, cfg.rms_norm_eps)
            self.k_norm = RMSNorm(self.D, cfg.rms_norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

        self.layer_idx = layer_idx
        self.kv_cache = None

    def forward(self, x, cos, sin):
        T = x.shape[0]  # x is passed in as packed

        q = self.q_proj(x).view(T, self.H, self.D)
        k = self.k_proj(x).view(T, self.Hkv, self.D)
        v = self.v_proj(x).view(T, self.Hkv, self.D)

        meta = state.ATTN_META
        qw = self.q_norm.weight if self.q_norm is not None else None
        kw = self.k_norm.weight if self.k_norm is not None else None

        if state.TRITON_KERNELS and state.tk is not None and x.is_cuda:
            if meta is None:
                state.tk.qk_norm_rope(q, k, cos, sin, qw, kw, self.eps)
                return self.o_proj(q.reshape(T, -1) * 0)

            if self.kv_cache is None:
                raise RuntimeError("KV cache has not been initialized")
            k_cache, v_cache = self.kv_cache[0], self.kv_cache[1]
            n = meta.slot_mapping.shape[0]
            state.tk.qk_norm_rope(
                q[:n],
                k[:n],
                cos[:n],
                sin[:n],
                qw,
                kw,
                self.eps,
                v=v[:n],
                k_cache=k_cache,
                v_cache=v_cache,
                slot_mapping=meta.slot_mapping,
            )
        else:
            if self.q_norm is not None and self.k_norm is not None:
                q, k = self.q_norm(q), self.k_norm(k)

            q, k = rotary(q, cos, sin), rotary(k, cos, sin)

            if meta is None:
                return self.o_proj(q.reshape(T, -1) * 0)

            if self.kv_cache is None:
                raise RuntimeError("KV cache has not been initialized")
            k_cache, v_cache = self.kv_cache[0], self.kv_cache[1]
            n = meta.slot_mapping.shape[0]

            k_cache.view(-1, self.Hkv, self.D).index_copy_(0, meta.slot_mapping, k[:n])
            v_cache.view(-1, self.Hkv, self.D).index_copy_(0, meta.slot_mapping, v[:n])

        attn_out = state.ATTN_FN(q[:n], k_cache, v_cache, meta, self.D ** -0.5)

        out = torch.zeros_like(q)
        out[:n] = attn_out
        return self.o_proj(out.reshape(T, -1))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        hidden_size = cfg.hidden_size
        intermediate_size = cfg.intermediate_size
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x):
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        if state.TRITON_KERNELS and state.tk is not None and x.is_cuda:
            act = state.tk.silu_and_mul(gate, up)
        else:
            act = F.silu(gate) * up
        return self.down_proj(act)


def add_rmsnorm(norm: RMSNorm, x: torch.Tensor, residual: torch.Tensor | None):
    """Apply residual addition (when present) followed by RMSNorm."""
    if state.TRITON_KERNELS and state.tk is not None and x.is_cuda:
        if residual is None:
            return state.tk.rmsnorm(x, norm.weight, norm.eps), x
        return state.tk.rmsnorm(x, norm.weight, norm.eps, residual=residual), residual

    residual = x if residual is None else residual + x
    return norm(residual), residual


class DecoderLayer(nn.Module):
    def __init__(self, cfg, layer_idx: int):
        super().__init__()
        self.self_attn = Attention(cfg, layer_idx)
        self.mlp = MLP(cfg)
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def forward(self, x, cos, sin, residual):
        h, residual = add_rmsnorm(self.input_layernorm, x, residual)
        h, residual = add_rmsnorm(self.post_attention_layernorm, self.self_attn(h, cos, sin), residual)
        return self.mlp(h), residual


class Model(nn.Module):
    def __init__(self, cfg, max_position: int):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(
            [DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers)]
        )
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.tie = getattr(cfg, "tie_word_embeddings", False)
        if not self.tie:
            self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

        head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        rope_theta = getattr(cfg, "rope_theta", 10000.0)
        inv_freq = 1.0 / (
            rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        t = torch.arange(max_position, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)

        self.register_buffer("cos", freqs.cos().float(), persistent=False)
        self.register_buffer("sin", freqs.sin().float(), persistent=False)

    def forward(self, input_ids, positions):
        cos, sin = self.cos[positions], self.sin[positions]
        x = self.embed_tokens(input_ids)
        residual = None
        for layer in self.layers:
            x, residual = layer(x, cos, sin, residual)
        x, _ = add_rmsnorm(self.norm, x, residual)
        return x

    def logits(self, hidden):
        w = self.embed_tokens.weight if self.tie else self.lm_head.weight
        return (hidden @ w.t()).float()
