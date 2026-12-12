import copy
import argparse
import asyncio
import glob
import importlib
import math
import os
import re
import time
import uuid
import warnings
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Any, AsyncIterator, Sequence
import numpy as np

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, Request as HTTPRequest
from fastapi.responses import JSONResponse, StreamingResponse
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer, GenerationConfig
import uvicorn

try:
    flash_attn_varlen_func = importlib.import_module("flash_attn").flash_attn_varlen_func
    FLASH_ATTN_AVAILABLE = True
except Exception:
    flash_attn_varlen_func = None
    FLASH_ATTN_AVAILABLE = False

try:
    tk = importlib.import_module("tinykernels")
    tc = importlib.import_module("tinycomm")
    TRITON_KERNELS_AVAILABLE = True
except Exception:
    tk = None
    tc = None
    TRITON_KERNELS_AVAILABLE = False

### GLOBAL VARIABLES ###
ATTN_FN = None           # the attention backend: ATTENTION_BACKENDS[cfg.attention_backend]
TRITON_KERNELS = True    # layers call the fused kernels in tinykernels.py instead of torch ops
ATTN_META = None         # AttnMetadata for this step, None during the memory profiling run
TP_RANK, TP_SIZE = 0, 1  # By default we use rank 0 with 1 worker.
TP_CPU_GROUP = None      # gloo (CPU) group used to broadcast python objects each step
TP_P2P = None            # tc.P2PAllReduce when cfg.p2p_all_reduce, else tp_all_reduce uses NCCL
TP_WORKERS: list = []    # rank 0 only: the worker processes, so /health can notice one dying
COLUMN_PARALLEL = ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")
ROW_PARALLEL = ("o_proj", "down_proj")
SUPPORTED_MODELS = ("llama", "qwen2", "qwen3", "qwen3_moe")
EXPERT_KEY = re.compile(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight")
FUSED_KEY = re.compile(r"(layers\.\d+\.(?:self_attn|mlp))\.(q_proj|k_proj|v_proj|gate_proj|up_proj)\.(weight|bias)")
FUSED_PARTS = {
    "q_proj": ("qkv_proj", 0),
    "k_proj": ("qkv_proj", 1),
    "v_proj": ("qkv_proj", 2),
    "gate_proj": ("gate_up_proj", 0),
    "up_proj": ("gate_up_proj", 1),
}


@dataclass
class Config:
    model: str
    dtype: torch.dtype = torch.float16
    max_model_len: int = 4096
    attention_backend: str = "flash_attn"

    max_num_batched_tokens: int = 2048
    gpu_memory_utilization: float = 0.85
    enable_prefix_caching: bool = True
    use_cuda_graphs: bool = True
    seed: int = 0

    block_size: int = 0
    max_num_seqs: int = 128
    tensor_parallel_size: int = 1
    expert_parallel: bool = False
    p2p_all_reduce: bool = True
    use_triton_kernels: bool = True

    def __post_init__(self):
        if self.attention_backend == "flash_attn" and not FLASH_ATTN_AVAILABLE:
            warnings.warn("flash_attention is not available; defaulting to torch")
            self.attention_backend = "torch"

        if self.block_size == 0:
            self.block_size = 256 if self.attention_backend == "flash_attn" else 16

        if self.attention_backend == "torch":
            self.use_cuda_graphs = False


@dataclass
class SamplingParams:
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    max_tokens: int = 64
    ignore_eos: bool = False
    repetition_penalty: float = 1.0
    repeat_last_n: int = 0

    forced_token_ids: list[int] | None = None
    return_logprobs: bool = False


class Request:
    def __init__(
        self,
        request_id: str,
        prompt_ids: list[int],
        params: SamplingParams,
    ):
        self.request_id = request_id
        self.prompt_len = len(prompt_ids)
        self.token_ids = list(prompt_ids)
        self.params = params
        self.num_computed_tokens = 0

        self.pending = 0
        self.pending_row = -1

        self.block_ids: list[int] = []
        self.block_hashes: list[int] = []
        self.num_cached_tokens = 0
        self.logprobs: list[torch.Tensor] = []
        self.finished = False
        self.finish_reason: str | None = None

        self.was_preempted = False
        self.was_chunked_prefill = False

    @property
    def num_tokens(self):
        return len(self.token_ids)

    @property
    def output_ids(self):
        return self.token_ids[self.prompt_len:]


class KVcacheManager:
    def __init__(self, num_blocks: int, block_size: int, enable_caching: bool):
        self.block_size = block_size
        self.enable_caching = enable_caching
        self.ref_cnt = [0] * num_blocks
        self.block_hash: list[int | None] = [None] * num_blocks
        # Block 0 is reserved as the dummy padding block
        self.free: OrderedDict[int, None] = OrderedDict((i, None) for i in range(1, num_blocks))
        self.hash_to_block: dict[int, int] = {}

    @property
    def num_free(self):
        return len(self.free)

    def _update_hashes(self, req: Request):
        bs = self.block_size
        while len(req.block_hashes) < (req.num_tokens - req.pending) // bs:
            i = len(req.block_hashes)
            parent = req.block_hashes[-1] if req.block_hashes else None
            req.block_hashes.append(hash((parent, tuple(req.token_ids[i * bs:(i + 1) * bs]))))

    def find_cached_prefix(self, req: Request):
        if not self.enable_caching:
            return []

        self._update_hashes(req)
        max_blocks = (req.num_tokens - 1) // self.block_size
        hits = []
        for h in req.block_hashes[:max_blocks]:
            b = self.hash_to_block.get(h)
            if b is None:
                break
            hits.append(b)
        return hits

    def allocate(self, req: Request, num_new_tokens: int, cached: list[int] = ()):
        total = (
            req.num_computed_tokens
            + len(cached) * self.block_size
            + num_new_tokens
        )
        total_needed_block = math.ceil(total / self.block_size)
        claimed_blocks = set(req.block_ids).union(cached)
        need = total_needed_block - len(claimed_blocks)
        reclaim = sum(1 for b in cached if self.ref_cnt[b] == 0)

        if need + reclaim > self.num_free:
            return False

        # Claim the cached blocks
        for b in cached:
            if self.ref_cnt[b] == 0:
                self.free.pop(b)

            if b not in req.block_ids:
                self.ref_cnt[b] += 1
                req.block_ids.append(b)

        for _ in range(max(need, 0)):
            b, _ = self.free.popitem(last=False)
            block_hash = self.block_hash[b]
            if block_hash is not None:
                self.hash_to_block.pop(block_hash, None)
                self.block_hash[b] = None
            self.ref_cnt[b] = 1
            req.block_ids.append(b)

        self.register_full_blocks(req, total)
        return True

    def register_full_blocks(self, req: Request, num_tokens: int):
        if not self.enable_caching:
            return

        self._update_hashes(req)
        for i in range(min(num_tokens, req.num_tokens) // self.block_size):
            b, h = req.block_ids[i], req.block_hashes[i]
            if self.block_hash[b] is None:
                self.block_hash[b] = h
                self.hash_to_block.setdefault(h, b)

    def free_request(self, req: Request):
        for b in reversed(req.block_ids):
            self.ref_cnt[b] -= 1
            if self.ref_cnt[b] == 0:
                self.free[b] = None
        req.block_ids = []


@dataclass
class ScheduledRequest:
    req: Request
    num_computed: int
    num_new: int

    @property
    def completes_prompt(self):
        return self.num_computed + self.num_new >= self.req.num_tokens


class Scheduler:
    def __init__(self, cfg: Config, kv: KVcacheManager):
        self.cfg = cfg
        self.kv = kv
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []

    def add(self, req: Request):
        self.waiting.append(req)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def schedule(self) -> list[ScheduledRequest]:
        budget = self.cfg.max_num_batched_tokens
        plan: dict[str, int] = {}
        preempted = False

        i = 0
        while i < len(self.running) and budget > 0:
            req = self.running[i]
            n = min(req.num_tokens - req.num_computed_tokens, budget)

            if not self.kv.allocate(req, n):
                victim = self.running.pop()
                victim.was_preempted = True
                victim.num_computed_tokens = 0
                self.kv.free_request(victim)
                self.waiting.appendleft(victim)
                budget += plan.pop(victim.request_id, 0)
                preempted = True
                if victim is req:
                    break
                continue

            plan[req.request_id] = n
            budget -= n
            i += 1

        # Currently waiting requests
        while (
            not preempted
            and self.waiting
            and budget > 0
            and len(self.running) < self.cfg.max_num_seqs
        ):
            req = self.waiting[0]
            cached = self.kv.find_cached_prefix(req)
            n = min(req.num_tokens - len(cached) * self.cfg.block_size, budget)

            if not self.kv.allocate(req, n, cached):
                break

            self.waiting.popleft()
            req.num_computed_tokens = len(cached) * self.cfg.block_size
            req.num_cached_tokens = max(req.num_cached_tokens, req.num_computed_tokens)
            self.running.append(req)

            plan[req.request_id] = n
            budget -= n

        batch = []
        for req in self.running:
            if req.request_id in plan:
                batch.append(ScheduledRequest(req, req.num_computed_tokens, plan[req.request_id]))
                req.num_computed_tokens += plan[req.request_id]

        return batch

    def finish(self, req: Request, reason: str) -> None:
        req.finished, req.finish_reason = True, reason
        if req in self.running:
            self.running.remove(req)
        elif req in self.waiting:
            self.waiting.remove(req)
        self.kv.free_request(req)


@dataclass
class AttnMetadata:
    slot_mapping: torch.Tensor
    query_start_loc: torch.Tensor
    cur_seqlens_k: torch.Tensor
    block_table: torch.Tensor
    num_seqs: int
    max_query_len: int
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
    if flash_attn_varlen_func is None:
        raise RuntimeError("flash_attn is not available")

    cu_seqlens_k = torch.tensor(
        [0, *torch.cumsum(torch.tensor(meta.seq_lens_cpu), dim=0).tolist()],
        dtype=torch.int32,
        device=q.device,
    )
    return flash_attn_varlen_func(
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
    raise NotImplementedError("triton attention is not implemented")


ATTN_BACKENDS = {
    "torch": torch_ref_attention,
    "flash_attn": flash_attention,
    "triton": triton_attention,
}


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

    if any(part in key for part in COLUMN_PARALLEL):
        n = shape[0] // tp
        return sl[rank * n:(rank + 1) * n]

    if any(part in key for part in ROW_PARALLEL):
        if key.endswith("bias"):
            tensor = sl[:]
            return tensor if rank == 0 else torch.zeros_like(tensor)

        n = shape[1] // tp
        return sl[:, rank * n:(rank + 1) * n]

    return sl[:]


def tp_all_reduce(x: torch.Tensor) -> torch.Tensor:
    if TP_SIZE > 1:
        if callable(TP_P2P) and hasattr(TP_P2P, "fits") and TP_P2P.fits(x):
            return TP_P2P(x)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(x)
    return x


class RMSNorm(nn.Module):
    """Root-mean-square normalization in fp32."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normalized = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normalized * self.weight.float()).to(x.dtype)


def rotary(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    x1, x2 = x.float().chunk(2, dim=-1)
    cos = cos[:, None, :].to(dtype=x1.dtype)
    sin = sin[:, None, :].to(dtype=x1.dtype)
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, cfg, layer_idx: int):
        super().__init__()
        self.H = cfg.num_attention_heads
        self.Hkv = cfg.num_key_value_heads
        self.D = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.H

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
        T = x.shape[0] #x is passed in as packed

        q = self.q_proj(x).view(T, self.H, self.D)
        k = self.k_proj(x).view(T, self.Hkv, self.D)
        v = self.v_proj(x).view(T, self.Hkv, self.D)

        if self.q_norm is not None and self.k_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)

        q, k = rotary(q, cos, sin), rotary(k, cos, sin)

        meta = ATTN_META
        if meta is None:
            return self.o_proj(q.reshape(T, -1) * 0)

        if self.kv_cache is None:
            raise RuntimeError("KV cache has not been initialized")
        k_cache, v_cache = self.kv_cache[0], self.kv_cache[1]
        n = meta.slot_mapping.shape[0]

        k_cache.view(-1, self.Hkv, self.D).index_copy_(0, meta.slot_mapping, k[:n])
        v_cache.view(-1, self.Hkv, self.D).index_copy_(0, meta.slot_mapping, v[:n])

        attn_out = ATTN_FN(q[:n], k_cache, v_cache, meta, self.D ** -0.5)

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
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, cfg, layer_idx: int):
        super().__init__()
        self.self_attn = Attention(cfg, layer_idx)
        self.mlp = MLP(cfg)
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def forward(self, x, cos, sin):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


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
        for layer in self.layers:
            x = layer(x, cos, sin)
        return self.norm(x)

    def logits(self, hidden):
        w = self.embed_tokens.weight if self.tie else self.lm_head.weight
        return (hidden @ w.t()).float()


def load_model(name: str, dtype, max_position: int):
    """Quick helper method to load weights into our model."""
    path = (
        name
        if os.path.isdir(name)
        else snapshot_download(
            name, allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.txt"]
        )
    )
    cfg = AutoConfig.from_pretrained(path)
    torch.set_default_dtype(dtype)
    with torch.device("cuda"):
        model = Model(cfg, max_position)
        torch.set_default_dtype(torch.float32)
        params = dict(model.named_parameters())
        with torch.no_grad():
            for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
                with safe_open(f, "pt", device="cuda") as fh:
                    for key in fh.keys():
                        name_ = key.removeprefix("model.")
                        if name_ in params:
                            params[name_].copy_(fh.get_tensor(key))
        model.config = cfg
        return model.eval()
    
    
def sample(logits,params):
    ##Logics: B*V
    #params:[sampling_1,sampling_2,sampling_3]
    greedy = logits.argmax(dim=-1)
    
    if all(p.temperature == 0 for p in params):
        return greedy.tolist()
    
    dev=logits.device 
    
    temp=torch.tensor([p.temperature or  1.0 for p in params],device=dev)
    logits=logits/temp[:,None] # B*V / B*1
    
    V=logits.shape[-1]
    
    top_k=torch.tensor([p.top_k if p.top_k >0 else V for p in params],device=dev)
    top_p=torch.tensor([p.top_p for p in params],device=dev)
    
    sorted_logits,idx=logits.sort(-1,descending=True)
    
    ranks = torch.arange(V, device=dev)[None, :]
    
    probs = sorted_logits.softmax(dim=-1)
    
    drop = (ranks >= top_k[:, None]) | (probs.cumsum(-1) - probs > top_p[:, None])
    sorted_logits=sorted_logits.masked_fill(drop,float("-inf"))
    
    probs=torch.empty_like(logits).scatter_(-1,idx,sorted_logits).softmax(dim=-1)
    
    #Gumble-max: argmax(log p + Gumble(0,1))-categorical(p). 
    #G=-log Exp(1) , so argmax(p/Exp(1)) is the same thing 
    
    gumble=-torch.empty_like(probs).exponential_().log()
    sample=(probs.log() + gumble).argmax(-1)
    
    is_greedy=torch.tensor([p.temperature==0 for p in params],device=dev)
    
    return torch.where(is_greedy,greedy,sample).tolist()


##### MAIN RUNNER ####
class ModelRunner:
    def __init__(self, cfg):
        global ATTN_FN
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        self.model = load_model(cfg.model, cfg.dtype, cfg.max_model_len)
        self.hf_cfg = self.model.config
        self.attn_fn = ATTN_BACKENDS[cfg.attention_backend]
        ATTN_FN = self.attn_fn
        self.max_blocks_per_seq = (cfg.max_model_len + cfg.block_size - 1) // cfg.block_size

        # Build persistent buffers for CUDA graphs
        N, S = cfg.max_num_batched_tokens, cfg.max_num_seqs

        # Helper method to create an input with a given shape
        z = lambda *shape, dt=torch.int32: torch.zeros(*shape, dtype=dt, device="cuda")

        # Create dummy inputs to act as persistent buffers
        self.input_ids, self.positions = z(N, dt=torch.int64), z(N, dt=torch.int64)
        self.slot_mapping = z(N, dt=torch.int64)
        self.query_start_loc, self.cu_seqlens_k = z(S + 1), z(S + 1)
        self.block_table = z(S, self.max_blocks_per_seq)

        # Place to store captured CUDA graphs: batch_size -> (CUDAGraph, output_tensor)
        self.graphs: dict[int, tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}
        self.graph_sizes = [
            s for s in [1, 2, 4] + list(range(8, cfg.max_num_seqs + 1, 8))
            if s <= cfg.max_num_seqs
        ]

    def allocate_kv_cache(self):
        global ATTN_META
        ATTN_META = None
        torch.cuda.reset_peak_memory_stats()

        # Profile peak activation & workspace memory using worst-case token count
        N = self.cfg.max_num_batched_tokens
        dummy_ids = torch.zeros(N, dtype=torch.int64, device="cuda")
        dummy_pos = torch.zeros(N, dtype=torch.int64, device="cuda")
        with torch.inference_mode():
            h = self.model(dummy_ids, dummy_pos)
            _ = self.model.logits(h)
        del h, dummy_ids, dummy_pos
        torch.cuda.synchronize()

        peak = torch.cuda.max_memory_allocated()
        free, total = torch.cuda.mem_get_info()
        reserved = torch.cuda.memory_reserved()
        other = total - free - reserved
        budget = int(total * self.cfg.gpu_memory_utilization) - other - peak

        # Compute bytes per block across all layers (2 for K and V, 2 bytes for fp16/bf16)
        num_layers = len(self.model.layers)
        first_layer = getattr(self.model.layers[0], "self_attn")
        num_kv_heads = first_layer.Hkv
        head_dim = first_layer.D
        bytes_per_block = 2 * num_layers * self.cfg.block_size * num_kv_heads * head_dim * 2

        max_possible_blocks = budget // bytes_per_block
        num_blocks = min(
            max_possible_blocks,
            self.cfg.max_num_seqs * self.max_blocks_per_seq + 1
        )
        assert (num_blocks - 1) * self.cfg.block_size >= self.cfg.max_model_len, (
            "Not enough GPU memory for even one max_model_len sequence"
        )

        # Initialize KV cache tensors for every attention layer
        for layer in self.model.layers:
            getattr(layer, "self_attn").kv_cache = torch.zeros(
                (2, num_blocks, self.cfg.block_size, num_kv_heads, head_dim),
                dtype=self.cfg.dtype,
                device="cuda",
            )
        return num_blocks

    def prepare(self, batch, pad_to: int = 0, for_graph: bool = False):
        block_size = self.cfg.block_size
        ids, positions, slots, logit_rows = [], [], [], []
        qsl, seq_lens = [0], []
        block_table = np.zeros((max(len(batch), pad_to), self.max_blocks_per_seq), dtype=np.int32)

        for i, s in enumerate(batch):
            start, n = s.num_computed, s.num_new
            pos = np.arange(start, start + n, dtype=np.int64)
            blocks = np.asarray(s.req.block_ids, dtype=np.int32)

            ids.extend(s.req.token_ids[start : start + n])
            positions.extend(pos.tolist())
            slots.extend((blocks[pos // block_size] * block_size + (pos % block_size)).tolist())

            qsl.append(qsl[-1] + n)
            seq_lens.append(start + n)
            block_table[i, : len(blocks)] = blocks

            if s.completes_prompt:
                logit_rows.append(len(ids) - 1)

        # Pad dummy sequences for CUDA graph batch sizes
        for _ in range(len(batch), pad_to):
            ids.append(0)
            positions.append(0)
            slots.append(0)
            qsl.append(qsl[-1] + 1)
            seq_lens.append(1)

        T, B = len(ids), len(seq_lens)

        # Copy prepared metadata into persistent GPU buffers
        self.input_ids[:T].copy_(torch.tensor(ids, dtype=torch.int64, device="cuda"))
        self.positions[:T].copy_(torch.tensor(positions, dtype=torch.int64, device="cuda"))
        self.slot_mapping[:T].copy_(torch.tensor(slots, dtype=torch.int64, device="cuda"))
        self.query_start_loc[: B + 1].copy_(torch.tensor(qsl, dtype=torch.int32, device="cuda"))
        self.cu_seqlens_k[: B + 1].copy_(
            torch.tensor([0] + list(np.cumsum(seq_lens)), dtype=torch.int32, device="cuda")
        )
        self.block_table[:B].copy_(torch.from_numpy(block_table).to("cuda"))

        max_seq_len = self.cfg.max_model_len if for_graph else max(seq_lens)
        meta = AttnMetadata(
            slot_mapping=self.slot_mapping[:T],
            query_start_loc=self.query_start_loc[: B + 1],
            cur_seqlens_k=self.cu_seqlens_k[: B + 1],
            block_table=self.block_table[:B],
            num_seqs=B,
            max_query_len=int(max(np.diff(qsl))),
            query_start_loc_cpu=qsl,
            seq_lens_cpu=seq_lens,
        )
        return T, meta, logit_rows

    def capture_cudagraphs(self):
        global ATTN_META
        if self.cfg.attention_backend == "torch":
            return

        pool = torch.cuda.graph_pool_handle()
        for batch_size in reversed(self.graph_sizes):
            T, meta, _ = self.prepare([], pad_to=batch_size, for_graph=True)
            ATTN_META = meta

            # Warmup run before graph capture
            with torch.inference_mode():
                _ = self.model(self.input_ids[:T], self.positions[:T])
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                with torch.inference_mode():
                    out = self.model(self.input_ids[:T], self.positions[:T])

            self.graphs[batch_size] = (g, out)

    @torch.inference_mode()
    def run(self, batch):
        global ATTN_META
        
        is_decode = all(s.num_new == 1 for s in batch)
        
        size = next((s for s in self.graph_sizes if s >= len(batch)), None)
        
        if self.graphs and is_decode and size is not None:
            T, ATTN_META, rows = self.prepare(batch, pad_to=size, for_graph=True)
            graph, out = self.graphs[size]
            graph.replay()
            hidden=out
        else:
            T, ATTN_META, rows = self.prepare(batch)
            hidden = self.model(self.input_ids[:T], self.positions[:T])
            
        logits = self.model.logits(hidden[rows])
        return sample(logits, [s.req.params for s in batch]), logits
    
###ENGINE
@dataclass
class Output:
    request_id:str
    text:str ## full text so far
    delta:str #new text since the last output
    token_ids:list[int]
    finished:bool
    finish_reason:str|None
    num_prompt_tokens:int
    num_cached_tokens:int
    logprobs:list[torch.Tensor] | None=None
    
class DeTokenizer:
    def __init__(self,tok):
        self.tok=tok
        self.text=""
        self.prefix=0
        self.read=0
    def update(self,ids,final):
        old=self.tok.decode(
            ids[self.prefix:self.read],
            skip_special_tokens=True
        )
        
        new=self.tok.decode(
            ids[self.prefix:],
            skip_special_tokens=True
        )
        
        if len(new) <= len(old) or (new.endswith("�") and not final):
            return ""
        
        delta=new[len(old):]
        self.text+=delta
        
        self.read = len(ids)
        
        return delta
class Engine:
    def __init__(self,cfg):
        self.cfg=cfg
        self.tokenizer=AutoTokenizer.from_pretrained(cfg.model)
        self.stop_ids={self.tokenizer.eos_token_id}
        
        try:
            eos=GenerationConfig.from_pretrained(cfg.model).eos_token_id
            self.stop_ids|=set(eos if isinstance(eos,list) else [eos])
        except Exception:
            pass 
        
        self.stop_ids.discard(None)
        self.runner=ModelRunner(cfg)
        num_blocks=self.runner.allocate_kv_cache()
       
        if cfg.use_cuda_graphs:
           self.runner.capture_cudagraphs()
           
        self.kv=KVcacheManager(num_blocks,cfg.block_size,cfg.enable_prefix_caching)
        self.scheduler=Scheduler(cfg,self.kv)
        
        self.detok:dict[str,DeTokenizer]={}
        self.requests:dict[str,Request]={}
        
    def add_request(self, prompt, params, request_id=None):
        ids = self.tokenizer.encode(prompt) if isinstance(prompt, str) else list(prompt)
        
        assert 0<len(ids) < self.cfg.max_model_len, "prompt is too long"
        
        rid=request_id or uuid.uuid4().hex
        
        self.requests[rid] = req = Request(rid, ids, params)
        self.scheduler.add(req)
        
        self.detok[rid]=DeTokenizer(self.tokenizer)
        
        return rid
    
    def abort(self,request_id:str)->None:
        """Client went away: stop the request and give its KV blocks back."""
        
        req=self.requests.pop(request_id,None) 
        if req is not None and not req.finished:
            self.scheduler.finish(req,"abort")
            self.detok.pop(request_id,None)
        
    def has_work(self):
        return self.scheduler.has_work()
    
    def step(self):
        batch=self.scheduler.schedule()
        
        if not batch:
            return []
        tokens,logits=self.runner.run(batch)
        
        outputs=[]
        
        for i ,(s,tok) in enumerate(zip(batch,tokens)):
            req=s.req
            
            if not s.completes_prompt:
                continue
            
            req.token_ids.append(tok)
            n_out=len(req.output_ids)
            if tok in self.stop_ids and not req.params.ignore_eos:
                self.scheduler.finish(req, "stop")
            elif n_out >= req.params.max_tokens or req.num_tokens >= self.cfg.max_model_len:
                self.scheduler.finish(req, "length")

            d = self.detok[req.request_id]
            delta = d.update(req.output_ids, req.finished)
            outputs.append(Output(
                req.request_id, d.text, delta, req.output_ids, req.finished,
                req.finish_reason, req.prompt_len, req.num_cached_tokens,
                req.logprobs if req.params.return_logprobs else None,
            ))
            if req.finished:
                del self.detok[req.request_id]
                self.requests.pop(req.request_id, None)

        return outputs
    def generate(self, prompts: Sequence[str | Sequence[int]], params: SamplingParams | list[SamplingParams]):
        params = params if isinstance(params, list) else [params] * len(prompts)
        if len(params) != len(prompts):
            raise ValueError("prompts and sampling parameters must have the same length")
        request_ids = [self.add_request(prompt, param) for prompt, param in zip(prompts, params)]
        completed: dict[str, Output] = {}
        while self.has_work():
            for output in self.step():
                if output.finished:
                    completed[output.request_id] = output
        return [completed[request_id] for request_id in request_ids]


def create_app(engine: Engine) -> FastAPI:
    app = FastAPI(title="mini-vLLM")

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/generate")
    async def generate(body: dict[str, Any]):
        prompts = body.get("prompts", body.get("prompt"))
        if prompts is None:
            return JSONResponse({"error": "provide prompt or prompts"}, status_code=422)
        prompts = [prompts] if isinstance(prompts, str) else prompts
        if not isinstance(prompts, list) or not all(isinstance(prompt, str) for prompt in prompts):
            return JSONResponse({"error": "prompt(s) must be strings"}, status_code=422)
        allowed = set(SamplingParams.__dataclass_fields__)
        params = SamplingParams(**{key: value for key, value in body.items() if key in allowed})
        outputs = await asyncio.to_thread(engine.generate, prompts, params)
        return {"outputs": [output.__dict__ for output in outputs]}

    return app


class AsyncEngine:
    """
    This class bridges the async web server (FastApi) with a syncronous , comoute heavy
    model engine.It runs the model in a dedicated Background thread, so that web
    request are not blocked while the Gpu is Processing.
    """
    def __init__(self,engine:Engine):
    self.engine=engine
    self.inbox=queue.Queue()

    self.streams:dict[str,tuple[asyncio.AbstractEventLoop,asyncio.Queue]]={}
    threding.Thread(target=self._loop,deamon=True).start()

    def _loop(self):
        """

        The main engine thread loop. It contineously checks for new requests
        and drives the model one step (token) at a time.
        """
        while True:

            block=not self.engine.has_work()

            try:

                kind,rid,payload=self.inbox.get(block=block)
            except queue.Empty:
                break


            block=False

            if kind=="add":
                self.engine.add_request(*payload,request_id=id)
            else:
                self.engine.abort(rid)


            try:

                outputs=self.engine.step()
            except Exception:
                traceback.print_exc()







def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["serve", "generate"])
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--attention-backend", default="flash_attn", choices=list(ATTN_BACKENDS))
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-num-seqs", type=int, default=256)
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--no-cuda-graphs", action="store_true")
    parser.add_argument("--no-prefix-caching", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    cfg = Config(model=args.model, attention_backend=args.attention_backend,
                 max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs,
                 max_num_batched_tokens=args.max_num_batched_tokens,
                 gpu_memory_utilization=args.gpu_memory_utilization,
                 use_cuda_graphs=not args.no_cuda_graphs,
                 enable_prefix_caching=not args.no_prefix_caching, seed=args.seed)
    engine = Engine(cfg)
    if args.command == "generate":
        output = engine.generate([args.prompt], SamplingParams(
            temperature=args.temperature, max_tokens=args.max_tokens))[0]
        print(args.prompt + output.text)
        return
    uvicorn.run(create_app(engine), host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
            
       
       
        
    
                  
                  
            
      
      
        

     
    
    
    
