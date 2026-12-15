from dataclasses import dataclass
import warnings

import torch

from . import state


@dataclass
class Config:
    model: str
    dtype: torch.dtype = torch.bfloat16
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
        if self.attention_backend == "flash_attn" and not state.FLASH_ATTN_AVAILABLE:
            warnings.warn("flash_attention is not available; defaulting to torch")
            self.attention_backend = "torch"

        if (self.attention_backend == "triton" or self.use_triton_kernels) and not state.TRITON_KERNELS_AVAILABLE:
            warnings.warn("triton kernels not available; falling back to torch")
            if self.attention_backend == "triton":
                self.attention_backend = "flash_attn" if state.FLASH_ATTN_AVAILABLE else "torch"
            self.use_triton_kernels = False

        if not self.use_triton_kernels:
            self.p2p_all_reduce = False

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
    stop: list[str] | None = None

    forced_token_ids: list[int] | None = None
    return_logprobs: bool = False
