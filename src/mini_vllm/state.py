import importlib
import re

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

# Runtime globals mutated across initialization and inference steps.
ATTN_FN = None           # the attention backend: ATTN_BACKENDS[cfg.attention_backend]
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
