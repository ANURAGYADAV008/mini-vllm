import glob
import os

from huggingface_hub import snapshot_download
from safetensors import safe_open
import torch
from transformers import AutoConfig

from .. import state
from .llama import Model


def load_model(name: str, dtype, max_position: int):
    """Load safetensors weights into Model, packing fused QKV and Gate/Up projections."""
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
                        if m := state.FUSED_KEY.fullmatch(name_):
                            module = model.get_submodule(m[1])
                            fused, part = state.FUSED_PARTS[m[2]]
                            sizes = module.qkv_sizes if fused == "qkv_proj" else module.gate_up_sizes
                            start = sum(sizes[:part])
                            target = getattr(getattr(module, fused), m[3])
                            target[start:start + sizes[part]].copy_(fh.get_tensor(key))
                        elif name_ in params:
                            params[name_].copy_(fh.get_tensor(key))

        model.config = cfg
        return model.eval()
