import glob
import os
from huggingface_hub import snapshot_download
from safetensors import safe_open
import torch
from transformers import AutoConfig

from .llama import Model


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
