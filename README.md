# mini-vllm

A lightweight LLM inference engine and FastAPI server with paged KV caching, prefix caching, continuous batching, and CUDA graph support.

- **Package entrypoint:** `python -m mini_vllm` or `mini-vllm` *(legacy shim: [`src/mini_vllm/server.py`](src/mini_vllm/server.py))*
- **Supported model architectures:** `llama`, `qwen2`, `qwen3`, `qwen3_moe`

---

## Project Structure

```text
mini-vllm/
├── pyproject.toml
├── README.md
└── src/
    └── mini_vllm/
        ├── __init__.py              # Public exports (Config, SamplingParams, Engine, Output, create_app, main)
        ├── __main__.py              # Enables `python -m mini_vllm ...`
        ├── config.py                # Config, SamplingParams
        ├── state.py                 # Shared runtime state (ATTN_FN, ATTN_META, TP_*)
        ├── distributed.py           # Tensor-parallel sharding & all-reduce helpers
        ├── server.py                # Compatibility shim forwarding to entrypoints
        ├── engine/
        │   ├── request.py           # Request, Output, DeTokenizer
        │   ├── kv_cache.py          # KVcacheManager (paged blocks + prefix caching)
        │   ├── scheduler.py         # ScheduledRequest, Scheduler (continuous batching)
        │   └── llm_engine.py        # Engine
        ├── layers/
        │   ├── attention.py         # AttnMetadata, torch_ref_attention, flash_attention, ATTN_BACKENDS
        │   ├── norm.py              # RMSNorm
        │   ├── rotary.py            # rotary()
        │   └── sampler.py           # sample()
        ├── models/
        │   ├── llama.py             # Attention, MLP, DecoderLayer, Model
        │   └── loader.py            # load_model()
        ├── worker/
        │   └── model_runner.py      # ModelRunner (KV allocation, CUDA graphs, forward step)
        └── entrypoints/
            ├── api_server.py        # FastAPI app (`GET /health`, `POST /generate`)
            └── cli.py               # CLI entrypoint (`serve`, `generate`)
```

---

## 1. Run on a Local GPU

### Prerequisites
- Python >= 3.10
- NVIDIA CUDA GPU

### Install dependencies

Using `uv`:
```bash
uv sync
```

Or with `pip`:
```bash
pip install torch fastapi uvicorn safetensors transformers huggingface_hub numpy
pip install -e . --no-deps
```

*(Optional, Ampere/SM 8.0+ GPUs such as RTX 30xx/40xx, L4, A100)*:
```bash
pip install flash-attn --no-build-isolation
```

> If `flash-attn` is not installed, `mini-vllm` automatically falls back to the PyTorch reference attention backend (`torch`) and disables CUDA graphs.

### Single-prompt generation (`generate`)
```bash
python -m mini_vllm generate \
  --model Qwen/Qwen3-0.6B \
  --prompt "The capital of France is" \
  --max-tokens 64 \
  --temperature 0.0
```

### Start the HTTP API server (`serve`)
```bash
python -m mini_vllm serve \
  --model Qwen/Qwen3-0.6B \
  --port 8000
```

If you do not have `flash-attn` installed (or are on a pre-Ampere GPU like T4), pass `--attention-backend torch`:
```bash
python -m mini_vllm serve \
  --model Qwen/Qwen3-0.6B \
  --attention-backend torch \
  --max-model-len 2048 \
  --port 8000
```

---

## 2. Run on Google Colab (Free GPU)

1. Open [Google Colab](https://colab.research.google.com) and create a new notebook.
2. Go to **Runtime → Change runtime type → Hardware accelerator → T4 GPU** (or **L4 / A100** on Colab Pro).
3. Clone the repo and install the package:

```python
!nvidia-smi
!git clone https://github.com/ANURAGYADAV008/mini-vllm.git
%cd mini-vllm
!pip install -q fastapi uvicorn safetensors transformers huggingface_hub
!pip install -q -e . --no-deps
```

4. **T4 GPU notes (15 GB VRAM, Turing SM 7.5):**
   - Use a smaller model than the default `Qwen/Qwen3-8B` (e.g., `Qwen/Qwen3-0.6B` or `Qwen/Qwen3-1.7B`) so weights + KV cache fit in 15 GB.
   - Use `--attention-backend torch` (`flash-attn` requires Ampere SM 8.0+).
   - `Config.dtype` in `src/mini_vllm/config.py` defaults to `torch.bfloat16`. If you hit a `bfloat16` kernel error on T4, switch it to `torch.float16`:
     ```python
     !sed -i 's/torch.bfloat16/torch.float16/' src/mini_vllm/config.py
     ```

5. Run generation:
```python
!python -m mini_vllm generate \
  --model Qwen/Qwen3-0.6B \
  --attention-backend torch \
  --max-model-len 2048 \
  --prompt "The capital of France is" \
  --max-tokens 64
```

6. Or run the FastAPI server in the background and query it from the next cell:
```python
import subprocess, time, requests

proc = subprocess.Popen([
    "python", "-m", "mini_vllm", "serve",
    "--model", "Qwen/Qwen3-0.6B",
    "--attention-backend", "torch",
    "--max-model-len", "2048",
    "--port", "8000",
])

for _ in range(60):
    try:
        if requests.get("http://localhost:8000/health").ok:
            print("Server ready!")
            break
    except Exception:
        time.sleep(2)
```

```python
import requests

resp = requests.post(
    "http://localhost:8000/generate",
    json={"prompt": "Explain KV caching in 2 sentences:", "max_tokens": 64, "temperature": 0.0},
)
print(resp.json())
```

---

## 3. Run on Kaggle (30 Free GPU hrs/week)

1. Create a new notebook at [kaggle.com/code](https://www.kaggle.com/code).
2. In the right sidebar under **Notebook options**:
   - **Accelerator:** select **GPU T4 x2** *(prefer T4 x2 over P100, which is older Pascal SM 6.0)*.
   - **Internet:** toggle **ON** *(required to `pip install` packages and download Hugging Face models; requires a phone-verified Kaggle account)*.
3. Clone the repo into `/kaggle/working` and install it:

```python
!nvidia-smi
%cd /kaggle/working
!git clone https://github.com/ANURAGYADAV008/mini-vllm.git
%cd /kaggle/working/mini-vllm
!pip install -q fastapi uvicorn safetensors transformers huggingface_hub
!pip install -q -e . --no-deps
```

4. *(Recommended on T4)* Switch default `bfloat16` to `float16` if needed:
```python
!sed -i 's/torch.bfloat16/torch.float16/' src/mini_vllm/config.py
```

5. Run `generate` or `serve`:
```python
!python -m mini_vllm generate \
  --model Qwen/Qwen3-0.6B \
  --attention-backend torch \
  --max-model-len 2048 \
  --prompt "The capital of France is" \
  --max-tokens 64
```

*(Note: `Config.tensor_parallel_size` defaults to `1`, so on `GPU T4 x2` it uses a single 15 GB T4 GPU.)*

---

## 4. Call Colab / Kaggle Server from Your Local Terminal

After starting the server in background mode on port `8000` (Step 2.6), expose it with a Cloudflare Quick Tunnel (no account required):

```python
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /tmp/cloudflared
!chmod +x /tmp/cloudflared

import subprocess, re

tunnel_proc = subprocess.Popen(
    ["/tmp/cloudflared", "tunnel", "--url", "http://localhost:8000"],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
)

for line in tunnel_proc.stdout:
    m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
    if m:
        print("Public URL:", m.group(0))
        break
```

Then from your local Ubuntu terminal, replace `<PUBLIC_URL>` with the printed URL:

```bash
curl https://<PUBLIC_URL>/health

curl -X POST https://<PUBLIC_URL>/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "The capital of France is",
    "max_tokens": 64,
    "temperature": 0.0
  }'
```

---

## 5. CLI Options & HTTP API

### CLI Arguments ([`src/mini_vllm/entrypoints/cli.py`](src/mini_vllm/entrypoints/cli.py))
| Argument | Default | Description |
|---|---|---|
| `command` | *(required)* | `serve` (HTTP server) or `generate` (single prompt CLI) |
| `--model` | `Qwen/Qwen3-8B` | Hugging Face model ID or local path |
| `--port` | `8000` | Port for `serve` mode |
| `--prompt` | `"The capital of France is"` | Prompt for `generate` mode |
| `--max-tokens` | `64` | Maximum tokens to generate (`generate` mode) |
| `--temperature` | `0.0` | Sampling temperature (`generate` mode) |
| `--attention-backend` | `flash_attn` | `flash_attn` or `torch` |
| `--max-model-len` | `8192` | Maximum sequence length |
| `--max-num-seqs` | `256` | Maximum concurrent sequences |
| `--max-num-batched-tokens` | `2048` | Max batched tokens per step |
| `--gpu-memory-utilization` | `0.85` | Fraction of GPU memory used for KV cache |
| `--no-cuda-graphs` | `False` | Disable CUDA graph capture |
| `--no-prefix-caching` | `False` | Disable KV prefix caching |
| `--seed` | `0` | Random seed |

### HTTP Endpoints (`serve` mode)
- `GET /health` — returns `{"status": "ok"}`
- `POST /generate` — accepts JSON with `prompt` (string) or `prompts` (list of strings) plus optional `SamplingParams` fields (`temperature`, `top_p`, `top_k`, `max_tokens`, `ignore_eos`, `repetition_penalty`, `repeat_last_n`, `return_logprobs`):

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "The capital of France is",
    "max_tokens": 64,
    "temperature": 0.0
  }'
```
