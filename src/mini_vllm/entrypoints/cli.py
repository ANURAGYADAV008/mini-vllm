import argparse

import uvicorn

from ..config import Config, SamplingParams
from ..engine.async_engine import AsyncEngine
from ..engine.llm_engine import Engine
from ..layers.attention import ATTN_BACKENDS
from .api_server import create_app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["serve", "generate"])
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--repetition-penalty", type=float, default=SamplingParams.repetition_penalty)
    parser.add_argument("--repeat-last-n", type=int, default=SamplingParams.repeat_last_n)
    parser.add_argument("--attention-backend", default="flash_attn", choices=list(ATTN_BACKENDS))
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-num-seqs", type=int, default=256)
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--no-cuda-graphs", action="store_true")
    parser.add_argument("--no-prefix-caching", action="store_true")
    parser.add_argument("--no-triton-kernels", action="store_true")
    parser.add_argument("--log-stats-interval", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = Config(
        model=args.model,
        attention_backend=args.attention_backend,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        use_cuda_graphs=not args.no_cuda_graphs,
        enable_prefix_caching=not args.no_prefix_caching,
        use_triton_kernels=not args.no_triton_kernels,
        seed=args.seed,
    )
    engine = Engine(cfg)
    if args.command == "generate":
        output = engine.generate(
            [args.prompt],
            SamplingParams(
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                repetition_penalty=args.repetition_penalty,
                repeat_last_n=args.repeat_last_n,
            ),
        )[0]
        print(args.prompt + output.text)
        return

    async_engine = AsyncEngine(engine, log_interval=args.log_stats_interval)
    print(f"[mini-vllm] serving {args.model} on http://localhost:{args.port}")
    uvicorn.run(
        create_app(async_engine, model_name=args.model),
        host="0.0.0.0",
        port=args.port,
        log_level="warning",
    )
