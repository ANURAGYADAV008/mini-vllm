import asyncio
import json
import time
from typing import Any
import uuid

from fastapi import FastAPI, Request as HTTPRequest
from fastapi.responses import JSONResponse, StreamingResponse
from transformers import GenerationConfig

from .. import state
from ..config import SamplingParams
from ..engine.async_engine import AsyncEngine
from ..engine.llm_engine import Engine
from ..engine.request import Output


def create_app(engine: AsyncEngine | Engine, model_name: str | None = None) -> FastAPI:
    async_engine = engine if isinstance(engine, AsyncEngine) else AsyncEngine(engine)
    eng = async_engine.engine
    model_id = model_name or eng.cfg.model

    app = FastAPI(title="mini-vLLM")

    defaults = {"temperature": 1.0, "top_p": 1.0, "top_k": -1}
    try:
        shipped = GenerationConfig.from_pretrained(eng.cfg.model).to_diff_dict()
        defaults.update({k: shipped[k] for k in defaults if shipped.get(k) is not None})
    except Exception:
        pass

    def get(body: dict[str, Any], key: str, default: Any):
        v = body.get(key)
        return default if v is None else v

    def params_from(body: dict[str, Any], prompt_len: int) -> SamplingParams:
        room = eng.cfg.max_model_len - prompt_len
        max_tokens = get(body, "max_completion_tokens", get(body, "max_tokens", room))
        stop = body.get("stop")
        return SamplingParams(
            temperature=get(body, "temperature", defaults["temperature"]),
            top_p=get(body, "top_p", defaults["top_p"]),
            top_k=get(body, "top_k", defaults["top_k"]),
            repetition_penalty=get(
                body, "repetition_penalty",
                get(body, "repeat_penalty", SamplingParams.repetition_penalty),
            ),
            repeat_last_n=get(body, "repeat_last_n", SamplingParams.repeat_last_n),
            max_tokens=min(max_tokens, room),
            ignore_eos=get(body, "ignore_eos", False),
            stop=[stop] if isinstance(stop, str) else (list(stop) if stop else None),
        )

    def error(message: str, status: int = 400):
        return JSONResponse(
            {"error": {"message": message, "type": "invalid_request_error"}},
            status_code=status,
        )

    async def respond(prompt, body: dict[str, Any], chat: bool):
        ids = list(prompt) if isinstance(prompt, list) else eng.tokenizer.encode(prompt)
        if not 0 < len(ids) < eng.cfg.max_model_len:
            return error(
                f"prompt is {len(ids)} tokens, it must be between 1 and "
                f"{eng.cfg.max_model_len - 1} (--max-model-len)"
            )

        params, created = params_from(body, len(ids)), int(time.time())
        rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex

        def choice(o: Output, text: str) -> dict:
            if chat:
                key = "delta" if body.get("stream") else "message"
                return {
                    "index": 0,
                    key: {"role": "assistant", "content": text},
                    "finish_reason": o.finish_reason,
                }
            return {"index": 0, "text": text, "finish_reason": o.finish_reason}

        def usage(o: Output) -> dict:
            return {
                "prompt_tokens": o.num_prompt_tokens,
                "completion_tokens": len(o.token_ids),
                "total_tokens": o.num_prompt_tokens + len(o.token_ids),
                "prompt_tokens_details": {"cached_tokens": o.num_cached_tokens},
            }

        def notes(o: Output) -> dict:
            return {
                "tinyserve_preempted": o.was_preempted,
                "tinyserve_chunked_prefill": o.was_chunked_prefill,
            }

        obj = "chat.completion" if chat else "text_completion"

        if body.get("stream"):
            async def events():
                async for o in async_engine.generate(ids, params):
                    chunk = {
                        "id": rid,
                        "object": obj + (".chunk" if chat else ""),
                        "created": created,
                        "model": model_id,
                        "choices": [choice(o, o.delta)],
                    }
                    if o.finished:
                        chunk["usage"] = usage(o)
                        chunk.update(notes(o))
                    yield f"data: {json.dumps(chunk)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(events(), media_type="text/event-stream")

        final = None
        async for o in async_engine.generate(ids, params):
            final = o
        return JSONResponse({
            "id": rid,
            "object": obj,
            "created": created,
            "model": model_id,
            "choices": [choice(final, final.text)],
            "usage": usage(final),
            **notes(final),
        })

    @app.get("/health")
    async def health():
        dead = [p.pid for p in state.TP_WORKERS if not p.is_alive()]
        if dead:
            return JSONResponse(
                {"status": "error", "message": f"tensor-parallel worker(s) {dead} died"},
                status_code=503,
            )
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models():
        return {
            "object": "list",
            "data": [{
                "id": model_id,
                "object": "model",
                "created": 0,
                "owned_by": "mini-vllm",
                "max_model_len": eng.cfg.max_model_len,
            }],
        }

    @app.get("/metrics")
    async def metrics():
        s = eng.scheduler
        kv = eng.kv
        return {
            "running": len(s.running),
            "waiting": len(s.waiting),
            "free_kv_blocks": kv.num_free,
            "total_kv_blocks": kv.num_blocks,
            "tokens_last_step": eng.tokens_last_step,
            "max_num_batched_tokens": eng.cfg.max_num_batched_tokens,
            "total_prompt_tokens": eng.total_prompt_tokens,
            "total_cached_tokens": eng.total_cached_tokens,
        }

    @app.get("/metrics/blocks")
    async def metrics_blocks():
        kv = eng.kv
        s = eng.scheduler
        if kv.num_blocks > 20000:
            return {"too_many_blocks": True, "num_blocks": kv.num_blocks}

        owner_count: dict[int, int] = {}
        owner_of: dict[int, str] = {}
        for req in s.running:
            for b in req.block_ids:
                owner_count[b] = owner_count.get(b, 0) + 1
                owner_of[b] = req.request_id

        owners = sorted(set(owner_of.values()))
        owner_index = {rid: i for i, rid in enumerate(owners)}
        block_hash = kv.block_hash

        cells = []
        for b in range(kv.num_blocks):
            if owner_count.get(b, 0) > 1:
                cells.append(-3)
            elif b in owner_of:
                cells.append(owner_index[owner_of[b]])
            elif block_hash is not None and block_hash[b] is not None:
                cells.append(-2)
            else:
                cells.append(-1)

        return {
            "num_blocks": kv.num_blocks,
            "block_size": kv.block_size,
            "owners": owners,
            "cells": cells,
        }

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

        async def run_one(prompt: str):
            final = None
            async for o in async_engine.generate(prompt, params):
                final = o
            return final

        if body.get("stream"):
            if len(prompts) != 1:
                return JSONResponse({"error": "streaming /generate requires a single prompt"}, status_code=422)

            async def sse():
                async for o in async_engine.generate(prompts[0], params):
                    yield f"data: {json.dumps(o.__dict__)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(sse(), media_type="text/event-stream")

        outputs = await asyncio.gather(*(run_one(p) for p in prompts))
        return {"outputs": [output.__dict__ for output in outputs]}

    @app.post("/v1/completions")
    async def completions(req: HTTPRequest):
        body = await req.json()
        return await respond(body["prompt"], body, chat=False)

    @app.post("/v1/chat/completions")
    async def chat(req: HTTPRequest):
        body = await req.json()
        messages = [
            {
                **m,
                "content": "".join(
                    p.get("text", "") for p in m["content"] if p.get("type") == "text"
                ),
            }
            if isinstance(m.get("content"), list)
            else m
            for m in body["messages"]
        ]
        prompt = eng.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            **(body.get("chat_template_kwargs") or {}),
        )
        return await respond(prompt, body, chat=True)

    return app
