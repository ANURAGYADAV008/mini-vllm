import asyncio
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from ..config import SamplingParams
from ..engine.llm_engine import Engine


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
