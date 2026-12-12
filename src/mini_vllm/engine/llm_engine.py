import uuid
from typing import Sequence

from transformers import AutoTokenizer, GenerationConfig

from ..config import SamplingParams
from ..worker.model_runner import ModelRunner
from .kv_cache import KVcacheManager
from .request import DeTokenizer, Output, Request
from .scheduler import Scheduler


class Engine:
    def __init__(self, cfg):
        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model)
        self.stop_ids = {self.tokenizer.eos_token_id}

        try:
            eos = GenerationConfig.from_pretrained(cfg.model).eos_token_id
            self.stop_ids |= set(eos if isinstance(eos, list) else [eos])
        except Exception:
            pass

        self.stop_ids.discard(None)
        self.runner = ModelRunner(cfg)
        num_blocks = self.runner.allocate_kv_cache()

        if cfg.use_cuda_graphs:
            self.runner.capture_cudagraphs()

        self.kv = KVcacheManager(num_blocks, cfg.block_size, cfg.enable_prefix_caching)
        self.scheduler = Scheduler(cfg, self.kv)

        self.detok: dict[str, DeTokenizer] = {}
        self.requests: dict[str, Request] = {}

    def add_request(self, prompt, params, request_id=None):
        ids = self.tokenizer.encode(prompt) if isinstance(prompt, str) else list(prompt)

        assert 0 < len(ids) < self.cfg.max_model_len, "prompt is too long"

        rid = request_id or uuid.uuid4().hex

        self.requests[rid] = req = Request(rid, ids, params)
        self.scheduler.add(req)

        self.detok[rid] = DeTokenizer(self.tokenizer)

        return rid

    def abort(self, request_id: str) -> None:
        """Client went away: stop the request and give its KV blocks back."""
        req = self.requests.pop(request_id, None)
        if req is not None and not req.finished:
            self.scheduler.finish(req, "abort")
            self.detok.pop(request_id, None)

    def has_work(self):
        return self.scheduler.has_work()

    def step(self):
        batch = self.scheduler.schedule()

        if not batch:
            return []
        tokens, logits = self.runner.run(batch)

        outputs = []

        for i, (s, tok) in enumerate(zip(batch, tokens)):
            req = s.req

            if not s.completes_prompt:
                continue

            req.token_ids.append(tok)
            n_out = len(req.output_ids)
            if tok in self.stop_ids and not req.params.ignore_eos:
                self.scheduler.finish(req, "stop")
            elif n_out >= req.params.max_tokens or req.num_tokens >= self.cfg.max_model_len:
                self.scheduler.finish(req, "length")

            d = self.detok[req.request_id]
            delta = d.update(req.output_ids, req.finished)
            outputs.append(
                Output(
                    req.request_id,
                    d.text,
                    delta,
                    req.output_ids,
                    req.finished,
                    req.finish_reason,
                    req.prompt_len,
                    req.num_cached_tokens,
                    req.logprobs if req.params.return_logprobs else None,
                )
            )
            if req.finished:
                del self.detok[req.request_id]
                self.requests.pop(req.request_id, None)

        return outputs

    def generate(
        self,
        prompts: Sequence[str | Sequence[int]],
        params: SamplingParams | list[SamplingParams],
    ):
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
