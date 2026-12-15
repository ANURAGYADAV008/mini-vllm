import time
from typing import Sequence
import uuid

from transformers import AutoTokenizer, GenerationConfig

from ..config import SamplingParams
from ..worker.model_runner import ModelRunner
from .kv_cache import KVcacheManager
from .request import DeTokenizer, Output, Request, apply_stop_strings
from .scheduler import Scheduler


class Engine:
    def __init__(self, cfg):
        t_start = time.time()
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

        # Async scheduling state: pre-packed next batch and in-flight GPU sample.
        self.next_step = None
        self.in_flight = None

        # Metrics and throughput counters.
        self.tokens_last_step = 0
        self.total_prompt_tokens = 0
        self.total_cached_tokens = 0
        self.num_prompt_tokens_run = 0
        self.num_generated_tokens = 0
        self._last_log = (time.time(), 0, 0)

        print(f"[mini-vllm] engine ready in {time.time() - t_start:.1f}s")

    def add_request(self, prompt, params: SamplingParams, request_id: str | None = None):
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

    def has_work(self) -> bool:
        return self.scheduler.has_work() or self.next_step is not None or self.in_flight is not None

    def maybe_log_stats(self, interval: float):
        t, prompt0, gen0 = self._last_log
        if time.time() - t < interval:
            return
        if self.has_work() or (self.num_prompt_tokens_run, self.num_generated_tokens) != (prompt0, gen0):
            self.log_stats()
        else:
            self._last_log = (time.time(), prompt0, gen0)

    def log_stats(self):
        now = time.time()
        t, prompt0, gen0 = self._last_log
        dt = max(now - t, 1e-6)
        self._last_log = (now, self.num_prompt_tokens_run, self.num_generated_tokens)
        kv_used = 1 - self.kv.num_free / max(self.kv.num_blocks - 1, 1)
        hit = self.total_cached_tokens / max(self.total_prompt_tokens, 1)
        print(
            f"[mini-vllm] prompt throughput: {(self.num_prompt_tokens_run - prompt0) / dt:.1f} tok/s, "
            f"generation throughput: {(self.num_generated_tokens - gen0) / dt:.1f} tok/s, "
            f"running: {len(self.scheduler.running)} reqs, waiting: {len(self.scheduler.waiting)} reqs, "
            f"KV cache usage: {kv_used:.1%}, prefix cache hit rate: {hit:.1%}",
            flush=True,
        )

    def step(self):
        # 1. Queue forward pass for the batch prepared in the previous step.
        batch, logits = None, None
        if self.next_step is not None:
            batch, prepared = self.next_step
            logits = self.runner.launch_forward(prepared)
            self.next_step = None

        # 2. Overlap CPU post-processing of the previous step while step i runs on GPU.
        outputs = self._finish_step(*self.in_flight) if self.in_flight is not None else []
        self.in_flight = None

        # 3. Queue sampling for the current batch and insert placeholders for step i+1.
        if batch:
            done = self.runner.launch_sample(batch, logits)
            self.num_prompt_tokens_run += sum(
                s.num_new for s in batch if s.num_computed < s.req.prompt_len
            )

            live = []
            for i, s in enumerate(batch):
                req = s.req

                if not s.completes_prompt:
                    req.was_chunked_prefill = True
                    continue

                if req.finished:
                    continue

                live.append(i)

                forced = req.params.forced_token_ids
                if forced is not None:
                    req.token_ids.append(forced[len(req.output_ids)])
                else:
                    req.token_ids.append(-1)
                    req.pending, req.pending_row = 1, i

                if len(req.output_ids) >= req.params.max_tokens or req.num_tokens >= self.cfg.max_model_len:
                    self.scheduler.finish(req, "length")

            self.in_flight = (batch, live, logits, done)
            self.num_generated_tokens += len(live)

        # 4. Schedule & pack step i+1 on CPU while the GPU is busy.
        nxt = self.scheduler.schedule()
        self.tokens_last_step = sum(s.num_new for s in nxt) if nxt else 0
        if nxt:
            self.next_step = (nxt, self.runner.prepare(nxt))

        return outputs

    def _finish_step(self, batch, live, logits, done):
        done.synchronize()
        tokens = self.runner.tokens_host[:len(batch)].tolist()

        outputs = []
        for i in live:
            req = batch[i].req

            if req.request_id not in self.requests:
                continue

            if req.pending:
                req.token_ids[-1] = tokens[i]
                req.pending = 0
            tok = req.token_ids[-1]

            if req.params.return_logprobs:
                req.logprobs.append(logits[i].float().log_softmax(-1).cpu())

            if tok in self.stop_ids and not req.params.ignore_eos:
                if req.finished:
                    req.finish_reason = "stop"
                else:
                    self.scheduler.finish(req, "stop")

            d = self.detok[req.request_id]
            delta = d.update(req.output_ids, req.finished)
            text = d.text

            if req.params.stop:
                text, hit = apply_stop_strings(d.text, req.params.stop)
                if hit and not req.finished:
                    self.scheduler.finish(req, "stop")
                elif req.finished and not hit:
                    text = d.text
                delta, d.released = text[d.released:], len(text)

            outputs.append(
                Output(
                    req.request_id,
                    text,
                    delta,
                    req.output_ids,
                    req.finished,
                    req.finish_reason,
                    req.prompt_len,
                    req.num_cached_tokens,
                    req.logprobs if req.params.return_logprobs else None,
                    req.was_preempted,
                    req.was_chunked_prefill,
                )
            )

            if req.finished:
                self.total_prompt_tokens += req.prompt_len
                self.total_cached_tokens += req.num_cached_tokens
                del self.detok[req.request_id]
                del self.requests[req.request_id]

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
