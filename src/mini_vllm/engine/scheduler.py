from collections import deque
from dataclasses import dataclass

from ..config import Config
from .kv_cache import KVcacheManager
from .request import Request


@dataclass
class ScheduledRequest:
    req: Request
    num_computed: int
    num_new: int

    @property
    def completes_prompt(self):
        return self.num_computed + self.num_new >= self.req.num_tokens


class Scheduler:
    def __init__(self, cfg: Config, kv: KVcacheManager):
        self.cfg = cfg
        self.kv = kv
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []

    def add(self, req: Request):
        self.waiting.append(req)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def schedule(self) -> list[ScheduledRequest]:
        budget = self.cfg.max_num_batched_tokens
        plan: dict[str, int] = {}
        preempted = False

        i = 0
        while i < len(self.running) and budget > 0:
            req = self.running[i]
            n = min(req.num_tokens - req.num_computed_tokens, budget)

            while not self.kv.allocate(req, n):
                victim = self.running.pop()
                victim.was_preempted = True
                victim.num_computed_tokens = 0
                self.kv.free_request(victim)
                self.waiting.appendleft(victim)
                budget += plan.pop(victim.request_id, 0)
                preempted = True
                if victim is req:
                    break

            if req not in self.running:
                break

            plan[req.request_id] = n
            budget -= n
            i += 1

        # Currently waiting requests
        while (
            not preempted
            and self.waiting
            and budget > 0
            and len(self.running) < self.cfg.max_num_seqs
        ):
            req = self.waiting[0]
            cached = self.kv.find_cached_prefix(req)
            n = min(req.num_tokens - len(cached) * self.cfg.block_size, budget)

            if not self.kv.allocate(req, n, cached):
                break

            self.waiting.popleft()
            req.num_computed_tokens = len(cached) * self.cfg.block_size
            req.num_cached_tokens = max(req.num_cached_tokens, req.num_computed_tokens)
            self.running.append(req)

            plan[req.request_id] = n
            budget -= n

        batch = []
        for req in self.running:
            if req.request_id in plan:
                batch.append(ScheduledRequest(req, req.num_computed_tokens, plan[req.request_id]))
                req.num_computed_tokens += plan[req.request_id]

        return batch

    def finish(self, req: Request, reason: str) -> None:
        req.finished, req.finish_reason = True, reason
        if req in self.running:
            self.running.remove(req)
        elif req in self.waiting:
            self.waiting.remove(req)
        self.kv.free_request(req)
