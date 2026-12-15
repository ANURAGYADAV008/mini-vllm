import asyncio
import faulthandler
import os
import queue
import signal
import threading
import time
import traceback
import uuid

from .. import state
from ..config import SamplingParams
from .llm_engine import Engine


class AsyncEngine:
    """
    Bridges async FastAPI endpoints with the synchronous GPU Engine on a dedicated
    background thread so HTTP handlers stay non-blocking and tokens stream per step.
    """

    def __init__(self, engine: Engine, log_interval: float = 10.0, start_watchdog: bool = True):
        self.engine = engine
        self.log_interval = log_interval
        self.inbox: queue.Queue = queue.Queue()
        self.streams: dict[str, tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = {}

        self._loop_thread = threading.Thread(target=self._loop, daemon=True)
        self._loop_thread.start()

        if start_watchdog:
            if hasattr(signal, "SIGUSR1"):
                faulthandler.register(signal.SIGUSR1, all_threads=True)
            self._watchdog_thread = threading.Thread(target=self._watchdog, daemon=True)
            self._watchdog_thread.start()

    def _loop(self):
        while True:
            block = not self.engine.has_work()

            while True:
                try:
                    kind, rid, payload = self.inbox.get(
                        block=block,
                        timeout=(self.log_interval or None) if block else None,
                    )
                except queue.Empty:
                    break

                block = False
                if kind == "add":
                    try:
                        self.engine.add_request(*payload, request_id=rid)
                    except Exception as exc:
                        stream = self.streams.get(rid)
                        if stream is not None:
                            loop, q = stream
                            loop.call_soon_threadsafe(q.put_nowait, exc)
                elif kind == "abort":
                    self.engine.abort(rid)

            try:
                outputs = self.engine.step()
            except Exception:
                traceback.print_exc()
                if state.TP_SIZE > 1:
                    print(
                        "[mini-vllm] a step failed under tensor parallel; shutting down workers",
                        flush=True,
                    )
                    for p in state.TP_WORKERS:
                        p.kill()
                    os._exit(1)
                continue

            for o in outputs:
                stream = self.streams.get(o.request_id)
                if stream is not None:
                    loop, q = stream
                    loop.call_soon_threadsafe(q.put_nowait, o)

            if self.log_interval:
                self.engine.maybe_log_stats(self.log_interval)

    def _watchdog(self, stall: float = 60.0):
        last, since, reported = None, time.time(), False
        while True:
            time.sleep(5)
            e = self.engine
            now = (e.num_prompt_tokens_run, e.num_generated_tokens)
            if now != last or not e.has_work():
                last, since, reported = now, time.time(), False
                continue
            if reported or time.time() - since < stall:
                continue
            reported = True
            print(
                f"[mini-vllm] WATCHDOG: no progress for {time.time() - since:.0f} s with "
                f"{len(e.scheduler.running)} running / {len(e.scheduler.waiting)} waiting requests. "
                f"Last step launched: {getattr(getattr(e, 'runner', None), 'last_launch', None)}",
                flush=True,
            )
            if state.TP_P2P is not None:
                try:
                    print(
                        f"[mini-vllm] WATCHDOG: P2P all-reduce state on rank 0: {state.TP_P2P.snapshot()}",
                        flush=True,
                    )
                except Exception as ex:
                    print(
                        f"[mini-vllm] WATCHDOG: couldn't read the P2P all-reduce state: {ex!r}",
                        flush=True,
                    )
            print("[mini-vllm] WATCHDOG: Python stacks, rank 0 then the workers:", flush=True)
            faulthandler.dump_traceback(all_threads=True)
            for p in state.TP_WORKERS:
                if hasattr(signal, "SIGUSR1") and p.pid is not None:
                    os.kill(p.pid, signal.SIGUSR1)

    async def generate(self, prompt, params: SamplingParams):
        """Async generator yielding per-step Output objects for a single request."""
        rid = uuid.uuid4().hex
        q: asyncio.Queue = asyncio.Queue()
        self.streams[rid] = (asyncio.get_running_loop(), q)
        self.inbox.put(("add", rid, (prompt, params)))

        finished = False
        try:
            while not finished:
                item = await q.get()
                if isinstance(item, Exception):
                    finished = True
                    raise item
                finished = item.finished
                yield item
        finally:
            self.streams.pop(rid, None)
            if not finished:
                self.inbox.put(("abort", rid, None))
