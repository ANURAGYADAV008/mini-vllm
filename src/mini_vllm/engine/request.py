from dataclasses import dataclass

import torch

from ..config import SamplingParams


class Request:
    def __init__(
        self,
        request_id: str,
        prompt_ids: list[int],
        params: SamplingParams,
    ):
        self.request_id = request_id
        self.prompt_len = len(prompt_ids)
        self.token_ids = list(prompt_ids)
        self.params = params
        self.num_computed_tokens = 0

        # Async scheduling placeholder tracking: step n+1 runs while step n's sample is in flight.
        self.pending = 0
        self.pending_row = -1

        self.block_ids: list[int] = []
        self.block_hashes: list[int] = []
        self.num_cached_tokens = 0
        self.logprobs: list[torch.Tensor] = []
        self.finished = False
        self.finish_reason: str | None = None

        self.was_preempted = False
        self.was_chunked_prefill = False

    @property
    def num_tokens(self):
        return len(self.token_ids)

    @property
    def output_ids(self):
        return self.token_ids[self.prompt_len:]


@dataclass
class Output:
    request_id: str
    text: str   # full text so far
    delta: str  # new text since the last output
    token_ids: list[int]
    finished: bool
    finish_reason: str | None
    num_prompt_tokens: int
    num_cached_tokens: int
    logprobs: list[torch.Tensor] | None = None
    was_preempted: bool = False
    was_chunked_prefill: bool = False


class DeTokenizer:
    """Incrementally convert generated token IDs into text, buffering incomplete UTF-8."""

    def __init__(self, tok):
        self.tok = tok
        self.text = ""
        self.prefix = 0
        self.read = 0
        self.released = 0

    def update(self, ids, final) -> str:
        old = self.tok.decode(
            ids[self.prefix:self.read],
            skip_special_tokens=True,
        )

        new = self.tok.decode(
            ids[self.prefix:],
            skip_special_tokens=True,
        )

        if len(new) <= len(old) or (new.endswith("\ufffd") and not final):
            return ""

        delta = new[len(old):]
        self.text += delta
        self.prefix, self.read = self.read, len(ids)

        return delta


def apply_stop_strings(text: str, stop: list[str]) -> tuple[str, bool]:
    """Filter cumulative text against stop strings, withholding partial trailing matches."""
    cut = min((i for s in stop if (i := text.find(s)) != -1), default=-1)
    if cut != -1:
        return text[:cut], True

    hold = max((k for s in stop for k in range(1, len(s)) if text.endswith(s[:k])), default=0)
    return text[:len(text) - hold], False
