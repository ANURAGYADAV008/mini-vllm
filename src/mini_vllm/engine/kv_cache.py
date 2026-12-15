import math
from collections import OrderedDict

from .request import Request


class KVcacheManager:
    def __init__(self, num_blocks: int, block_size: int, enable_caching: bool):
        self.block_size = block_size
        self.enable_caching = enable_caching
        self.num_blocks = num_blocks
        self.ref_cnt = [0] * num_blocks
        self.block_hash: list[int | None] = [None] * num_blocks
        # Block 0 is reserved as the dummy padding block
        self.free: OrderedDict[int, None] = OrderedDict((i, None) for i in range(1, num_blocks))
        self.hash_to_block: dict[int, int] = {}

    @property
    def num_free(self):
        return len(self.free)

    def _update_hashes(self, req: Request):
        bs = self.block_size
        while len(req.block_hashes) < (req.num_tokens - req.pending) // bs:
            i = len(req.block_hashes)
            parent = req.block_hashes[-1] if req.block_hashes else None
            req.block_hashes.append(hash((parent, tuple(req.token_ids[i * bs:(i + 1) * bs]))))

    def find_cached_prefix(self, req: Request):
        if not self.enable_caching:
            return []

        self._update_hashes(req)
        max_blocks = (req.num_tokens - 1) // self.block_size
        hits = []
        for h in req.block_hashes[:max_blocks]:
            b = self.hash_to_block.get(h)
            if b is None:
                break
            hits.append(b)
        return hits

    def allocate(self, req: Request, num_new_tokens: int, cached: list[int] = ()):
        total = (
            req.num_computed_tokens
            + len(cached) * self.block_size
            + num_new_tokens
        )
        total_needed_block = math.ceil(total / self.block_size)
        claimed_blocks = set(req.block_ids).union(cached)
        need = total_needed_block - len(claimed_blocks)
        reclaim = sum(1 for b in cached if self.ref_cnt[b] == 0)

        if need + reclaim > self.num_free:
            return False

        # Claim the cached blocks
        for b in cached:
            if self.ref_cnt[b] == 0:
                self.free.pop(b)

            if b not in req.block_ids:
                self.ref_cnt[b] += 1
                req.block_ids.append(b)

        for _ in range(max(need, 0)):
            b, _ = self.free.popitem(last=False)
            block_hash = self.block_hash[b]
            if block_hash is not None:
                self.hash_to_block.pop(block_hash, None)
                self.block_hash[b] = None
            self.ref_cnt[b] = 1
            req.block_ids.append(b)

        self.register_full_blocks(req, total)
        return True

    def register_full_blocks(self, req: Request, num_tokens: int):
        if not self.enable_caching:
            return

        self._update_hashes(req)
        for i in range(min(num_tokens, req.num_tokens - req.pending) // self.block_size):
            b, h = req.block_ids[i], req.block_hashes[i]
            if self.block_hash[b] is None:
                self.block_hash[b] = h
                self.hash_to_block.setdefault(h, b)

    def free_request(self, req: Request):
        for b in reversed(req.block_ids):
            self.ref_cnt[b] -= 1
            if self.ref_cnt[b] == 0:
                self.free[b] = None
        req.block_ids = []
