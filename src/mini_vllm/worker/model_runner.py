from dataclasses import dataclass
import time

import numpy as np
import torch
import torch.distributed as dist

from .. import state
from ..layers.attention import ATTN_BACKENDS, AttnMetadata
from ..layers.sampler import sample
from ..models.loader import load_model


def _copy_to_gpu(cpu_buf: torch.Tensor, gpu_buf: torch.Tensor, data) -> torch.Tensor:
    """Copy a host sequence into a pre-allocated pinned buffer, then async-copy to GPU."""
    n = len(data)
    if n == 0:
        return gpu_buf[:0]
    cpu_buf[:n].copy_(torch.as_tensor(data, dtype=cpu_buf.dtype))
    return gpu_buf[:n].copy_(cpu_buf[:n], non_blocking=True)


@dataclass
class PackedBatch:
    """One step's inputs as plain host data prepared on the CPU."""
    ids: list[int]
    pos: list[int]
    slots: list[int]
    qsl: list[int]
    seq_lens: list[int]
    bt: np.ndarray
    logit_rows: list[int]
    max_query_len: int
    fill_rows: list[int]
    fill_src: list[int]


class ModelRunner:
    def __init__(self, cfg):
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        self.model = load_model(cfg.model, cfg.dtype, cfg.max_model_len)
        self.hf_cfg = self.model.config
        self.attn_fn = ATTN_BACKENDS[cfg.attention_backend]
        state.ATTN_FN = self.attn_fn
        self.max_blocks_per_seq = (cfg.max_model_len + cfg.block_size - 1) // cfg.block_size
        state.TRITON_KERNELS = cfg.use_triton_kernels and state.TRITON_KERNELS_AVAILABLE

        mc = self.hf_cfg
        self.H = mc.num_attention_heads
        self.Hkv = mc.num_key_value_heads
        self.D = getattr(mc, "head_dim", None) or mc.hidden_size // self.H
        self.num_layers = mc.num_hidden_layers

        N, S = cfg.max_num_batched_tokens, cfg.max_num_seqs
        z = lambda *shape, dt=torch.int32: torch.zeros(*shape, dtype=dt, device="cuda")
        pin = lambda *shape, dt=torch.int32: torch.zeros(*shape, dtype=dt, pin_memory=True)

        # Persistent GPU buffers (fixed addresses for CUDA graphs).
        self.input_ids, self.positions = z(N, dt=torch.int64), z(N, dt=torch.int64)
        self.slot_mapping = z(N, dt=torch.int64)
        self.query_start_loc, self.cu_seqlens_k = z(S + 1), z(S + 1)
        self.block_table = z(S, self.max_blocks_per_seq)
        self.gpu_logit_rows = z(S, dt=torch.int64)
        self.gpu_fill_rows = z(S, dt=torch.int64)
        self.gpu_fill_src = z(S, dt=torch.int64)

        # Pre-allocated pinned CPU staging buffers (avoids per-step cudaHostAlloc).
        self.cpu_input_ids = pin(N, dt=torch.int64)
        self.cpu_positions = pin(N, dt=torch.int64)
        self.cpu_slot_mapping = pin(N, dt=torch.int64)
        self.cpu_query_start_loc = pin(S + 1)
        self.cpu_cu_seqlens_k = pin(S + 1)
        self.cpu_block_table = pin(S, self.max_blocks_per_seq)
        self.cpu_logit_rows = pin(S, dt=torch.int64)
        self.cpu_fill_rows = pin(S, dt=torch.int64)
        self.cpu_fill_src = pin(S, dt=torch.int64)

        # Captured CUDA graphs: ("decode", batch_size) or ("mixed", token_count) -> (graph, out)
        self.graphs: dict[tuple[str, int], tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}
        self.graph_sizes = [
            s for s in [1, 2, 4] + list(range(8, cfg.max_num_seqs + 1, 8))
            if s <= cfg.max_num_seqs
        ]

        # Sampled token IDs stay on GPU in prev_tokens and copy async into pinned tokens_host.
        self.prev_tokens = z(S, dt=torch.int64)
        self.tokens_host = pin(S, dt=torch.int64)
        self.last_launch: dict | None = None

    @torch.inference_mode()
    def autotune_triton(self):
        """Trigger Triton autotuning ahead of profiling and CUDA graph capture."""
        if state.TRITON_KERNELS and state.tk is not None:
            n = self.cfg.max_num_batched_tokens
            self.model(self.input_ids[:n], self.positions[:n])

        if self.cfg.attention_backend == "triton" and state.tk is not None:
            state.tk.autotune_prefill_attention(
                self.H, self.Hkv, self.D, self.cfg.block_size,
                self.cfg.dtype, self.cfg.max_num_batched_tokens,
            )
            state.tk.autotune_decode_attention(
                self.H, self.Hkv, self.D, self.cfg.block_size,
                self.cfg.dtype, self.cfg.max_model_len,
            )

        torch.cuda.synchronize()

    @torch.inference_mode()
    def allocate_kv_cache(self):
        state.ATTN_META = None
        self.autotune_triton()
        torch.cuda.reset_peak_memory_stats()

        N = self.cfg.max_num_batched_tokens
        h = self.model(self.input_ids[:N], self.positions[:N])
        _ = self.model.logits(h[:self.cfg.max_num_seqs]).float().softmax(-1)
        del h
        torch.cuda.synchronize()

        peak = torch.cuda.max_memory_allocated()
        free, total = torch.cuda.mem_get_info()
        reserved = torch.cuda.memory_reserved()
        other = total - free - reserved
        budget = int(total * self.cfg.gpu_memory_utilization) - other - peak

        bytes_per_block = 2 * self.num_layers * self.cfg.block_size * self.Hkv * self.D * 2
        max_possible_blocks = budget // bytes_per_block
        num_blocks = min(
            max_possible_blocks,
            self.cfg.max_num_seqs * self.max_blocks_per_seq + 1,
        )
        assert (num_blocks - 1) * self.cfg.block_size >= self.cfg.max_model_len, (
            "Not enough GPU memory for even one max_model_len sequence"
        )

        for layer in self.model.layers:
            getattr(layer, "self_attn").kv_cache = torch.zeros(
                (2, num_blocks, self.cfg.block_size, self.Hkv, self.D),
                dtype=self.cfg.dtype,
                device="cuda",
            )
        return num_blocks

    def mixed_sizes(self) -> list[int]:
        if self.cfg.attention_backend != "triton":
            return []
        return [s for s in range(16, 513, 16) if s <= self.cfg.max_num_batched_tokens]

    def mixed_num_seqs(self, num_tokens: int) -> int:
        return min(num_tokens, self.cfg.max_num_seqs)

    def _pack(self, batch, pad_to: int = 0, pad_tokens: int = 0) -> PackedBatch:
        block_size = self.cfg.block_size
        num_seqs = max(len(batch), pad_to, self.mixed_num_seqs(pad_tokens) if pad_tokens else 0)

        ids, positions, slots, logit_rows = [], [], [], []
        fill_rows, fill_src = [], []
        qsl, seq_lens = [0], []
        block_table = np.zeros((num_seqs, self.max_blocks_per_seq), dtype=np.int32)

        for i, s in enumerate(batch):
            start, n = s.num_computed, s.num_new
            pos = np.arange(start, start + n, dtype=np.int64)
            blocks = np.asarray(s.req.block_ids, dtype=np.int32)

            ids.extend(s.req.token_ids[start:start + n])
            if s.req.pending and start + n == s.req.num_tokens:
                ids[-1] = 0
                fill_rows.append(len(ids) - 1)
                fill_src.append(s.req.pending_row)
            positions.extend(pos.tolist())
            slots.extend((blocks[pos // block_size] * block_size + (pos % block_size)).tolist())

            qsl.append(qsl[-1] + n)
            seq_lens.append(start + n)
            block_table[i, :len(blocks)] = blocks
            logit_rows.append(qsl[-1] - 1)

        for _ in range(len(batch), pad_to):
            ids.append(0)
            positions.append(0)
            slots.append(0)
            qsl.append(qsl[-1] + 1)
            seq_lens.append(1)

        max_query_len = max(s.num_new for s in batch) if batch else 1
        if pad_tokens:
            ids += [0] * (pad_tokens - len(ids))
            positions += [0] * (pad_tokens - len(positions))
            slots += [0] * (pad_tokens - len(slots))
            qsl += [qsl[-1]] * (num_seqs - len(seq_lens))
            seq_lens += [0] * (num_seqs - len(seq_lens))
            max_query_len = pad_tokens

        return PackedBatch(
            ids, positions, slots, qsl, seq_lens, block_table,
            logit_rows, max_query_len, fill_rows, fill_src,
        )

    def _upload(self, p: PackedBatch, for_graph: bool):
        T, B = len(p.ids), len(p.seq_lens)

        _copy_to_gpu(self.cpu_input_ids, self.input_ids, p.ids)
        _copy_to_gpu(self.cpu_positions, self.positions, p.pos)
        _copy_to_gpu(self.cpu_slot_mapping, self.slot_mapping, p.slots)
        _copy_to_gpu(self.cpu_query_start_loc, self.query_start_loc, p.qsl)

        self.cpu_cu_seqlens_k[0] = 0
        if B:
            np.cumsum(p.seq_lens, dtype=np.int32, out=self.cpu_cu_seqlens_k[1:B + 1].numpy())
        self.cu_seqlens_k[:B + 1].copy_(self.cpu_cu_seqlens_k[:B + 1], non_blocking=True)

        self.cpu_block_table[:B].copy_(torch.from_numpy(p.bt))
        self.block_table[:B].copy_(self.cpu_block_table[:B], non_blocking=True)

        if p.fill_rows:
            if state.TP_SIZE > 1 and dist.is_available() and dist.is_initialized():
                dist.broadcast(self.prev_tokens, src=0)
            rows = _copy_to_gpu(self.cpu_fill_rows, self.gpu_fill_rows, p.fill_rows)
            src = _copy_to_gpu(self.cpu_fill_src, self.gpu_fill_src, p.fill_src)
            self.input_ids[rows] = self.prev_tokens[src]

        max_seq_len = self.cfg.max_model_len if for_graph else max(p.seq_lens)
        meta = AttnMetadata(
            slot_mapping=self.slot_mapping[:T],
            query_start_loc=self.query_start_loc[:B + 1],
            cu_seqlens_k=self.cu_seqlens_k[:B + 1],
            block_table=self.block_table[:B],
            num_seqs=B,
            max_query_len=p.max_query_len,
            max_seq_len=max_seq_len,
            query_start_loc_cpu=p.qsl,
            seq_lens_cpu=p.seq_lens,
        )
        return T, meta

    @torch.inference_mode()
    def capture_cudagraphs(self):
        if self.cfg.attention_backend == "torch":
            return

        pool = torch.cuda.graph_pool_handle()
        captures = [("mixed", T) for T in reversed(self.mixed_sizes())] + [
            ("decode", B) for B in reversed(self.graph_sizes)
        ]

        for kind, size in captures:
            packed = self._pack([], pad_to=size) if kind == "decode" else self._pack([], pad_tokens=size)
            T, state.ATTN_META = self._upload(packed, for_graph=True)

            _ = self.model(self.input_ids[:T], self.positions[:T])
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                out = self.model(self.input_ids[:T], self.positions[:T])

            self.graphs[(kind, size)] = (g, out)

    def prepare(self, batch):
        """CPU half of a step: pick graph or eager mode and pack host lists."""
        is_decode = all(s.num_new == 1 for s in batch)
        size = next((s for s in self.graph_sizes if s >= len(batch)), None)
        if self.graphs and is_decode and size is not None:
            return self._pack(batch, pad_to=size), "decode", size

        T = sum(s.num_new for s in batch)
        size = next((s for s in self.mixed_sizes() if s >= T), None)
        if self.graphs and size is not None:
            return self._pack(batch, pad_tokens=size), "mixed", size

        return self._pack(batch), "eager", None

    @torch.inference_mode()
    def forward_step(self, packed: PackedBatch, mode: str, size: int | None) -> torch.Tensor:
        if mode != "eager":
            T, state.ATTN_META = self._upload(packed, for_graph=True)
            graph, out = self.graphs[(mode, size)]
            graph.replay()
            return out

        T, state.ATTN_META = self._upload(packed, for_graph=False)
        return self.model(self.input_ids[:T], self.positions[:T])

    @torch.inference_mode()
    def forward_logits(self, packed: PackedBatch, mode: str, size: int | None) -> torch.Tensor:
        hidden = self.forward_step(packed, mode, size)
        rows = _copy_to_gpu(self.cpu_logit_rows, self.gpu_logit_rows, packed.logit_rows)
        return self.model.logits(hidden[rows])

    @torch.inference_mode()
    def launch_forward(self, prepared) -> torch.Tensor:
        packed, mode, size = prepared
        self.last_launch = dict(
            mode=mode,
            size=size,
            requests=len(packed.seq_lens),
            tokens=len(packed.ids),
            at=time.strftime("%H:%M:%S"),
        )
        return self.forward_logits(packed, mode, size)

    @torch.inference_mode()
    def launch_sample(self, batch, logits: torch.Tensor) -> torch.cuda.Event:
        tokens = sample(logits, [s.req.params for s in batch], [s.req.token_ids for s in batch])
        B = len(batch)
        self.prev_tokens[:B].copy_(tokens)
        self.tokens_host[:B].copy_(tokens, non_blocking=True)

        done = torch.cuda.Event()
        done.record()
        return done

    @torch.inference_mode()
    def run(self, batch):
        """Synchronous convenience wrapper for single-step forward + sample."""
        prepared = self.prepare(batch)
        logits = self.launch_forward(prepared)
        done = self.launch_sample(batch, logits)
        done.synchronize()
        tokens = self.tokens_host[:len(batch)].tolist()
        return tokens, logits
