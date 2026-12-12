import numpy as np
import torch

from .. import state
from ..layers.attention import ATTN_BACKENDS, AttnMetadata
from ..layers.sampler import sample
from ..models.loader import load_model


class ModelRunner:
    def __init__(self, cfg):
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        self.model = load_model(cfg.model, cfg.dtype, cfg.max_model_len)
        self.hf_cfg = self.model.config
        self.attn_fn = ATTN_BACKENDS[cfg.attention_backend]
        state.ATTN_FN = self.attn_fn
        self.max_blocks_per_seq = (cfg.max_model_len + cfg.block_size - 1) // cfg.block_size

        # Build persistent buffers for CUDA graphs
        N, S = cfg.max_num_batched_tokens, cfg.max_num_seqs

        # Helper method to create an input with a given shape
        z = lambda *shape, dt=torch.int32: torch.zeros(*shape, dtype=dt, device="cuda")

        # Create dummy inputs to act as persistent buffers
        self.input_ids, self.positions = z(N, dt=torch.int64), z(N, dt=torch.int64)
        self.slot_mapping = z(N, dt=torch.int64)
        self.query_start_loc, self.cu_seqlens_k = z(S + 1), z(S + 1)
        self.block_table = z(S, self.max_blocks_per_seq)

        # Place to store captured CUDA graphs: batch_size -> (CUDAGraph, output_tensor)
        self.graphs: dict[int, tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}
        self.graph_sizes = [
            s for s in [1, 2, 4] + list(range(8, cfg.max_num_seqs + 1, 8))
            if s <= cfg.max_num_seqs
        ]

    def allocate_kv_cache(self):
        state.ATTN_META = None
        torch.cuda.reset_peak_memory_stats()

        # Profile peak activation & workspace memory using worst-case token count
        N = self.cfg.max_num_batched_tokens
        dummy_ids = torch.zeros(N, dtype=torch.int64, device="cuda")
        dummy_pos = torch.zeros(N, dtype=torch.int64, device="cuda")
        with torch.inference_mode():
            h = self.model(dummy_ids, dummy_pos)
            _ = self.model.logits(h)
        del h, dummy_ids, dummy_pos
        torch.cuda.synchronize()

        peak = torch.cuda.max_memory_allocated()
        free, total = torch.cuda.mem_get_info()
        reserved = torch.cuda.memory_reserved()
        other = total - free - reserved
        budget = int(total * self.cfg.gpu_memory_utilization) - other - peak

        # Compute bytes per block across all layers (2 for K and V, 2 bytes for fp16/bf16)
        num_layers = len(self.model.layers)
        first_layer = getattr(self.model.layers[0], "self_attn")
        num_kv_heads = first_layer.Hkv
        head_dim = first_layer.D
        bytes_per_block = 2 * num_layers * self.cfg.block_size * num_kv_heads * head_dim * 2

        max_possible_blocks = budget // bytes_per_block
        num_blocks = min(
            max_possible_blocks,
            self.cfg.max_num_seqs * self.max_blocks_per_seq + 1,
        )
        assert (num_blocks - 1) * self.cfg.block_size >= self.cfg.max_model_len, (
            "Not enough GPU memory for even one max_model_len sequence"
        )

        # Initialize KV cache tensors for every attention layer
        for layer in self.model.layers:
            getattr(layer, "self_attn").kv_cache = torch.zeros(
                (2, num_blocks, self.cfg.block_size, num_kv_heads, head_dim),
                dtype=self.cfg.dtype,
                device="cuda",
            )
        return num_blocks

    def prepare(self, batch, pad_to: int = 0, for_graph: bool = False):
        block_size = self.cfg.block_size
        ids, positions, slots, logit_rows = [], [], [], []
        qsl, seq_lens = [0], []
        block_table = np.zeros((max(len(batch), pad_to), self.max_blocks_per_seq), dtype=np.int32)

        for i, s in enumerate(batch):
            start, n = s.num_computed, s.num_new
            pos = np.arange(start, start + n, dtype=np.int64)
            blocks = np.asarray(s.req.block_ids, dtype=np.int32)

            ids.extend(s.req.token_ids[start : start + n])
            positions.extend(pos.tolist())
            slots.extend((blocks[pos // block_size] * block_size + (pos % block_size)).tolist())

            qsl.append(qsl[-1] + n)
            seq_lens.append(start + n)
            block_table[i, : len(blocks)] = blocks

            if s.completes_prompt:
                logit_rows.append(len(ids) - 1)

        # Pad dummy sequences for CUDA graph batch sizes
        for _ in range(len(batch), pad_to):
            ids.append(0)
            positions.append(0)
            slots.append(0)
            qsl.append(qsl[-1] + 1)
            seq_lens.append(1)

        T, B = len(ids), len(seq_lens)

        # Copy prepared metadata into persistent GPU buffers
        self.input_ids[:T].copy_(torch.tensor(ids, dtype=torch.int64, device="cuda"))
        self.positions[:T].copy_(torch.tensor(positions, dtype=torch.int64, device="cuda"))
        self.slot_mapping[:T].copy_(torch.tensor(slots, dtype=torch.int64, device="cuda"))
        self.query_start_loc[: B + 1].copy_(torch.tensor(qsl, dtype=torch.int32, device="cuda"))
        self.cu_seqlens_k[: B + 1].copy_(
            torch.tensor([0] + list(np.cumsum(seq_lens)), dtype=torch.int32, device="cuda")
        )
        self.block_table[:B].copy_(torch.from_numpy(block_table).to("cuda"))

        _ = self.cfg.max_model_len if for_graph else max(seq_lens)
        meta = AttnMetadata(
            slot_mapping=self.slot_mapping[:T],
            query_start_loc=self.query_start_loc[: B + 1],
            cur_seqlens_k=self.cu_seqlens_k[: B + 1],
            block_table=self.block_table[:B],
            num_seqs=B,
            max_query_len=int(max(np.diff(qsl))),
            query_start_loc_cpu=qsl,
            seq_lens_cpu=seq_lens,
        )
        return T, meta, logit_rows

    def capture_cudagraphs(self):
        if self.cfg.attention_backend == "torch":
            return

        pool = torch.cuda.graph_pool_handle()
        for batch_size in reversed(self.graph_sizes):
            T, meta, _ = self.prepare([], pad_to=batch_size, for_graph=True)
            state.ATTN_META = meta

            # Warmup run before graph capture
            with torch.inference_mode():
                _ = self.model(self.input_ids[:T], self.positions[:T])
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                with torch.inference_mode():
                    out = self.model(self.input_ids[:T], self.positions[:T])

            self.graphs[batch_size] = (g, out)

    @torch.inference_mode()
    def run(self, batch):
        is_decode = all(s.num_new == 1 for s in batch)
        size = next((s for s in self.graph_sizes if s >= len(batch)), None)

        if self.graphs and is_decode and size is not None:
            T, state.ATTN_META, rows = self.prepare(batch, pad_to=size, for_graph=True)
            graph, out = self.graphs[size]
            graph.replay()
            hidden = out
        else:
            T, state.ATTN_META, rows = self.prepare(batch)
            hidden = self.model(self.input_ids[:T], self.positions[:T])

        logits = self.model.logits(hidden[rows])
        return sample(logits, [s.req.params for s in batch]), logits
