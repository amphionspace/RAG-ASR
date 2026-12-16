"""Fast Gemma hotword enrollment: length-sorted, fixed-shape batches through a torch.compile'd text tower.

The eager text forward is GPU-bound on unfused elementwise ops (RMSNorm casts, mul/pow/mean: ~75% of GPU time at
batch 1024); inductor fuses them. Every (batch, seq) bucket is compiled at start-up so a request never triggers a
compile; texts longer than the largest seq bucket take the stock eager path. Sorting by token length keeps padding
low (prompt + hotword is 9-13 tokens for ~95% of words).

12-13 A800 idle, v3, 100k English words: 23 s -> 6.5 s (tokenizer ~2 s of it); 1 word 33 -> 10 ms. Cosine to the
stock path: mean 0.99984, min 0.992 -- bf16 noise: on the worst 20 words the compiled vectors are as close to an
fp32 forward as the stock ones (0.9990 vs 0.9986).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from .gemma_embed import DEFAULT_TEXT_PROMPT, GemmaEmbedder
from .gemma_graph import _no_mask_skip

BATCH_BUCKETS = (64, 512)
SEQ_BUCKETS = (12, 16, 24, 32)  # tokens, prompt included


class CompiledTextEncoder:
    """``encode(texts) -> (N, dim)`` CPU float tensor, same contract as ``GemmaEmbedder.encode_texts``."""

    def __init__(self, emb: GemmaEmbedder, batch_buckets: Sequence[int] = BATCH_BUCKETS,
                 seq_buckets: Sequence[int] = SEQ_BUCKETS, prompt: str = DEFAULT_TEXT_PROMPT):
        if emb.text_tower is None:
            raise ValueError("CompiledTextEncoder needs trained towers (adapter_ckpt)")
        import torch._dynamo

        self.emb, self.dev, self.prompt = emb, emb.device, prompt
        self.tok = emb.processor.tokenizer
        self.batches, self.seqs = sorted(batch_buckets), sorted(seq_buckets)
        n_shapes = len(self.batches) * len(self.seqs)
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 2 * n_shapes)
        tower = emb.text_tower
        self._fn = torch.compile(lambda ids, am: tower.encode({"input_ids": ids, "attention_mask": am}),
                                 dynamic=False)
        for b in self.batches:
            for s in self.seqs:
                self._run(np.zeros((b, s), np.int64), np.ones((b, s), np.int64))

    def _run(self, ids: np.ndarray, am: np.ndarray) -> torch.Tensor:
        with _no_mask_skip(), torch.no_grad():
            return self._fn(torch.from_numpy(ids).to(self.dev), torch.from_numpy(am).to(self.dev))

    def encode(self, texts: Sequence[str]) -> torch.Tensor:
        ids = self.tok([self.prompt + t for t in texts])["input_ids"]
        lens = np.array([len(x) for x in ids])
        out = torch.empty((len(texts), self.emb.dim))
        long = np.flatnonzero(lens > self.seqs[-1])
        if len(long):
            out[long] = self.emb.encode_texts([texts[i] for i in long], prompt=self.prompt).float()
        order = np.flatnonzero(lens <= self.seqs[-1])
        order = order[np.argsort(lens[order], kind="stable")]
        cap = self.batches[-1]
        for i in range(0, len(order), cap):
            idx = order[i:i + cap]
            n = next(b for b in self.batches if b >= len(idx))
            s = next(s for s in self.seqs if s >= lens[idx].max())
            x, m = np.zeros((n, s), np.int64), np.zeros((n, s), np.int64)
            for r, j in enumerate(idx):
                x[r, :lens[j]], m[r, :lens[j]] = ids[j], 1
            m[len(idx):, 0] = 1  # filler rows: one token, so no row is fully masked
            out[idx] = self._run(x, m)[:len(idx)].float().cpu()
        return out

    def check_against_stock(self, texts: Sequence[str]) -> dict:
        v, ref = self.encode(texts), self.emb.encode_texts(texts, prompt=self.prompt).float()
        cos = (v * ref).sum(-1)
        invalid = torch.where(~torch.isfinite(cos))[0]
        if invalid.numel():
            index = invalid[0].item()
            raise RuntimeError(f"Non-finite text cosine similarity at sample {index + 1}: {cos[index].item()}")
        return {"n": len(texts), "cos_min": float(cos.min()), "cos_mean": float(cos.mean())}
