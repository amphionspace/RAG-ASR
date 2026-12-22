"""Single-pass, bounded local matching for Gemma hotword retrieval."""

from __future__ import annotations

import hashlib
import json
import math

import torch
from torch import nn
from torch.nn import functional as functional


CANDIDATES = 100
LIMIT = 50
SCHEMA = "gemma-local-reranker/1"
COMPETITIVE_SCHEMA = "gemma-local-reranker/2"


def shortlist(pooled, vocabulary):
    if vocabulary.ndim != 2 or not len(vocabulary):
        raise ValueError("Expected a nonempty hotword embedding matrix")
    return (pooled @ vocabulary.T).topk(min(CANDIDATES, len(vocabulary)), dim=1)


def local_features(hidden, audio_mask, candidates):
    """Return [batch, words, time, scales] without an expanded word × time × dim tensor."""
    if hidden.shape[:2] != audio_mask.shape or audio_mask.dtype != torch.bool:
        raise ValueError("Expected a boolean mask aligned with Gemma audio tokens")
    tokens = functional.normalize(hidden.masked_fill(~audio_mask.unsqueeze(-1), 0), dim=-1)
    similarity = candidates @ tokens.transpose(1, 2)
    scales = [similarity]
    for width in (3, 9):
        scales.append(functional.avg_pool1d(similarity, width, stride=1, padding=width // 2))
    return torch.stack(scales, dim=-1)


def competitor_margin(values):
    """Compare each candidate to its strongest rival at the same position and scale."""
    if values.shape[1] == 1:
        return torch.zeros_like(values)
    best, second = values.topk(2, dim=1).values.split(1, dim=1)
    return values - torch.where(values == best, second, best)


class GemmaReranker(nn.Module):
    """Learn temporal attention for each candidate and an independent acceptance logit."""

    def __init__(self, *, competitive=False):
        super().__init__()
        self.competitive = competitive
        self.attention = nn.Parameter(torch.tensor([10., 20., 10.]))
        self.classifier = nn.Sequential(nn.Linear(15 if competitive else 8, 16), nn.SiLU(), nn.Linear(16, 1))

    @classmethod
    def load(cls, data, pool, info):
        record = json.loads(data)
        if record.get("schema") not in (SCHEMA, COMPETITIVE_SCHEMA):
            raise ValueError("Unknown reranker schema")
        expected = {"candidates": CANDIDATES, "pool_sha256": hashlib.sha256(pool).hexdigest(),
                    "pool_size": len(pool.splitlines())}
        for field in ("model_sha256", "adapter_sha256", "text_prompt"):
            if not info.get(field):
                raise ValueError(f"Missing {field}")
            expected[field] = info[field]
        if any(record.get(key) != value for key, value in expected.items()):
            raise ValueError("Reranker does not match the model or pool")
        model = cls(competitive=record["schema"] == COMPETITIVE_SCHEMA)
        model.load_state_dict({key: torch.tensor(value) for key, value in record["weights"].items()})
        if any(not parameter.isfinite().all() for parameter in model.parameters()):
            raise ValueError("Invalid reranker weights")
        return model.eval()

    def forward(self, scores, local, audio_mask):
        valid = audio_mask[:, None, :]
        attention = (local @ self.attention).masked_fill(~valid, -1e4).softmax(dim=-1)
        evidence = (local * attention.unsqueeze(-1)).sum(dim=2)
        peak = local.masked_fill(~valid.unsqueeze(-1), -1.).amax(dim=2)
        global_scores = torch.stack((scores, scores - scores.amin(dim=1, keepdim=True)), dim=-1)
        features = torch.cat((global_scores, peak, evidence), dim=-1)
        if self.competitive:
            margin = competitor_margin(local)
            local_lead = margin.masked_fill(~valid.unsqueeze(-1), -2.).amax(dim=2)
            attended_lead = (margin * attention.unsqueeze(-1)).sum(dim=2)
            global_lead = competitor_margin(scores).unsqueeze(-1)
            features = torch.cat((features, global_lead, local_lead, attended_lead), dim=-1)
        return self.classifier(features * 10).squeeze(-1)

    def rank(self, pooled, hidden, audio_mask, vocabulary):
        scores, indices = shortlist(pooled, vocabulary)
        local = local_features(hidden, audio_mask, vocabulary[indices])
        logits = self(scores, local, audio_mask)
        return indices, logits.masked_fill(~audio_mask.any(dim=1, keepdim=True), -torch.inf)


def select(indices, logits, *, top_k=LIMIT, min_probability=None):
    """Return fixed-width device indices. -1 slots never reach the prompt."""
    if not 1 <= top_k <= LIMIT or indices.shape != logits.shape:
        raise ValueError("Expected aligned scores and candidate IDs and a cap in [1, 50]")
    if min_probability is not None and not 0 < min_probability < 1:
        raise ValueError("Expected a probability in (0, 1)")
    threshold = -math.inf if min_probability is None else math.log(min_probability / (1 - min_probability))
    values, order = logits.topk(min(top_k, logits.shape[1]), dim=1)
    return indices.gather(1, order).masked_fill(~torch.isfinite(values) | (values < threshold), -1)


class LocalRetriever:
    """Hold the fixed experimental pool on device and return only selected word IDs."""

    def __init__(self, embedder, graph, model_data, pool, info):
        self.embedder = embedder
        self.graph = graph
        self.model = GemmaReranker.load(model_data, pool, info).to(embedder.device)
        words = pool.decode("utf-8").splitlines()
        if not words or len(set(words)) != len(words) or any(
            not word or not word.isprintable() or word.strip() != word or "," in word for word in words
        ):
            raise ValueError("Invalid prompt vocabulary")
        self.vocabulary = embedder.encode_texts(words).to(embedder.device)
        if len(self.vocabulary) != len(words) or not torch.isfinite(self.vocabulary).all():
            raise ValueError("Invalid vocabulary embeddings")
        self.info = {"reranker_sha256": hashlib.sha256(model_data).hexdigest(),
                     "pool_sha256": hashlib.sha256(pool).hexdigest(), "pool_size": len(words),
                     "candidates": CANDIDATES}

    @torch.no_grad()
    def retrieve(self, wav, top_k, min_probability, coarse_only):
        pooled, hidden, mask = (self.graph.encode_tokens(wav) if self.graph is not None
                                else self.embedder.encode_audio_tokens([wav]))
        if coarse_only:
            scores, indices = shortlist(pooled, self.vocabulary)
            selected = indices[:, :top_k]
        else:
            indices, scores = self.model.rank(pooled, hidden, mask, self.vocabulary)
            selected = select(indices, scores, top_k=top_k, min_probability=min_probability)
        valid = torch.isfinite(scores).all(dim=1, keepdim=True) & mask.any(dim=1, keepdim=True)
        result = selected.masked_fill(~valid, -2)[0].tolist()
        if -2 in result:
            raise ValueError("Invalid audio or non-finite retrieval score")
        return [index for index in result if index >= 0]
