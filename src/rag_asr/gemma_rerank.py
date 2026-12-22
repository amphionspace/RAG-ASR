"""Single-pass, bounded local matching for Gemma hotword retrieval."""

from __future__ import annotations

import hashlib
import json
import math

import torch
from torch import nn
from torch.nn import functional as functional

from .hotwords import is_char_based_script


CANDIDATES = 100
LIMIT = 50
SCHEMA = "gemma-local-reranker/1"
COMPETITIVE_SCHEMA = "gemma-local-reranker/2"
SPAN_SCHEMA = "gemma-local-reranker/3"
ORDERED_SCHEMA = "gemma-local-reranker/4"
VERIFIED_SCHEMA = "gemma-local-reranker/5"


def shortlist(pooled, vocabulary):
    if vocabulary.ndim != 2 or not len(vocabulary):
        raise ValueError("Expected a nonempty hotword embedding matrix")
    return (pooled @ vocabulary.T).topk(min(CANDIDATES, len(vocabulary)), dim=1)


def audio_tokens(hidden, audio_mask):
    if hidden.shape[:2] != audio_mask.shape or audio_mask.dtype != torch.bool:
        raise ValueError("Expected a boolean mask aligned with Gemma audio tokens")
    return functional.normalize(hidden.masked_fill(~audio_mask.unsqueeze(-1), 0), dim=-1)


def local_features(hidden, audio_mask, candidates):
    """Return [batch, words, time, scales] without an expanded word × time × dim tensor."""
    return local_scales(audio_tokens(hidden, audio_mask), candidates)


def local_scales(tokens, candidates):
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


def span_widths(words, device):
    """Approximate duration at 25 audio tokens/s for the Chinese and English pilot pools."""
    widths = []
    for word in words:
        letters = sum(char.isalnum() for char in word)
        widths.append(max(3, min(50, letters * (5 if is_char_based_script(word) else 2))))
    return torch.tensor(widths, device=device, dtype=torch.long)


class FragmentIndex:
    """Embed distinct spelling fragments once and gather only shortlisted pairs."""

    def __init__(self, words, embedder):
        fragments = {}
        pairs = []
        for word in words:
            letters = "".join(char for char in word if char.isalnum()).casefold()
            size = min(3, len(letters) // 2)
            if not size or letters[:size] == letters[-size:]:
                pairs.append((0, 0))
                continue
            pairs.append(tuple(fragments.setdefault(part, len(fragments) + 1)
                               for part in (letters[:size], letters[-size:])))
        self.pairs = torch.tensor(pairs, device=embedder.device)
        vectors = embedder.encode_texts(list(fragments))
        if len(vectors) != len(fragments) or not torch.isfinite(vectors).all():
            raise ValueError("Invalid fragment embeddings")
        self.vectors = functional.pad(vectors, (0, 0, 1, 0)).to(embedder.device)

    def lookup(self, indices):
        pairs = self.pairs[indices]
        return self.vectors[pairs], pairs[..., 0] != 0


def order_features(tokens, fragments, position, size):
    """Compare both spelling orders within the winning whole-word span."""
    vectors, available = fragments
    prefix = functional.pad(tokens.cumsum(dim=1), (0, 0, 1, 0))
    stop = position + 1
    start = stop - size
    half = (size // 2).clamp_min(1)

    def at(index):
        return prefix.gather(1, index.clamp_min(0).expand(-1, -1, tokens.shape[-1]))

    first = (at(start + half) - at(start)) / half
    last = (at(stop) - at(stop - half)) / half
    left, right = vectors.unbind(dim=2)
    head = (first * left).sum(dim=-1)
    tail = (last * right).sum(dim=-1)
    direction = ((first - last) * (left - right)).sum(dim=-1)
    valid = available & (size.squeeze(-1) >= 2)
    features = torch.stack((head, tail, direction, valid.to(head.dtype) / 10), dim=-1)
    return features.masked_fill(~valid.unsqueeze(-1), 0.)


def span_features(similarity, audio_mask, widths, *, order=None):
    """Find each word's strongest contiguous span, excluding padding and non-audio positions."""
    valid = audio_mask[:, None, :]
    count = valid.sum(dim=-1).clamp_min(1)
    size = torch.minimum(widths, count).unsqueeze(-1)
    end = torch.arange(1, similarity.shape[-1] + 1, device=similarity.device)
    start = (end - size).clamp_min(0)

    def window_sum(values):
        prefix = functional.pad(values.cumsum(dim=-1), (1, 0))
        return prefix[..., 1:] - prefix.expand(-1, similarity.shape[1], -1).gather(-1, start)

    complete = window_sum(valid) == size
    scores = similarity.masked_fill(~valid, 0)
    means = window_sum(scores) / size
    peak, position = means.masked_fill(~complete, -torch.inf).max(dim=-1, keepdim=True)
    margin = window_sum(competitor_margin(scores)) / size
    support = margin.gather(-1, position).squeeze(-1)
    best = peak.squeeze(-1)
    features = torch.stack((widths.log() / 10, best, best - scores.sum(dim=-1) / count, support), dim=-1)
    if order is not None:
        features = torch.cat((features, order_features(*order, position, size)), dim=-1)
    return features.masked_fill(~complete.any(dim=-1, keepdim=True), 0.)


def candidate_features(pooled, hidden, mask, vocabulary, widths=None, fragments=None):
    scores, indices = shortlist(pooled, vocabulary)
    tokens = audio_tokens(hidden, mask)
    local = local_scales(tokens, vocabulary[indices])
    features = (scores, local, mask)
    if widths is not None:
        order = (tokens, fragments.lookup(indices)) if fragments is not None else None
        features += (span_features(local[..., 0], mask, widths[indices], order=order),)
    return indices, features


class GemmaReranker(nn.Module):
    """Learn temporal attention for each candidate and an independent acceptance logit."""

    def __init__(self, *, competitive=False, length_aware=False, ordered=False, verified=False):
        super().__init__()
        if verified and ordered:
            raise ValueError("Verification requires the original span features")
        self.ordered = ordered
        self.length_aware = length_aware or ordered or verified
        self.competitive = competitive or self.length_aware
        self.schema = SPAN_SCHEMA if length_aware else COMPETITIVE_SCHEMA if competitive else SCHEMA
        if ordered:
            self.schema = ORDERED_SCHEMA
        self.attention = nn.Parameter(torch.tensor([10., 20., 10.]))
        inputs = 8 + 7 * self.competitive + 4 * self.length_aware + 4 * ordered
        self.classifier = nn.Sequential(nn.Linear(inputs, 16), nn.SiLU(), nn.Linear(16, 1))
        self.verifier = None
        if verified:
            self.schema = VERIFIED_SCHEMA
            self.verifier = nn.Sequential(nn.Linear(inputs, 16), nn.SiLU(), nn.Linear(16, 1))

    @classmethod
    def load(cls, data, pool, info, *, graph=None):
        record = json.loads(data)
        if record.get("schema") not in (SCHEMA, COMPETITIVE_SCHEMA, SPAN_SCHEMA, ORDERED_SCHEMA, VERIFIED_SCHEMA):
            raise ValueError("Unknown reranker schema")
        expected = {"candidates": CANDIDATES, "pool_sha256": hashlib.sha256(pool).hexdigest(),
                    "pool_size": len(pool.splitlines())}
        for field in ("model_sha256", "adapter_sha256", "text_prompt"):
            if not info.get(field):
                raise ValueError(f"Missing {field}")
            expected[field] = info[field]
        if any(record.get(key) != value for key, value in expected.items()):
            raise ValueError("Reranker does not match the model or pool")
        if "fit_audio" in record or record["schema"] == VERIFIED_SCHEMA:
            if graph is None or not graph.keep_tokens or record.get("fit_audio") != {
                "encoder": "cuda_graph", "buckets_s": graph.buckets,
            }:
                raise ValueError("Reranker requires the CUDA graph audio buckets used during fitting")
        model = cls(competitive=record["schema"] == COMPETITIVE_SCHEMA, length_aware=record["schema"] == SPAN_SCHEMA,
                    ordered=record["schema"] == ORDERED_SCHEMA, verified=record["schema"] == VERIFIED_SCHEMA)
        model.load_state_dict({key: torch.tensor(value) for key, value in record["weights"].items()})
        if any(not parameter.isfinite().all() for parameter in model.parameters()):
            raise ValueError("Invalid reranker weights")
        return model.eval()

    def evidence_features(self, scores, local, audio_mask, spans=None):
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
        if self.length_aware:
            if spans is None or spans.shape[-1] != (8 if self.ordered else 4):
                raise ValueError("Length-aware reranking requires candidate span features")
            features = torch.cat((features, spans), dim=-1)
        return features * 10

    def forward(self, scores, local, audio_mask, spans=None):
        features = self.evidence_features(scores, local, audio_mask, spans)
        logits = self.classifier(features).squeeze(-1)
        if self.verifier is None:
            return logits
        verification = self.verifier(features).squeeze(-1)
        return -torch.logaddexp(torch.logaddexp(-logits, -verification), -logits - verification)

    def rank(self, pooled, hidden, audio_mask, vocabulary, widths=None, fragments=None):
        indices, features = candidate_features(pooled, hidden, audio_mask, vocabulary, widths, fragments)
        logits = self(*features)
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
        self.model = GemmaReranker.load(model_data, pool, info, graph=graph).to(embedder.device)
        words = pool.decode("utf-8").splitlines()
        if not words or len(set(words)) != len(words) or any(
            not word or not word.isprintable() or word.strip() != word or "," in word for word in words
        ):
            raise ValueError("Invalid prompt vocabulary")
        self.vocabulary = embedder.encode_texts(words).to(embedder.device)
        self.widths = span_widths(words, embedder.device) if self.model.length_aware else None
        self.fragments = FragmentIndex(words, embedder) if self.model.ordered else None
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
            indices, scores = self.model.rank(pooled, hidden, mask, self.vocabulary, self.widths, self.fragments)
            selected = select(indices, scores, top_k=top_k, min_probability=min_probability)
        valid = torch.isfinite(scores).all(dim=1, keepdim=True) & mask.any(dim=1, keepdim=True)
        result = selected.masked_fill(~valid, -2)[0].tolist()
        if -2 in result:
            raise ValueError("Invalid audio or non-finite retrieval score")
        return [index for index in result if index >= 0]
