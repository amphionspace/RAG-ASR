"""Fit a small Gemma local reranker from registered retrieval training data."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import tempfile
from pathlib import Path

import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from .gemma_embed import DEFAULT_TEXT_PROMPT, GemmaEmbedder
from .gemma_graph import GraphAudioEncoder
from .gemma_rerank import CANDIDATES, FragmentIndex, GemmaReranker, candidate_features, span_widths
from .hotwords import hotword_dedupe_key, normalize_hotword
from .utility_data import VERSION, digest_ids, rows, utility_manifests
from .utility_pilot import GEMMA_SHA256, V3_SHA256, file_digest, prepare


def disjoint_pool(supervisions, fit_ids):
    """Build candidates from other training recordings, including independently repeated terms."""
    vocabulary = {}
    excluded = set()
    for item, _ in supervisions:
        identifier = item["id"]
        if item["recording_id"] != identifier or identifier in excluded:
            raise ValueError("Invalid training recording identity")
        if identifier in fit_ids:
            excluded.add(identifier)
            continue
        for value in (item.get("custom") or {}).get("hotwords") or []:
            word = normalize_hotword(value)
            if not word:
                raise ValueError("Empty training hotword")
            vocabulary.setdefault(hotword_dedupe_key(word), word)
    if not fit_ids or excluded != fit_ids:
        raise ValueError("Fitting recordings differ from the training selection")
    return sorted(word for word in vocabulary.values() if word.isprintable() and "," not in word)


@torch.no_grad()
def training_batches(embedder, dataset, words, report, *, graph=None, length_aware=False, ordered=False):
    if not report["source"].endswith(":train") or len(words) < CANDIDATES:
        raise ValueError("Expected a training selection and at least 100 eligible candidates")
    vocabulary = embedder.encode_texts(words).to(embedder.device)
    if len(vocabulary) != len(words) or not torch.isfinite(vocabulary).all():
        raise ValueError("Invalid training vocabulary")
    keys = [hotword_dedupe_key(word) for word in words]
    widths = span_widths(words, embedder.device) if length_aware or ordered else None
    fragments = FragmentIndex(words, embedder) if ordered else None
    encode = graph.encode_token_batch if graph is not None else embedder.encode_audio_tokens
    seen = set()
    batches = []
    for start in range(0, len(dataset), 16):
        batch = [dataset[index] for index in range(start, min(start + 16, len(dataset)))]
        for item in batch:
            if item["source"] != report["source"] or item["id"] in seen:
                raise ValueError("Unexpected training source or duplicate ID")
            seen.add(item["id"])
        pooled, hidden, mask = encode([item["audio"] for item in batch])
        indices, features = candidate_features(pooled, hidden, mask, vocabulary, widths, fragments)
        if not mask.any(dim=1).all() or any(not torch.isfinite(value).all() for value in features):
            raise ValueError("Empty audio or non-finite training features")
        targets = []
        for item, positions in zip(batch, indices.tolist(), strict=True):
            gold = {hotword_dedupe_key(normalize_hotword(word)) for word in item["hotwords"]}
            targets.append([keys[position] in gold for position in positions])
        batches.append((*features, pooled.new_tensor(targets)))
    if digest_ids(seen) != report["ids_sha256"]:
        raise ValueError("Training selection changed")
    return batches


def zlpr_loss(logits, targets):
    """Zero-bounded log-sum-exp over positives and negatives independently per recording."""
    positive = targets.bool()
    zero = torch.zeros_like(logits[:, :1])
    negatives = logits.masked_fill(positive, -torch.inf)
    positives = (-logits).masked_fill(~positive, -torch.inf)
    return (torch.logsumexp(torch.cat((zero, negatives), dim=1), dim=1)
            + torch.logsumexp(torch.cat((zero, positives), dim=1), dim=1)).mean()


def fit(batches, seed, epochs, *, competitive=False, length_aware=False, zlpr=False, ordered=False):
    torch.manual_seed(seed)
    generator = random.Random(seed)
    labels = torch.cat([batch[-1] for batch in batches])
    if not labels.any() or labels.all():
        raise ValueError("Need both positive and negative training candidates")
    model = GemmaReranker(competitive=competitive, length_aware=length_aware, ordered=ordered).to(labels.device)
    criterion = zlpr_loss if zlpr else binary_cross_entropy_with_logits
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.008)
    for epoch in range(epochs):
        generator.shuffle(batches)
        losses = []
        for *features, targets in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(*features), targets)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        average = torch.stack(losses).mean()
        if not torch.isfinite(average) or any(not parameter.isfinite().all() for parameter in model.parameters()):
            raise FloatingPointError("Non-finite reranker training")
        print(f"epoch={epoch + 1} loss={average.item():.7f}", flush=True)
    return model.eval()


def train(args):
    from audio_data_contract import load_catalog, load_roots

    from .train import _load_cutset
    from .utility_dataset import UtilityDataset

    if file_digest(args.v3_adapter) != V3_SHA256 or file_digest(args.gemma_base / "model.safetensors") != GEMMA_SHA256:
        raise ValueError("Unexpected Gemma base or adapter")
    catalog, roots = load_catalog(args.catalog), load_roots(args.roots)
    stats = catalog.get(f"common_voice_{args.language}", VERSION).split("train").statistics
    empty = round(args.samples * stats["without_hotwords"] / stats["record_count"])
    if not 0 < empty < args.samples <= stats["record_count"]:
        raise ValueError("Expected a feasible train sample with both positive and empty recordings")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        subset = Path(temporary) / "train"
        report = prepare(catalog, roots, args.language, subset, positive=args.samples - empty, empty=empty,
                         seed=args.seed)
        words = (subset / "vocab.txt").read_text(encoding="utf-8").splitlines()
        words = [word for word in words if word.isprintable() and "," not in word]
        fit_words = words
        if args.disjoint_fit_pool:
            _, _, paths = utility_manifests(catalog, roots, args.language, purpose="train")
            fit_ids = {item["id"] for item, _ in rows(subset / "supervisions.jsonl.gz")}
            if len(fit_ids) != args.samples or digest_ids(fit_ids) != report["ids_sha256"]:
                raise ValueError("Fitting IDs differ from the registered train selection")
            fit_words = disjoint_pool(rows(paths["supervisions"]), fit_ids)
        cuts = _load_cutset([str(subset / "supervisions.jsonl.gz")], [str(subset / "recordings.jsonl.gz")])
        dataset = UtilityDataset(cuts, language=args.language, split="train")
        embedder = GemmaEmbedder(str(args.gemma_base), adapter_ckpt=str(args.v3_adapter))
        graph = None
        if args.serving_buckets:
            graph = GraphAudioEncoder(embedder, keep_tokens=True)
            print(f"CUDA graph retrieval check: {graph.validate()}", flush=True)
        batches = training_batches(embedder, dataset, fit_words, report, graph=graph, length_aware=args.length_aware,
                                   ordered=args.ordered)
        model = fit(batches, args.seed, args.epochs, competitive=args.competitive, length_aware=args.length_aware,
                    zlpr=args.zlpr, ordered=args.ordered)
        stage = Path(temporary) / "fitted"
        stage.mkdir()
        pool = stage / "pool.txt"
        pool.write_text("\n".join(words) + "\n", encoding="utf-8")
        metadata = dict(schema=model.schema,
                        training=report, epochs=args.epochs, candidates=CANDIDATES,
                        model_sha256=GEMMA_SHA256, adapter_sha256=V3_SHA256, text_prompt=DEFAULT_TEXT_PROMPT,
                        pool_sha256=file_digest(pool), pool_size=len(words))
        if graph is not None:
            metadata["fit_audio"] = {"encoder": "cuda_graph", "buckets_s": graph.buckets}
        if args.zlpr:
            metadata["fit_loss"] = "zlpr"
        if args.disjoint_fit_pool:
            metadata["fit_pool"] = {
                "source": "train_excluding_fit_recordings", "size": len(fit_words),
                "sha256": hashlib.sha256(("\n".join(fit_words) + "\n").encode()).hexdigest(),
                "recordings_with_positive_candidate": sum(int(batch[-1].any(dim=1).sum()) for batch in batches),
            }
        print(json.dumps(metadata), flush=True)
        weights = {name: value.tolist() for name, value in model.state_dict().items()}
        (stage / "reranker.json").write_text(json.dumps(dict(metadata, weights=weights), allow_nan=False) + "\n")
        stage.rename(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("catalog", "roots", "gemma-base", "v3-adapter", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--language", choices=("zh", "en"), required=True)
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--competitive", action="store_true", help="Learn global and time-local competitor margins")
    parser.add_argument("--zlpr", action="store_true", help="Use per-recording zero-bounded ranking instead of BCE")
    parser.add_argument("--length-aware", action="store_true",
                        help="Extend competitive reranking with word-length-dependent audio spans")
    parser.add_argument("--ordered", action="store_true",
                        help="Include spelling order in the best length-aware span for each candidate")
    parser.add_argument("--serving-buckets", action="store_true",
                        help="Fit from individual CUDA graph replays using the serving length buckets")
    parser.add_argument("--disjoint-fit-pool", action="store_true",
                        help="Build fitting candidates only from training recordings outside the fitting sample")
    parser.add_argument("--seed", type=int, default=980)
    args = parser.parse_args()
    if args.output.exists() or args.epochs < 1:
        parser.error("Expected a new output directory and positive epoch count")
    train(args)


if __name__ == "__main__":
    main()
