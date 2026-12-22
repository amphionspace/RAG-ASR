"""Fit a small Gemma local reranker from registered retrieval training data."""

from __future__ import annotations

import argparse
import json
import random
import tempfile
from pathlib import Path

import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from .gemma_embed import DEFAULT_TEXT_PROMPT, GemmaEmbedder
from .gemma_rerank import CANDIDATES, COMPETITIVE_SCHEMA, SCHEMA, GemmaReranker, local_features, shortlist
from .hotwords import hotword_dedupe_key, normalize_hotword
from .utility_data import VERSION, digest_ids
from .utility_pilot import GEMMA_SHA256, V3_SHA256, file_digest, prepare


@torch.no_grad()
def training_batches(embedder, dataset, words, report):
    if not report["source"].endswith(":train") or len(words) < CANDIDATES:
        raise ValueError("Expected a training selection and the full training pool")
    vocabulary = embedder.encode_texts(words).to(embedder.device)
    if len(vocabulary) != len(words) or not torch.isfinite(vocabulary).all():
        raise ValueError("Invalid training vocabulary")
    keys = [hotword_dedupe_key(word) for word in words]
    seen = set()
    batches = []
    for start in range(0, len(dataset), 16):
        batch = [dataset[index] for index in range(start, min(start + 16, len(dataset)))]
        for item in batch:
            if item["source"] != report["source"] or item["id"] in seen:
                raise ValueError("Unexpected training source or duplicate ID")
            seen.add(item["id"])
        pooled, hidden, mask = embedder.encode_audio_tokens([item["audio"] for item in batch])
        scores, indices = shortlist(pooled, vocabulary)
        local = local_features(hidden, mask, vocabulary[indices])
        if not mask.any(dim=1).all() or not torch.isfinite(local).all() or not torch.isfinite(scores).all():
            raise ValueError("Empty audio or non-finite training features")
        targets = []
        for item, positions in zip(batch, indices.tolist(), strict=True):
            gold = {hotword_dedupe_key(normalize_hotword(word)) for word in item["hotwords"]}
            targets.append([keys[position] in gold for position in positions])
        batches.append((scores, local, mask, scores.new_tensor(targets)))
    if digest_ids(seen) != report["ids_sha256"]:
        raise ValueError("Training selection changed")
    return batches


def fit(batches, seed, epochs, *, competitive=False):
    torch.manual_seed(seed)
    generator = random.Random(seed)
    labels = torch.cat([batch[-1] for batch in batches])
    if not labels.any() or labels.all():
        raise ValueError("Need both positive and negative training candidates")
    model = GemmaReranker(competitive=competitive).to(labels.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.008)
    for epoch in range(epochs):
        generator.shuffle(batches)
        losses = []
        for scores, local, mask, targets in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = binary_cross_entropy_with_logits(model(scores, local, mask), targets)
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
        cuts = _load_cutset([str(subset / "supervisions.jsonl.gz")], [str(subset / "recordings.jsonl.gz")])
        dataset = UtilityDataset(cuts, language=args.language, split="train")
        embedder = GemmaEmbedder(str(args.gemma_base), adapter_ckpt=str(args.v3_adapter))
        batches = training_batches(embedder, dataset, words, report)
        model = fit(batches, args.seed, args.epochs, competitive=args.competitive)
        stage = Path(temporary) / "fitted"
        stage.mkdir()
        pool = stage / "pool.txt"
        pool.write_text("\n".join(words) + "\n", encoding="utf-8")
        metadata = dict(schema=COMPETITIVE_SCHEMA if args.competitive else SCHEMA,
                        training=report, epochs=args.epochs, candidates=CANDIDATES,
                        model_sha256=GEMMA_SHA256, adapter_sha256=V3_SHA256, text_prompt=DEFAULT_TEXT_PROMPT,
                        pool_sha256=file_digest(pool), pool_size=len(words))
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
    parser.add_argument("--seed", type=int, default=980)
    args = parser.parse_args()
    if args.output.exists() or args.epochs < 1:
        parser.error("Expected a new output directory and positive epoch count")
    train(args)


if __name__ == "__main__":
    main()
