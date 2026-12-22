"""Distill Jev word decisions into a frozen Gemma span reranker using registered train audio."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import tempfile
from pathlib import Path

import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from .gemma_embed import DEFAULT_TEXT_PROMPT, GemmaEmbedder
from .gemma_graph import GraphAudioEncoder
from .gemma_rerank import SPAN_SCHEMA, GemmaReranker, candidate_features, span_widths
from .hotwords import hotword_dedupe_key, normalize_hotword
from .train_gemma_reranker import disjoint_pool
from .utility_data import VERSION, digest_ids, rows, utility_manifests
from .utility_pilot import GEMMA_SHA256, V3_SHA256, file_digest, prepare


JEV_MANIFEST = "130d12cfe3e214bb14c5963227b5dcede204343c543de9bc54beac0950a0f83f"
QUESTION = "Does a speaker in audio_0 say the exact word or phrase {word}?"


def load_teacher(directory, verified):
    from transformers import pipeline

    directory = directory.resolve(strict=True)
    manifest = directory / "HF_EXPORT_COMPLETE.json"
    contents = manifest.read_bytes()
    if hashlib.sha256(contents).hexdigest() != JEV_MANIFEST:
        raise ValueError("Unexpected Jev Base export")
    verified.mkdir()
    for entry in json.loads(contents)["files"]:
        source = directory / entry["file"]
        if file_digest(source) != entry["sha256"]:
            raise ValueError(f"Unexpected Jev file {entry['file']}")
        (verified / source.name).symlink_to(source)
    return pipeline("decision", model=str(verified.resolve()), device="cuda:0", dtype=torch.bfloat16,
                    trust_remote_code=True)


def teacher_targets(decide, audio, words):
    questions = {}
    for index, word in enumerate(words):
        if not word or "<" in word or ">" in word:
            raise ValueError("Invalid decision candidate")
        instruction = QUESTION.format(word=json.dumps(word, ensure_ascii=False))
        questions[f"q{index + 1}"] = {"type": "noul", "instructions": instruction}
    answers = decide({"state": {"audio": [{"id": "audio_0", "role": "input"}]},
                      "assets": {"audio_0": audio}, "questions": questions})
    if not isinstance(answers, dict) or answers.keys() != questions.keys():
        raise ValueError("Incomplete Jev decisions")
    values = [answers[name].get("noul") if isinstance(answers[name], dict) else None for name in questions]
    if not all(type(value) in (float, int) and math.isfinite(value) and 0 <= value <= 1 for value in values):
        raise ValueError("Invalid Jev probability")
    return values


@torch.no_grad()
def verifier_examples(dataset, source, model, embedder, graph, words, top_k):
    vocabulary = embedder.encode_texts(words).to(embedder.device)
    widths = span_widths(words, embedder.device)
    if len(vocabulary) != len(words) or not torch.isfinite(vocabulary).all():
        raise ValueError("Invalid fitting embeddings")
    features, labels, candidates = [], [], []
    for item in dataset:
        if item["source"] != source or not source.endswith(":train"):
            raise ValueError("Verification requires matching training audio")
        pooled, hidden, mask = graph.encode_tokens(item["audio"])
        indices, inputs = candidate_features(pooled, hidden, mask, vocabulary, widths)
        evidence = model.evidence_features(*inputs)
        logits = model.classifier(evidence).squeeze(-1)
        if not mask.any() or not torch.isfinite(logits).all():
            raise ValueError("Invalid training audio or candidate scores")
        order = logits[0].topk(top_k).indices
        selected = [words[index] for index in indices[0, order].tolist()]
        gold = {hotword_dedupe_key(normalize_hotword(word)) for word in item["hotwords"]}
        features.append(evidence[0, order].float().cpu())
        labels.append([hotword_dedupe_key(word) in gold for word in selected])
        candidates.append(selected)
    return torch.stack(features), torch.tensor(labels, dtype=torch.float32), candidates


def fit_verifier(base, features, targets, seed, epochs):
    if features.shape[:-1] != targets.shape or not torch.isfinite(features).all():
        raise ValueError("Invalid verifier features")
    if not ((targets >= 0) & (targets <= 1)).all() or targets.min() == targets.max():
        raise ValueError("Expected varied probabilities in [0, 1]")
    torch.manual_seed(seed)
    model = GemmaReranker(verified=True)
    model.classifier.load_state_dict(base.classifier.state_dict())
    with torch.no_grad():
        model.attention.copy_(base.attention)
    mean = features.mean(dim=(0, 1))
    scale = features.std(dim=(0, 1), unbiased=False).clamp_min(0.01)
    normalized = (features - mean) / scale
    optimizer = torch.optim.AdamW(model.verifier.parameters(), lr=0.008)
    for _ in range(epochs):
        for indices in torch.randperm(len(targets)).split(16):
            optimizer.zero_grad(set_to_none=True)
            logits = model.verifier(normalized[indices]).squeeze(-1)
            loss = binary_cross_entropy_with_logits(logits, targets[indices])
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        first = model.verifier[0]
        first.weight.div_(scale)
        first.bias.sub_(first.weight @ mean)
    if any(not parameter.isfinite().all() for parameter in model.parameters()):
        raise FloatingPointError("Non-finite verifier training")
    return model.eval()


def training_selection(args, record, temporary):
    from audio_data_contract import load_catalog, load_roots

    from .train import _load_cutset
    from .utility_dataset import UtilityDataset

    catalog, roots = load_catalog(args.catalog), load_roots(args.roots)
    training = record["training"]
    if (record["schema"] != SPAN_SCHEMA or "fit_audio" not in record
            or training["source"] != f"common_voice_{args.language}@{VERSION}:train"):
        raise ValueError("Expected registered span reranker training data")
    subset = temporary / "train"
    report = prepare(catalog, roots, args.language, subset, positive=training["positive"],
                     empty=training["empty"], seed=training["seed"])
    if report != training:
        raise ValueError("Training selection changed")
    _, _, paths = utility_manifests(catalog, roots, args.language, purpose="train")
    fit_ids = {item["id"] for item, _ in rows(subset / "supervisions.jsonl.gz")}
    if len(fit_ids) != training["positive"] + training["empty"] or digest_ids(fit_ids) != training["ids_sha256"]:
        raise ValueError("Training recording IDs changed")
    words = disjoint_pool(rows(paths["supervisions"]), fit_ids)
    pool = record["fit_pool"]
    if (pool["source"] != "train_excluding_fit_recordings" or pool["size"] != len(words)
            or pool["sha256"] != hashlib.sha256(("\n".join(words) + "\n").encode()).hexdigest()):
        raise ValueError("Fitting vocabulary changed")
    cuts = _load_cutset([str(subset / "supervisions.jsonl.gz")], [str(subset / "recordings.jsonl.gz")])
    dataset = UtilityDataset(cuts, language=args.language, split="train")
    indices = random.Random(args.selection_seed).sample(range(len(dataset)), args.samples)
    selected = [dataset[index] for index in indices]
    identifiers = {item["id"] for item in selected}
    if len(identifiers) != args.samples or not identifiers <= fit_ids:
        raise ValueError("Unexpected verifier recording IDs")
    return selected, words


def train(args):
    if file_digest(args.v3_adapter) != V3_SHA256 or file_digest(args.gemma_base / "model.safetensors") != GEMMA_SHA256:
        raise ValueError("Unexpected Gemma base or adapter")
    data = args.reranker.read_bytes()
    record = json.loads(data)
    info = dict(model_sha256=GEMMA_SHA256, adapter_sha256=V3_SHA256, text_prompt=DEFAULT_TEXT_PROMPT)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        temporary = Path(directory)
        selected, words = training_selection(args, record, temporary)
        embedder = GemmaEmbedder(str(args.gemma_base), adapter_ckpt=str(args.v3_adapter))
        graph = GraphAudioEncoder(embedder, keep_tokens=True)
        base = GemmaReranker.load(data, args.pool.read_bytes(), info, graph=graph).to(embedder.device)
        print(f"CUDA graph retrieval check: {graph.validate()}", flush=True)
        features, labels, candidates = verifier_examples(
            selected, record["training"]["source"], base, embedder, graph, words, args.top_k,
        )
        base.cpu()
        del graph, embedder
        gc.collect()
        torch.cuda.empty_cache()
        print(f"recordings={len(selected)} candidates={labels.numel()} positives={int(labels.sum())}", flush=True)
        decide = load_teacher(args.jev_base, temporary / "jev_base")
        probabilities = []
        for item, shortlist in zip(selected, candidates, strict=True):
            probabilities.append(teacher_targets(decide, item["audio"], shortlist))
            if len(probabilities) % 32 == 0:
                print(f"teacher_recordings={len(probabilities)}", flush=True)
        teacher = torch.tensor(probabilities, dtype=labels.dtype)
        print(f"teacher_accepts={int((teacher >= 0.5).sum())} protected={int(((teacher < 0.5) & labels.bool()).sum())}",
              flush=True)
        stage = temporary / "fitted"
        stage.mkdir()
        for seed in args.seeds:
            for target, values in (("labels", labels), ("jev", torch.maximum(labels, teacher))):
                model = fit_verifier(base, features, values, seed, args.epochs)
                metadata = dict(target=target, seed=seed, epochs=args.epochs, top_k=args.top_k, samples=args.samples,
                                selection_seed=args.selection_seed, ids_sha256=digest_ids(item["id"] for item in selected),
                                reranker_sha256=hashlib.sha256(data).hexdigest())
                if target == "jev":
                    metadata.update(teacher="Qwen-Audio-3.1-Jev", manifest_sha256=JEV_MANIFEST, question=QUESTION,
                                    head="noul", weight_license="cc-by-nc-sa-4.0")
                weights = {name: parameter.tolist() for name, parameter in model.state_dict().items()}
                result = dict(record, schema=model.schema, verifier=metadata, weights=weights)
                path = stage / f"{target}-{seed}.json"
                path.write_text(json.dumps(result, allow_nan=False) + "\n")
                print(path.name, file_digest(path), flush=True)
        stage.rename(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("catalog", "roots", "gemma-base", "v3-adapter", "reranker", "pool", "jev-base", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--language", choices=("zh", "en"), required=True)
    parser.add_argument("--samples", type=int, default=384)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--selection-seed", type=int, default=980)
    parser.add_argument("--seeds", type=int, nargs="+", default=[980, 981])
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if (args.output.exists() or args.samples < 1 or not 1 <= args.top_k <= 10 or args.epochs < 1
            or len(set(args.seeds)) != len(args.seeds)):
        parser.error("Expected new output, positive sample and epoch counts, top-k in [1, 10] and distinct seeds")
    train(args)


if __name__ == "__main__":
    main()
