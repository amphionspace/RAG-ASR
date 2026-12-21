"""Fit and apply a per-utterance stopping rule for frozen Gemma retrieval."""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .hotwords import hotword_dedupe_key, normalize_hotword
from .utility_data import VERSION
from .utility_pilot import GEMMA_SHA256, V3_SHA256, file_digest, prepare, training_candidates


LIMIT = 50
SCHEMA = "gemma-hotword-selection/1"


@dataclass(frozen=True)
class GemmaSelector:
    bias: float
    score_weight: float
    margin_weight: float

    def __post_init__(self):
        if not all(type(value) in (int, float) and math.isfinite(value) for value in asdict(self).values()):
            raise ValueError("Expected finite selector coefficients")
        if self.score_weight + self.margin_weight <= 0:
            raise ValueError("Expected confidence to increase with similarity")

    @classmethod
    def load(cls, data: bytes, *, model_sha256: str, adapter_sha256: str, text_prompt: str, pool_sha256: str):
        record = json.loads(data)
        expected = {
            "schema": SCHEMA, "model_sha256": model_sha256, "adapter_sha256": adapter_sha256,
            "text_prompt": text_prompt, "pool_sha256": pool_sha256,
        }
        if (model_sha256 != GEMMA_SHA256 or adapter_sha256 != V3_SHA256 or not text_prompt
                or any(record.get(key) != value for key, value in expected.items())):
            raise ValueError("Selector does not match the retrieval configuration")
        return cls(**record["coefficients"])

    def count(self, ranked_scores, *, min_probability: float, top_k: int = LIMIT) -> int:
        """Use rank 51 as the background even when the caller requests a smaller cap."""
        if not 0 < min_probability < 1 or not 1 <= top_k <= LIMIT:
            raise ValueError("Expected probability in (0, 1) and top_k in [1, 50]")
        scores = np.asarray(ranked_scores, dtype=np.float64)
        if (scores.shape != (LIMIT + 1,) or not np.isfinite(scores).all()
                or np.any(scores[1:] > scores[:-1])):
            raise ValueError("Expected 51 finite scores in descending order")
        candidates = scores[:top_k]
        logits = self.bias + self.score_weight * candidates + self.margin_weight * (candidates - scores[-1])
        return int(np.count_nonzero(logits >= math.log(min_probability / (1 - min_probability))))


def fit_selector(ranked):
    """Estimate reference hotword membership including negatives from empty utterances."""
    examples = []
    for item, words, scores in ranked:
        gold = {hotword_dedupe_key(normalize_hotword(word)) for word in item["hotwords"]}
        if len(words) != LIMIT + 1 or len(scores) != LIMIT + 1:
            raise ValueError("Expected 50 candidates and a background score")
        for word, score in zip(words[:-1], scores[:-1], strict=True):
            examples.append((score, score - scores[-1], hotword_dedupe_key(word) in gold))
    matrix = np.asarray(examples, dtype=np.float64)
    if not examples or not np.isfinite(matrix).all() or np.unique(matrix[:, 2]).size != 2:
        raise ValueError("Need finite training scores with positive and negative candidates")
    features, targets = matrix[:, :2], matrix[:, 2]
    center = features.mean(axis=0)
    scale = features.std(axis=0, ddof=1).clip(min=1e-6)
    design = np.column_stack((np.ones(len(targets)), (features - center) / scale))
    penalty = np.diag([0.0, 1.0, 1.0])
    params = np.zeros(3)
    for _ in range(100):
        logits = design @ params
        probabilities = np.exp(-np.logaddexp(0, -logits))
        gradient = design.T @ (probabilities - targets) + penalty @ params
        curvature = probabilities * (1 - probabilities)
        hessian = design.T @ (curvature[:, None] * design) + penalty
        step = np.linalg.solve(hessian, gradient)
        params -= step / max(1.0, np.max(np.abs(design @ step)) / 5)
        if np.max(np.abs(step)) < 1e-9:
            break
    else:
        raise ValueError("Selector fitting did not converge")
    weights = params[1:] / scale
    return GemmaSelector(float(params[0] - center @ weights), *weights.tolist())


def train_language(catalog, roots, embedder, language, destination, samples, seed):
    from .gemma_embed import DEFAULT_TEXT_PROMPT
    from .train import _load_cutset
    from .utility_dataset import UtilityDataset

    statistics = catalog.get(f"common_voice_{language}", VERSION).split("train").statistics
    empty = round(samples * statistics["without_hotwords"] / statistics["record_count"])
    if not 0 < empty < samples:
        raise ValueError("Include both empty and positive training utterances")
    destination.mkdir()
    with tempfile.TemporaryDirectory(dir=destination) as temporary:
        subset = Path(temporary) / "train"
        report = prepare(catalog, roots, language, subset, positive=samples - empty, empty=empty, seed=seed)
        vocab = (subset / "vocab.txt").read_text(encoding="utf-8").splitlines()
        pool = [word for word in vocab if word.isprintable() and "," not in word]
        pool_path = destination / "pool.txt"
        pool_path.write_text("\n".join(pool) + "\n", encoding="utf-8")
        cuts = _load_cutset([str(subset / "supervisions.jsonl.gz")], [str(subset / "recordings.jsonl.gz")])
        dataset = UtilityDataset(cuts, language=language, split="train")
        ranked = training_candidates(embedder, dataset, pool, report, count=LIMIT + 1)
        selector = fit_selector(ranked)
    record = {
        "schema": SCHEMA, "training": report, "model_sha256": GEMMA_SHA256, "adapter_sha256": V3_SHA256,
        "text_prompt": DEFAULT_TEXT_PROMPT, "pool_sha256": file_digest(pool_path), "pool_size": len(pool),
        "coefficients": asdict(selector),
    }
    (destination / "selector.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record), flush=True)


def main():
    from audio_data_contract import load_catalog, load_roots
    from .gemma_embed import GemmaEmbedder

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("catalog", "roots", "gemma-base", "v3-adapter", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=640, help="Training utterances per language")
    parser.add_argument("--seed", type=int, default=980)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be a new directory")
    if (file_digest(args.v3_adapter) != V3_SHA256
            or file_digest(args.gemma_base / "model.safetensors") != GEMMA_SHA256):
        raise ValueError("Unexpected Gemma base or v3 adapter")
    catalog, roots = load_catalog(args.catalog), load_roots(args.roots)
    embedder = GemmaEmbedder(str(args.gemma_base), adapter_ckpt=str(args.v3_adapter))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        stage = Path(temporary) / "selectors"
        stage.mkdir()
        for language in ("zh", "en"):
            train_language(catalog, roots, embedder, language, stage / language, args.samples, args.seed)
        stage.rename(args.output)


if __name__ == "__main__":
    main()
