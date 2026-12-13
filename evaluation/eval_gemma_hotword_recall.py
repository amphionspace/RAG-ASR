#!/usr/bin/env python3
"""EmbeddingGemma 2 hotword recall on Lhotse hotword manifests.

Audio and hotwords are both embedded by EmbeddingGemma 2 (no AuT encoder):
zero-shot by default, or through towers trained by ``rag_asr.train`` when
``--adapter-ckpt`` is given. Each utterance retrieves the top-K pool words by
cosine similarity. Output matches ``scripts/retrieve.py``: an ``hw_map`` JSONL plus a
``.recall.txt`` micro Recall@K summary, scored by ``rag_asr.infer``.

The pool is read as ``sorted({stripped non-empty lines})``, the same way the
AmphionASR release package evaluation read ``data/hotword/*/*-10k.txt``, so
results are comparable to its recorded CommonVoice R@50.

Example::

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python evaluation/eval_gemma_hotword_recall.py \\
        --model-path /path/to/embeddinggemma-2 \\
        --hotword-pool-file zh-10k.txt \\
        --supervisions cv-zh-CN_supervisions_test_punc_hotwords.jsonl.gz \\
        --recordings cv-zh-CN_recordings_test.jsonl.gz \\
        --require-clean-pass --output var/eval/gemma/hw_map_zh.jsonl
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s")
logger = logging.getLogger(__name__)


def load_items(sup_path: str, rec_path: str, *, require_clean_pass: bool, limit: int | None):
    from lhotse import CutSet, RecordingSet, SupervisionSet

    cuts = CutSet.from_manifests(
        recordings=RecordingSet.from_jsonl_lazy(rec_path),
        supervisions=SupervisionSet.from_jsonl_lazy(sup_path),
    ).trim_to_supervisions(keep_overlapping=False)
    items, n_dropped = [], 0
    for cut in cuts:
        custom = cut.supervisions[0].custom or {}
        if require_clean_pass and not (custom.get("clean") or {}).get("pass"):
            n_dropped += 1
            continue
        items.append({
            "id": cut.id,
            "audio": cut.recording.sources[0].source,
            "start": cut.start,
            "duration": cut.duration,
            "hotwords": list(custom.get("hotwords") or []),
        })
        if limit and len(items) >= limit:
            break
    logger.info("loaded %d items (dropped %d failing clean.pass)", len(items), n_dropped)
    return items


def load_bench_items(record_paths: list[str], audio_index: str, data_root: str, *, limit: int | None):
    """hotword_bench asr_hotwords records; gold words are ``metadata.bias_lists.gold``."""
    import gzip
    import json

    audio = {}
    with gzip.open(audio_index, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            audio[d["cut_id"]] = (str(Path(data_root) / d["relative_path"]), d["duration"])
    items = []
    for path in record_paths:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                wav, duration = audio[d["audio_slots"][0]["ref"]["cut_id"]]
                items.append({
                    "id": d["id"],
                    "audio": wav,
                    "start": 0.0,
                    "duration": duration,
                    "hotwords": list(d["metadata"]["bias_lists"]["gold"]),
                })
                if limit and len(items) >= limit:
                    break
        if limit and len(items) >= limit:
            break
    logger.info("loaded %d bench items from %d record files", len(items), len(record_paths))
    return items


def load_jsonl_items(path: str, *, limit: int | None):
    """Plain JSONL: ``audio`` (path) required; ``id``, ``start``, ``duration``, ``hotwords`` optional."""
    import gzip
    import json

    items = []
    with (gzip.open if path.endswith(".gz") else open)(path, "rt", encoding="utf-8") as f:
        for n, line in enumerate(f):
            if not line.strip():
                continue
            d = json.loads(line)
            items.append({
                "id": d.get("id") or f"{n:09d}",
                "audio": d["audio"],
                "start": float(d.get("start") or 0.0),
                "duration": d.get("duration"),
                "hotwords": list(d.get("hotwords") or []),
            })
            if limit and len(items) >= limit:
                break
    logger.info("loaded %d items from %s", len(items), path)
    return items


def load_audio_16k(item: dict) -> np.ndarray:
    import librosa
    import soundfile as sf

    with sf.SoundFile(item["audio"]) as f:
        sr = f.samplerate
        f.seek(int(item["start"] * sr))
        frames = -1 if item.get("duration") is None else int(item["duration"] * sr)
        audio = f.read(frames, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != 16000:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
    return audio.astype(np.float32)


def main() -> None:
    from rag_asr.gemma_embed import DEFAULT_TEXT_PROMPT, GemmaEmbedder
    from rag_asr.infer import (
        aggregate_recall_stats,
        compute_hotword_recall,
        write_hw_map_jsonl,
        write_recall_summary_txt,
    )

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-path", required=True, help="EmbeddingGemma 2 checkpoint directory")
    p.add_argument("--adapter-ckpt", default=None,
                   help="Tower weights from rag_asr.train (best_adapter.pt / last_adapter.pt); "
                        "omit for zero-shot")
    p.add_argument("--hotword-pool-file", required=True)
    p.add_argument("--supervisions", help="Lhotse supervisions (with --recordings)")
    p.add_argument("--recordings")
    p.add_argument("--bench-records", nargs="+",
                   help="hotword_bench records/*.jsonl.gz instead of Lhotse manifests")
    p.add_argument("--bench-audio-index", help="hotword_bench audio-index.jsonl.gz")
    p.add_argument("--jsonl", help="Plain JSONL input: audio (path) [, id, start, duration, hotwords]")
    p.add_argument("--data-root", default="/workspace/data",
                   help="Root that audio-index relative_path is under")
    p.add_argument("--output", required=True, help="Output hw_map JSONL path")
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--dim", type=int, default=768, choices=[128, 256, 512, 768],
                   help="Matryoshka embedding dimension")
    p.add_argument("--text-prompt", default=DEFAULT_TEXT_PROMPT,
                   help="Prefix for hotword text; audio takes no prefix")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default="cuda")
    p.add_argument("--require-clean-pass", action="store_true",
                   help="Drop cuts whose supervision custom.clean.pass is not true")
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    if args.jsonl:
        items = load_jsonl_items(args.jsonl, limit=args.limit)
    elif args.bench_records:
        if not args.bench_audio_index:
            p.error("--bench-records needs --bench-audio-index")
        items = load_bench_items(args.bench_records, args.bench_audio_index, args.data_root,
                                 limit=args.limit)
    elif args.supervisions and args.recordings:
        items = load_items(args.supervisions, args.recordings,
                           require_clean_pass=args.require_clean_pass, limit=args.limit)
    else:
        p.error("give --supervisions and --recordings, --bench-records, or --jsonl")
    with open(args.hotword_pool_file, encoding="utf-8") as f:
        pool = sorted({line.strip() for line in f if line.strip()})
    logger.info("hotword pool: %s (%d words), prompt=%r, dim=%d, adapter=%s",
                args.hotword_pool_file, len(pool), args.text_prompt, args.dim, args.adapter_ckpt)

    embedder = GemmaEmbedder(args.model_path, device=args.device, dim=args.dim,
                             adapter_ckpt=args.adapter_ckpt)
    pool_embs = embedder.encode_texts(pool, prompt=args.text_prompt).to(embedder.device)
    top_k = min(args.top_k, len(pool))

    hw_map: dict[str, dict] = {}
    t0 = time.time()
    for start in range(0, len(items), args.batch_size):
        batch, wavs = [], []
        for it in items[start : start + args.batch_size]:
            try:
                wavs.append(load_audio_16k(it))
                batch.append(it)
            except Exception as e:  # noqa: BLE001 - keep going like retrieve_neural
                logger.warning("skipping %s: %s", it["id"], e)
        if not batch:
            continue
        top = (embedder.encode_audios(wavs) @ pool_embs.T).topk(top_k, dim=1)
        for it, idx, sc in zip(batch, top.indices.cpu().tolist(), top.values.float().cpu().tolist()):
            retrieved = [pool[j] for j in idx]
            real = it["hotwords"]
            real_lower = {h.lower() for h in real}
            hw_map[it["id"]] = {
                "id": it["id"],
                "retrieved": retrieved,
                "scores": [round(x, 5) for x in sc],
                "all": sorted(set(retrieved) | set(real)),
                "real": real,
                "distractor": [w for w in retrieved if w.lower() not in real_lower],
                "recall": compute_hotword_recall(real, retrieved),
            }
        done = start + len(batch)
        if done % 1000 < args.batch_size or done >= len(items):
            rate = done / max(time.time() - t0, 1e-6)
            sys.stdout.write(f"\r  [{done}/{len(items)}] {rate:.1f} it/s")
            sys.stdout.flush()
    print()

    out = Path(args.output)
    write_hw_map_jsonl(out, hw_map)
    write_recall_summary_txt(out.with_suffix(".recall.txt"), hw_map, top_k=top_k)
    for k in sorted({1, 5, 10, top_k}):
        cut_map = {uid: {**rec, "retrieved": rec["retrieved"][:k]} for uid, rec in hw_map.items()}
        stats = aggregate_recall_stats(cut_map)
        logger.info("R@%d = %.2f%%  (%d/%d hotwords, %d utts with GT)", k, stats["recall_at_k"],
                    stats["recall_hit"], stats["recall_total_gt"], stats["n_with_real"])
    logger.info("wrote %s (%d utts) in %.0fs", out, len(hw_map), time.time() - t0)


if __name__ == "__main__":
    main()
