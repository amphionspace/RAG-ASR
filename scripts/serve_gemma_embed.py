#!/usr/bin/env python3
"""EmbeddingGemma 2 hotword-recall embedder (HTTP).

By default the caller (audiollm-go) owns hotword pools, caches and top-K. The service turns audio and hotword
texts into L2-normalised vectors in the same space, so recall is a dot product on the caller's side.

    GET  /health        -> {"status": "ok", "dim": 768, "model_fingerprint": ..., ...}
    POST /embed/audio   {"pcm_s16le_base64": str, "sample_rate": 16000}
                        -> {"dim": 768, "embedding_f32_base64": str}            (one vector, float32 LE)
    POST /embed/short   same contract as /embed/audio, enabled by --cuda-graphs --short-batch [4|8]
    POST /retrieve/audio  audio fields plus pool_sha256, top_k, coarse_only and optional min_probability
                          -> indices and pool identity, enabled by --reranker and --rerank-pool
    POST /embed/texts   {"texts": [str, ...]}
                        -> {"dim": 768, "count": N, "embeddings_f32_base64": str}  (N x dim, row-major, float32 LE)

usage: python scripts/serve_gemma_embed.py --adapter-ckpt CK [--model-path DIR] [--port 8120] [--cuda-graphs] [--compile-text]

--cuda-graphs (recommended): /embed/audio runs as one CUDA graph per length bucket (rag_asr.gemma_graph);
p50 ~17 ms instead of ~74 ms, captured in seconds at start-up.
--compile-text (recommended): /embed/texts through fixed-shape torch.compile (rag_asr.gemma_text_compiled);
100k words 23 s -> ~6.5 s, a 512-word request ~25 ms; adds ~2 min to start-up.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import queue
import threading
from concurrent.futures import TimeoutError
from pathlib import Path
from typing import Any, Optional

import numpy as np
from fastapi import Body, FastAPI, HTTPException

SAMPLE_RATE = 16000
MIN_AUDIO_SAMPLES = 1600  # 0.1 s

app = FastAPI(title="RAG-ASR Gemma embedder")
_embedder: Any = None
_graph: Any = None  # GraphAudioEncoder when --cuda-graphs
_text: Any = None  # CompiledTextEncoder when --compile-text
_lock = threading.Lock()  # one GPU; requests run one at a time
_info: dict[str, Any] = {}


def _b64(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype="<f4").tobytes()).decode("ascii")


def _require_embedder():
    if _embedder is None:
        raise HTTPException(status_code=503, detail="embedder is not ready")
    return _embedder


def _decode_pcm(payload: dict) -> np.ndarray:
    if payload.get("sample_rate", SAMPLE_RATE) != SAMPLE_RATE:
        raise HTTPException(status_code=400, detail=f"sample_rate must be {SAMPLE_RATE}")
    raw = payload.get("pcm_s16le_base64")
    if not isinstance(raw, str) or not raw:
        raise HTTPException(status_code=400, detail="pcm_s16le_base64 is required")
    try:
        data = base64.b64decode(raw, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=400, detail="pcm_s16le_base64 is not valid base64")
    if len(data) % 2:
        raise HTTPException(status_code=400, detail="PCM byte length must be even (int16)")
    samples = len(data) // 2
    if samples < MIN_AUDIO_SAMPLES:
        raise HTTPException(status_code=400, detail=f"audio shorter than {MIN_AUDIO_SAMPLES} samples")
    if samples > app.state.max_audio_sec * SAMPLE_RATE:
        raise HTTPException(status_code=400, detail=f"audio longer than {app.state.max_audio_sec} s")
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def _texts(payload: dict) -> list[str]:
    texts = payload.get("texts")
    if not isinstance(texts, list) or not texts:
        raise HTTPException(status_code=400, detail="texts must be a non-empty list")
    if len(texts) > app.state.max_texts:
        raise HTTPException(status_code=400, detail=f"at most {app.state.max_texts} texts per request")
    if not all(isinstance(t, str) and t.strip() for t in texts):
        raise HTTPException(status_code=400, detail="every text must be a non-empty string")
    return texts


@app.get("/health")
def health():
    _require_embedder()
    return {"status": "ok", **_info}


@app.post("/embed/audio")
def embed_audio(payload: dict = Body(...)):
    emb = _require_embedder()
    wav = _decode_pcm(payload)
    with _lock:
        vec = _graph.encode(wav) if _graph is not None else emb.encode_audios([wav])[0].float().cpu().numpy()
    return {"dim": int(vec.shape[0]), "embedding_f32_base64": _b64(vec)}


def retrieve_audio(payload: dict = Body(...)):
    wav = _decode_pcm(payload)
    top_k = payload.get("top_k", 50)
    threshold = payload.get("min_probability")
    coarse = payload.get("coarse_only", False)
    if type(top_k) is not int or not 1 <= top_k <= 50 or type(coarse) is not bool:
        raise HTTPException(status_code=400, detail="Expected top_k in [1, 50] and boolean coarse_only")
    if threshold is not None and (coarse or type(threshold) not in (int, float) or not 0 < threshold < 1):
        raise HTTPException(status_code=400, detail="Invalid reranking threshold")
    retriever = app.state.retriever
    if payload.get("pool_sha256") != retriever.info["pool_sha256"]:
        raise HTTPException(status_code=409, detail="Hotword pool changed")
    with _lock:
        indices = retriever.retrieve(wav, top_k, threshold, coarse)
    return {"indices": indices, **retriever.info}


def embed_short(payload: dict = Body(...)):
    _require_embedder()
    wav = _decode_pcm(payload)
    if len(wav) > 2 * SAMPLE_RATE:
        with _lock:
            vec = _graph.encode(wav)
    else:
        try:
            vec = app.state.short.submit(wav)
        except (queue.Full, TimeoutError) as error:
            raise HTTPException(status_code=503, detail="audio batch unavailable") from error
    return {"dim": int(vec.shape[0]), "embedding_f32_base64": _b64(vec)}


@app.post("/embed/texts")
def embed_texts(payload: dict = Body(...)):
    emb = _require_embedder()
    texts = _texts(payload)
    with _lock:
        mat = (_text.encode(texts) if _text is not None
               else emb.encode_texts(texts, batch_size=app.state.max_texts)).float().numpy()
    return {"dim": int(mat.shape[1]), "count": int(mat.shape[0]), "embeddings_f32_base64": _b64(mat)}


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(model_path: str, adapter_ckpt: str, device: str, compile_model: bool = False,
         cuda_graphs: bool = False, compile_text: bool = False, *, keep_tokens=False) -> None:
    global _embedder, _graph, _text
    import torch
    from rag_asr.gemma_embed import DEFAULT_TEXT_PROMPT, GemmaEmbedder

    emb = GemmaEmbedder(model_path, device=device, adapter_ckpt=adapter_ckpt)
    if compile_model:
        # Fuses kernels: per-request time is launch-bound (~4,600 kernels). 12-08 A800: 3/10/30 s audio
        # 124/108/121 -> 36/59/62 ms, cosine to eager >= 0.999; compiling takes ~4-5 min at start-up.
        emb.model = torch.compile(emb.model, dynamic=True)
        emb.audio_tower.backbone = emb.text_tower.backbone = emb.model
    for sec in (1, 5, 30):  # warm-up (and compile) across lengths
        emb.encode_audios([np.zeros(sec * SAMPLE_RATE, dtype=np.float32)])
    emb.encode_texts(["warm-up"])
    if cuda_graphs:
        from rag_asr.gemma_graph import GraphAudioEncoder

        _graph = GraphAudioEncoder(emb, keep_tokens=keep_tokens)
        rng = np.random.default_rng(0)
        chk = _graph.check_against_processor([(rng.standard_normal(int(s * SAMPLE_RATE)) * 0.05).astype(np.float32)
                                              for s in (0.5, 3.3, 9.7, 29.9)])
        if chk["inputs_match"] != chk["n"] or chk["cos_min"] < 0.999:
            raise RuntimeError(f"CUDA-graph audio path disagrees with the stock path: {chk}")
        if keep_tokens:
            print(f"CUDA graph retrieval check: {chk}", flush=True)
    if compile_text:
        from rag_asr.gemma_text_compiled import CompiledTextEncoder

        _text = CompiledTextEncoder(emb)  # compiles 8 shapes, ~2 min
        chk = _text.check_against_stock(["warm-up", "北京大学", "Humuya River", "สวัสดี", "x" * 40])
        if chk["cos_min"] < 0.99:  # bf16 noise reaches ~0.992 on 100k words
            raise RuntimeError(f"compiled text path disagrees with the stock path: {chk}")
    adapter_sha = _sha256(adapter_ckpt)
    weights = Path(model_path) / "model.safetensors"
    model_sha = _sha256(str(weights)) if weights.is_file() else None
    _info.update(dim=emb.dim, model_path=model_path, adapter_sha256=adapter_sha, text_prompt=DEFAULT_TEXT_PROMPT,
                 model_sha256=model_sha,
                 # Text vectors cached by the caller are valid only for this exact model + adapter.
                 model_fingerprint=f"embeddinggemma-2:{adapter_sha[:16]}:{emb.dim}",
                 audio_path="cuda_graphs" if cuda_graphs else ("compiled" if compile_model else "eager"),
                 text_path="compiled" if compile_text or compile_model else "eager")
    _embedder = emb


def main(argv: Optional[list[str]] = None) -> None:
    import uvicorn

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-path", default="/workspace/model/embeddinggemma-2")
    ap.add_argument("--adapter-ckpt", required=True)
    ap.add_argument("--reranker", type=Path, help="Opt in to local retrieval with a fitted Gemma reranker")
    ap.add_argument("--rerank-pool", type=Path, help="Fixed pool.txt paired with --reranker")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8120)
    ap.add_argument("--max-audio-sec", type=float, default=30.0)
    ap.add_argument("--max-texts", type=int, default=512)
    ap.add_argument("--compile", action="store_true", help="torch.compile the backbone (faster, slow start-up)")
    ap.add_argument("--cuda-graphs", action="store_true", help="per-bucket CUDA graphs for /embed/audio (fastest)")
    ap.add_argument("--short-batch", type=int, choices=(4, 8), nargs="?", const=8,
                    help="add /embed/short for concurrent clips up to 2 s with --cuda-graphs (default width 8)")
    ap.add_argument("--compile-text", action="store_true",
                    help="fixed-shape torch.compile for /embed/texts (~4x faster enrollment, ~2 min more start-up)")
    a = ap.parse_args(argv)
    if a.short_batch and not a.cuda_graphs:
        ap.error("--short-batch requires --cuda-graphs")
    if a.compile and a.cuda_graphs:
        ap.error("--compile and --cuda-graphs are exclusive")
    if a.compile and a.compile_text:
        ap.error("--compile already compiles the text path")
    app.state.max_audio_sec, app.state.max_texts = a.max_audio_sec, a.max_texts
    if (a.reranker is None) != (a.rerank_pool is None):
        ap.error("--reranker and --rerank-pool must be supplied together")
    load(a.model_path, a.adapter_ckpt, a.device, a.compile, a.cuda_graphs, a.compile_text,
         keep_tokens=a.reranker is not None)
    if a.reranker:
        from rag_asr.gemma_rerank import LocalRetriever

        app.state.retriever = LocalRetriever(_embedder, _graph, a.reranker.read_bytes(),
                                             a.rerank_pool.read_bytes(), _info)
        app.state.retriever.retrieve(np.zeros(SAMPLE_RATE, dtype=np.float32), 50, 0.05, False)
        _info["retrieval"] = app.state.retriever.info
        app.add_api_route("/retrieve/audio", retrieve_audio, methods=["POST"])
    if a.short_batch:
        from rag_asr.gemma_short_batch import ShortBatch

        candidate = ShortBatch(_graph, _lock, a.short_batch)
        candidate.start()
        app.state.short = candidate
        app.add_api_route("/embed/short", embed_short, methods=["POST"])
        _info["short_batch"] = {"size": candidate.width, "max_seconds": 2, "wait_ms": 0}
    try:
        uvicorn.run(app, host=a.host, port=a.port)
    finally:
        if a.short_batch:
            candidate.close()


if __name__ == "__main__":
    main()
