"""Low-latency Gemma audio embedding: log-mel + backbone + adapter replayed as one CUDA graph per length bucket.

A single request is launch-bound (~9,400 small kernels: ~19 ms of GPU work, ~63 ms wall), and the HF processor's CPU
log-mel adds 4-57 ms on a busy host. Here each request is zero-padded to the next bucket length (masks keep padding
out of the result), so every bucket has static shapes and can be captured once at start-up.

Two things in the stock HF forward block capture because they sync with the CPU, and are replaced for fixed-shape,
audio-only inputs:
- merging audio features into the sequence by boolean indexing -> ``torch.where`` at the fixed placeholder offset;
- the "can the attention mask be skipped" check -> answered False during capture (padded inputs always have padding).

The CPU side only does arithmetic (token count, masks) mirroring the processor; ``check_against_processor`` verifies
that. 12-13 A800 idle, v3: p50 16.7 ms / p95 21.6 ms (2-30 s), cosine to the stock path >= 0.9995.
"""
from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .gemma_embed import SAMPLE_RATE, GemmaEmbedder

DEFAULT_BUCKETS_S = (2, 4, 6, 8, 10, 15, 20, 30)
MAX_SAMPLES = 480_000  # processor truncation (30 s)


def _never(*args, **kw):
    return False


@contextmanager
def _no_mask_skip():
    import transformers.masking_utils as mu

    orig = mu._ignore_bidirectional_mask_sdpa
    # One function object: torch.compile guards on its identity (a fresh lambda per call would recompile).
    mu._ignore_bidirectional_mask_sdpa = _never
    try:
        yield
    finally:
        mu._ignore_bidirectional_mask_sdpa = orig


class _Backbone(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, **kw):
        return self.fn(**kw)


class GraphAudioEncoder:
    """``encode(wav) -> (dim,)`` for one 16 kHz float32 waveform, via per-bucket CUDA graphs. Not thread-safe."""

    def __init__(self, emb: GemmaEmbedder, buckets_s: Sequence[float] = DEFAULT_BUCKETS_S, *, keep_tokens=False):
        if emb.audio_tower is None:
            raise ValueError("GraphAudioEncoder needs trained towers (adapter_ckpt)")
        self.emb, self.dev = emb, emb.device
        self.keep_tokens = keep_tokens
        proc, model = emb.processor, emb.model
        fe = proc.feature_extractor
        if fe.preemphasis or fe.dither or fe.input_scale_factor != 1.0 or fe.per_bin_mean is not None \
                or fe.per_bin_stddev is not None:
            raise ValueError("feature extractor settings not supported by the GPU log-mel")
        self.fl, self.hop, self.nfft = fe.frame_length, fe.hop_length, fe.fft_length
        self.win = torch.tensor(fe.window, dtype=torch.float32, device=self.dev)
        self.mel = torch.tensor(fe.mel_filters, dtype=torch.float32, device=self.dev)
        self.mel_floor = float(fe.mel_floor)
        self.pad_id = model.config.text_config.pad_token_id
        self.audio_id = proc.audio_token_id
        t = proc(audio=[np.zeros(SAMPLE_RATE, np.float32)], sampling_rate=SAMPLE_RATE,
                 return_tensors="pt")["input_ids"][0].tolist()
        self.start = t.index(self.audio_id)
        self.prefix, self.suffix = t[:self.start], t[len(t) - t[::-1].index(self.audio_id):]
        self.buckets = sorted(float(b) for b in buckets_s)
        if self.buckets[-1] * SAMPLE_RATE < MAX_SAMPLES:
            raise ValueError("largest bucket must cover 30 s")
        self.shapes = {}
        for b in self.buckets:
            s = self._padded_len(int(b * SAMPLE_RATE))
            self.shapes[b] = (s, len(self.prefix) + self._n_tokens(self._feat_mask(s, s)) + len(self.suffix),
                              self._n_frames(s))
        self.graphs = {b: self._capture(b) for b in self.buckets}

    # ---- CPU arithmetic, mirrors the HF processor
    @staticmethod
    def _padded_len(n):
        return -(-min(n, MAX_SAMPLES) // 128) * 128

    def _n_frames(self, s):
        return (s + self.fl // 2 - (self.fl + 1)) // self.hop + 1

    def _feat_mask(self, n, s):
        ends = np.arange(self._n_frames(s)) * self.hop + self.fl
        return (ends >= self.fl // 2) & (ends < self.fl // 2 + n)

    @staticmethod
    def _n_tokens(fmask):
        m = fmask
        for _ in range(2):
            m = m[::2][:(len(m) + 2 - 3) // 2 + 1]
        return int(m.sum())

    def bucket_of(self, n):
        n = min(n, MAX_SAMPLES)
        return next(b for b in self.buckets if n <= b * SAMPLE_RATE)

    def prepare(self, wav: np.ndarray, b: float) -> dict:
        n = min(len(wav), MAX_SAMPLES)
        S, L, Fr = self.shapes[b]
        fm = self._feat_mask(n, self._padded_len(n))
        seq = self.prefix + [self.audio_id] * self._n_tokens(fm) + self.suffix
        ids = np.full((1, L), self.pad_id, np.int64)
        am = np.zeros((1, L), np.int64)
        ids[0, :len(seq)], am[0, :len(seq)] = seq, 1
        fmask = np.zeros((1, Fr), bool)
        fmask[0, :len(fm)] = fm
        w = np.zeros((1, S), np.float32)
        w[0, :n] = wav[:n]
        return {"wav": w, "input_ids": ids, "attention_mask": am, "input_features_mask": fmask}

    # ---- GPU graph
    def _logmel(self, wav, fmask):
        x = F.pad(wav, (self.fl // 2, 0))
        frames = x.unfold(-1, self.fl + 1, self.hop)[..., :-1] * self.win
        logmel = torch.log(torch.fft.rfft(frames, n=self.nfft, dim=-1).abs() @ self.mel + self.mel_floor)
        return logmel * fmask[..., None]

    def _backbone(self, input_ids, attention_mask, input_features, input_features_mask):
        model = self.emb.model
        audio_mask = input_ids == self.audio_id
        e = model.get_input_embeddings()(torch.where(audio_mask, self.pad_id, input_ids))
        feats = model.get_audio_features(input_features, input_features_mask, return_dict=True).pooler_output
        s, t = self.start, feats.shape[1]
        e = torch.cat([e[:, :s], torch.where(audio_mask[:, s:s + t, None], feats.to(e.dtype), e[:, s:s + t]),
                       e[:, s + t:]], 1)
        out = model.language_model(attention_mask=attention_mask, inputs_embeds=e, return_dict=True)
        return SimpleNamespace(last_hidden_state=out.last_hidden_state)

    def _forward(self, st):
        tower = self.emb.audio_tower
        stock = tower.backbone
        tower.backbone = _Backbone(self._backbone)
        try:
            inputs = {"input_ids": st["input_ids"], "attention_mask": st["attention_mask"],
                      "input_features": self._logmel(st["wav"], st["input_features_mask"]),
                      "input_features_mask": st["input_features_mask"]}
            if self.keep_tokens and st["input_ids"].shape[0] == 1:
                pooled, hidden = tower.encode_with_tokens(inputs)
                return pooled, hidden, st["input_ids"].eq(self.audio_id)
            return tower.encode(inputs)
        finally:
            tower.backbone = stock

    def _capture(self, b, width=1):
        x = self.prepare(np.zeros(int(b * SAMPLE_RATE * 0.5), np.float32), b)
        if width > 1:
            x = {key: np.repeat(value, width, axis=0) for key, value in x.items()}
        st = {k: torch.from_numpy(v).to(self.dev) for k, v in x.items()}
        pinned = {k: torch.from_numpy(v).pin_memory() for k, v in x.items()}
        with _no_mask_skip(), torch.no_grad():
            s = torch.cuda.Stream(self.dev)
            s.wait_stream(torch.cuda.current_stream(self.dev))
            with torch.cuda.stream(s):
                for _ in range(3):
                    self._forward(st)
            torch.cuda.current_stream(self.dev).wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = self._forward(st)
        return g, st, pinned, out

    def capture_short_batch(self, width: int):
        if 2 not in self.shapes or width not in (4, 8):
            raise ValueError("short batches need a 2 s bucket and width 4 or 8")
        with torch.cuda.device(self.dev):
            graph, buffers, pinned, output = self._capture(2, width)

        def encode(waves: Sequence[np.ndarray]) -> np.ndarray:
            if not 1 <= len(waves) <= width or any(len(wave) > 2 * SAMPLE_RATE for wave in waves):
                raise ValueError("invalid short batch")
            inputs = [self.prepare(wave, 2) for wave in waves]
            with torch.cuda.device(self.dev):
                for key, tensor in buffers.items():
                    rows = pinned[key].numpy()
                    for index, prepared in enumerate(inputs):
                        rows[index] = prepared[key][0]
                    rows[len(inputs):] = rows[0]
                    tensor.copy_(pinned[key], non_blocking=True)
                graph.replay()
                return output[:len(inputs)].float().cpu().numpy()

        return encode

    def _replay(self, wav: np.ndarray):
        b = self.bucket_of(len(wav))
        x = self.prepare(np.asarray(wav, np.float32), b)
        g, st, pinned, out = self.graphs[b]
        for k in st:
            pinned[k].numpy()[...] = x[k]
            st[k].copy_(pinned[k], non_blocking=True)
        g.replay()
        return out

    def encode_tokens(self, wav: np.ndarray):
        """Borrow GPU outputs until the next replay. The caller must hold the encoder lock."""
        if not self.keep_tokens:
            raise RuntimeError("Token outputs not enabled during graph capture")
        return self._replay(wav)

    def encode_token_batch(self, waves: Sequence[np.ndarray]):
        """Collect independent single-request replays for offline fitting, padding only after encoding."""
        pooled_rows, hidden_rows, mask_rows = [], [], []
        for wave in waves:
            pooled, hidden, mask = self.encode_tokens(wave)
            pooled_rows.append(pooled[0].clone())
            hidden_rows.append(hidden[0].clone())
            mask_rows.append(mask[0].clone())
            if pooled.is_cuda:
                torch.cuda.current_stream(pooled.device).synchronize()
        return (torch.stack(pooled_rows), torch.nn.utils.rnn.pad_sequence(hidden_rows, batch_first=True),
                torch.nn.utils.rnn.pad_sequence(mask_rows, batch_first=True))

    def encode(self, wav: np.ndarray) -> np.ndarray:
        out = self._replay(wav)
        if self.keep_tokens:
            out = out[0]
        return out[0].float().cpu().numpy()

    def validate(self) -> dict:
        rng = np.random.default_rng(0)
        checks = self.check_against_processor([
            (rng.standard_normal(int(seconds * SAMPLE_RATE)) * 0.05).astype(np.float32)
            for seconds in (0.5, 3.3, 9.7, 29.9)
        ])
        if checks["inputs_match"] != checks["n"] or not checks["cos_min"] >= 0.999:
            raise RuntimeError(f"CUDA-graph audio path disagrees with the stock path: {checks}")
        return checks

    def check_against_processor(self, wavs: Sequence[np.ndarray]) -> dict:
        """Inputs equal to the processor's, GPU log-mel error, and embedding cosine to the stock eager path."""
        proc, ok, err, cos = self.emb.processor, 0, 0.0, []
        bucket_cos, unpadded_cos = [], []
        for sample, wav in enumerate(wavs, start=1):
            p = proc(audio=[wav], sampling_rate=SAMPLE_RATE, return_tensors="pt")
            x = self.prepare(wav, self.bucket_of(len(wav)))
            n, fr = p["input_ids"].shape[1], p["input_features"].shape[1]
            ok += bool((x["input_ids"][0, :n] == p["input_ids"][0].numpy()).all()
                       and x["attention_mask"][0, n:].sum() == 0
                       and (x["input_features_mask"][0, :fr] == p["input_features_mask"][0].numpy()).all())
            with torch.no_grad():
                gm = self._logmel(torch.from_numpy(x["wav"]).to(self.dev),
                                  torch.from_numpy(x["input_features_mask"]).to(self.dev))[0, :fr]
                if self.keep_tokens:
                    pooled, unpadded, mask = self.emb.encode_audio_tokens([wav])
                    graph_pooled, graph_hidden, graph_mask = self.encode_tokens(wav)
                    if not torch.equal(graph_mask[:, :n], mask) or graph_mask[:, n:].any() or not mask.any():
                        raise RuntimeError(f"Inconsistent audio token mask at sample {sample}")
                    padded = {key: torch.from_numpy(value).to(self.dev) for key, value in x.items()}
                    padded["input_features"] = self._logmel(padded.pop("wav"), padded["input_features_mask"])
                    _, hidden = self.emb.audio_tower.encode_with_tokens(padded)
                    actual = graph_hidden[graph_mask]
                    reference = F.cosine_similarity(hidden[graph_mask], actual, dim=-1).mean().item()
                    original = F.cosine_similarity(unpadded[mask], actual, dim=-1).mean().item()
                    if not (reference >= 0.999 and np.isfinite(original)):
                        raise RuntimeError(f"Inconsistent local audio features at sample {sample}: "
                                           f"same bucket={reference}, unpadded={original}")
                    bucket_cos.append(reference)
                    unpadded_cos.append(original)
                    ref = pooled[0].float().cpu().numpy()
                    vector = graph_pooled[0].float().cpu().numpy()
                else:
                    ref = self.emb.encode_audios([wav])[0].float().cpu().numpy()
                    vector = self.encode(wav)
            err = max(err, (gm.cpu() - p["input_features"][0]).abs().max().item())
            with np.errstate(divide="ignore", invalid="ignore"):
                similarity = float(vector @ ref / (np.linalg.norm(vector) * np.linalg.norm(ref)))
            if not np.isfinite(similarity):
                raise RuntimeError(f"Non-finite audio cosine similarity at sample {sample}: {similarity}")
            cos.append(similarity)
        result = {"n": len(wavs), "inputs_match": ok, "logmel_max_abs_err": err, "cos_min": min(cos)}
        if self.keep_tokens:
            result.update(token_bucket_cos_min=min(bucket_cos), token_unpadded_cos_min=min(unpadded_cos))
        return result
