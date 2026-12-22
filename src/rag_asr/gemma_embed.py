"""Audio/text hotword embeddings from EmbeddingGemma 2 (no AuT encoder).

EmbeddingGemma 2 maps audio and text into one shared space, so hotword
retrieval is a cosine top-K between an utterance embedding and hotword text
embeddings. The zero-shot path mirrors the model's sentence-transformers
pipeline: transformer ``last_hidden_state`` → mean pooling over all valid
tokens (prompt included) → optional Matryoshka truncation → L2 normalisation.

The trained path adds, per tower, a residual MLP adapter on the token states
plus an attention pool (``GemmaAudioTower`` / ``GemmaTextTower``). Both start
as the identity and a plain mean, so an untrained tower reproduces the
zero-shot embedding. Gemma stays frozen, except that ``finetune_audio`` also
trains the audio encoder and its projection into the language model; the
language model and therefore every hotword text embedding stay fixed.

Requires transformers with ``embedding_gemma2`` support (>= 5.19) plus Pillow
and torchvision for the processor. Runs in bfloat16 on CUDA and float32 on
CPU; float16 overflows for this model and silently yields NaN embeddings.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rag_asr.dual_tower import AttentionPool, MLPAdapter

# sentence-transformers "Document" prompt: hotwords are the corpus side.
# Audio inputs take no prefix.
DEFAULT_TEXT_PROMPT = "title: none | text: "
SAMPLE_RATE = 16000
HIDDEN_SCALE = 64.0


def is_gemma_checkpoint(model_path: str) -> bool:
    import json
    from pathlib import Path

    config = Path(model_path) / "config.json"
    return config.is_file() and json.loads(config.read_text()).get("model_type") == "embedding_gemma2"


def load_gemma(model_path: str, device: torch.device):
    """Load the frozen model (audio + text only) and its processor."""
    from transformers import AutoConfig, AutoModel, AutoProcessor

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    config = AutoConfig.from_pretrained(model_path)
    config.vision_config = None  # audio + text only
    model = AutoModel.from_pretrained(model_path, config=config, dtype=dtype).to(device).eval()
    model.requires_grad_(False)
    processor = AutoProcessor.from_pretrained(model_path)
    # AttentionPool masks by length, which assumes right padding.
    processor.tokenizer.padding_side = "right"
    return model, processor


class _GemmaTower(nn.Module):
    """Frozen Gemma token states → residual MLP adapter → attention pool → L2 norm."""

    def __init__(
        self,
        backbone: nn.Module,
        hidden_dim: int,
        adapter_hidden_dim: Optional[int] = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        # Shared, frozen and in eval mode: kept out of state_dict, .train() and DDP.
        object.__setattr__(self, "backbone", backbone)
        self.embed_dim = hidden_dim
        self.adapter = MLPAdapter(hidden_dim, hidden_dim, adapter_hidden_dim, dropout)
        nn.init.zeros_(self.adapter.net[-1].weight)
        nn.init.zeros_(self.adapter.net[-1].bias)
        self.pool = AttentionPool(hidden_dim)

    finetune = False

    def encode_with_tokens(self, inputs) -> tuple[torch.Tensor, torch.Tensor]:
        if self.finetune:
            # fp32 audio encoder + bf16 language model; gradients flow through the frozen LM.
            device_type = inputs["input_ids"].device.type
            with torch.autocast(device_type, dtype=torch.bfloat16, enabled=device_type == "cuda"):
                hidden = self.backbone(**inputs).last_hidden_state.float() / HIDDEN_SCALE
        else:
            with torch.no_grad():
                # Token states have norms of ~300-7000 (about 60 per dim). Bring them to ~1 per
                # dim so the adapter and pool can move them; the output is L2-normalised, so a
                # global scale leaves the zero-shot embedding unchanged.
                hidden = self.backbone(**inputs).last_hidden_state.float() / HIDDEN_SCALE
        hidden = hidden + self.adapter(hidden)
        lengths = inputs["attention_mask"].sum(dim=1).long()
        return F.normalize(self.pool(hidden, lengths), dim=-1), hidden

    def encode(self, inputs) -> torch.Tensor:
        return self.encode_with_tokens(inputs)[0]


class GemmaAudioTower(_GemmaTower):
    def enable_finetune(self) -> None:
        """Train the audio encoder and its projection (kept in fp32) with the adapter."""
        # Registered here so DDP syncs their gradients and checkpoints include them.
        self.audio_encoder = self.backbone.audio_tower.float().requires_grad_(True)
        self.audio_embed = self.backbone.embed_audio.float().requires_grad_(True)
        self.finetune = True

    def backbone_state(self) -> dict:
        return {"audio_encoder": self.audio_encoder.state_dict(), "audio_embed": self.audio_embed.state_dict()}

    def forward(self, inputs, feature_lens=None) -> torch.Tensor:
        """``inputs``: processor output for a batch of waveforms (see ``gemma_collate_fn_factory``)."""
        return self.encode(inputs)


class GemmaTextTower(_GemmaTower):
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.encode({"input_ids": input_ids, "attention_mask": attention_mask.long()})


def build_gemma_towers(
    backbone: nn.Module, adapter_hidden_dim=None, dropout: float = 0.1, finetune_audio: bool = False,
):
    # last_hidden_state comes out of language_model.embedding_projection (512 → 768).
    hidden_dim = backbone.config.get_text_config().embedding_dim
    audio_tower = GemmaAudioTower(backbone, hidden_dim, adapter_hidden_dim, dropout)
    if finetune_audio:
        audio_tower.enable_finetune()
    return audio_tower, GemmaTextTower(backbone, hidden_dim, adapter_hidden_dim, dropout)


def load_audio_backbone(backbone: nn.Module, ckpt: dict) -> None:
    """Load fine-tuned audio encoder weights saved by ``rag_asr.train``, if any."""
    if "audio_encoder" in ckpt:
        backbone.audio_tower.load_state_dict(ckpt["audio_encoder"])
        backbone.embed_audio.load_state_dict(ckpt["audio_embed"])


class PromptTokenizer:
    """Tokenizer for the text tower: adds the document prompt and never truncates.

    Training and evaluation must see the same token ids for a hotword, and the
    callers' ``max_length`` limits were sized for bare words, not prompt + word.
    """

    def __init__(self, tokenizer, prompt: str = DEFAULT_TEXT_PROMPT):
        self.tokenizer = tokenizer
        self.prompt = prompt

    def __call__(self, words, **kwargs):
        kwargs.pop("max_length", None)
        kwargs["truncation"] = False
        return self.tokenizer([self.prompt + w for w in words], **kwargs)


def gemma_collate_fn_factory(processor):
    """Collate ``HotwordsRetrievalDataset`` items into Gemma audio inputs.

    ``features`` is the processor's ``BatchFeature`` (it supports ``.to`` and
    ``pin_memory``), so the training loop treats it like a feature tensor.
    """

    def collate(batch: list[dict]) -> dict:
        inputs = processor(
            audio=[item["audio"] for item in batch],
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding=True,
        )
        return {
            "ids": [item["id"] for item in batch],
            "features": inputs,
            "feature_lens": inputs["attention_mask"].sum(dim=1),
            "hotwords": [item["hotwords"] for item in batch],
            "langs": [item.get("lang", "zh") for item in batch],
        }

    return collate


class GemmaEmbedder:
    """Embed audio and hotwords, zero-shot or through trained towers (``adapter_ckpt``)."""

    def __init__(
        self,
        model_path: str,
        *,
        device: str = "cuda",
        dim: int = 768,
        adapter_ckpt: Optional[str] = None,
    ):
        self.device = torch.device(device)
        self.model, self.processor = load_gemma(model_path, self.device)
        self.dim = dim
        self.audio_tower = self.text_tower = None
        if adapter_ckpt:
            audio_tower, text_tower = build_gemma_towers(self.model)
            ckpt = torch.load(adapter_ckpt, map_location="cpu")
            load_audio_backbone(self.model, ckpt)
            audio_tower.adapter.load_state_dict(ckpt["audio_adapter"])
            audio_tower.pool.load_state_dict(ckpt["audio_pool"])
            text_tower.adapter.load_state_dict(ckpt["text_adapter"])
            text_tower.pool.load_state_dict(ckpt["text_pool"])
            self.audio_tower = audio_tower.to(self.device).eval()
            self.text_tower = text_tower.to(self.device).eval()

    @torch.no_grad()
    def _embed(self, inputs, tower: Optional[_GemmaTower]) -> torch.Tensor:
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        if tower is not None:
            return tower.encode(inputs)
        hidden = self.model(**inputs).last_hidden_state.float()
        mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return F.normalize(pooled[:, : self.dim], dim=-1)

    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        prompt: str = DEFAULT_TEXT_PROMPT,
        batch_size: int = 256,
    ) -> torch.Tensor:
        """Return ``(N, dim)`` L2-normalised text embeddings on CPU."""
        parts = []
        for i in range(0, len(texts), batch_size):
            chunk = [prompt + t for t in texts[i : i + batch_size]]
            inputs = self.processor(text=chunk, return_tensors="pt", padding=True)
            parts.append(self._embed(inputs, self.text_tower).cpu())
        if not parts:
            return torch.empty((0, self.dim))
        return torch.cat(parts)

    def encode_audios(self, wavs: Sequence[np.ndarray]) -> torch.Tensor:
        """Embed 16 kHz mono float32 waveforms; returns ``(B, dim)`` on device."""
        inputs = self.processor(
            audio=list(wavs),
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding=True,
        )
        return self._embed(inputs, self.audio_tower)

    @torch.no_grad()
    def encode_audio_tokens(self, wavs: Sequence[np.ndarray]):
        if self.audio_tower is None:
            raise ValueError("Audio reranking requires a trained Gemma adapter")
        inputs = self.processor(audio=list(wavs), sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True)
        inputs = {name: value.to(self.device) for name, value in inputs.items()}
        pooled, hidden = self.audio_tower.encode_with_tokens(inputs)
        return pooled, hidden, inputs["input_ids"].eq(self.processor.audio_token_id)
