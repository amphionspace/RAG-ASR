"""Dataset and data utilities for dual-tower retrieval training.

Data format
-----------
Each training sample is derived from a Lhotse *cut* whose supervision
carries ``custom.hotwords`` — a list of rare-word strings that are
considered the ground-truth hotwords for that utterance.

The dataset yields items in the form::

    {
        "id"      : str,
        "audio"   : np.ndarray  shape (num_samples,)  float32, 16 kHz
        "hotwords": list[str]   (may be empty, those items are skipped)
    }

The ``retrieval_collate_fn`` batches those items, extracts WhisperFbank
mel features on-the-fly, and pads everything to the same length.

Usage
-----
>>> from lhotse import CutSet
>>> from lhotse.features import WhisperFbank, WhisperFbankConfig
>>> fbank = WhisperFbank(WhisperFbankConfig(num_filters=128))
>>> dataset = HotwordsRetrievalDataset(cuts)
>>> loader  = DataLoader(dataset, batch_size=16, collate_fn=retrieval_collate_fn_factory(fbank))
"""

from __future__ import annotations

import logging
import random
import re
from typing import Any, Callable, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler

logger = logging.getLogger(__name__)


_RETRIEVAL_LANG_ALIASES = {
    "en": ("en", "english", "eng"),
    "zh": ("zh", "chinese", "cmn", "mandarin", "zho",
           # KeSpeech Mandarin sub-dialects
           "beijing", "ji-lu", "jiang-huai", "jiao-liao", "lan-yin", "northeastern",
           "southwestern", "zhongyuan"),
    "ar": ("ar", "arabic", "ara"),
    "es": ("es", "spanish", "spa"),
    "pt": ("pt", "portuguese", "por"),
    "ru": ("ru", "russian", "rus"),
    "ja": ("ja", "japanese", "jpn"),
    "ko": ("ko", "korean", "kor"),
    "id": ("id", "indonesian", "ind"),
    "th": ("th", "thai", "tha"),
}
_RETRIEVAL_LANG = {alias: code for code, aliases in _RETRIEVAL_LANG_ALIASES.items() for alias in aliases}


def infer_retrieval_lang(language: Optional[str]) -> str:
    """Map Lhotse supervision ``language`` to a retrieval pool key (ISO 639-1, e.g. ``ar``).

    A missing language means Chinese (older Chinese manifests leave it empty).
    Region suffixes are ignored (``pt-BR`` → ``pt``). Any other unknown value
    raises, so a new language can never be trained against another
    language's negatives by accident.
    """
    if not language:
        return "zh"
    lang = language.strip().lower()
    code = _RETRIEVAL_LANG.get(lang) or _RETRIEVAL_LANG.get(re.split(r"[-_]", lang)[0])
    if code:
        return code
    # Legacy prefixes kept for existing en/zh manifests.
    if lang.startswith("en"):
        return "en"
    if lang.startswith("zh") or lang.startswith("cmn"):
        return "zh"
    raise ValueError(f"unsupported supervision language {language!r}")


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class HotwordsRetrievalDataset(Dataset):
    """Lhotse-backed dataset for dual-tower contrastive training.

    Only cuts that have at least one non-empty hotword are retained.

    Parameters
    ----------
    cuts
        A Lhotse ``CutSet`` (in-memory list or lazy).  Cuts must be
        pre-trimmed so that each cut spans exactly one supervision.
    min_hotwords : int
        Minimum number of hotwords required; cuts with fewer are discarded.
    max_duration_s : float or None
        Discard cuts longer than this (seconds).  Avoids OOM on very long
        utterances during training.
    """

    def __init__(
        self,
        cuts,
        min_hotwords: int = 1,
        max_duration_s: Optional[float] = 30.0,
    ):
        super().__init__()
        self._cuts: list = []
        n_skipped = 0
        for cut in cuts:
            sups = list(cut.supervisions)
            if not sups:
                n_skipped += 1
                continue
            custom = getattr(sups[0], "custom", None) or {}
            hotwords = [
                h.strip()
                for h in (custom.get("hotwords") or [])
                if isinstance(h, str) and h.strip()
            ]
            if len(hotwords) < min_hotwords:
                n_skipped += 1
                continue
            if max_duration_s is not None and cut.duration > max_duration_s:
                n_skipped += 1
                continue
            lang = infer_retrieval_lang(getattr(sups[0], "language", None))
            self._cuts.append((cut, hotwords, lang))
        self.lang_counts: dict[str, int] = {}
        for _, _, lang in self._cuts:
            self.lang_counts[lang] = self.lang_counts.get(lang, 0) + 1
        logger.info(
            "HotwordsRetrievalDataset: loaded %d cuts %s, skipped %d "
            "(too short hotword list or over max_duration).",
            len(self._cuts), self.lang_counts, n_skipped,
        )

    def __len__(self) -> int:
        return len(self._cuts)

    @property
    def langs(self) -> list[str]:
        """Retrieval language of each item, in index order."""
        return [lang for _, _, lang in self._cuts]

    def __getitem__(self, idx: int) -> dict:
        cut, hotwords, lang = self._cuts[idx]
        # Load mono audio; CutSet should already be resampled to 16 kHz upstream.
        audio = cut.load_audio()  # (C, T) float32 numpy
        if audio.ndim == 2:
            audio = audio[0]  # take first channel → (T,)
        return {
            "id": cut.id,
            "audio": audio.astype(np.float32),
            "sample_rate": 16000,
            "hotwords": hotwords,
            "lang": lang,
        }


class LanguageBatchSampler(Sampler):
    """Batches that each hold a single language, split across DDP ranks.

    With per-language negatives, every language present in a batch costs one
    more negative-pool encoding per step; single-language batches keep that at
    one. Each language's items are shuffled and cut into full batches, the
    batch order is shuffled with the same seed on every rank, and batch ``i``
    goes to rank ``i % num_replicas``. Incomplete batches are dropped and the
    batch count is cut to a multiple of ``num_replicas``, so all ranks run the
    same number of steps. Languages appear in proportion to their data.
    """

    def __init__(self, langs: list[str], batch_size: int, num_replicas: int = 1, rank: int = 0, seed: int = 0):
        self.langs = list(langs)
        self.batch_size = batch_size
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _batches(self) -> list[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        by_lang: dict[str, list[int]] = {}
        for i, lang in enumerate(self.langs):
            by_lang.setdefault(lang, []).append(i)
        batches = []
        for lang in sorted(by_lang):
            idx = by_lang[lang]
            rng.shuffle(idx)
            batches += [idx[j : j + self.batch_size] for j in range(0, len(idx) - self.batch_size + 1, self.batch_size)]
        rng.shuffle(batches)
        return batches[: len(batches) // self.num_replicas * self.num_replicas]

    def __iter__(self):
        return iter(self._batches()[self.rank :: self.num_replicas])

    def __len__(self) -> int:
        counts: dict[str, int] = {}
        for lang in self.langs:
            counts[lang] = counts.get(lang, 0) + 1
        return sum(n // self.batch_size for n in counts.values()) // self.num_replicas


# ---------------------------------------------------------------------------
# Global rare-word vocabulary helper
# ---------------------------------------------------------------------------

def build_rare_word_vocab(cuts) -> list[str]:
    """Collect the union of all ``custom.hotwords`` across a CutSet.

    Used to build the global negative-sampling pool for training.
    Duplicates and empty strings are removed; ordering is alphabetical
    for reproducibility.
    """
    vocab: set[str] = set()
    for cut in cuts:
        sups = list(cut.supervisions)
        if not sups:
            continue
        custom = getattr(sups[0], "custom", None) or {}
        for h in custom.get("hotwords") or []:
            if isinstance(h, str) and h.strip():
                vocab.add(h.strip())
    return sorted(vocab)


# ---------------------------------------------------------------------------
# Collate function factory
# ---------------------------------------------------------------------------

def retrieval_collate_fn_factory(fbank_extractor) -> Callable[[list[dict]], dict]:
    """Return a collate function that extracts WhisperFbank features.

    Parameters
    ----------
    fbank_extractor
        A ``lhotse.features.WhisperFbank`` instance (or any object with a
        ``.extract(samples, sampling_rate)`` method that returns an
        ``(T, F)`` numpy array).

    Returns
    -------
    A function suitable for passing as ``collate_fn`` to a DataLoader.
    """

    def collate(batch: list[dict]) -> dict:
        ids = [item["id"] for item in batch]
        hotwords_list = [item["hotwords"] for item in batch]
        langs = [item.get("lang", "zh") for item in batch]

        # Extract per-utterance mel features
        feats_list: list[torch.Tensor] = []
        for item in batch:
            feat = fbank_extractor.extract(
                samples=item["audio"],
                sampling_rate=item["sample_rate"],
            )  # (T, F) numpy
            feats_list.append(torch.from_numpy(feat))

        # Pad features to max length in batch
        feature_lens = torch.tensor([f.shape[0] for f in feats_list], dtype=torch.long)
        max_t = int(feature_lens.max().item())
        n_feats = feats_list[0].shape[1]
        features = torch.zeros(len(feats_list), max_t, n_feats, dtype=torch.float32)
        for i, f in enumerate(feats_list):
            features[i, : f.shape[0], :] = f

        return {
            "ids": ids,
            "features": features,          # (B, T_max, F)
            "feature_lens": feature_lens,  # (B,)
            "hotwords": hotwords_list,     # list[list[str]]
            "langs": langs,                # list[str]  infer_retrieval_lang codes
        }

    return collate


# ---------------------------------------------------------------------------
# Tokenise a flat list of words for the text tower
# ---------------------------------------------------------------------------

def tokenise_words(
    words: list[str],
    tokenizer,
    max_length: int = 32,
    device: torch.device = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokenise ``words`` for the text tower.

    Returns
    -------
    input_ids : ``(N, L)`` long
    attention_mask : ``(N, L)`` float
    """
    enc = tokenizer(
        words,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"].float()
    if device is not None:
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
    return input_ids, attention_mask
