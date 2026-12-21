"""Join registered training labels to the AF-980 audio and build ranking batches."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

from .dataset import HotwordsRetrievalDataset, tokenise_words
from .hotwords import hotword_dedupe_key, normalize_hotword
from .utility_data import VERSION, rows
from .utility_dataset import load_training_subset
from .utility_loss import utility_ranking_loss


class Candidate(NamedTuple):
    word: str
    gold: bool
    missed: bool
    near_sound: bool
    utility: float | None


def _key(word):
    if not isinstance(word, str) or not word.strip():
        raise ValueError("Expected a nonempty hotword")
    return hotword_dedupe_key(normalize_hotword(word))


def align_candidates(hotwords, row):
    """Take gold from the source supervision, including words missing from retrieval."""
    gold = {_key(word): word for word in hotwords}
    if not isinstance(row["missed"], list) or not isinstance(row["candidates"], list):
        raise TypeError("Expected missed and candidates lists")
    missed = {_key(word) for word in row["missed"]}
    if not missed.issubset(gold) or len(row["candidates"]) > 50:
        raise ValueError("Expected missed gold words and at most 50 retrieved candidates")
    aligned = {}
    for candidate in row["candidates"]:
        key = _key(candidate["word"])
        value = candidate["u_add"]
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
            raise ValueError("Expected a finite utility or null")
        if key in aligned or not isinstance(candidate["near_sound"], bool):
            raise ValueError("Expected unique candidates with boolean near_sound")
        aligned[key] = Candidate(
            normalize_hotword(candidate["word"]), key in gold, key in missed, candidate["near_sound"], value
        )
    for key, word in gold.items():
        aligned.setdefault(key, Candidate(word, True, key in missed, False, None))
    return tuple(aligned.values())


def _read_labels(catalog, roots, ref, teacher):
    from audio_data_contract import (
        provenance_of,
        resolve_artifact,
        verify_artifact_file,
    )

    dataset_id, version = ref.split("@")
    spec = catalog.get(dataset_id, version)
    language, = spec.languages
    source = f"common_voice_{language}@{VERSION}"
    provenance = provenance_of(catalog, dataset_id, version, "train")
    sources = spec.provenance.get("sources", [])
    if (
        spec.key != ref or language not in ("zh", "en") or not provenance.declared
        or set(provenance.allowed_uses) != {"train"} or not isinstance(sources, list) or source not in sources
    ):
        raise ValueError(f"Invalid training label provenance for {ref}")
    split = spec.split("train")
    name, = split.artifacts["utility_labels"]
    artifact = spec.artifact(name)
    if not teacher or not artifact.sha256 or artifact.metadata.get("teacher") != teacher:
        raise ValueError(f"Missing digest or wrong teacher for {ref}")
    path = resolve_artifact(catalog, dataset_id, version, name, roots)
    verify_artifact_file(artifact, path)
    labels = {}
    for row, _ in rows(path):
        key = row["id"]
        if row["source"] != f"{source}:train" or not isinstance(key, str) or not key or key in labels:
            raise ValueError(f"Wrong source or duplicate training ID in {ref}")
        labels[key] = row
    if not labels or len(labels) != split.statistics["record_count"]:
        raise ValueError(f"Unexpected training label count for {ref}")
    return language, labels


def load_labeled_training(catalog, roots, refs, teacher, max_duration_s):
    """Use labeled train rows for ranking and the full train vocabulary for negatives."""
    cuts, vocabularies, targets = [], {}, {}
    for ref in refs:
        language, labels = _read_labels(catalog, roots, ref, teacher)
        if language in vocabularies:
            raise ValueError(f"Duplicate label source for {language}")
        source, vocabulary = load_training_subset(catalog, roots, language, frozenset(labels))
        for cut, hotwords, _ in source._cuts:
            key = cut.supervisions[0].id
            row = labels.pop(key)
            aligned = align_candidates(hotwords, row)
            if hotwords and (max_duration_s is None or cut.duration <= max_duration_s):
                cuts.append(cut if cut.id == key else cut.with_id(key))
                targets[language, key] = aligned
        if labels:
            raise ValueError(f"{len(labels)} label IDs outside {source.source}")
        vocabularies[language] = sorted(vocabulary)
        del source
    dataset = HotwordsRetrievalDataset(cuts, max_duration_s=None)
    if not len(dataset) or set(dataset.lang_counts) != set(vocabularies):
        raise ValueError("Each label source needs usable training rows with gold words")
    return dataset, vocabularies, targets


def positive_miss_flags(batch, targets):
    """Follow the flattened audio-to-text positive order, independent of retrieval rank."""
    flags = []
    for language, identifier, words in zip(batch["langs"], batch["ids"], batch["hotwords"], strict=True):
        aligned = targets[language, identifier]
        gold = {_key(item.word): item.missed for item in aligned if item.gold}
        keys = [_key(word) for word in words]
        if set(keys) != gold.keys():
            raise ValueError("Audio-to-text positives do not match registered gold words")
        flags.extend(gold[key] for key in keys)
    return flags


def ranking_batch_loss(batch, targets, audio, text_tower, tokenizer, scale, miss_weight):
    aligned = [targets[key] for key in zip(batch["langs"], batch["ids"], strict=True)]
    words = list(dict.fromkeys(candidate.word for group in aligned for candidate in group))
    indices = {word: index for index, word in enumerate(words)}
    width = max(map(len, aligned))
    padded = []
    for group in aligned:
        values = [
            (indices[item.word], item.gold, item.missed, item.near_sound,
             item.utility if item.utility is not None else math.nan)
            for item in group
        ]
        padded.append(values + [(0, False, False, False, math.nan)] * (width - len(group)))
    positions, gold, missed, near_sound, utilities = torch.tensor(
        padded, dtype=torch.float32, device=audio.device
    ).unbind(-1)
    ids, mask = tokenise_words(words, tokenizer, device=audio.device)
    embeddings = text_tower(ids, mask)
    logits = scale * (audio.unsqueeze(1) * embeddings[positions.long()]).sum(-1)
    return utility_ranking_loss(
        logits, gold=gold.bool(), missed=missed.bool(), near_sound=near_sound.bool(),
        u_add=utilities, measured=~utilities.isnan(), miss_weight=miss_weight,
    )
