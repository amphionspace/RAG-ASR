"""Load the registered AF-980 sources for labeling or model selection."""

from __future__ import annotations

from .dataset import HotwordsRetrievalDataset
from .utility_data import VERSION


class UtilityDataset(HotwordsRetrievalDataset):
    """Keep source identities stable across trimming and resampling."""

    def __init__(self, cuts, *, language: str, split: str):
        if language not in ("zh", "en") or split not in ("train", "dev"):
            raise ValueError("Expected zh/en and train/dev")
        super().__init__(cuts, min_hotwords=0, max_duration_s=None)
        self.source = f"common_voice_{language}@{VERSION}:{split}"
        self.split = split
        if set(self.lang_counts) != {language}:
            raise ValueError(f"Unexpected language for {self.source}")

    def __getitem__(self, idx: int) -> dict:
        cut, _, _ = self._cuts[idx]
        supervision, = cut.supervisions
        item = super().__getitem__(idx)
        item.update(id=supervision.id, source=self.source)
        if self.split == "train":
            if not supervision.text or not supervision.text.strip():
                raise ValueError(f"Missing reference for {self.source}:{supervision.id}")
            item["text"] = supervision.text
        return item


def load_utility_dataset(catalog, roots, language: str, *, purpose: str):
    """Load a single language with all no-hotword examples retained."""
    splits = {"train": "train", "model_selection": "dev"}
    if language not in ("zh", "en") or purpose not in splits:
        raise ValueError("Expected zh/en and train/model_selection")

    from audio_data_contract import (
        provenance_of,
        resolve_artifact,
        verify_artifact_file,
    )

    from .train import _load_cutset

    dataset = f"common_voice_{language}"
    split = splits[purpose]
    spec = catalog.get(dataset, VERSION)
    provenance = provenance_of(catalog, dataset, VERSION, split)
    if not provenance.declared or set(provenance.allowed_uses) != {purpose}:
        raise ValueError(f"{spec.key}/{split} is not reserved for {purpose}")
    paths = {}
    for role in ("supervisions", "recordings"):
        name, = spec.split(split).artifacts[role]
        artifact = spec.artifact(name)
        if name != f"{split}_{role}" or not artifact.sha256:
            raise ValueError(f"Invalid {role} for {spec.key}/{split}")
        path = resolve_artifact(catalog, dataset, VERSION, name, roots)
        verify_artifact_file(artifact, path)
        paths[role] = [str(path)]

    cuts = _load_cutset(paths["supervisions"], paths["recordings"])
    result = UtilityDataset(cuts, language=language, split=split)
    if len(result) != spec.split(split).statistics["record_count"]:
        raise ValueError(f"Unexpected sample count for {spec.key}/{split}")
    return result
