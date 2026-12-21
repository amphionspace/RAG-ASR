"""Load the registered AF-980 sources for labeling or model selection."""

from __future__ import annotations

from .dataset import HotwordsRetrievalDataset, infer_retrieval_lang
from .utility_data import VERSION, rows, utility_manifests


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
    spec, split, paths = utility_manifests(catalog, roots, language, purpose=purpose)

    from .train import _load_cutset

    cuts = _load_cutset([str(paths["supervisions"])], [str(paths["recordings"])])
    result = UtilityDataset(cuts, language=language, split=split)
    if len(result) != spec.split(split).statistics["record_count"]:
        raise ValueError(f"Unexpected sample count for {spec.key}/{split}")
    return result


def load_training_subset(catalog, roots, language, identifiers):
    """Build cuts only for labeled IDs while retaining the full train vocabulary."""
    from lhotse import CutSet, Recording, RecordingSet, SupervisionSegment, SupervisionSet

    spec, split, paths = utility_manifests(catalog, roots, language, purpose="train")
    expected = spec.split(split).statistics["record_count"]
    vocabulary = set()

    def select(role, parse):
        selected = {}
        count = 0
        for row, _ in rows(paths[role]):
            count += 1
            identifier = row["id"]
            if role == "supervisions":
                if row["recording_id"] != identifier or infer_retrieval_lang(row["language"]) != language:
                    raise ValueError(f"Inconsistent supervision in {spec.key}")
                words = (row.get("custom") or {}).get("hotwords") or []
                vocabulary.update(word.strip() for word in words if isinstance(word, str) and word.strip())
            if identifier in identifiers:
                if identifier in selected:
                    raise ValueError(f"Duplicate {role} ID in {spec.key}")
                selected[identifier] = parse(row)
        if count != expected or selected.keys() != identifiers:
            raise ValueError(f"Unexpected {role} count or label IDs outside {spec.key}/{split}")
        return selected.values()

    supervisions = SupervisionSet.from_segments(select("supervisions", SupervisionSegment.from_dict))
    recordings = RecordingSet.from_recordings(select("recordings", Recording.from_dict))
    cuts = CutSet.from_manifests(recordings=recordings, supervisions=supervisions)
    cuts = cuts.trim_to_supervisions(keep_overlapping=False).resample(16000)
    return UtilityDataset(cuts, language=language, split=split), vocabulary
