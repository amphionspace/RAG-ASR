"""Load the registered AF-980 sources for labeling or model selection."""

from __future__ import annotations

from .utility_data import VERSION


def load_utility_dataset(catalog, roots, language: str, *, purpose: str):
    """Load a single language with all no-hotword examples retained."""
    splits = {"train": "train", "model_selection": "dev"}
    if language not in ("zh", "en") or purpose not in splits:
        raise ValueError("Expected zh/en and train/model_selection")

    from audio_data_contract import provenance_of, resolve_artifact, verify_artifact_file

    from .dataset import HotwordsRetrievalDataset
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
    result = HotwordsRetrievalDataset(cuts, min_hotwords=0, max_duration_s=None)
    if len(result) != spec.split(split).statistics["record_count"]:
        raise ValueError(f"Unexpected sample count for {spec.key}/{split}")
    return result
