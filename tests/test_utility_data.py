import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from rag_asr import utility_data as data
from rag_asr.utility_dataset import UtilityDataset, load_utility_dataset


@pytest.mark.parametrize("language,purpose", [("zh", "test"), ("en", "evaluation"), ("fr", "train")])
def test_utility_reader_rejects_unregistered_selections(language, purpose):
    with pytest.raises(ValueError, match="train/model_selection"):
        load_utility_dataset(None, None, language, purpose=purpose)


def test_label_inputs_use_source_ids_and_only_train_exposes_reference():
    supervision = SimpleNamespace(id="original", language="English", text="A reference.", custom={"hotwords": []})
    cut = SimpleNamespace(
        id="resampled", supervisions=[supervision], load_audio=lambda: np.zeros((1, 16)), duration=0.001
    )
    train = UtilityDataset([cut], language="en", split="train")
    item = train[0]
    assert item["source"] == f"common_voice_en@{data.VERSION}:train"
    assert item["id"] == supervision.id and item["text"] == supervision.text
    assert item["hotwords"] == [] and item["audio"].shape == (16,)
    dev = UtilityDataset([cut], language="en", split="dev")[0]
    assert dev["source"] == f"common_voice_en@{data.VERSION}:dev"
    assert dev["id"] == supervision.id and "text" not in dev
    with pytest.raises(ValueError, match="language"):
        UtilityDataset([cut], language="zh", split="train")
    supervision.text = " "
    with pytest.raises(ValueError, match="Missing reference"):
        train[0]


def test_training_config_uses_only_the_isolated_versions():
    path = Path(__file__).parents[1] / "configs/cv-hotword-utility.yaml"
    config = yaml.safe_load(path.read_text())
    assert config["visibility"] == "restricted"
    assert "evaluation" not in config
    for group, split in (("train", "train"), ("validation", "dev")):
        assert len(config[group]) == 2
        for entry, lang in zip(config[group], ("zh", "en")):
            assert entry["dataset_id"] == f"common_voice_{lang}"
            assert entry["version"] == data.VERSION
            assert entry["split"] == split
            assert entry["task"] == "asr_hotwords"
            assert set(entry) <= {"dataset_id", "version", "split", "task", "label", "display"}


def manifest(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    return path


def supervision(key, speaker, text, passed=None):
    custom = {"hotwords": []}
    if passed is not None:
        custom["clean"] = {"pass": passed}
    return {"id": key, "recording_id": key, "speaker": speaker, "text": text, "duration": 2, "custom": custom}


def recording(key, name=None):
    return {"id": key, "sources": [{"type": "file", "source": f"/audio/{name or key}.mp3"}]}


def test_eval_config_preserves_the_full_clean_test_set():
    config = Path(__file__).parents[1] / "configs/cv-hotword-retrieval.yaml"
    selection = yaml.safe_load(config.read_text())
    assert set(selection) == {"task", "sampling_rate", "evaluation"}
    assert [entry["dataset_id"] for entry in selection["evaluation"]] == [
        f"commonvoice_{lang}_hotwords" for lang in data.ACCEPTANCE
    ]
    for entry in selection["evaluation"]:
        assert entry["version"] == data.SOURCE
        assert entry["split"] == "test"
        assert entry["task"] == "asr_hotwords"
        assert entry["require_clean_pass"] is True
        assert not {"max_samples", "max_duration", "min_duration"}.intersection(entry)


def test_isolation_includes_rejected_tests_and_preserves_empty_hotwords(tmp_path, monkeypatch):
    holdout = data.Holdout()
    test = [supervision("one", "test", "Straße!", True), supervision("two", "other", "故 事", False)]
    files = {
        "test_recordings": manifest(tmp_path / "test_rec.gz", [recording(row["id"]) for row in test]),
        "test_supervisions": manifest(tmp_path / "test_sup.gz", test),
    }
    holdout.add_test("zh", files, (1, data.digest_ids(["one"])))
    monkeypatch.setattr(data, "is_dev", lambda speaker: speaker == "dev")
    examples = [
        supervision("one", "train", "shared id"),
        supervision("speaker", "other", "different sentence"),
        supervision("m2", "dev", "STRASSE"),
        supervision("reject", "train", "故事。"),
        supervision("other-eval", "train", "benchmark"),
        supervision("quality", "train", "low quality", False),
        supervision("repeat", "dev", "ＴＲＡＩＮ"),
        supervision("train", "train", "Train!"),
        supervision("dev", "dev", "Different", True),
    ]
    files["train_supervisions"] = manifest(tmp_path / "sup.gz", examples)
    files["train_recordings"] = manifest(tmp_path / "rec.gz", [recording(row["id"]) for row in examples])
    texts = set()
    assigned, candidates, stats, historical = data.partition(
        "zh", files["train_supervisions"], holdout, {"other-eval"}, texts
    )
    data.finalize(assigned, candidates, stats, texts)
    assert historical == {"m2"}
    assert sum(stats.values()) == 7
    assert {key: split for key, split in assigned.items() if split} == {"train": "train", "dev": "dev"}
    counts = data.write_split_files(files, tmp_path / "out", assigned, holdout, {})
    for split in ("train", "dev"):
        assert counts[split]["no_hotwords"] == 1
        for role in ("recordings", "supervisions"):
            path = tmp_path / "out" / f"{split}_{role}.jsonl.gz"
            assert [row["id"] for row, _ in data.rows(path)] == [split]


def test_fail_closed_on_wrong_version_or_changed_audit(tmp_path):
    audit = tmp_path / "overlap.txt"
    audit.write_bytes(b"source@old:train:sample\n")
    digest = hashlib.sha256(audit.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="namespace"):
        data.read_exclusions(audit, "source", digest)
    audit.write_bytes(b"")
    with pytest.raises(ValueError, match="Unexpected overlap"):
        data.read_exclusions(audit, "source", digest)


def test_audio_alias_between_splits_is_fatal(tmp_path):
    files = {
        "train_recordings": manifest(tmp_path / "rec.gz", [recording("aa"), recording("bb", "aa")]),
        "train_supervisions": manifest(tmp_path / "sup.gz", [
            supervision("aa", "alice", "Train"), supervision("bb", "bob", "Dev"),
        ]),
    }
    with pytest.raises(ValueError, match="Audio file shared"):
        data.write_split_files(files, tmp_path / "out", {"aa": "train", "bb": "dev"}, data.Holdout(), {})
