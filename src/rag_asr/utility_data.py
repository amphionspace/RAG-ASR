"""Prepare AF-980 train/dev manifests using only registered Common Voice training rows."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import tempfile
import unicodedata
from collections import Counter
from contextlib import ExitStack
from pathlib import Path


SOURCE = "hotwords-v1-20260805"
VERSION = "retrieval-v1-20261221"
SOURCE_SHA256 = {
    "commonvoice_zh_hotwords": {
        "train_recordings": "45248c8beb117549796ab441fcb1b5bd4e391811e2c463d4925a6af53e05bd80",
        "train_supervisions": "0de63dac317470a23bf572025249501b594b34ad56d1fc17c8e6071ca734cb0b",
        "test_recordings": "39c4abfcd8b315b3f845fa55a4ff69d112af59217a6ad8c4e1a9b43a27a584d3",
        "test_supervisions": "a96fbecf80d9fa48c7b42736cbce10b8d99d5b52562d47560b41a4fc437c0176",
    },
    "commonvoice_en_hotwords": {
        "train_recordings": "859d664439690a58f1f400611eb5b80c127891388cef7f7170959f3137578471",
        "train_supervisions": "14eec2374d8038ab19a3ec32e15a63296756c474f0e0a53a5669e7671d8022cb",
        "test_recordings": "718d8c12f69434f49ab29f348c842c7dd0f9acc3255ac3502137fa2dde81ddf7",
        "test_supervisions": "14e0d5b151510b8990c3edee947d032b38846cc12cba06ce9d4a31ff3d396a94",
    },
}
ACCEPTANCE = {
    "zh": (10550, "3958f721d054d435e956b39c84a6d37b85b6c6f94fb667658a5a39f6930b9bd2"),
    "en": (16294, "88d1d90fc12b8dc02121c5d982bd033fd114f8904eb44670ab3de6d19294481c"),
}
OVERLAP_SHA256 = {
    "zh": "56f93feff8dac6943006cdb05c8d793163b9edcd3b35fbbe16e94f702ff634d8",
    "en": "067c557d147b91e35ad1194e0a1e2ca64d51400e5fff217fbdf68b092c049d05",
}
M2_EXCLUSIONS = "246da35ad9b7f0c414fcac1d89e6a199fd363818667529b20a24feeffa03398b"


def digest_ids(ids):
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def sentence(text):
    return "".join(char for char in unicodedata.normalize("NFKC", text).casefold() if char.isalnum())


def is_dev(speaker):
    digest = hashlib.sha256(f"AF-980/v1/{speaker}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % 20 == 0


def rows(path):
    with gzip.open(path, "rb") as stream:
        for line in stream:
            yield json.loads(line), line


def utility_manifests(catalog, roots, language, *, purpose):
    splits = {"train": "train", "model_selection": "dev"}
    if language not in ("zh", "en") or purpose not in splits:
        raise ValueError("Expected zh/en and train/model_selection")

    from audio_data_contract import provenance_of, resolve_artifact, verify_artifact_file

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
        paths[role] = path
    return spec, split, paths


def source_files(catalog, roots, dataset):
    from audio_data_contract import resolve_artifact, verify_artifact_file

    spec = catalog.get(dataset, SOURCE)
    files = {}
    for split in ("train", "test"):
        for role in ("recordings", "supervisions"):
            name, = spec.split(split).artifacts[role]
            artifact = spec.artifact(name)
            if artifact.sha256 != SOURCE_SHA256[dataset][f"{split}_{role}"]:
                raise ValueError(f"Expected the AIDC manifest for {dataset}@{SOURCE}/{name}")
            path = resolve_artifact(catalog, dataset, SOURCE, name, roots)
            verify_artifact_file(artifact, path)
            files[f"{split}_{role}"] = path
    return files


def read_exclusions(path, dataset, expected_sha):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha:
        raise ValueError(f"Unexpected overlap list for {dataset}")
    prefix = f"{dataset}@{SOURCE}:train:"
    ids = set()
    for line in data.decode().splitlines():
        if not line.startswith(prefix) or not line[len(prefix):]:
            raise ValueError(f"Wrong record namespace for {dataset}")
        ids.add(line[len(prefix):])
    return ids


def audio_name(recording):
    source, = recording["sources"]
    if source["type"] != "file" or not source["source"]:
        raise ValueError("Expected a single audio file")
    return os.path.basename(source["source"])


class Holdout:
    def __init__(self):
        self.ids = set()
        self.speakers = set()
        self.texts = set()
        self.files = set()
        self.accepted_texts = {}

    def add_test(self, lang, files, expected):
        accepted = set()
        texts = set()
        recorded = set()
        for recording, _ in rows(files["test_recordings"]):
            if recording["id"] in recorded:
                raise ValueError(f"Duplicate {lang} test recording")
            recorded.add(recording["id"])
            self.files.add(audio_name(recording))
        for row, _ in rows(files["test_supervisions"]):
            if row["id"] != row["recording_id"] or row["id"] not in recorded:
                raise ValueError(f"Inconsistent {lang} test manifests")
            recorded.remove(row["id"])
            self.ids.add(row["id"])
            self.speakers.add(row["speaker"])
            text = sentence(row["text"])
            self.texts.add(text)
            if row["custom"]["clean"]["pass"] is True:
                accepted.add(row["id"])
                texts.add(text)
        if recorded or (len(accepted), digest_ids(accepted)) != expected:
            raise ValueError(f"{lang} acceptance membership changed")
        self.accepted_texts[lang] = texts


def partition(lang, path, holdout, exclusions, train_texts):
    assignments = {}
    candidates = {}
    historical = set()
    stats = Counter()
    for row, _ in rows(path):
        key = row["id"]
        if not key or key != row["recording_id"] or key in assignments:
            raise ValueError(f"Expected unique one-to-one {lang} supervision IDs")
        if not row.get("speaker") or not isinstance(row["custom"]["hotwords"], list):
            raise ValueError(f"Missing {lang} speaker or hotword labels")
        text = sentence(row["text"])
        if text and text in holdout.accepted_texts[lang]:
            historical.add(key)
        passed = row["custom"].get("clean", {}).get("pass")
        assignments[key] = None
        if (passed is not True and (lang == "en" or "clean" in row["custom"])) or not text:
            stats["quality"] += 1
        elif key in holdout.ids or row["speaker"] in holdout.speakers:
            stats["test_identity"] += 1
        elif text in holdout.texts:
            stats["test_text"] += 1
        elif key in exclusions:
            stats["other_eval_text"] += 1
        elif is_dev(row["speaker"]):
            candidates[key] = text
        else:
            train_texts.add(text)
            assignments[key] = "train"
    if exclusions.difference(assignments):
        raise ValueError(f"Unknown {lang} exclusion IDs")
    return assignments, candidates, stats, historical


def finalize(assignments, candidates, stats, train_texts):
    for key, text in candidates.items():
        if text in train_texts:
            stats["dev_text_in_train"] += 1
        else:
            assignments[key] = "dev"


def write_split_files(files, output, assignments, holdout, used_audio):
    output.mkdir(parents=True)
    counts = {split: Counter() for split in ("train", "dev")}
    for role in ("supervisions", "recordings"):
        with ExitStack() as stack:
            streams = {}
            for split in counts:
                raw = stack.enter_context((output / f"{split}_{role}.jsonl.gz").open("xb"))
                streams[split] = stack.enter_context(
                    gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=4)
                )
            for row, line in rows(files[f"train_{role}"]):
                key = row["id"]
                split = assignments.pop(key) if role == "recordings" else assignments[key]
                if not split:
                    continue
                if role == "recordings":
                    name = audio_name(row)
                    if name in holdout.files or used_audio.setdefault(name, split) != split:
                        raise ValueError("Audio file shared between splits")
                else:
                    counts[split]["rows"] += 1
                    counts[split]["seconds"] += row["duration"]
                    counts[split]["no_hotwords"] += not row["custom"]["hotwords"]
                streams[split].write(line)
    if assignments or not all(count["rows"] for count in counts.values()):
        raise ValueError("Missing recordings or empty split")
    return counts


def prepare(catalog, roots, overlap, stage):
    holdout = Holdout()
    inputs = {}
    for lang, expected in ACCEPTANCE.items():
        files = source_files(catalog, roots, f"commonvoice_{lang}_hotwords")
        holdout.add_test(lang, files, expected)
        inputs[lang] = files

    train_texts = set()
    partitions = {}
    for lang, files in inputs.items():
        dataset = f"commonvoice_{lang}_hotwords"
        folder = stage / "datasets" / f"common_voice_{lang}" / "versions" / VERSION
        audit = overlap / f"{dataset}@{SOURCE}@train.txt"
        exclusions = read_exclusions(audit, dataset, OVERLAP_SHA256[lang])
        assignments, candidates, stats, historical = partition(
            lang, files["train_supervisions"], holdout, exclusions, train_texts
        )
        if (lang == "zh" and historical) or (lang == "en" and digest_ids(historical) != M2_EXCLUSIONS):
            raise ValueError(f"Unexpected {lang} overlap with M2")
        partitions[lang] = folder, audit, assignments, candidates, stats

    used_audio = {}
    for lang, (folder, audit, assignments, candidates, stats) in partitions.items():
        finalize(assignments, candidates, stats, train_texts)
        counts = write_split_files(inputs[lang], folder, assignments, holdout, used_audio)
        shutil.copyfile(audit, folder / "source_overlap.txt")
        report = {"splits": counts, "removed": stats, "acceptance": ACCEPTANCE[lang]}
        report["files"] = {
            path.name: {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for path in sorted(folder.iterdir())
        }
        (folder / "qc.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(lang, json.dumps(report, sort_keys=True), flush=True)


def main():
    from audio_data_contract import load_catalog, load_roots

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--roots", type=Path, required=True)
    parser.add_argument("--overlap", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be a new directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "staging"
        prepare(load_catalog(args.catalog), load_roots(args.roots), args.overlap, stage)
        stage.rename(args.output)


if __name__ == "__main__":
    main()
