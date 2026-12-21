"""Prepare a reproducible, train-only teacher pilot from the AF-980 catalog."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import tempfile
from pathlib import Path

from .hotwords import hotword_dedupe_key, normalize_hotword
from .utility_data import VERSION, digest_ids, rows, utility_manifests


def sample_train(supervisions, *, positive, empty, seed):
    if positive < 1 or empty < 0:
        raise ValueError("Expected positive > 0 and empty >= 0")
    sizes = {True: positive, False: empty}
    counts = {True: 0, False: 0}
    samples = {True: [], False: []}
    vocab = {}
    generator = random.Random(seed)
    for row, line in supervisions:
        if row["recording_id"] != row["id"] or not row["text"].strip():
            raise ValueError("Expected one complete reference per training recording")
        words = (row.get("custom") or {}).get("hotwords") or []
        for word in words:
            word = normalize_hotword(word)
            if not word:
                raise ValueError("Empty training hotword")
            vocab.setdefault(hotword_dedupe_key(word), word)
        group = bool(words)
        counts[group] += 1
        if counts[group] <= sizes[group]:
            samples[group].append((row["id"], line))
        elif sizes[group]:
            index = generator.randrange(counts[group])
            if index < sizes[group]:
                samples[group][index] = (row["id"], line)
    selected = dict(samples[True] + samples[False])
    if len(selected) != positive + empty:
        raise ValueError("Insufficient distinct training samples for pilot")
    return selected, sorted(vocab.values()), counts


def align_drafts(supervisions, report, result, language, matches):
    source = f"common_voice_{language}@{VERSION}:train"
    flags = result["flags"]
    if (report["source"] != source or result["task"] != "asr" or result["failed"] != 0
            or flags.get("language_override") or not all(flags.get(key) is True for key in (
                "no_language", "no_hotwords", "no_enrollment"
            ))):
        raise ValueError("Expected successful, unprompted training drafts")
    drafts = {}
    for record in result["records"]:
        if (record["id"] in drafts or record.get("error") or record.get("has_enrollment")
                or not isinstance(record["hyp"], str)):
            raise ValueError("Invalid or duplicate teacher draft")
        drafts[record["id"]] = record
    if (len(drafts) != report["positive"] + report["empty"] or result["total"] != len(drafts)
            or digest_ids(drafts) != report["ids_sha256"]):
        raise ValueError("Teacher IDs differ from training selection")
    output = []
    for supervision, _ in supervisions:
        identifier = supervision["id"]
        draft = drafts.pop(identifier, None)
        if draft is None or draft["ref"] != supervision["text"]:
            raise ValueError("Missing draft or changed training reference")
        words = (supervision.get("custom") or {}).get("hotwords") or []
        missed = [word for word in words if not matches(word, draft["hyp"], language)]
        output.append({"id": identifier, "source": source, "missed": missed})
    if drafts:
        raise ValueError("Unexpected teacher IDs")
    return output


def prepare(catalog, roots, language, destination, *, positive, empty, seed):
    spec, _, paths = utility_manifests(catalog, roots, language, purpose="train")
    split = spec.split("train")
    selected, vocab, counts = sample_train(
        rows(paths["supervisions"]), positive=positive, empty=empty, seed=seed
    )
    if (sum(counts.values()), counts[False]) != (
        split.statistics["record_count"], split.statistics["without_hotwords"]
    ):
        raise ValueError(f"Training statistics changed for {spec.key}")
    recordings = {}
    for recording, line in rows(paths["recordings"]):
        identifier = recording["id"]
        if identifier in selected:
            if identifier in recordings:
                raise ValueError("Duplicate training recording")
            recordings[identifier] = line
    if recordings.keys() != selected.keys():
        raise ValueError("Missing training recordings")
    destination.mkdir()
    for role, data in (("supervisions", selected), ("recordings", recordings)):
        with gzip.GzipFile(destination / f"{role}.jsonl.gz", "wb", mtime=0) as stream:
            for identifier in sorted(data):
                stream.write(data[identifier])
    (destination / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    report = {
        "source": f"{spec.key}:train", "seed": seed, "positive": positive, "empty": empty,
        "vocabulary": len(vocab), "ids_sha256": digest_ids(selected),
        "artifacts": {role: spec.artifact(f"train_{role}").sha256 for role in paths},
    }
    return report


def main():
    from audio_data_contract import load_catalog, load_roots

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--roots", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--positive", type=int, default=256)
    parser.add_argument("--empty", type=int, default=64)
    parser.add_argument("--seed", type=int, default=980)
    parser.add_argument("--drafts", type=Path, help="Directory of unprompted ae outputs (zh.json, en.json)")
    parser.add_argument("--teacher", help="Model@version of the verified teacher package")
    parser.add_argument("--mine", action="store_true", help="Prepare train-only phonetic candidates and controls")
    args = parser.parse_args()
    if bool(args.drafts) != bool(args.teacher) or (args.teacher and (
            args.teacher.count("@") != 1 or not all(args.teacher.split("@")))):
        parser.error("--drafts and --teacher MODEL@VERSION must be used together")
    if args.output.exists():
        parser.error("output must be a new directory")
    catalog, roots = load_catalog(args.catalog), load_roots(args.roots)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        stage = Path(temporary) / "pilot"
        stage.mkdir()
        for language in ("zh", "en"):
            destination = stage / language
            report = prepare(catalog, roots, language, destination, positive=args.positive,
                             empty=args.empty, seed=args.seed)
            if args.drafts:
                from amphion_eval.legacy.vllm.hotword_recall import hotword_in_text

                raw = (args.drafts / f"{language}.json").read_bytes()
                result = json.loads(raw)
                if result["model"] != args.teacher.split("@")[0]:
                    raise ValueError("Unexpected teacher model")
                labels = align_drafts(rows(destination / "supervisions.jsonl.gz"), report, result,
                                      language, hotword_in_text)
                with gzip.GzipFile(destination / "missed.jsonl.gz", "wb", mtime=0) as stream:
                    for label in labels:
                        stream.write((json.dumps(label, ensure_ascii=False) + "\n").encode())
                report.update(teacher=args.teacher, draft_sha256=hashlib.sha256(raw).hexdigest(),
                              rows_with_misses=sum(bool(label["missed"]) for label in labels))
            if args.mine:
                from amphion_eval.legacy.vllm.hotword_recall import hotword_in_text

                from .utility_negatives import mine_candidates

                vocabulary = (destination / "vocab.txt").read_text(encoding="utf-8").splitlines()
                samples = [row for row, _ in rows(destination / "supervisions.jsonl.gz")]
                candidates = list(mine_candidates(samples, vocabulary, language, hotword_in_text, args.seed))
                with gzip.GzipFile(destination / "candidates.jsonl.gz", "wb", mtime=0) as stream:
                    for item in candidates:
                        stream.write((json.dumps(item, ensure_ascii=False) + "\n").encode())
                report.update(rows_with_neighbors=sum(bool(item["near"]) for item in candidates),
                              near_words=sum(len(item["near"]) for item in candidates))
            (destination / "selection.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(report), flush=True)
        stage.rename(args.output)


if __name__ == "__main__":
    main()
