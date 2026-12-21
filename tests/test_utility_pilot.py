import json

import pytest
import torch

from rag_asr.utility_data import VERSION, digest_ids
from rag_asr.utility_negatives import mine_candidates, phonetic_neighbors
from rag_asr.utility_pilot import align_drafts, sample_train, training_top50


def sample(identifier, words):
    row = {"id": identifier, "recording_id": identifier, "text": "the coast", "custom": {"hotwords": words}}
    return row, json.dumps(row).encode()


def test_reservoir_strata_and_vocabulary_are_reproducible():
    examples = [sample(str(index), [f"word{index}"] if index % 2 else []) for index in range(100)]
    result = sample_train(examples, positive=4, empty=2, seed=980)
    assert result == sample_train(iter(examples), positive=4, empty=2, seed=980)
    selected, vocab, counts = result
    assert len(selected) == 6 and sum(int(key) % 2 for key in selected) == 4
    assert len(vocab) == 50 and counts == {True: 50, False: 50}
    with pytest.raises(ValueError, match="Insufficient"):
        sample_train(examples, positive=51, empty=2, seed=980)


def test_draft_join_requires_matching_train_and_disabled_prompts():
    source = f"common_voice_en@{VERSION}:train"
    report = {"source": source, "positive": 1, "empty": 0, "ids_sha256": digest_ids(["one"])}
    record = {"id": "one", "ref": "the coast", "hyp": "the cost"}
    result = {"flags": {"no_enrollment": True, "no_language": True, "no_hotwords": True},
              "task": "asr", "failed": 0, "total": 1, "records": [record]}

    def align():
        return align_drafts([sample("one", ["the", "coast"])], report, result, "en",
                            lambda word, text, language: word in text.split())

    assert align() == [{"id": "one", "source": source, "missed": ["coast"]}]
    for invalid in ([record, record], [], [dict(record, error="timeout")],
                    [dict(record, ref="other")], [dict(record, id="two")]):
        result["records"] = invalid
        with pytest.raises(ValueError):
            align()
    result["records"] = [record]
    result["flags"]["no_hotwords"] = False
    with pytest.raises(ValueError, match="unprompted"):
        align()
    result["flags"]["no_hotwords"] = True
    report["source"] = source.replace(":train", ":dev")
    with pytest.raises(ValueError, match="unprompted"):
        align()


def test_phonetic_mining_excludes_present_words_and_unknown_pronunciations(monkeypatch):
    phones = {"coast": tuple("KOST"), "Coast": tuple("KOST"), "cost": tuple("KAST"),
              "host": tuple("HOST"), "other": ()}
    neighbors = phonetic_neighbors({"coast"}, list(phones), phones.get, 4)
    assert neighbors["coast"] == {"cost", "host"}
    monkeypatch.setattr("rag_asr.utility_negatives.pronunciation", lambda language: phones.get)
    examples = [sample("one", ["coast"])[0], sample("two", [])[0]]
    examples[0]["text"] = "the host on the coast"
    candidates = list(mine_candidates(examples, list(phones), "en", lambda word, text, lang: word in text, 980))
    assert candidates == [{"id": "one", "near": ["cost"], "controls": ["other"]},
                          {"id": "two", "near": [], "controls": []}]


def test_ranked_mining_stays_within_each_list_and_balances_in_order(monkeypatch):
    phones = {word: tuple(word) for word in ("coast", "toast", "boast", "roast", "moast")}
    monkeypatch.setattr("rag_asr.utility_negatives.pronunciation", lambda language: lambda word: phones.get(word, ()))
    examples = [sample(identifier, ["coast"])[0] for identifier in ("one", "two", "three")]
    examples[0]["text"] = "the roast on the coast"
    examples.append(sample("four", [])[0])
    ranked = {"one": ["roast", "Coast", "zulu", "toast", "alpha", "boast", "moast"],
              "two": ["toast", "boast"], "three": ["zulu", "alpha"], "four": ["toast", "zulu"]}
    result = list(mine_candidates(examples, list(phones), "en", lambda word, text, lang: word in text.split(),
                                  980, ranked=ranked))
    assert result[0] == {"id": "one", "near": ["toast", "boast"], "controls": ["zulu", "alpha"]}
    assert result[1:] == [{"id": identifier, "near": [], "controls": []} for identifier in ("two", "three", "four")]


class ToyEmbedder:
    device = "cpu"

    def encode_texts(self, vocabulary):
        return torch.arange(len(vocabulary), dtype=torch.float32).reshape(-1, 1)

    def encode_audios(self, waveforms):
        return torch.tensor(waveforms, dtype=torch.float32).reshape(-1, 1)


def test_training_top50_keeps_rank_and_audio_identity_across_batches():
    source = f"common_voice_en@{VERSION}:train"
    dataset = [{"id": str(index), "source": source, "audio": (-1) ** index} for index in range(17)]
    report = {"source": source, "ids_sha256": digest_ids(item["id"] for item in dataset)}
    vocabulary = [str(index) for index in range(73)]
    ranked = training_top50(ToyEmbedder(), dataset, vocabulary, report)
    assert ranked["0"] == ranked["16"] == vocabulary[::-1][:50]
    assert ranked["1"] == vocabulary[:50]
    for invalid in (dataset[:-1], dataset + dataset[:1], [dict(dataset[0], source="other")],
                    [dict(dataset[0], audio=float("nan"))]):
        with pytest.raises(ValueError):
            training_top50(ToyEmbedder(), invalid, vocabulary, report)
    with pytest.raises(ValueError, match="training selection"):
        training_top50(ToyEmbedder(), dataset, vocabulary, dict(report, source=source.replace(":train", ":dev")))
