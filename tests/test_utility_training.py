import gzip
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from rag_asr import utility_training as training
from rag_asr.dual_tower import per_positive_infonce_loss
from rag_asr.train import (
    _build_parser,
    _check_training_inputs,
    _load_adapter,
    _save_adapter,
)
from rag_asr.utility_data import VERSION
from rag_asr.utility_dataset import UtilityDataset


def parse(*options):
    args = _build_parser().parse_args(["--base-model-path", "base", "--output-dir", "out", *options])
    _check_training_inputs(args)
    return args


def test_training_inputs_require_a_registered_version_or_paired_manifests():
    assert parse("--supervisions", "sup", "--recordings", "rec").utility_labels is None
    with pytest.raises(ValueError, match="matching"):
        parse("--supervisions", "sup")
    options = ["--utility-labels", "labels@v1", "--utility-teacher", "teacher@v1",
               "--utility-weight", "0.1", "--utility-miss-weight", "2"]
    assert parse(*options).utility_weight == 0.1
    for extra in (["--val-supervisions", "test"], ["--recordings", "rec"], ["--train-vocab", "vocab"]):
        with pytest.raises(ValueError, match="registered"):
            parse(*options, *extra)
    with pytest.raises(ValueError, match="NAME@VERSION"):
        parse(*options, "--utility-teacher", "teacher")
    with pytest.raises(ValueError, match="utility-weight"):
        parse(*options, "--utility-weight", "nan")


def test_a2t_miss_weight_requires_labels_and_active_contrastive_loss():
    options = ["--utility-labels", "labels@v1", "--utility-teacher", "teacher@v1",
               "--utility-weight", "0.1", "--utility-miss-weight", "2"]
    flag = "--utility-a2t-miss-weight"
    assert parse(*options).utility_a2t_miss_weight is None
    assert parse(*options, flag, "1.5").utility_a2t_miss_weight == 1.5
    with pytest.raises(ValueError, match="utility-labels"):
        parse("--supervisions", "sup", "--recordings", "rec", flag, "2")
    for value in ("0.99", "nan", "inf"):
        with pytest.raises(ValueError, match=flag):
            parse(*options, flag, value)
    for extra in (["--loss-w-a2t", "0"], ["--num-negatives", "1"]):
        with pytest.raises(ValueError, match="loss-w-a2t"):
            parse(*options, flag, "2", *extra)


def test_a2t_misses_follow_batch_positives_even_without_near_sounds():
    targets = {
        ("en", "one"): training.align_candidates(["found", "lost"], label()),
        ("zh", "one"): training.align_candidates(["热词", "配对"], {"candidates": [], "missed": ["热词"]}),
        ("en", "two"): training.align_candidates(["lost"], {"candidates": [], "missed": []}),
    }
    batch = dict(ids=["one", "one", "two"], langs=["en", "zh", "en"],
                 hotwords=[["LOST", "found"], ["配对", "热词"], ["lost"]])
    assert training.positive_miss_flags(batch, targets) == [True, False, False, True, False]
    batch["hotwords"][0] = ["found"]
    with pytest.raises(ValueError, match="registered gold"):
        training.positive_miss_flags(batch, targets)


def test_a2t_weights_scale_only_the_selected_positive_gradients():
    audio = torch.eye(2, requires_grad=True)
    positive = torch.tensor([[0., 1.], [1., 0.]], requires_grad=True)
    negative = torch.tensor([[1., 0.]])
    inputs = audio, positive, negative, torch.tensor(1.)
    baseline = per_positive_infonce_loss(*inputs)
    torch.testing.assert_close(per_positive_infonce_loss(*inputs, positive_weights=torch.ones(2)), baseline)
    weights = torch.tensor([2., 1.])
    weighted = per_positive_infonce_loss(*inputs, positive_weights=weights)
    gradients = torch.autograd.grad(baseline, (audio, positive))
    for actual, original in zip(torch.autograd.grad(weighted, (audio, positive)), gradients, strict=True):
        torch.testing.assert_close(actual, original * weights[:, None])
    with pytest.raises(ValueError, match="one weight"):
        per_positive_infonce_loss(*inputs, positive_weights=weights[:, None])


def label():
    return {
        "id": "one", "source": f"common_voice_en@{VERSION}:train", "missed": ["Lost"],
        "candidates": [
            {"word": "Found", "near_sound": True, "u_add": 3.0},
            {"word": "cost", "near_sound": True, "u_add": -1.0},
        ],
    }


def test_padded_ranking_batch_propagates_gradients_to_both_towers():
    aligned = training.align_candidates(["found", "lost"], label())
    assert aligned[0].gold and not aligned[0].missed
    assert aligned[-1] == training.Candidate("lost", True, True, False, None)
    targets = {("en", "one"): aligned, ("zh", "one"): training.align_candidates(
        ["词"], {"missed": [], "candidates": []}
    )}
    batch = {"ids": ["one", "one"], "langs": ["zh", "en"]}
    audio = torch.tensor([[0., 1.], [1., 0.]], requires_grad=True)
    text = torch.tensor([[0., 0.], [0., 1.], [0., -1.], [0., 1.]], requires_grad=True)

    def tokenizer(words, **kwargs):
        assert words == ["词", "Found", "cost", "lost"]
        return {"input_ids": torch.arange(4), "attention_mask": torch.ones(4)}

    loss = training.ranking_batch_loss(batch, targets, audio, lambda ids, mask: text[ids], tokenizer, 1., 2.)
    loss.backward()
    torch.testing.assert_close(audio.grad, torch.tensor([[0., 0.], [0., -1.5]]))
    torch.testing.assert_close(text.grad[:, 0], torch.tensor([0., -0.25, 0.75, -0.5]))


def test_bad_candidates_are_rejected():
    row = label()
    with pytest.raises(ValueError, match="missed gold"):
        training.align_candidates(["found"], row)
    row["candidates"][1]["word"] = "FOUND"
    with pytest.raises(ValueError, match="unique"):
        training.align_candidates(["lost"], row)
    row["candidates"][1]["u_add"] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        training.align_candidates(["lost"], row)


def test_training_join_checks_registration_teacher_and_membership(monkeypatch, tmp_path):
    path = tmp_path / "labels.jsonl.gz"
    artifact = SimpleNamespace(sha256="a" * 64, metadata={"teacher": "teacher@v1"})
    split = SimpleNamespace(artifacts={"utility_labels": ["labels"]}, statistics={"record_count": 1})
    spec = SimpleNamespace(
        key="labels@v1", languages=("en",), provenance={"sources": [f"common_voice_en@{VERSION}"]},
        split=lambda name: split, artifact=lambda name: artifact,
    )
    provenance = SimpleNamespace(declared=True, allowed_uses=["train"])
    contract = SimpleNamespace(provenance_of=Mock(return_value=provenance),
                               resolve_artifact=Mock(return_value=path), verify_artifact_file=Mock())
    monkeypatch.setitem(sys.modules, "audio_data_contract", contract)
    catalog = Mock()
    catalog.get.return_value = spec
    supervision = SimpleNamespace(id="one", language="en", custom={"hotwords": ["found", "lost"]})
    cut = SimpleNamespace(id="one", duration=1., supervisions=[supervision])
    source = UtilityDataset([cut], language="en", split="train")
    loader = Mock(return_value=(source, {"found", "lost", "other"}))
    monkeypatch.setattr(training, "load_training_subset", loader)

    def load(row):
        with gzip.open(path, "wt") as stream:
            stream.write(json.dumps(row) + "\n")
        return training.load_labeled_training(catalog, {}, [spec.key], "teacher@v1", 15.)

    dataset, vocab, targets = load(label())
    loader.assert_called_once_with(catalog, {}, "en", {"one"})
    contract.verify_artifact_file.assert_called_once_with(artifact, path)
    assert len(dataset) == 1 and vocab == {"en": ["found", "lost", "other"]}
    assert set(targets) == {("en", "one")}
    with pytest.raises(ValueError, match="source"):
        load(dict(label(), source=f"common_voice_en@{VERSION}:dev"))
    artifact.metadata["teacher"] = "teacher@v2"
    with pytest.raises(ValueError, match="wrong teacher"):
        load(label())
    provenance.allowed_uses = ["model_selection"]
    with pytest.raises(ValueError, match="provenance"):
        load(label())


def test_sparse_training_join_keeps_unselected_vocabulary(monkeypatch, tmp_path):
    from rag_asr import utility_dataset

    paths = {role: tmp_path / role for role in ("supervisions", "recordings")}
    split = SimpleNamespace(statistics={"record_count": 2})
    spec = SimpleNamespace(key="source@v1", split=lambda name: split)
    manifests = Mock(return_value=(spec, "train", paths))
    monkeypatch.setattr(utility_dataset, "utility_manifests", manifests)
    with gzip.open(paths["supervisions"], "wt") as supervision, gzip.open(paths["recordings"], "wt") as recording:
        for key in ["one", "two"]:
            segment = dict(id=key, start=0, duration=1, recording_id=key, language="en", text=key,
                           custom={"hotwords": [key]})
            audio = dict(id=key, duration=1, num_samples=8000, sampling_rate=8000,
                         sources=[dict(type="file", channels=[0], source=key + ".wav")])
            supervision.write(json.dumps(segment) + "\n")
            recording.write(json.dumps(audio) + "\n")
    dataset, vocabulary = training.load_training_subset({}, {}, "en", {"one"})
    manifests.assert_called_once_with({}, {}, "en", purpose="train")
    assert vocabulary == {"one", "two"}
    assert len(dataset) == 1 and dataset._cuts[0][0].sampling_rate == 16000
    assert dataset._cuts[0][0].supervisions[0].id == "one"
    with pytest.raises(ValueError, match="outside"):
        training.load_training_subset({}, {}, "en", {"test-only"})


def test_frozen_resume_preserves_the_original_audio_encoder(tmp_path):
    def tower():
        return SimpleNamespace(adapter=torch.nn.Linear(2, 2), pool=torch.nn.Linear(2, 1))

    audio, text = tower(), tower()
    audio.backbone = SimpleNamespace(audio_tower=torch.nn.Linear(2, 2), embed_audio=torch.nn.Linear(2, 2))
    original = tmp_path / "original.pt"
    resumed = tmp_path / "resumed.pt"
    _save_adapter(audio, text, 2, original)
    state = torch.load(original, weights_only=True)
    assert "audio_encoder" not in state
    state.update(audio_encoder=torch.nn.Linear(2, 2).state_dict(), audio_embed=torch.nn.Linear(2, 2).state_dict())
    torch.save(state, original)
    _load_adapter(audio, text, original)
    _save_adapter(audio, text, 2, resumed)
    torch.testing.assert_close(torch.load(resumed, weights_only=True), state)
