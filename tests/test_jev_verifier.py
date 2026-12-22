import hashlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")

from rag_asr import train_jev_verifier as training
from rag_asr.gemma_embed import DEFAULT_TEXT_PROMPT
from rag_asr.gemma_rerank import CANDIDATES, VERIFIED_SCHEMA, GemmaReranker, LocalRetriever, span_widths


def test_jev_questions_are_aligned_and_only_contain_audio_and_candidates():
    decide = Mock(return_value={"q2": {"noul": 0.8}, "q1": {"noul": 0.1}})
    audio = object()
    assert training.teacher_targets(decide, audio, ['量"子', "ABC"]) == [0.1, 0.8]
    request, = decide.call_args.args
    assert request == {
        "state": {"audio": [{"id": "audio_0", "role": "input"}]}, "assets": {"audio_0": audio},
        "questions": {
            "q1": {"type": "noul", "instructions": 'Does a speaker in audio_0 say the exact word or phrase "量\\"子"?'},
            "q2": {"type": "noul", "instructions": 'Does a speaker in audio_0 say the exact word or phrase "ABC"?'},
        },
    }
    with pytest.raises(ValueError, match="candidate"):
        training.teacher_targets(decide, audio, ["<|reserved|>"])
    decide.assert_called_once()


@pytest.mark.parametrize("answers", [None, {}, {"q1": {}}, {"q1": None}, {"q2": {"noul": 0.5}},
                                     {"q1": {"noul": float("nan")}},
                                     {"q1": {"noul": 1.01}}, {"q1": {"noul": True}}])
def test_jev_rejects_incomplete_or_invalid_answers(answers):
    with pytest.raises(ValueError):
        training.teacher_targets(Mock(return_value=answers), object(), ["word"])


def test_teacher_rejects_unpinned_files_before_loading(tmp_path, monkeypatch):
    transformers = Mock()
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    manifest = tmp_path / "HF_EXPORT_COMPLETE.json"
    manifest.write_text(json.dumps({"files": [{"file": "modeling.py", "sha256": "a" * 64}]}))
    (tmp_path / "modeling.py").write_text("changed")
    with pytest.raises(ValueError, match="export"):
        training.load_teacher(tmp_path, tmp_path / "verified")
    monkeypatch.setattr(training, "JEV_MANIFEST", training.file_digest(manifest))
    with pytest.raises(ValueError, match="modeling.py"):
        training.load_teacher(tmp_path, tmp_path / "verified")
    transformers.pipeline.assert_not_called()


def test_teacher_loader_only_sees_manifest_files(tmp_path, monkeypatch):
    transformers = Mock()
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    source = tmp_path / "export"
    source.mkdir()
    (source / "model.safetensors").write_bytes(b"stale single-file checkpoint")
    shard = source / "part-00001.safetensors"
    shard.write_bytes(b"expected shard")
    manifest = source / "HF_EXPORT_COMPLETE.json"
    manifest.write_text(json.dumps({"files": [{"file": shard.name, "sha256": training.file_digest(shard)}]}))
    monkeypatch.setattr(training, "JEV_MANIFEST", training.file_digest(manifest))
    verified = tmp_path / "verified"
    training.load_teacher(source, verified)
    assert transformers.pipeline.call_args.kwargs["model"] == str(verified.resolve())
    assert [path.resolve() for path in verified.iterdir()] == [shard.resolve()]


def test_verifier_reconstructs_only_the_original_disjoint_training_pool(tmp_path, monkeypatch):
    args = SimpleNamespace(catalog=None, roots=None, language="zh", samples=1, selection_seed=980)
    report = dict(source=f"common_voice_zh@{training.VERSION}:train", positive=1, empty=1, seed=980,
                  ids_sha256=training.digest_ids(["one", "two"]))
    record = dict(schema=training.SPAN_SCHEMA, training=report, fit_audio={"encoder": "cuda_graph"},
                  fit_pool=dict(source="train_excluding_fit_recordings", size=1,
                                sha256=hashlib.sha256(b"other\n").hexdigest()))
    dataset = [{"id": "one"}, {"id": "two"}]
    subset = [(dict(item, recording_id=item["id"], custom={"hotwords": ["private"]}), b"") for item in dataset]
    remaining = ({"id": "three", "recording_id": "three", "custom": {"hotwords": ["other"]}}, b"")
    monkeypatch.setitem(sys.modules, "audio_data_contract", Mock())
    monkeypatch.setattr(training, "prepare", Mock(return_value=report))
    monkeypatch.setattr(training, "utility_manifests", Mock(return_value=(None, "train", {"supervisions": "all"})))
    monkeypatch.setattr(training, "rows", lambda path: iter(subset + [remaining] if path == "all" else subset))
    monkeypatch.setattr("rag_asr.train._load_cutset", Mock())
    monkeypatch.setattr("rag_asr.utility_dataset.UtilityDataset", Mock(return_value=dataset))
    selected, words = training.training_selection(args, record, tmp_path)
    assert len(selected) == 1 and selected[0] in dataset
    assert words == ["other"]
    with pytest.raises(ValueError, match="vocabulary"):
        training.training_selection(args, dict(record, fit_pool=dict(record["fit_pool"], size=2)), tmp_path)
    subset.pop()
    with pytest.raises(ValueError, match="recording IDs"):
        training.training_selection(args, record, tmp_path)
    del record["fit_audio"]
    with pytest.raises(ValueError, match="registered span"):
        training.training_selection(args, record, tmp_path)


def test_verifier_training_reuses_the_ranked_evidence_and_only_training_audio():
    words = [f"word{index}" for index in range(CANDIDATES)]
    embedder = Mock(device="cpu")
    vocabulary = torch.eye(CANDIDATES)
    embedder.encode_texts.return_value = vocabulary
    graph = Mock()
    pooled = torch.linspace(0, 1, CANDIDATES)[None]
    hidden = torch.randn(1, 12, CANDIDATES)
    mask = torch.ones(1, 12, dtype=torch.bool)
    graph.encode_tokens.return_value = pooled, hidden, mask
    base = GemmaReranker(length_aware=True)
    evidence = []
    handle = base.classifier.register_forward_pre_hook(lambda module, inputs: evidence.append(inputs[0]))
    indices, logits = base.rank(pooled, hidden, mask, vocabulary, span_widths(words, "cpu"))
    handle.remove()
    order = logits[0].topk(3).indices
    expected = [words[index] for index in indices[0, order]]
    item = {"audio": object(), "source": "cv:train", "hotwords": [expected[1]]}
    features, labels, candidates = training.verifier_examples([item], "cv:train", base, embedder, graph, words, 3)
    assert candidates == [expected]
    assert labels.tolist() == [[0., 1., 0.]]
    torch.testing.assert_close(features[0], evidence[0][0, order])
    assert not features.requires_grad
    with pytest.raises(ValueError, match="training audio"):
        training.verifier_examples([dict(item, source="cv:dev")], "cv:dev", base, embedder, graph, words, 3)
    graph.encode_tokens.assert_called_once_with(item["audio"])


def test_full_shortlist_keeps_teacher_prefix_and_every_candidate_once_even_on_ties():
    words = [f"word{index}" for index in range(CANDIDATES + 1)]
    embedder = Mock(device="cpu")
    embedder.encode_texts.return_value = torch.eye(len(words))
    graph = Mock()
    pooled = torch.linspace(0, 1, len(words))[None]
    graph.encode_tokens.return_value = pooled, torch.ones(1, 5, len(words)), torch.ones(1, 5, dtype=torch.bool)
    base = GemmaReranker(length_aware=True)
    with torch.no_grad():
        base.classifier[-1].weight.zero_()
    item = dict(audio=object(), source="cv:train", hotwords=[])
    arguments = ("cv:train", base, embedder, graph, words, 3)
    prefix, _, questions = training.verifier_examples([item], *arguments)
    tail_word = next(word for word in words[1:] if word not in questions[0])
    positives = [words[0], questions[0][1], tail_word]
    features, labels, candidates = training.verifier_examples(
        [dict(item, hotwords=positives), item], *arguments, full_shortlist=True,
    )
    assert candidates == questions * 2
    torch.testing.assert_close(features[:, :3], prefix.expand(2, -1, -1))
    torch.testing.assert_close(features[0], features[1])
    positions = (features[0, :, 0] * CANDIDATES / 10).round().long().tolist()
    assert sorted(positions) == list(range(1, len(words)))
    assert labels[0].tolist() == [float(words[position] in positives) for position in positions]
    assert labels[0, 3:].sum() == 1
    assert not labels[1].any()
    assert graph.encode_tokens.call_count == 3


def test_full_shortlist_learns_from_positives_outside_an_empty_teacher_prefix():
    base = GemmaReranker(length_aware=True)
    features = torch.zeros(2, CANDIDATES, 19)
    features[0, -1, 0] = 0.01
    features[0, -2, 0] = -0.01
    labels = torch.zeros(2, CANDIDATES)
    labels[0, -1] = 1
    targets = labels[:, :3]
    first = training.fit_verifier(base, features, targets, 980, 2, shortlist_labels=labels)
    second = training.fit_verifier(base, features, targets, 980, 2, shortlist_labels=labels.roll(-1, dims=1))
    assert not torch.equal(first.verifier[0].weight, second.verifier[0].weight)
    for invalid in (labels[:, :-1], labels * 0.5, torch.zeros_like(labels)):
        with pytest.raises(ValueError, match="binary shortlists"):
            training.fit_verifier(base, features, targets, 980, 2, shortlist_labels=invalid)
    with pytest.raises(ValueError, match="all features"):
        training.fit_verifier(base, features, targets, 980, 2)


def test_shared_verification_preserves_base_and_combines_probabilities_stably():
    base = GemmaReranker(length_aware=True)
    scores = torch.randn(3, 4)
    inputs = (scores, torch.randn(3, 4, 5, 3), torch.ones(3, 5, dtype=torch.bool), torch.randn(3, 4, 4))
    features = base.evidence_features(*inputs).detach()
    labels = torch.eye(3, 4)
    model = training.fit_verifier(base, features, labels, seed=980, epochs=3)
    soft = training.fit_verifier(base, features, labels.clamp_min(0.3), seed=980, epochs=3)
    for name, value in base.state_dict().items():
        assert torch.equal(model.state_dict()[name], value)
        assert torch.equal(soft.state_dict()[name], value)
    assert not torch.equal(model(*inputs), soft(*inputs))
    expected = base(*inputs).sigmoid() * model.verifier(features).squeeze(-1).sigmoid()
    torch.testing.assert_close(model(*inputs).sigmoid(), expected)
    with torch.no_grad():
        model.verifier[-1].bias.fill_(1000)
        model.classifier[-1].bias.fill_(1000)
    assert torch.isfinite(model(*inputs)).all()
    with torch.no_grad():
        model.verifier[-1].bias.fill_(-1000)
    assert torch.isfinite(model(*inputs)).all()
    assert (model(*inputs) < -900).all()


@pytest.mark.parametrize("full_shortlist", [False, True])
def test_verifier_export_protects_positives_and_serves_without_teacher(tmp_path, monkeypatch, full_shortlist):
    base = GemmaReranker(length_aware=True)
    graph = Mock(keep_tokens=True, buckets=[2, 30])
    embedder = Mock(device="cpu")
    words = [f"word{index}" for index in range(CANDIDATES)]
    pool = tmp_path / "pool.txt"
    pool.write_text("\n".join(words) + "\n")
    reranker = tmp_path / "base.json"
    for name, constant in [("adapter", "V3_SHA256"), ("model.safetensors", "GEMMA_SHA256")]:
        (tmp_path / name).write_bytes(name.encode())
        monkeypatch.setattr(training, constant, training.file_digest(tmp_path / name))
    info = dict(model_sha256=training.GEMMA_SHA256, adapter_sha256=training.V3_SHA256, text_prompt=DEFAULT_TEXT_PROMPT)
    record = dict(info, pool_sha256=training.file_digest(pool), pool_size=len(words), candidates=CANDIDATES,
                  schema=base.schema, training={"source": "cv:train"},
                  fit_audio={"encoder": "cuda_graph", "buckets_s": graph.buckets},
                  weights={name: parameter.tolist() for name, parameter in base.state_dict().items()})
    reranker.write_text(json.dumps(record))
    items = [{"id": "one", "audio": object()}, {"id": "two", "audio": object()}]
    monkeypatch.setattr(training, "training_selection", Mock(return_value=(items, words)))
    monkeypatch.setattr(training, "GemmaEmbedder", Mock(return_value=embedder))
    monkeypatch.setattr(training, "GraphAudioEncoder", Mock(return_value=graph))
    count = CANDIDATES if full_shortlist else 2
    features = torch.randn(2, count, 19)
    labels = torch.eye(2, count)
    if full_shortlist:
        labels[0, -1] = 1
    monkeypatch.setattr(training, "verifier_examples", Mock(return_value=(features, labels, [words[:2], words[2:4]])))
    decide = Mock(return_value={"q1": {"noul": 0.01}, "q2": {"noul": 0.87}})
    monkeypatch.setattr(training, "load_teacher", Mock(return_value=decide))
    fit = Mock(wraps=training.fit_verifier)
    monkeypatch.setattr(training, "fit_verifier", fit)
    output = tmp_path / "trained"
    training.train(SimpleNamespace(output=output, pool=pool, reranker=reranker, v3_adapter=tmp_path / "adapter",
                                   gemma_base=tmp_path, jev_base=None, samples=2, top_k=2, epochs=2,
                                   selection_seed=980, seeds=[980, 981], full_shortlist=full_shortlist))
    assert decide.call_count == 2
    assert sorted(path.name for path in output.iterdir()) == ["jev-980.json", "jev-981.json", "labels-980.json",
                                                              "labels-981.json"]
    for index, call in enumerate(fit.call_args_list):
        expected = labels[:, :2] if index % 2 == 0 else torch.tensor([[1., 0.87], [0.01, 1.]])
        torch.testing.assert_close(call.args[2], expected)
        assert call.kwargs["shortlist_labels"] is (labels if full_shortlist else None)
    data = (output / "jev-980.json").read_bytes()
    assert json.loads(data)["schema"] == VERIFIED_SCHEMA
    assert json.loads(data)["verifier"]["manifest_sha256"] == training.JEV_MANIFEST
    if full_shortlist:
        assert json.loads(data)["verifier"]["loss"] == "top_k_bce+shortlist_zlpr"
        assert json.loads(data)["verifier"]["shortlist_size"] == CANDIDATES
    else:
        assert "loss" not in json.loads(data)["verifier"]
    assert "teacher" not in json.loads((output / "labels-980.json").read_bytes())["verifier"]
    embedder.encode_texts.return_value = torch.eye(CANDIDATES)
    graph.encode_tokens.return_value = (
        torch.rand(1, CANDIDATES), torch.rand(1, 5, CANDIDATES), torch.ones(1, 5, dtype=torch.bool),
    )
    unpinned = json.loads(data)
    del unpinned["fit_audio"]
    with pytest.raises(ValueError, match="CUDA graph"):
        GemmaReranker.load(json.dumps(unpinned), pool.read_bytes(), info, graph=graph)
    retriever = LocalRetriever(embedder, graph, data, pool.read_bytes(), info)
    assert len(retriever.retrieve(object(), 5, None, False)) == 5
    graph.encode_tokens.assert_called_once()
    assert decide.call_count == 2
