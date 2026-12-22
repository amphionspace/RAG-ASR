import hashlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rag_asr import train_gemma_reranker as training
from rag_asr.gemma_rerank import (
    CANDIDATES, COMPETITIVE_SCHEMA, SCHEMA, GemmaReranker, LocalRetriever, competitor_margin,
    local_features, select, shortlist,
)
from rag_asr.train_gemma_reranker import disjoint_pool, training_batches
from rag_asr.utility_data import digest_ids


POOL = b"first\nsecond\nthird\n"
INFO = {"model_sha256": "a" * 64, "adapter_sha256": "b" * 64, "text_prompt": "title: "}


def artifact():
    return dict(INFO, schema=SCHEMA, candidates=CANDIDATES, pool_sha256=hashlib.sha256(POOL).hexdigest(),
                pool_size=3, weights={key: value.tolist() for key, value in GemmaReranker().state_dict().items()})


def test_competition_is_local_with_ties_and_multiple_winners():
    scores = torch.tensor([[[0.8, 0.1, 0.7], [0.3, 0.7, 0.7], [0.2, 0.2, 0.1]]])
    expected = torch.tensor([[[0.5, -0.6, 0.], [-0.5, 0.5, 0.], [-0.6, -0.5, -0.6]]])
    torch.testing.assert_close(competitor_margin(scores), expected)
    torch.testing.assert_close(competitor_margin(scores[:, :1]), torch.zeros_like(scores[:, :1]))


def test_competitive_artifact_round_trip():
    data = artifact()
    model = GemmaReranker(competitive=True)
    data.update(schema=COMPETITIVE_SCHEMA, weights={key: value.tolist() for key, value in model.state_dict().items()})
    loaded = GemmaReranker.load(json.dumps(data), POOL, INFO)
    assert loaded.competitive
    torch.testing.assert_close(loaded.state_dict(), model.state_dict())
    with pytest.raises(ValueError, match="schema"):
        GemmaReranker.load(json.dumps(dict(data, schema="unexpected")), POOL, INFO)


@pytest.mark.parametrize("competitive", [False, True])
def test_padding_and_prompt_tokens_cannot_affect_rank(competitive):
    model = GemmaReranker(competitive=competitive)
    pooled = torch.tensor([[0.1, 0.2, 0.3]])
    words = torch.eye(3)
    hidden = torch.randn(1, 7, 3)
    mask = torch.ones(1, 7, dtype=torch.bool)
    padded = torch.nn.functional.pad(hidden, (0, 0, 3, 5), value=1000)
    valid = torch.nn.functional.pad(mask, (3, 5))
    indices, logits = model.rank(pooled, hidden, mask, words)
    pad_indices, pad_logits = model.rank(pooled, padded, valid, words)
    torch.testing.assert_close(indices, pad_indices)
    torch.testing.assert_close(logits, pad_logits)
    _, empty = model.rank(pooled, padded, ~torch.ones_like(valid), words)
    assert torch.isneginf(empty).all()


@pytest.mark.parametrize("competitive", [False, True])
def test_bounded_shortlist_and_trainable_local_evidence(competitive):
    model = GemmaReranker(competitive=competitive)
    vocabulary = torch.nn.functional.normalize(torch.randn(110, 8), dim=-1)
    scores, indices = shortlist(torch.randn(2, 8), vocabulary)
    mask = torch.ones(2, 13, dtype=torch.bool)
    local = local_features(torch.randn(2, 13, 8), mask, vocabulary[indices])
    assert local.shape == (2, 100, 13, 3)
    logits = model(scores, local, mask)
    torch.testing.assert_close(model(scores.flip(1), local.flip(1), mask), logits.flip(1))
    logits.sum().backward()
    assert all(parameter.grad.isfinite().all() for parameter in model.parameters())


def test_selection_accepts_zero_or_five_and_skips_low_scores():
    indices = torch.arange(7).expand(2, -1)
    logits = torch.tensor([[-3., 1., 2., -2., 0., 3., 4.], [-1.] * 7])
    result = select(indices, logits, min_probability=0.5)
    assert result.tolist() == [[6, 5, 2, 1, 4, -1, -1], [-1] * 7]
    assert select(indices, logits, top_k=1)[0].item() == 6
    for threshold in (0, 1, float("nan")):
        with pytest.raises(ValueError):
            select(indices, logits, min_probability=threshold)


def test_artifact_bound_to_model_and_pool():
    data = artifact()
    with pytest.raises(ValueError, match="model or pool"):
        GemmaReranker.load(json.dumps(data), POOL[::-1], INFO)
    for field in INFO:
        with pytest.raises(ValueError, match="model or pool"):
            GemmaReranker.load(json.dumps(data), POOL, {**INFO, field: "changed"})
    data["weights"]["attention"][0] = float("nan")
    with pytest.raises(ValueError, match="weights"):
        GemmaReranker.load(json.dumps(data), POOL, INFO)


def test_disjoint_fit_pool_keeps_independent_spelling_and_excludes_private_terms():
    def row(identifier, *words):
        return {"id": identifier, "recording_id": identifier, "custom": {"hotwords": words}}, b""

    source = [row("fit", "Only here", "WORD", "经纬"), row("empty"),
              row("other", " word ", "WoRd", "经纬", "bad,entry", "外部")]
    assert disjoint_pool(iter(source), {"fit", "empty"}) == ["word", "外部", "经纬"]
    with pytest.raises(ValueError, match="training selection"):
        disjoint_pool(source, {"missing"})
    with pytest.raises(ValueError, match="identity"):
        disjoint_pool(source + [source[0]], {"fit"})
    with pytest.raises(ValueError, match="identity"):
        disjoint_pool(source + [({"id": "alias", "recording_id": "fit"}, b"")], {"fit"})


def test_disjoint_training_exports_only_the_complete_serving_pool(tmp_path, monkeypatch):
    words = [f"word{number:03d}" for number in range(CANDIDATES)]
    full = ["private", *words]
    source = "example:train"
    dataset = [{"source": source, "id": "one", "hotwords": ["private", words[0]], "audio": 1},
               {"source": source, "id": "two", "hotwords": [], "audio": 2}]
    selected = [({"id": item["id"], "recording_id": item["id"], "custom": item}, b"") for item in dataset]
    remaining = ({"id": "other", "recording_id": "other", "custom": {"hotwords": words}}, b"")

    def prepare(catalog, roots, language, subset, **kwargs):
        subset.mkdir()
        (subset / "vocab.txt").write_text("\n".join(full) + "\n")
        return {"source": source, "ids_sha256": digest_ids(["one", "two"])}

    contract = Mock()
    contract.load_catalog.return_value.get.return_value.split.return_value.statistics = {
        "record_count": 3, "without_hotwords": 1,
    }
    monkeypatch.setitem(sys.modules, "audio_data_contract", contract)
    monkeypatch.setattr(training, "prepare", prepare)
    monkeypatch.setattr(training, "utility_manifests", Mock(return_value=(None, "train", {"supervisions": "all"})))
    monkeypatch.setattr(training, "rows", lambda path: iter(selected + [remaining] if path == "all" else selected))
    monkeypatch.setattr("rag_asr.train._load_cutset", Mock())
    monkeypatch.setattr("rag_asr.utility_dataset.UtilityDataset", Mock(return_value=dataset))
    embedder = Mock(device="cpu")
    embedder.encode_texts.side_effect = lambda vocabulary: torch.eye(len(vocabulary), CANDIDATES)
    pooled = torch.ones(2, CANDIDATES)
    embedder.encode_audio_tokens.return_value = pooled, pooled[:, None], torch.ones(2, 1, dtype=torch.bool)
    monkeypatch.setattr(training, "GemmaEmbedder", Mock(return_value=embedder))
    for name, constant in [("adapter", "V3_SHA256"), ("model.safetensors", "GEMMA_SHA256")]:
        (tmp_path / name).write_bytes(name.encode())
        monkeypatch.setattr(training, constant, training.file_digest(tmp_path / name))
    output = tmp_path / "result"
    training.train(SimpleNamespace(catalog=None, roots=None, gemma_base=tmp_path, v3_adapter=tmp_path / "adapter",
                                   language="en", samples=2, seed=980, epochs=1, output=output,
                                   disjoint_fit_pool=True, competitive=True))
    embedder.encode_texts.assert_called_once_with(words)
    pool = (output / "pool.txt").read_bytes()
    data = (output / "reranker.json").read_bytes()
    record = json.loads(data)
    assert pool.decode().splitlines() == full
    assert record["fit_pool"]["recordings_with_positive_candidate"] == 1
    fitting = ("\n".join(words) + "\n").encode()
    assert record["fit_pool"]["sha256"] == hashlib.sha256(fitting).hexdigest()
    assert GemmaReranker.load(data, pool, record).competitive
    with pytest.raises(ValueError, match="model or pool"):
        GemmaReranker.load(data, fitting, record)


def test_training_uses_observed_shortlist_and_empty_negatives_only():
    words = [f"word{number}" for number in range(101)]
    items = [{"source": "example:train", "id": "first", "hotwords": ["WORD0", "word100"], "audio": 1},
             {"source": "example:train", "id": "second", "hotwords": [], "audio": 2}]
    report = {"source": "example:train", "ids_sha256": digest_ids(["first", "second"])}
    embedder = Mock(device="cpu")
    embedder.encode_texts.return_value = torch.eye(101)
    pooled = torch.arange(101, 0, -1, dtype=torch.float32).expand(2, -1)
    embedder.encode_audio_tokens.return_value = pooled, pooled[:, None], torch.ones(2, 1, dtype=torch.bool)
    [(scores, local, mask, targets)] = training_batches(embedder, items, words, report)
    assert targets.shape == (2, 100)
    assert torch.nonzero(targets).tolist() == [[0, 0]]
    assert not any(tensor.requires_grad for tensor in (scores, local, mask, targets))
    with pytest.raises(ValueError, match="training selection"):
        training_batches(embedder, items, words, {**report, "source": "example:dev"})
    with pytest.raises(ValueError, match="duplicate ID"):
        training_batches(embedder, [items[0], items[0]], words, report)


@pytest.mark.parametrize("use_graph", [True, False])
def test_one_encoding_per_request_and_cached_texts(use_graph):
    embedder = Mock(device="cpu")
    embedder.encode_texts.return_value = torch.eye(3)
    graph = Mock() if use_graph else None
    encoder = graph.encode_tokens if use_graph else embedder.encode_audio_tokens
    encoder.return_value = torch.tensor([[0.2, 0.1, 0.3]]), torch.eye(3)[None], torch.ones(1, 3, dtype=torch.bool)
    retriever = LocalRetriever(embedder, graph, json.dumps(artifact()).encode(), POOL, INFO)
    wav = np.zeros(16000, dtype=np.float32)
    assert retriever.retrieve(wav, 2, None, True) == [2, 0]
    assert len(retriever.retrieve(wav, 2, None, False)) == 2
    assert encoder.call_count == 2
    embedder.encode_texts.assert_called_once()
    embedder.encode_audios.assert_not_called()
    encoder.return_value[-1].fill_(False)
    with pytest.raises(ValueError, match="Invalid audio"):
        retriever.retrieve(wav, 2, 0.5, False)
