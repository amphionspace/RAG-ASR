import hashlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rag_asr import train_gemma_reranker as training
from rag_asr.gemma_graph import GraphAudioEncoder
from rag_asr.gemma_rerank import (
    CANDIDATES, COMPETITIVE_SCHEMA, ORDERED_SCHEMA, SCHEMA, SPAN_SCHEMA, FragmentIndex, GemmaReranker,
    LocalRetriever, competitor_margin,
    local_features, select, shortlist, span_features, span_widths,
)
from rag_asr.train_gemma_reranker import disjoint_pool, training_batches
from rag_asr.utility_data import digest_ids


POOL = b"first\nsecond\nthird\n"
INFO = {"model_sha256": "a" * 64, "adapter_sha256": "b" * 64, "text_prompt": "title: "}


def artifact():
    return dict(INFO, schema=SCHEMA, candidates=CANDIDATES, pool_sha256=hashlib.sha256(POOL).hexdigest(),
                pool_size=3, weights={key: value.tolist() for key, value in GemmaReranker().state_dict().items()})


def test_zlpr_fits_empty_and_multiple_labels_without_cross_recording_competition():
    logits = torch.zeros(3, 4, requires_grad=True)
    targets = torch.tensor([[0, 0, 0, 0], [1, 0, 1, 0], [1, 1, 1, 1]])
    loss = training.zlpr_loss(logits, targets)
    torch.testing.assert_close(loss, torch.tensor([5., 9., 5.]).log().mean())
    loss.backward()
    assert (logits.grad[targets.bool()] < 0).all()
    assert (logits.grad[~targets.bool()] > 0).all()
    extreme = torch.tensor([[1000., -1000., -1000., 1000.]], requires_grad=True)
    hard = training.zlpr_loss(extreme, targets[1:2])
    assert torch.isfinite(hard)
    hard.backward()
    torch.testing.assert_close(extreme.grad, torch.tensor([[0., 0., -1., 1.]]))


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


def test_span_features_require_continuous_audio_and_use_the_rival_in_the_winning_window():
    assert span_widths(["北京", "New York", "A", "long" * 20], "cpu").tolist() == [10, 14, 3, 50]
    scores = torch.tensor([[[1., 0., 0., 0., 0.], [0., .5, .5, .5, 0.]]])
    mask = torch.ones(1, 5, dtype=torch.bool)
    widths = torch.tensor([[3, 3]])
    spans = span_features(scores, mask, widths)
    torch.testing.assert_close(spans[..., 1:], torch.tensor([[[1/3, 1/3 - .2, 0.], [.5, .2, .5]]]))
    short = span_features(scores, mask, widths + 10)
    torch.testing.assert_close(short[..., 1], scores.mean(dim=-1))
    mask[:, 2] = False
    assert not span_features(scores, mask, widths).any()
    assert not span_features(scores, torch.zeros_like(mask), widths).any()


def test_span_features_follow_each_candidate_in_a_mixed_batch():
    scores = torch.randn(2, 4, 14)
    widths = torch.tensor([[3, 7, 10, 50], [8, 3, 15, 4]])
    valid = torch.zeros(2, 14, dtype=torch.bool)
    valid[0, 1:11] = True
    valid[1, 2:6] = True
    actual = span_features(scores, valid, widths)
    torch.testing.assert_close(span_features(scores.flip(1), valid, widths.flip(1)), actual.flip(1))
    for row, positions in enumerate(valid):
        audio = scores[row, :, positions]
        for candidate, width in enumerate(widths[row].tolist()):
            size = min(width, audio.shape[-1])
            means = audio[candidate].unfold(0, size, 1).mean(dim=1)
            start = means.argmax().item()
            others = torch.cat((audio[:candidate], audio[candidate + 1:]))
            lead = audio[candidate] - others.amax(dim=0)
            expected = torch.stack((means.max(), means.max() - audio[candidate].mean(), lead[start:start + size].mean()))
            torch.testing.assert_close(actual[row, candidate, 1:], expected)


def test_order_in_the_winning_span_ignores_the_middle_and_rejects_gaps():
    embedder = Mock(device="cpu")
    embedder.encode_texts.return_value = torch.eye(2)
    index = FragmentIndex(["北京", "京北", "北", "北-北"], embedder)
    embedder.encode_texts.assert_called_once_with(["北", "京"])
    ids = torch.arange(4).expand(2, -1)
    tokens = torch.tensor([[[0., 1.], [1., 0.], [1., 0.], [9., 9.], [0., 1.], [0., 1.], [1., 0.]]])
    tokens = torch.cat((tokens, tokens.flip(1)))
    scores = torch.tensor([0., 1., 1., 1., 1., 1., 0.]).expand(2, 4, -1)
    mask = torch.ones(2, 7, dtype=torch.bool)
    widths = torch.full_like(ids, 5)
    order = tokens, index.lookup(ids)
    spans = span_features(scores, mask, widths, order=order)
    expected = torch.tensor([[1., 1., 2., .1], [0., 0., -2., .1]])
    torch.testing.assert_close(spans[0, :2, 4:], expected)
    torch.testing.assert_close(spans[1, :2, 4:], expected.flip(0))
    assert not spans[:, 2:, 4:].any()
    mask[0, 3] = False
    mask[1, 1:] = False
    short = span_features(scores, mask, widths, order=order)
    assert not short[0].any() and not short[1, :, 4:].any()
    assert torch.isfinite(short).all()


def test_ordered_retriever_reuses_vocabulary_and_audio_encoding():
    embedder = Mock(device="cpu")
    embedder.encode_texts.side_effect = [torch.eye(3), torch.randn(6, 3)]
    graph = Mock()
    graph.encode_tokens.return_value = (torch.tensor([[.1, .4, .2]]), torch.randn(1, 6, 3),
                                        torch.ones(1, 6, dtype=torch.bool))
    model = GemmaReranker(ordered=True)
    data = dict(artifact(), schema=ORDERED_SCHEMA,
                weights={key: value.tolist() for key, value in model.state_dict().items()})
    retriever = LocalRetriever(embedder, graph, json.dumps(data).encode(), POOL, INFO)
    assert retriever.model.ordered and retriever.model.competitive and retriever.model.length_aware
    assert sorted(retriever.retrieve(None, 3, None, False)) == [0, 1, 2]
    assert retriever.retrieve(None, 2, None, True) == [1, 2]
    assert graph.encode_tokens.call_count == 2
    assert embedder.encode_texts.call_count == 2
    with pytest.raises(ValueError, match="span features"):
        model.rank(*graph.encode_tokens.return_value, torch.eye(3), retriever.widths)


def test_order_features_reach_training_and_serving_in_the_same_candidate_order():
    words = ["ab", "ba", *(str(number) for number in range(2, CANDIDATES))]
    embedder = Mock(device="cpu")
    vocabulary = torch.stack((torch.linspace(0, 1, CANDIDATES), torch.zeros(CANDIDATES)), dim=1)
    fragments = {"a": [1., 0.], "b": [0., 1.]}

    def encode_texts(texts):
        if texts == words:
            return vocabulary
        return torch.tensor([fragments.get(text, [0., 0.]) for text in texts])

    embedder.encode_texts.side_effect = encode_texts
    tokens = torch.tensor([[[1., 0.], [1., 0.], [0., 1.], [0., 1.]]])
    embedder.encode_audio_tokens.return_value = torch.tensor([[1., 0.]]), tokens, torch.ones(1, 4, dtype=torch.bool)
    item = {"source": "example:train", "id": "first", "hotwords": ["ab"], "audio": 1}
    report = {"source": item["source"], "ids_sha256": digest_ids([item["id"]])}
    [batch] = training_batches(embedder, [item], words, report, ordered=True)
    assert batch[-1][0, -1] == 1
    torch.testing.assert_close(batch[-2][0, -2:, -4:], torch.tensor([[0., 0., -2., .1], [1., 1., 2., .1]]))
    model = GemmaReranker(ordered=True)
    pool = ("\n".join(words) + "\n").encode()
    data = dict(artifact(), schema=model.schema, pool_size=len(words), pool_sha256=hashlib.sha256(pool).hexdigest(),
                weights={key: value.tolist() for key, value in model.state_dict().items()})
    service = LocalRetriever(embedder, None, json.dumps(data).encode(), pool, INFO)
    captured = []
    service.model.register_forward_pre_hook(lambda module, features: captured.append(features))
    service.retrieve(1, 2, None, False)
    torch.testing.assert_close(captured[0], batch[:-1])


@pytest.mark.parametrize("competitive,length_aware,ordered", [
    (False, False, False), (True, False, False), (True, True, False), (False, False, True),
])
def test_padding_and_prompt_tokens_cannot_affect_rank(competitive, length_aware, ordered):
    model = GemmaReranker(competitive=competitive, length_aware=length_aware, ordered=ordered)
    pooled = torch.tensor([[0.1, 0.2, 0.3]])
    words = torch.eye(3)
    hidden = torch.randn(1, 7, 3)
    mask = torch.ones(1, 7, dtype=torch.bool)
    padded = torch.nn.functional.pad(hidden, (0, 0, 3, 5), value=1000)
    valid = torch.nn.functional.pad(mask, (3, 5))
    widths = torch.tensor([3, 4, 10]) if model.length_aware else None
    embedder = Mock(device="cpu")
    embedder.encode_texts.return_value = torch.eye(3)
    fragments = FragmentIndex(["ab", "bc", "ac"], embedder) if ordered else None
    indices, logits = model.rank(pooled, hidden, mask, words, widths, fragments)
    pad_indices, pad_logits = model.rank(pooled, padded, valid, words, widths, fragments)
    torch.testing.assert_close(indices, pad_indices)
    torch.testing.assert_close(logits, pad_logits)
    _, empty = model.rank(pooled, padded, ~torch.ones_like(valid), words, widths, fragments)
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


def test_retriever_checks_fitting_buckets_before_embedding_words():
    data = json.dumps(dict(artifact(), fit_audio={"encoder": "cuda_graph", "buckets_s": [2., 30.]})).encode()
    embedder = Mock(device="cpu")
    embedder.encode_texts.return_value = torch.eye(3)
    for graph in (None, Mock(keep_tokens=False, buckets=[2., 30.]), Mock(keep_tokens=True, buckets=[4., 30.])):
        with pytest.raises(ValueError, match="audio buckets"):
            LocalRetriever(embedder, graph, data, POOL, INFO)
    embedder.encode_texts.assert_not_called()
    LocalRetriever(embedder, Mock(keep_tokens=True, buckets=[2., 30.]), data, POOL, INFO)
    embedder.encode_texts.assert_called_once()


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


@pytest.mark.parametrize("serving_buckets,length_aware,zlpr,ordered", [
    (False, False, False, False), (True, False, False, False), (True, True, False, False),
    (True, True, True, False), (True, True, True, True),
])
def test_disjoint_training_exports_only_the_complete_serving_pool(tmp_path, monkeypatch, serving_buckets, length_aware,
                                                                 zlpr, ordered):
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
    graph = Mock(keep_tokens=True, buckets=[2., 30.])
    graph.encode_token_batch.return_value = embedder.encode_audio_tokens.return_value
    monkeypatch.setattr(training, "GraphAudioEncoder", Mock(return_value=graph))
    monkeypatch.setattr(training, "GemmaEmbedder", Mock(return_value=embedder))
    for name, constant in [("adapter", "V3_SHA256"), ("model.safetensors", "GEMMA_SHA256")]:
        (tmp_path / name).write_bytes(name.encode())
        monkeypatch.setattr(training, constant, training.file_digest(tmp_path / name))
    output = tmp_path / "result"
    training.train(SimpleNamespace(catalog=None, roots=None, gemma_base=tmp_path, v3_adapter=tmp_path / "adapter",
                                   language="en", samples=2, seed=980, epochs=1, output=output,
                                   disjoint_fit_pool=True, competitive=True, serving_buckets=serving_buckets,
                                   length_aware=length_aware, zlpr=zlpr, ordered=ordered))
    assert embedder.encode_texts.call_args_list[0].args == (words,)
    assert embedder.encode_texts.call_count == 1 + ordered
    if ordered:
        assert embedder.encode_texts.call_args.args[0] == ["wor", *(f"{number:03d}" for number in range(CANDIDATES))]
    pool = (output / "pool.txt").read_bytes()
    data = (output / "reranker.json").read_bytes()
    record = json.loads(data)
    assert record.get("fit_loss") == ("zlpr" if zlpr else None)
    if serving_buckets:
        graph.validate.assert_called_once()
        graph.encode_token_batch.assert_called_once_with([1, 2])
        embedder.encode_audio_tokens.assert_not_called()
        assert record["fit_audio"] == {"encoder": "cuda_graph", "buckets_s": graph.buckets}
    else:
        training.GraphAudioEncoder.assert_not_called()
        assert "fit_audio" not in record
    assert pool.decode().splitlines() == full
    assert record["fit_pool"]["recordings_with_positive_candidate"] == 1
    fitting = ("\n".join(words) + "\n").encode()
    assert record["fit_pool"]["sha256"] == hashlib.sha256(fitting).hexdigest()
    loaded = GemmaReranker.load(data, pool, record, graph=graph if serving_buckets else None)
    assert loaded.competitive and loaded.length_aware == length_aware
    assert record["schema"] == (ORDERED_SCHEMA if ordered else SPAN_SCHEMA if length_aware else COMPETITIVE_SCHEMA)
    with pytest.raises(ValueError, match="model or pool"):
        GemmaReranker.load(data, fitting, record)


def test_bucketed_training_owns_replayed_outputs_and_pads_mixed_lengths():
    graph = object.__new__(GraphAudioEncoder)
    pooled, hidden, mask = torch.zeros(1, 2), torch.zeros(1, 4, 2), torch.zeros(1, 4, dtype=torch.bool)

    def replay(wave):
        length = len(wave)
        mask.zero_()
        mask[0, 1:length] = True
        return pooled.fill_(length), hidden.fill_(length)[:, :length], mask[:, :length]

    graph.encode_tokens = replay
    features, tokens, valid = graph.encode_token_batch([np.zeros(4), np.zeros(2), np.zeros(3)])
    replay(np.zeros(1))
    assert features.tolist() == [[4, 4], [2, 2], [3, 3]]
    assert tokens[:, :, 0].tolist() == [[4, 4, 4, 4], [2, 2, 0, 0], [3, 3, 3, 0]]
    assert valid.tolist() == [[False, True, True, True], [False, True, False, False], [False, True, True, False]]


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


@pytest.mark.parametrize("use_graph,length_aware", [(True, False), (False, False), (True, True)])
def test_one_encoding_per_request_and_cached_texts(use_graph, length_aware):
    embedder = Mock(device="cpu")
    embedder.encode_texts.return_value = torch.eye(3)
    graph = Mock() if use_graph else None
    encoder = graph.encode_tokens if use_graph else embedder.encode_audio_tokens
    encoder.return_value = torch.tensor([[0.2, 0.1, 0.3]]), torch.eye(3)[None], torch.ones(1, 3, dtype=torch.bool)
    data = artifact()
    if length_aware:
        model = GemmaReranker(length_aware=True)
        data.update(schema=SPAN_SCHEMA, weights={key: value.tolist() for key, value in model.state_dict().items()})
    retriever = LocalRetriever(embedder, graph, json.dumps(data).encode(), POOL, INFO)
    wav = np.zeros(16000, dtype=np.float32)
    assert retriever.retrieve(wav, 2, None, True) == [2, 0]
    assert len(retriever.retrieve(wav, 2, None, False)) == 2
    assert encoder.call_count == 2
    embedder.encode_texts.assert_called_once()
    embedder.encode_audios.assert_not_called()
    encoder.return_value[-1].fill_(False)
    with pytest.raises(ValueError, match="Invalid audio"):
        retriever.retrieve(wav, 2, 0.5, False)
