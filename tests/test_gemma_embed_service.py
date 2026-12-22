import base64
import hashlib
import importlib.util
import queue
import sys
import threading
from concurrent.futures import Future, TimeoutError
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
torch = pytest.importorskip("torch")
from fastapi.testclient import TestClient  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "serve_gemma_embed", Path(__file__).resolve().parents[1] / "scripts" / "serve_gemma_embed.py")
svc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(svc)

DIM = 4


class FakeEmbedder:
    dim = DIM

    def encode_audios(self, wavs):
        # first value = mean amplitude, so tests can check the int16 -> float scaling
        return torch.stack([torch.tensor([float(np.mean(w)), 0.0, 0.0, 1.0]) for w in wavs])

    def encode_texts(self, texts, batch_size=512):
        return torch.stack([torch.tensor([float(len(t)), 1.0, 0.0, 0.0]) for t in texts])


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(svc, "_embedder", FakeEmbedder())
    monkeypatch.setattr(svc, "_info", {"dim": DIM, "model_fingerprint": "fake"})
    svc.app.state.max_audio_sec, svc.app.state.max_texts = 30.0, 3
    return TestClient(svc.app)


def _pcm(values):
    return base64.b64encode(np.asarray(values, dtype="<i2").tobytes()).decode()


def _decode(b64, shape):
    return np.frombuffer(base64.b64decode(b64), dtype="<f4").reshape(shape)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "dim": DIM, "model_fingerprint": "fake"}


def test_retrieval_is_opt_in_and_checks_pool_and_cap(client, monkeypatch):
    payload = {"pcm_s16le_base64": _pcm([2] * 1600), "pool_sha256": "pool"}
    assert client.post("/retrieve/audio", json=payload).status_code == 404
    retriever = Mock(info={"pool_sha256": "pool"})
    retriever.retrieve.return_value = []
    monkeypatch.setattr(svc.app.state, "retriever", retriever, raising=False)
    for change, status in [({"top_k": True}, 400), ({"top_k": 51}, 400), ({"pool_sha256": "other"}, 409),
                           ({"min_probability": True}, 400), ({"coarse_only": True, "min_probability": 0.1}, 400)]:
        with pytest.raises(svc.HTTPException) as raised:
            svc.retrieve_audio({**payload, **change})
        assert raised.value.status_code == status
    retriever.retrieve.assert_not_called()
    assert svc.retrieve_audio({**payload, "min_probability": 0.1}) == {"pool_sha256": "pool", "indices": []}
    retriever.retrieve.assert_called_once()


def test_service_reports_local_base_weights_separately_from_adapter(monkeypatch, tmp_path):
    monkeypatch.setattr("rag_asr.gemma_embed.GemmaEmbedder", Mock(return_value=FakeEmbedder()))
    monkeypatch.setattr(svc, "_embedder", None)
    monkeypatch.setattr(svc, "_info", {})
    adapter = tmp_path / "adapter.pt"
    adapter.write_bytes(b"adapter")
    (tmp_path / "model.safetensors").write_bytes(b"base")
    svc.load(str(tmp_path), str(adapter), "cpu")
    assert svc.health()["model_sha256"] == hashlib.sha256(b"base").hexdigest()
    assert svc.health()["adapter_sha256"] == hashlib.sha256(b"adapter").hexdigest()


def test_embed_audio_returns_one_float32_vector(client):
    r = client.post("/embed/audio", json={"pcm_s16le_base64": _pcm([16384] * 1600)})
    assert r.status_code == 200
    body = r.json()
    assert body["dim"] == DIM
    vec = _decode(body["embedding_f32_base64"], (DIM,))
    assert vec[0] == pytest.approx(0.5) and vec[3] == 1.0


def test_embed_texts_keeps_order(client):
    r = client.post("/embed/texts", json={"texts": ["a", "abc"]})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 2
    mat = _decode(body["embeddings_f32_base64"], (2, DIM))
    assert mat[:, 0].tolist() == [1.0, 3.0]


def test_embed_audio_uses_graph(client, monkeypatch):
    graph = Mock()
    graph.encode.return_value = np.arange(DIM, dtype=np.float32)
    monkeypatch.setattr(svc, "_graph", graph)
    response = client.post("/embed/audio", json={"pcm_s16le_base64": _pcm([16384] * 1600)})
    assert response.status_code == 200
    graph.encode.assert_called_once()
    np.testing.assert_array_equal(graph.encode.call_args.args[0], np.full(1600, 0.5))
    np.testing.assert_array_equal(_decode(response.json()["embedding_f32_base64"], (DIM,)), np.arange(DIM))


def test_embed_texts_uses_compiled_encoder(client, monkeypatch):
    encoder = Mock()
    expected = torch.arange(2 * DIM, dtype=torch.float32).reshape(2, DIM)
    encoder.encode.return_value = expected
    monkeypatch.setattr(svc, "_text", encoder)
    texts = ["北京大学", "a"]
    response = client.post("/embed/texts", json={"texts": texts})
    assert response.status_code == 200
    encoder.encode.assert_called_once_with(texts)
    body = response.json()
    assert (body["count"], body["dim"]) == expected.shape
    np.testing.assert_array_equal(_decode(body["embeddings_f32_base64"], expected.shape), expected.numpy())


@pytest.mark.parametrize("payload", [
    {},
    {"pcm_s16le_base64": "!!"},
    {"pcm_s16le_base64": base64.b64encode(b"\x00").decode()},
    {"pcm_s16le_base64": _pcm([0] * 100)},
    {"pcm_s16le_base64": _pcm([0] * 1600), "sample_rate": 8000},
    {"pcm_s16le_base64": _pcm([0] * (30 * 16000 + 1))},
])
def test_embed_audio_rejects_bad_input(client, payload):
    assert client.post("/embed/audio", json=payload).status_code == 400


@pytest.mark.parametrize("payload", [{}, {"texts": []}, {"texts": ["a", " "]}, {"texts": ["a", 1]},
                                     {"texts": ["a", "b", "c", "d"]}])
def test_embed_texts_rejects_bad_input(client, payload):
    assert client.post("/embed/texts", json=payload).status_code == 400


def test_not_ready_returns_503(monkeypatch):
    monkeypatch.setattr(svc, "_embedder", None)
    assert TestClient(svc.app).post("/embed/texts", json={"texts": ["a"]}).status_code == 503


def test_short_route_requires_opt_in(client, monkeypatch):
    monkeypatch.setitem(sys.modules, "uvicorn", Mock())
    assert client.post("/embed/short", json={"pcm_s16le_base64": _pcm([0] * 1600)}).status_code == 404
    with pytest.raises(SystemExit) as result:
        svc.main(["--adapter-ckpt", "unused", "--short-batch"])
    assert result.value.code == 2


@pytest.mark.parametrize("args, width", [([], 8), (["4"], 4)])
def test_short_route_lifetime_and_boundaries(monkeypatch, args, width):
    monkeypatch.setattr(svc, "app", svc.FastAPI())
    monkeypatch.setattr(svc, "_embedder", FakeEmbedder())
    monkeypatch.setattr(svc, "load", Mock())
    graph = Mock()
    graph.encode.return_value = np.full(DIM, 9, dtype=np.float32)
    monkeypatch.setattr(svc, "_graph", graph)
    batch = Mock(width=width)
    batch.submit.return_value = np.ones(DIM, dtype=np.float32)
    factory = Mock(return_value=batch)
    monkeypatch.setattr("rag_asr.gemma_short_batch.ShortBatch", factory)
    monkeypatch.setattr(svc, "_info", {})

    def verify(app, **kwargs):
        batch.start.assert_called_once()
        client = TestClient(app)
        for length, expected in [(32000, 1), (32001, 9)]:
            result = client.post("/embed/short", json={"pcm_s16le_base64": _pcm([0] * length)})
            assert result.status_code == 200
            assert set(result.json()) == {"dim", "embedding_f32_base64"}
            assert np.all(_decode(result.json()["embedding_f32_base64"], (DIM,)) == expected)
        graph.encode.assert_called_once()
        batch.submit.assert_called_once()
        assert client.post("/embed/short", json={"pcm_s16le_base64": "!!"}).status_code == 400
        for failure in [queue.Full, TimeoutError]:
            batch.submit.side_effect = failure
            assert client.post("/embed/short", json={"pcm_s16le_base64": _pcm([0] * 1600)}).status_code == 503

    monkeypatch.setitem(sys.modules, "uvicorn", Mock(run=verify))
    svc.main(["--adapter-ckpt", "unused", "--cuda-graphs", "--short-batch", *args])
    factory.assert_called_once_with(graph, svc._lock, width)
    assert svc.health()["short_batch"] == {"size": width, "max_seconds": 2, "wait_ms": 0}
    batch.close.assert_called_once()


def test_short_batch_order_partial_failure_and_recovery():
    from rag_asr.gemma_short_batch import ShortBatch

    graph = Mock()
    candidate = ShortBatch(graph, threading.Lock())
    candidate._encode = Mock(side_effect=[list(range(8)), ValueError("bad batch"), [19]])
    waiting = [Future() for _ in range(10)]
    for index, future in enumerate(waiting):
        candidate.inbox.put_nowait((index, future))
    candidate.worker.start()
    try:
        assert [future.result(2) for future in waiting[:8]] == list(range(8))
        errors = [future.exception(2) for future in waiting[8:]]
        assert errors[0] is not errors[1]
        assert all(isinstance(error, RuntimeError) and str(error) == "short batch failed" for error in errors)
        assert candidate.submit(np.zeros(1600)) == 19
        with pytest.raises(ValueError):
            candidate.submit(np.zeros(32001))
    finally:
        candidate.close()
    assert not candidate.worker.is_alive()


def test_short_batch_drains_full_queue_and_rejects_late_requests():
    from rag_asr.gemma_short_batch import ShortBatch

    graph = Mock()
    started = threading.Event()
    release = threading.Event()

    def blocked(waves):
        started.set()
        assert release.wait(2)
        return waves

    graph.capture_short_batch.return_value = blocked
    batch = ShortBatch(graph, threading.Lock())
    current = Future()
    batch.inbox.put_nowait((0, current))
    batch.worker.start()
    assert started.wait(2)
    pending = [Future() for _ in range(batch.queue_limit)]
    for index, future in enumerate(pending):
        batch.inbox.put_nowait((index, future))
    with pytest.raises(queue.Full):
        batch.submit(np.zeros(1600))
    closed = threading.Event()
    enqueue = batch.inbox.put_nowait

    def observe(item):
        enqueue(item)
        if item is None:
            closed.set()

    batch.inbox.put_nowait = observe
    closer = threading.Thread(target=batch.close)
    closer.start()
    try:
        assert closed.wait(2)
        with pytest.raises(queue.Full):
            batch.submit(np.zeros(1600))
    finally:
        release.set()
        closer.join(3)
    assert not closer.is_alive() and not batch.worker.is_alive()
    assert current.result(0) == 0
    assert [future.result(0) for future in pending] == list(range(batch.queue_limit))
    with pytest.raises(queue.Full):
        batch.submit(np.zeros(1600))


def test_short_batch_replaces_unused_slots_and_limits_outputs(monkeypatch):
    from rag_asr.gemma_graph import GraphAudioEncoder

    encoder = GraphAudioEncoder.__new__(GraphAudioEncoder)
    encoder.dev, encoder.shapes = "cpu", {2: ()}
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    encoder.prepare = lambda wave, bucket: {"wav": wave[None, :]}
    storage = torch.empty((4, 1))
    encoder._capture = Mock(return_value=(Mock(), {"wav": storage}, {"wav": torch.empty_like(storage)}, storage))
    encode = encoder.capture_short_batch(4)
    full = np.arange(4, dtype=np.float32).reshape(4, 1)
    np.testing.assert_array_equal(encode(list(full)), full)
    np.testing.assert_array_equal(encode(list(full[3:1:-1])), [[3], [2]])
    assert storage[:, 0].tolist() == [3, 2, 3, 3]


def test_short_batch_skips_cancelled_rows_and_stops_after_last_batch():
    from rag_asr.gemma_short_batch import ShortBatch

    graph = Mock()
    encode = graph.capture_short_batch.return_value
    encode.return_value = [11, 13]
    batch = ShortBatch(graph, threading.Lock(), 4)
    pending = [Future() for _ in range(3)]
    pending[1].cancel()
    for index, future in enumerate(pending):
        batch.inbox.put_nowait((index, future))
    batch.worker.start()
    batch.close()
    encode.assert_called_once_with([0, 2])
    assert pending[0].result(0) == 11 and pending[2].result(0) == 13
    assert pending[1].cancelled()


@pytest.mark.parametrize("bad", ["nan", "reorder", "missing"])
def test_short_batch_startup_rejects_invalid_replay(bad):
    from rag_asr.gemma_short_batch import ShortBatch

    graph = Mock()
    graph.encode.side_effect = lambda wave: wave[:16]

    def broken(waves):
        rows = np.stack([wave[:16] for wave in waves])
        if bad == "nan":
            rows[-1, 0] = np.nan
            return rows
        return rows[::-1] if bad == "reorder" else rows[:-1]

    graph.capture_short_batch.return_value = broken
    batch = ShortBatch(graph, threading.Lock(), 4)
    with pytest.raises(RuntimeError, match="short batch"):
        batch.start()
    assert not batch.worker.is_alive()


@pytest.mark.parametrize("path, threshold", [("audio", 0.999), ("text", 0.99)])
def test_similarity_threshold_is_inclusive(monkeypatch, path, threshold):
    monkeypatch.setattr("rag_asr.gemma_embed.GemmaEmbedder", Mock(return_value=FakeEmbedder()))
    monkeypatch.setattr(svc, "_embedder", None)
    monkeypatch.setattr(svc, "_info", {})
    monkeypatch.setattr(svc, "_sha256", Mock(return_value="fake"))
    if path == "audio":
        from rag_asr.gemma_graph import GraphAudioEncoder

        encoder = object.__new__(GraphAudioEncoder)
        encoder.check_against_processor = Mock()
        monkeypatch.setattr(svc, "_graph", None)
        monkeypatch.setattr("rag_asr.gemma_graph.GraphAudioEncoder", Mock(return_value=encoder))
        check = encoder.check_against_processor
    else:
        encoder = Mock()
        monkeypatch.setattr(svc, "_text", None)
        monkeypatch.setattr("rag_asr.gemma_text_compiled.CompiledTextEncoder", Mock(return_value=encoder))
        check = encoder.check_against_stock

    flags = {"cuda_graphs": path == "audio", "compile_text": path == "text"}
    check.return_value = {"n": 3, "inputs_match": 3, "cos_min": np.nextafter(threshold, 0.0)}
    with pytest.raises(RuntimeError, match=f"{path} path disagrees"):
        svc.load("model", "adapter", "cpu", **flags)
    assert svc._embedder is None
    assert not svc._info
    check.return_value["cos_min"] = threshold
    svc.load("model", "adapter", "cpu", **flags)
    assert svc._embedder is not None
