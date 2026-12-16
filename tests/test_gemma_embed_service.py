import base64
import importlib.util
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


@pytest.mark.parametrize("path, threshold", [("audio", 0.999), ("text", 0.99)])
def test_similarity_threshold_is_inclusive(monkeypatch, path, threshold):
    monkeypatch.setattr("rag_asr.gemma_embed.GemmaEmbedder", Mock(return_value=FakeEmbedder()))
    monkeypatch.setattr(svc, "_embedder", None)
    monkeypatch.setattr(svc, "_info", {})
    monkeypatch.setattr(svc, "_sha256", Mock(return_value="fake"))
    encoder = Mock()
    if path == "audio":
        monkeypatch.setattr(svc, "_graph", None)
        monkeypatch.setattr("rag_asr.gemma_graph.GraphAudioEncoder", Mock(return_value=encoder))
        check = encoder.check_against_processor
    else:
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
