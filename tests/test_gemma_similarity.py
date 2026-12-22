from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from rag_asr.gemma_graph import GraphAudioEncoder
from rag_asr.gemma_text_compiled import CompiledTextEncoder


def check_audio(scores):
    encoder = Mock(dev="cpu", keep_tokens=False)
    encoder.emb.processor.return_value = {
        "input_ids": torch.ones(1, 1),
        "input_features": torch.zeros(1, 1, 1),
        "input_features_mask": torch.ones(1, 1),
    }
    encoder.prepare.return_value = {
        "input_ids": np.ones((1, 1)),
        "attention_mask": np.ones((1, 1)),
        "input_features_mask": np.ones((1, 1)),
        "wav": np.zeros((1, 1)),
    }
    encoder._logmel.return_value = torch.zeros(1, 1, 1)
    encoder.emb.encode_audios.return_value = torch.ones(1, 1)
    encoder.encode.side_effect = [np.array([score]) for score in scores]
    with patch("numpy.linalg.norm", return_value=1.0):
        return GraphAudioEncoder.check_against_processor(encoder, [np.zeros(1)] * len(scores))


def check_text(scores):
    encoder = Mock()
    encoder.encode.return_value = torch.tensor(scores, dtype=torch.float64).reshape(-1, 1)
    encoder.emb.encode_texts.return_value = torch.ones(len(scores), 1)
    return CompiledTextEncoder.check_against_stock(encoder, ["word"] * len(scores))


@pytest.mark.parametrize("check, path", [(check_audio, "audio"), (check_text, "text")])
@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_similarity_identifies_sample(check, path, index, value):
    scores = [1.0, 1.0, 1.0]
    scores[index] = value
    with pytest.raises(RuntimeError, match=rf"{path} cosine similarity at sample {index + 1}: {value}$"):
        check(scores)


@pytest.mark.parametrize("check, threshold", [(check_audio, 0.999), (check_text, 0.99)])
def test_finite_similarity_preserves_minimum(check, threshold):
    for score in (threshold, np.nextafter(threshold, 0.0)):
        result = check([1.0, score, 1.0])
        assert result["n"] == 3
        assert result["cos_min"] == score
