import json

import pytest

from rag_asr.gemma_selection import SCHEMA, GemmaSelector, fit_selector
from rag_asr.utility_pilot import GEMMA_SHA256, V3_SHA256


@pytest.mark.parametrize("size", [0, 1, 5, 17, 50])
def test_selects_only_confident_words_with_a_separate_cap(size):
    selector = GemmaSelector(-3, 2, 8)
    scores = [0.7] * size + [0.21] * (50 - size) + [0.2]
    assert selector.count(scores, min_probability=0.5) == size
    assert selector.count(scores, min_probability=0.5, top_k=3) == min(3, size)
    assert selector.count([0.7] * 51, min_probability=0.5) == 0


def test_selection_rejects_invalid_scores_and_parameters():
    selector = GemmaSelector(0, 1, 1)
    for scores in ([0] * 50, [0] * 50 + [1], [float("nan")] + [0] * 50):
        with pytest.raises(ValueError, match="51 finite"):
            selector.count(scores, min_probability=0.5)
    for probability in (0, 1, float("nan")):
        with pytest.raises(ValueError, match="probability"):
            selector.count([0] * 51, min_probability=probability)
    for bad in (-1, float("nan"), True):
        with pytest.raises(ValueError):
            GemmaSelector(0, bad, 0)


def test_selector_is_bound_to_the_encoder_prompt_and_vocabulary():
    configuration = dict(model_sha256=GEMMA_SHA256, adapter_sha256=V3_SHA256, text_prompt="query", pool_sha256="pool")
    record = dict(configuration, schema=SCHEMA, coefficients=dict(bias=-2, score_weight=3, margin_weight=4))
    data = json.dumps(record).encode()
    assert GemmaSelector.load(data, **configuration) == GemmaSelector(-2, 3, 4)
    for key in configuration:
        with pytest.raises(ValueError, match="configuration"):
            GemmaSelector.load(data, **{**configuration, key: "changed"})
    record.pop("model_sha256")
    with pytest.raises(ValueError, match="configuration"):
        GemmaSelector.load(json.dumps(record).encode(), **configuration)


def test_fitting_uses_only_source_hotwords_and_includes_empty_utterances():
    words = ["Coast", *map(str, range(50))]
    positive = ({"hotwords": ["coast"]}, words, [0.8] + [0.2] * 50)
    empty = ({"hotwords": []}, words, [0.4] + [0.3] * 50)
    selector = fit_selector([positive, empty] * 10)
    assert selector.count(positive[2], min_probability=0.5) == 1
    assert selector.count(empty[2], min_probability=0.5) == 0
    assert fit_selector([positive] * 10) != selector
    with pytest.raises(ValueError, match="positive and negative"):
        fit_selector([empty])
