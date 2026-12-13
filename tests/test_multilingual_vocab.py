"""Per-language negative pools: language mapping and vocab argument handling."""

from types import SimpleNamespace

import pytest

pytest.importorskip("torch")

from rag_asr.dataset import infer_retrieval_lang  # noqa: E402
from rag_asr.train import _check_vocab_langs, _lang_vocab_paths, _load_train_vocab_lists, _load_val_vocab_lists  # noqa: E402

# language values found in the existing zh/en training manifests, with what they mapped to before
LEGACY = {
    None: "zh", "": "zh", "Chinese": "zh", "zh-CN": "zh", "Mandarin": "zh", "en": "en", "English": "en",
    "Beijing": "zh", "Ji-Lu": "zh", "Jiang-Huai": "zh", "Jiao-Liao": "zh", "Lan-Yin": "zh",
    "Northeastern": "zh", "Southwestern": "zh", "Zhongyuan": "zh",
}


@pytest.mark.parametrize("value,code", LEGACY.items())
def test_existing_zh_en_values_unchanged(value, code):
    assert infer_retrieval_lang(value) == code


@pytest.mark.parametrize("value,code", [
    ("ar", "ar"), ("es", "es"), ("spanish", "es"), ("pt", "pt"), ("pt-BR", "pt"), ("ru", "ru"),
    ("ja", "ja"), ("Korean", "ko"), ("id", "id"), ("th_TH", "th"),
])
def test_new_languages(value, code):
    assert infer_retrieval_lang(value) == code


@pytest.mark.parametrize("value", ["fr", "yue", "vi", "xx"])
def test_unknown_language_raises(value):
    with pytest.raises(ValueError, match="unsupported supervision language"):
        infer_retrieval_lang(value)


def test_lang_vocab_paths():
    assert _lang_vocab_paths(["ar=a.txt", "spanish=e.txt"], "en.txt", None) == {
        "ar": "a.txt", "es": "e.txt", "en": "en.txt"}
    assert _lang_vocab_paths(None, None, None) == {}
    with pytest.raises(ValueError, match="twice"):
        _lang_vocab_paths(["en=a.txt"], "b.txt", None)
    with pytest.raises(ValueError, match="LANG=PATH"):
        _lang_vocab_paths(["ar"], None, None)


def _args(**kw):
    base = dict(train_vocab=None, train_vocab_lang=None, train_vocab_en=None, train_vocab_zh=None,
                val_vocab=None, val_vocab_lang=None, val_vocab_en=None, val_vocab_zh=None)
    return SimpleNamespace(**{**base, **kw})


def test_en_zh_flags_keep_old_layout(tmp_path):
    (tmp_path / "en.txt").write_text("a\nb\n")
    (tmp_path / "zh.txt").write_text("甲\n")
    args = _args(train_vocab_en=str(tmp_path / "en.txt"), train_vocab_zh=str(tmp_path / "zh.txt"))
    train = _load_train_vocab_lists(args, train_cuts=None)
    assert list(train) == ["en", "zh"] and train["en"] == ["a", "b"]
    assert _load_val_vocab_lists(args, train) == train


def test_mixed_lang_flags(tmp_path):
    for lang in ("ar", "en"):
        (tmp_path / f"{lang}.txt").write_text(f"{lang}1\n")
    args = _args(train_vocab_lang=[f"ar={tmp_path / 'ar.txt'}"], train_vocab_en=str(tmp_path / "en.txt"))
    assert _load_train_vocab_lists(args, train_cuts=None) == {"ar": ["ar1"], "en": ["en1"]}


def test_missing_language_vocab_raises():
    ds = SimpleNamespace(lang_counts={"ar": 3, "en": 2})
    _check_vocab_langs(ds, {"ar": ["x"], "en": ["y"]}, "train")
    _check_vocab_langs(ds, {"all": ["x"]}, "train")
    with pytest.raises(ValueError, match=r"\['ar'\]"):
        _check_vocab_langs(ds, {"en": ["y"]}, "train")


def test_language_batch_sampler_splits_by_language_and_rank():
    from rag_asr.dataset import LanguageBatchSampler

    langs = ["ar"] * 70 + ["en"] * 45 + ["zh"] * 33  # 7 + 4 + 3 = 14 full batches of 10
    ranks = [LanguageBatchSampler(langs, 10, num_replicas=4, rank=r, seed=1) for r in range(4)]
    for s in ranks:
        s.set_epoch(3)
    per_rank = [list(s) for s in ranks]
    assert all(len(b) == len(ranks[0]) == 3 for b in per_rank)  # 14 // 4 = 3 steps per rank
    seen = [i for batches in per_rank for b in batches for i in b]
    assert len(seen) == len(set(seen)) == 120
    for batches in per_rank:
        for b in batches:
            assert len(b) == 10 and len({langs[i] for i in b}) == 1
    again = LanguageBatchSampler(langs, 10, num_replicas=4, rank=0, seed=1)
    again.set_epoch(3)
    assert list(again) == per_rank[0]
    again.set_epoch(4)
    assert list(again) != per_rank[0]
