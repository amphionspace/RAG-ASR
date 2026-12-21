"""Mine phonetic confusions for teacher labeling from the training vocabulary."""

from __future__ import annotations

import random
import re
from collections import defaultdict
from functools import lru_cache

from .hotwords import hotword_dedupe_key, normalize_hotword


def pronunciation(language):
    if language == "zh":
        from pypinyin import lazy_pinyin

        def mandarin(word):
            if not re.fullmatch(r"[\u3400-\u9fff]{2,}", word):
                return ()
            return tuple(lazy_pinyin(word, errors="ignore"))

        return mandarin
    if language != "en":
        raise ValueError("Expected zh or en")
    import cmudict

    dictionary = cmudict.dict()

    @lru_cache(maxsize=100000)
    def phones(token):
        variants = dictionary.get(token)
        return tuple(phone.rstrip("012") for phone in variants[0]) if variants else ()

    def english(word):
        parts = [phones(token) for token in word.casefold().split()]
        return tuple(phone for part in parts for phone in part) if all(parts) else ()

    return english


def signatures(phones, minimum):
    if len(phones) >= 2:
        yield phones
    if len(phones) >= minimum:
        for position in range(len(phones)):
            yield phones[:position] + (None,) + phones[position + 1:]


def phonetic_neighbors(gold, vocabulary, pronounce, minimum):
    index = defaultdict(list)
    for word in sorted(gold):
        for key in signatures(pronounce(word), minimum):
            index[key].append(word)
    neighbors = defaultdict(set)
    for candidate in vocabulary:
        for key in signatures(pronounce(candidate), minimum):
            for word in index.get(key, ()):
                if hotword_dedupe_key(word) != hotword_dedupe_key(candidate):
                    neighbors[word].add(candidate)
    return neighbors


def mine_candidates(samples, vocabulary, language, matches, seed, *, ranked=None):
    def words(sample):
        return [normalize_hotword(word) for word in (sample.get("custom") or {}).get("hotwords", [])]

    gold = {word for sample in samples for word in words(sample)}
    pool_words = vocabulary if ranked is None else {word for group in ranked.values() for word in group}
    neighbors = phonetic_neighbors(gold, pool_words, pronunciation(language), 3 if language == "zh" else 4)
    for sample in samples:
        positives = words(sample)
        positive_keys = {hotword_dedupe_key(word) for word in positives}
        near = set().union(*(neighbors[word] for word in positives))
        if ranked is not None:
            selected, controls = [], []
            for word in ranked[sample["id"]]:
                group = selected if word in near else controls
                if len(group) < 5 and hotword_dedupe_key(word) not in positive_keys and not matches(
                    word, sample["text"], language
                ):
                    group.append(word)
            size = min(len(selected), len(controls))
            yield {"id": sample["id"], "near": selected[:size], "controls": controls[:size]}
            continue
        generator = random.Random(f"{seed}/{sample['id']}")
        pool = sorted(word for word in near if hotword_dedupe_key(word) not in positive_keys)
        generator.shuffle(pool)
        selected = []
        for word in pool:
            if not matches(word, sample["text"], language):
                selected.append(word)
            if len(selected) == 5:
                break
        controls = []
        if selected:
            for word in generator.sample(vocabulary, min(100, len(vocabulary))):
                if word not in near and hotword_dedupe_key(word) not in positive_keys and not matches(
                    word, sample["text"], language
                ):
                    controls.append(word)
                if len(controls) == len(selected):
                    break
            if len(controls) != len(selected):
                raise ValueError("Insufficient training controls")
        yield {"id": sample["id"], "near": selected, "controls": controls}
