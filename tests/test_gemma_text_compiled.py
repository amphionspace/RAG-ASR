from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from rag_asr.gemma_text_compiled import BATCH_BUCKETS, SEQ_BUCKETS, CompiledTextEncoder


@pytest.fixture
def encoder():
    def run(ids, mask):
        assert mask.any(axis=1).all()
        return torch.from_numpy(ids[:, :1]).float()

    compiled = CompiledTextEncoder.__new__(CompiledTextEncoder)
    compiled.batches = BATCH_BUCKETS
    compiled.seqs = SEQ_BUCKETS
    compiled.prompt = "prefix: "
    compiled.tok = Mock()
    compiled.emb = SimpleNamespace(dim=1, encode_texts=Mock())
    compiled._run = Mock(side_effect=run)
    return compiled


@pytest.mark.parametrize("count, batch_sizes", [(64, [64]), (65, [512]), (512, [512]), (513, [512, 64])])
def test_batch_buckets_discard_padding(encoder, count, batch_sizes):
    encoder.tok.return_value = {"input_ids": [[index] for index in range(count)]}
    result = encoder.encode([str(index) for index in range(count)])
    assert [call.args[0].shape for call in encoder._run.call_args_list] == [(size, 12) for size in batch_sizes]
    torch.testing.assert_close(result, torch.arange(count, dtype=torch.float32).reshape(count, 1))
    encoder.emb.encode_texts.assert_not_called()


@pytest.mark.parametrize("length, bucket", [(12, 12), (13, 16), (16, 16), (17, 24), (24, 24), (25, 32), (32, 32)])
def test_sequence_bucket_boundaries(encoder, length, bucket):
    encoder.tok.return_value = {"input_ids": [[1] * length]}
    encoder.encode(["word"])
    encoder._run.assert_called_once()
    ids, mask = encoder._run.call_args.args
    assert ids.shape == (64, bucket)
    assert mask[0].sum() == length


def test_length_sort_and_long_text_fallback_restore_input_order(encoder):
    texts = ["medium", "long", "short", "limit"]
    encoder.tok.return_value = {"input_ids": [[1] * 16, [2] * 33, [3] * 12, [4] * 32]}
    encoder.emb.encode_texts.return_value = torch.tensor([[20.0]])
    result = encoder.encode(texts)
    encoder.tok.assert_called_once_with([encoder.prompt + text for text in texts])
    encoder.emb.encode_texts.assert_called_once_with(["long"], prompt=encoder.prompt)
    encoder._run.assert_called_once()
    ids, mask = encoder._run.call_args.args
    assert ids.shape == (64, 32)
    np.testing.assert_array_equal(ids[:3, 0], [3, 1, 4])
    np.testing.assert_array_equal(mask[:3].sum(axis=1), [12, 16, 32])
    assert result.tolist() == [[1.0], [20.0], [3.0], [4.0]]
