import math

import pytest
import torch

from rag_asr.utility_loss import utility_ranking_loss


def test_only_harmful_near_sounds_compete_with_gold():
    logits = torch.zeros(1, 7, requires_grad=True)
    teacher = torch.tensor([[-8., 2., -3., 1., -5., 4., float("nan")]], requires_grad=True)
    masks = dict(
        gold=torch.tensor([[True, True, False, False, False, False, False]]),
        missed=torch.tensor([[True, False, False, False, False, False, False]]),
        near_sound=torch.tensor([[True, False, True, True, False, False, True]]),
        measured=torch.tensor([[True, True, True, True, True, True, False]]),
        miss_weight=2.0,
    )
    loss = utility_ranking_loss(logits, u_add=teacher, **masks)
    torch.testing.assert_close(loss, utility_ranking_loss(logits, u_add=teacher + 50, **masks))
    assert loss.item() == pytest.approx(1.5 * math.log(2))
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.tensor([[-0.5, -0.25, 0.75, 0., 0., 0., 0.]]))
    assert teacher.grad is None


def test_empty_golds_ties_and_unmeasured_rows_produce_no_pairs():
    logits = torch.zeros(3, 2, requires_grad=True)
    loss = utility_ranking_loss(
        logits,
        gold=torch.tensor([[False, False], [True, False], [True, False]]),
        missed=torch.zeros_like(logits, dtype=torch.bool),
        near_sound=torch.ones_like(logits, dtype=torch.bool),
        u_add=torch.tensor([[0., -1.], [2., 2.], [0., -1.]]),
        measured=torch.tensor([[True, True], [True, True], [False, False]]),
        miss_weight=2.0,
    )
    loss.backward()
    assert loss.item() == 0.0
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits))


def test_unretrieved_gold_is_still_a_positive():
    logits = torch.zeros(1, 3, requires_grad=True)
    loss = utility_ranking_loss(
        logits,
        gold=torch.tensor([[True, False, False]]),
        missed=torch.tensor([[True, False, False]]),
        near_sound=torch.tensor([[False, True, True]]),
        u_add=torch.tensor([[float("nan"), 2., 3.]]),
        measured=torch.tensor([[False, True, True]]),
        miss_weight=3.0,
    )
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.tensor([[-1.5, 1.5, 0.]]))


def test_invalid_labels_fail_closed():
    logits = torch.zeros(1, 2)
    empty = torch.zeros_like(logits, dtype=torch.bool)
    labels = dict(gold=empty, missed=~empty, near_sound=empty, measured=~empty, miss_weight=2.0)
    with pytest.raises(ValueError, match="subset"):
        utility_ranking_loss(logits, u_add=logits, **labels)
    labels["missed"] = empty
    with pytest.raises(ValueError, match="finite"):
        utility_ranking_loss(logits, u_add=logits + torch.nan, **labels)
