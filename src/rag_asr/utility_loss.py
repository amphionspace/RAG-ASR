"""Training-only auxiliary loss for AF-980 hotword retrieval."""

import math

import torch
import torch.nn.functional as functional


def utility_ranking_loss(
    logits: torch.Tensor,
    *,
    gold: torch.Tensor,
    missed: torch.Tensor,
    near_sound: torch.Tensor,
    u_add: torch.Tensor,
    measured: torch.Tensor,
    miss_weight: float,
) -> torch.Tensor:
    """Rank gold words above harmful near-sounds within each utterance.

    All tensors have shape [utterances, candidates]. Include every gold word,
    even if retrieval missed it. Only measured candidates enter the teacher
    median. Padded positions have all masks cleared. Average over pairs so
    the requested weight still applies to an utterance with one missed word.
    """
    masks = (gold, missed, near_sound, measured)
    if logits.ndim != 2 or any(value.shape != logits.shape for value in (*masks, u_add)):
        raise ValueError("Expected aligned [utterances, candidates] tensors")
    if not logits.is_floating_point() or not u_add.is_floating_point():
        raise ValueError("Expected floating-point logits and utilities")
    if any(mask.dtype != torch.bool for mask in masks) or (missed & ~gold).any():
        raise ValueError("Expected boolean masks with missed a subset of gold")
    if not math.isfinite(miss_weight) or miss_weight < 1:
        raise ValueError("miss_weight must be finite and at least 1")
    if not torch.isfinite(u_add[measured]).all():
        raise ValueError("Measured utilities must be finite")
    if not logits.numel():
        return logits.sum()

    utilities = u_add.detach().float().masked_fill(~measured, torch.nan)
    median = torch.nanquantile(utilities, 0.5, dim=1, keepdim=True)
    harmful = near_sound & ~gold & measured & (utilities < median)
    batch, positive, negative = torch.where(gold.unsqueeze(2) & harmful.unsqueeze(1))
    gap = logits[batch, negative].float() - logits[batch, positive].float()
    weights = torch.where(missed[batch, positive], miss_weight, 1.0)
    return (functional.softplus(gap) * weights).sum() / max(1, gap.numel())
