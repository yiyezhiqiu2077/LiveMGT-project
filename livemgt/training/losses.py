from typing import Optional

import torch
import torch.nn.functional as F


def prepare_edit_only_corruption(
    target_tokens: torch.Tensor,
    source_tokens: torch.Tensor,
    token_edit_mask: torch.Tensor,
    mask_probability: torch.Tensor,
    mask_token_id: int,
    random_scores: Optional[torch.Tensor] = None,
):
    """Mask/supervise a generation region, including halo when the caller enables it."""
    if target_tokens.shape != source_tokens.shape or target_tokens.shape != token_edit_mask.shape:
        raise ValueError("target, source, and token edit mask must have identical [B,N] shapes")
    token_edit_mask = token_edit_mask.bool()
    edit_count = token_edit_mask.sum(dim=-1)
    if (edit_count == 0).any():
        raise ValueError("Every sample must contain at least one editable token")
    if random_scores is None:
        random_scores = torch.rand(target_tokens.shape, device=target_tokens.device)
    random_scores = random_scores.masked_fill(~token_edit_mask, 2.0)
    edit_rank = random_scores.argsort(dim=-1).argsort(dim=-1)
    masked_count = (edit_count * mask_probability).round().long().clamp(min=1)
    corruption_mask = token_edit_mask & (edit_rank < masked_count.unsqueeze(-1))
    clean_composite = torch.where(token_edit_mask, target_tokens, source_tokens)
    input_tokens = torch.where(corruption_mask, mask_token_id, clean_composite)
    loss_mask = token_edit_mask & corruption_mask
    labels = torch.where(loss_mask, target_tokens, -100)
    if (loss_mask & ~token_edit_mask).any():
        raise AssertionError("Preserve-region token entered the generation loss")
    return input_tokens, labels, corruption_mask, loss_mask


def masked_token_cross_entropy(logits, labels, batch_size, reduction):
    if reduction == "sample":
        token_loss = F.cross_entropy(
            logits, labels.reshape(-1), ignore_index=-100, reduction="none",
        ).reshape(batch_size, -1)
        supervised = (labels.reshape(batch_size, -1) != -100).sum(dim=-1)
        sample_loss = token_loss.sum(dim=-1) / supervised.clamp(min=1)
        return sample_loss.sum() / (supervised > 0).sum().clamp(min=1)
    return F.cross_entropy(logits, labels.reshape(-1), ignore_index=-100, reduction="mean")
