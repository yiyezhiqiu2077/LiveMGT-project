import math
import torch
import torch.nn.functional as F
from livemgt.models.sparse import expand_edit_mask_for_halo

def generation_mask(original, model):
    c = model.config
    if c.supervise_target_halo and c.sparse_target_halo > 0:
        h, w = original.shape[-2:]
        grid = (h // 2, w // 2) if model.down_block.downsample is not None else (h, w)
        return expand_edit_mask_for_halo(original, (h, w), grid, c.sparse_target_halo)
    return original.bool()


def pseudo_mask(region, ratio, weights=None):
    """Sample an exact-size pseudo mask, optionally without replacement by weight."""
    flat = region.flatten(1)
    if (~flat.any(1)).any():
        raise ValueError('Empty generation region')
    if ratio.shape != (len(region),) or not torch.isfinite(ratio).all() or ((ratio < 0) | (ratio > 1)).any():
        raise ValueError('Expected one finite mask ratio in [0,1] per sample')
    count = (flat.sum(1) * ratio).round().long().clamp_min(1)
    if weights is None:
        # Uniform exact-count sampling, matching SFT/upstream DiMO's mask counts.
        order = torch.rand_like(flat.float()).masked_fill(~flat, 2).argsort(1).argsort(1)
    else:
        if weights.shape != region.shape or not torch.isfinite(weights).all() or (weights < 0).any():
            raise ValueError('Pseudo-mask weights must be finite, nonnegative and match the region')
        flat_weights = weights.float().flatten(1).masked_fill(~flat, 0)
        if ((flat_weights > 0).sum(1) < count).any():
            raise ValueError('Pseudo-mask weights must be positive for enough generation tokens')
        # Gumbel top-k is weighted sampling without replacement. Ranking supports
        # a different exact mask count per sample without a Python batch loop.
        uniform = torch.rand_like(flat_weights).clamp_(min=torch.finfo(torch.float32).tiny,
                                                        max=1 - torch.finfo(torch.float32).eps)
        score = flat_weights.clamp_min(torch.finfo(torch.float32).tiny).log()
        score = score - (-uniform.log()).log()
        order = score.masked_fill(~flat, -torch.inf).argsort(1, descending=True).argsort(1)
    q = (order < count[:, None]) & flat
    return q.reshape_as(region)


def signed_mask_distance(mask, region):
    """Discrete signed distance to a mask boundary on the token grid.

    Positive values are inside ``mask`` and negative values are in the exterior
    part of ``region``. Distances use an 8-connected (chessboard) metric, which
    is inexpensive on GPU and matches the square token receptive field. The two
    token bands adjacent to the boundary have magnitudes 0.5.
    """
    if mask.shape != region.shape or mask.ndim != 3:
        raise ValueError('Mask and generation region must have matching [B,H,W] shapes')
    mask, region = mask.bool(), region.bool()
    if (mask & ~region).any():
        raise ValueError('The original mask must be a subset of the generation region')
    distance = torch.zeros(mask.shape, device=mask.device, dtype=torch.float32)
    current = mask
    # A fixed bound avoids a device-to-host synchronization at every erosion.
    for depth in range(max(mask.shape[-2:])):
        eroded = -F.max_pool2d(-F.pad(current[:, None].float(), (1, 1, 1, 1)), 3, stride=1)
        eroded = eroded[:, 0].bool()
        distance.masked_fill_(current & ~eroded, depth + 0.5)
        current = eroded
    covered = mask
    for depth in range(max(mask.shape[-2:])):
        expanded = F.max_pool2d(covered[:, None].float(), 3, stride=1, padding=1)[:, 0].bool()
        band = expanded & ~covered & region
        distance.masked_fill_(band, -(depth + 0.5))
        covered = expanded
    if (region & ~mask & distance.eq(0)).any():
        raise ValueError('Generation region contains tokens unreachable from the edit mask')
    return distance


def region_weight_map(original, region, config, evidence=None, distance=None):
    """Build normalized Core--Boundary--Context weights on the token grid."""
    if not config or not config.get('enabled', False):
        return None
    original, region = original.bool(), region.bool()
    distance = signed_mask_distance(original, region) if distance is None else distance.float()
    if distance.shape != region.shape:
        raise ValueError('Region distance must match the generation region')
    core = original & (distance >= config['core_margin'])
    weights = (config['core_weight'] * core.float()
               + config['boundary_weight'] * torch.exp(-distance.abs() / config['boundary_sigma']))
    if evidence is not None:
        if evidence.shape != region.shape or not torch.isfinite(evidence).all() or (evidence < 0).any():
            raise ValueError('Teacher edit evidence must be finite, nonnegative and match the region')
        weights = weights + config['evidence_weight'] * evidence.float()
    weights = weights.masked_fill(~region, 0)
    # Preserve the effective loss scale: each sample has mean weight one in G.
    denominator = weights.flatten(1).sum(1)
    # Evidence-only ablation has uniform supervision if JS is zero everywhere.
    if evidence is not None and config["core_weight"] == config["boundary_weight"] == 0:
        weights = torch.where((denominator == 0)[:, None, None], region.float(), weights)
        denominator = weights.flatten(1).sum(1)
    if (denominator <= 0).any() or not torch.isfinite(denominator).all():
        raise ValueError('Region weights must have positive finite mass in every sample')
    scale = region.flatten(1).sum(1).float() / denominator
    return weights * scale[:, None, None]


@torch.no_grad()
def teacher_edit_evidence(conditional_logits, unconditional_logits, chunk_size=1024):
    """Normalized JS divergence between conditional/unconditional Teacher distributions."""
    if conditional_logits.shape != unconditional_logits.shape or conditional_logits.ndim != 4:
        raise ValueError('Teacher evidence expects matching [B,H,W,V] logits')
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError('Evidence chunk_size must be a positive integer')
    conditional_logits, unconditional_logits = conditional_logits.detach(), unconditional_logits.detach()
    log_z_c = torch.logsumexp(conditional_logits.float(), dim=-1)
    log_z_u = torch.logsumexp(unconditional_logits.float(), dim=-1)
    evidence = torch.zeros_like(log_z_c)
    log_two = math.log(2.0)
    for start in range(0, conditional_logits.shape[-1], chunk_size):
        end = min(start + chunk_size, conditional_logits.shape[-1])
        log_c = conditional_logits[..., start:end].float() - log_z_c[..., None]
        log_u = unconditional_logits[..., start:end].float() - log_z_u[..., None]
        log_m = torch.logaddexp(log_c, log_u) - log_two
        evidence.add_(0.5 * ((log_c.exp() * (log_c - log_m)).sum(-1)
                             + (log_u.exp() * (log_u - log_m)).sum(-1)))
    return (evidence / log_two).clamp_(0, 1)
