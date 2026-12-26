import math
import torch
import torch.nn.functional as F
from livemgt.distillation.modeling import generate_one_step, predict
from livemgt.distillation.region import pseudo_mask, signed_mask_distance, region_weight_map, teacher_edit_evidence

def masked_mean(values, mask):
    return ((values * mask).flatten(1).sum(1) / mask.flatten(1).sum(1).clamp_min(1)).mean()


def fkl_surrogate(student_logits, teacher_logits, auxiliary_logits, q, weights=None):
    """DiMO FKL logit gradient p_aux - p_teacher; normalized per edited sample.

    Follows upstream train_DIMO_Meissonic.py FKL/MSE gradient injection,
    with explicit per-sample Q normalization for regional training.
    All logits use [B,H,W,V].
    """
    direction = (auxiliary_logits.float().softmax(-1) - teacher_logits.float().softmax(-1)).detach()
    z = student_logits.float()
    loss = 0.5 * (z - (z - direction).detach()).square().sum(-1)
    if weights is not None:
        if weights.shape != q.shape or not torch.isfinite(weights).all() or (weights < 0).any():
            raise ValueError('FKL weights must be finite, nonnegative and match Q')
        loss = loss * weights
    return masked_mean(loss, q)


def auxiliary_ce(logits, sampled_tokens, q, label_smoothing=0.1):
    loss = F.cross_entropy(logits.movedim(-1, 1).float(), sampled_tokens.detach(),
                           label_smoothing=label_smoothing, reduction='none')
    return masked_mean(loss, q)


def distillation_losses(teacher, student, auxiliary, source, original, region, mask_id,
                        conditions, empty_conditions, ratio, r_init=1.0, diagnostics=None,
                        teacher_cfg=4.0, noise_emb_perturb=0.0, region_weighting=None):
    if isinstance(teacher_cfg, bool) or not math.isfinite(teacher_cfg) or teacher_cfg < 1:
        raise ValueError('teacher_cfg must be finite and >=1')
    if (not torch.equal(conditions['target_edit_mask'], original)
            or not torch.equal(empty_conditions['target_edit_mask'], original)):
        raise ValueError('Transformer must receive the original edit mask')
    logits, sampled = generate_one_step(student, source, original, mask_id, conditions,
                                        r_init=r_init, return_logits=True, noise_emb_perturb=noise_emb_perturb)
    with torch.no_grad():
        distance = signed_mask_distance(original, region) if region_weighting and region_weighting.get('enabled') else None
        geometry_weights = region_weight_map(original, region, region_weighting, distance=distance)
        if geometry_weights is not None and region_weighting['weighted_pseudo_mask']:
            q = pseudo_mask(region, ratio, geometry_weights)
        else:
            q = pseudo_mask(region, ratio)
        corrupted = torch.where(q, mask_id, sampled)
        conditional = predict(teacher, corrupted, ratio, conditions)
        unconditional = predict(teacher, corrupted, ratio, empty_conditions)
        teacher_logits = unconditional + teacher_cfg * (conditional - unconditional)
        evidence = (teacher_edit_evidence(conditional, unconditional,
                                          region_weighting['evidence_chunk_size'])
                    if geometry_weights is not None and region_weighting['evidence_weight'] > 0 else None)
        if region_weighting and not region_weighting.get("geometry_loss", True):
            loss_weights = None
            if evidence is not None:
                loss_weights = region_weight_map(
                    original, region, {**region_weighting, "core_weight": 0, "boundary_weight": 0},
                    evidence, distance,
                )
        else:
            loss_weights = region_weight_map(original, region, region_weighting, evidence, distance)
        # Only the gradient-enabled Auxiliary forward owns its DDP reducer.
        auxiliary_logits = predict(getattr(auxiliary, 'module', auxiliary), corrupted, ratio, conditions)
    student_loss = fkl_surrogate(logits, teacher_logits, auxiliary_logits, q, loss_weights)
    if diagnostics is not None:
        diagnostics(logits, teacher_logits, auxiliary_logits, q, sampled, region,
                    weights=loss_weights, evidence=evidence, distance=distance)
    return student_loss, (corrupted, sampled, q, ratio)
