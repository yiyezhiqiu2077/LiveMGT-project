"""Mask invariants and the upstream DiMO forward-KL logit gradient."""
import copy
import math
import torch
import torch.nn.functional as F
from livemgt.models.sparse import expand_edit_mask_for_halo




















def composite_pixels(decoded, source, original_pixel_mask):
    return torch.where(original_pixel_mask.bool(), decoded, source)






def predict(model, tokens, ratio, conditions, noise_emb_perturb=0.0):
    mode = getattr(getattr(model, 'module', model), 'config').time_conditioning
    logits = model(hidden_states=tokens, timestep=ratio if mode == 'mask_ratio' else ratio * 1000,
                   mask_ratio=ratio, sparse_target=True, noise_emb_perturb=noise_emb_perturb, **conditions)
    return logits.movedim(1, -1)




def generate_one_step(student, source, original, mask_id, conditions, r_init=1.0, return_logits=False,
                      noise_emb_perturb=0.0):
    """Official random-code initialization within G, with source hard lock outside.

    r_init=1 masks all of G for editing. The r_init=0.5 ablation masks half
    of initially uniform VQ codes in G, rather than leaking source/GT into G.
    Gradients on the returned logits are enabled only in the Student phase;
    Auxiliary target generation and previews call this under no_grad.
    """
    if isinstance(r_init, bool) or not math.isfinite(r_init) or not 0 < r_init <= 1:
        raise ValueError('r_init must be finite and in (0,1]')
    if not torch.equal(conditions['target_edit_mask'], original):
        raise ValueError('Transformer must receive the original edit mask')
    bare_student = getattr(student, 'module', student)
    region = generation_mask(original, bare_student)
    ratio = torch.full((len(source),), r_init, device=source.device, dtype=torch.float32)
    with torch.no_grad():
        if r_init == 1:
            initial = torch.where(region, mask_id, source)
        else:
            random_codes = torch.randint(bare_student.config.codebook_size, source.shape, device=source.device)
            initial = torch.where(region, random_codes, source)
            initial = torch.where(pseudo_mask(region, ratio), mask_id, initial)
    logits = predict(student, initial, ratio, conditions, noise_emb_perturb=noise_emb_perturb)
    with torch.no_grad():
        sampled = torch.distributions.Categorical(logits=logits.float()).sample()
        sampled = torch.where(region, sampled, source)
    return (logits, sampled) if return_logits else sampled

from livemgt.distillation.region import generation_mask, pseudo_mask
