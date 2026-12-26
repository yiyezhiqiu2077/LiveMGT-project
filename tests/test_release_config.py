from pathlib import Path

import pytest
import torch
from diffusers import VQModel
from PIL import Image

from livemgt.distillation.config import resolve_config, set_effective_batch
from livemgt.models.components import set_inference_cache_threshold
from livemgt.pipeline import Pipeline
from livemgt.scheduler import Scheduler
from livemgt.training.config import sft_defaults
from tests.test_sparse_target import tiny_model

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(("world_size", "accumulation"), [(8, 32), (4, 64), (2, 128)])
def test_release_training_recipes(world_size, accumulation):
    sft = sft_defaults(ROOT / "configs/sft.yaml", None)
    assert sft["dataset_split"] == "train"
    assert sft["condition_cache_threshold"] == sft["validation_reference_kv_cache_threshold"] == 1.0
    assert sft["max_train_steps"] == 8000
    cbc = resolve_config(ROOT / "configs/cbc_distillation.yaml", {})
    assert cbc["dataset_split"] == "train"
    assert cbc["max_steps"] == 4000
    assert cbc["expected_profile"]["condition_cache_threshold"] == 1.0
    set_effective_batch(cbc, world_size)
    assert cbc["gradient_accumulation"] == accumulation
    with pytest.raises(ValueError, match="not divisible"):
        set_effective_batch(cbc, 3)


def test_saved_profile_and_strict_first_forward_cfg_cache():
    model = tiny_model(sparse=True).eval()
    model.set_time_conditioning("mask_ratio")
    model.enable_condition_cache_training(0.8)
    set_inference_cache_threshold(model)
    assert model.config.condition_cache_threshold == 0.8
    model.enable_condition_cache_training(1.0)

    vq = VQModel(block_out_channels=(16,), latent_channels=4, vq_embed_dim=4,
                 num_vq_embeddings=31, norm_num_groups=4).eval()
    pipe = Pipeline(vq, None, None, model, Scheduler(mask_token_id=31), None, None)
    pipe.set_progress_bar_config(disable=True)
    args = dict(prompt_embeds=torch.randn(1, 8), encoder_hidden_states=torch.randn(1, 3, 24),
                negative_prompt_embeds=torch.zeros(1, 8), negative_encoder_hidden_states=torch.zeros(1, 3, 24),
                reference_image=[Image.new("RGB", (16, 16), (80, 140, 50))],
                mask_image=torch.ones(1, 1, 16, 16), edit_only_diffusion=True, sparse_target=True,
                height=16, width=16, num_inference_steps=4, guidance_scale=2.0,
                output_type="latent", reference_kv_cache_threshold=1.0)
    cached = pipe(**args, generator=torch.Generator().manual_seed(12)).images
    report = pipe.last_condition_cache_info
    assert report["capture_step"] == 0
    assert report["reuse_steps"] == [1, 2, 3]
    assert report["approximate_early_snapshot"] is False
    recomputed = pipe(**args, generator=torch.Generator().manual_seed(12),
                      use_condition_kv_cache=False).images
    torch.testing.assert_close(cached, recomputed, rtol=0, atol=0)
