"""Public inference facade for full SFT checkpoints and distilled EMA exports."""
import warnings
from pathlib import Path


class LiveMGTPipeline:
    @classmethod
    def from_pretrained(cls, model_path, *, base_model_path=None, device=None, dtype=None):
        import torch

        device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        dtype = torch.bfloat16 if dtype is None else dtype
        if dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("Supported inference dtypes are torch.bfloat16 and torch.float32")
        path = Path(model_path).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(path)
        base = Path(base_model_path).expanduser().resolve() if base_model_path else path
        distilled = (path / "export.json").is_file() or (path / "COMPLETE").is_file()
        folders = ("text_encoder", "tokenizer", "llm_encoder", "vqvae", "scheduler")
        if any(not (base / name).is_dir() for name in folders):
            raise FileNotFoundError(f"Frozen EditMGT components are missing from {base}; pass base_model_path")
        instance = cls()
        instance.device = device
        instance.dtype = dtype
        instance.distilled = distilled
        if distilled:
            from livemgt.distillation.inference import load_components, load_role

            instance.model, instance.origin = load_role(path, "ema")
            instance.components = load_components(base, device, "bf16" if dtype == torch.bfloat16 else "no")
        else:
            from livemgt.models.components import init_edit_mgt

            folder = next((candidate for candidate in (path / "transformer", path / "editmgt", path)
                           if (candidate / "config.json").is_file()), None)
            if folder is None:
                raise FileNotFoundError(f"No Transformer config in {path}")
            instance.pipeline = init_edit_mgt(device, enable_bf16=dtype == torch.bfloat16,
                                             base_model_path=str(base), transformer_path=str(folder))
            instance.model = instance.pipeline.transformer
            for component in (instance.model, instance.pipeline.vqvae, instance.pipeline.text_encoder,
                              instance.pipeline.text_encoder_t5):
                if component is not None:
                    component.eval().requires_grad_(False)
        profile = instance.model.config
        if profile.cache_conditioning and profile.condition_cache_threshold != 1.0:
            warnings.warn(f"Using the saved context threshold {profile.condition_cache_threshold}; "
                          "the LiveMGT paper protocol uses 1.0.", stacklevel=2)
        return instance

    def __call__(self, image, mask, prompt, *, resolution=1024, num_inference_steps=None,
                 guidance_scale=None, seed=42, output_size="input"):
        import torch
        from PIL import Image
        from livemgt.data.masks import normalize_edit_mask_image, resize_binary_edit_mask

        if not isinstance(resolution, int) or resolution < 32 or resolution % 32:
            raise ValueError("Resolution must be a positive multiple of 32")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Provide a nonempty edit instruction")
        if output_size not in ("input", "model"):
            raise ValueError("output_size must be 'input' or 'model'")
        image = image.convert("RGB")
        input_size = image.size
        mask = normalize_edit_mask_image(mask)
        if self.distilled:
            if num_inference_steps not in (None, 1) or guidance_scale not in (None, 1.0):
                raise ValueError("Distilled EMA uses one step with guidance 1")
            from livemgt.distillation.inference import OneStepEditor

            editor = OneStepEditor(
                self.model, *self.components, device=self.device, resolution=resolution,
                precision="bf16" if self.dtype == torch.bfloat16 else "no",
                lora_part_enable=self.origin["config"].get("lora_part_enable", True),
            )
            return editor.edit(image, mask, prompt, seed=seed, output_size=output_size)[0]

        if num_inference_steps is not None and num_inference_steps < 1:
            raise ValueError("Inference steps must be positive")
        if not self.model.config.sparse_target:
            warnings.warn("This checkpoint uses dense target attention.", stacklevel=2)
        size = (resolution, resolution)
        mask = resize_binary_edit_mask(mask, size)
        if not mask.getbbox():
            raise ValueError("Provide a nonempty edit mask")
        result = self.pipeline(
            prompt=prompt, reference_image=image.resize(size, Image.Resampling.BILINEAR),
            mask_image=mask, height=resolution, width=resolution,
            edit_only_diffusion=True, sparse_target=self.model.config.sparse_target,
            sparse_target_halo=None, preserve_unmasked_pixels=False,
            num_inference_steps=18 if num_inference_steps is None else num_inference_steps,
            guidance_scale=6.0 if guidance_scale is None else guidance_scale,
            reference_kv_cache_threshold=self.model.config.condition_cache_threshold,
            generator=torch.Generator(device=self.device).manual_seed(seed),
            lora_part_enable=self.model.config.sparse_target,
        ).images[0]
        return result.resize(input_size, Image.Resampling.BICUBIC) if output_size == "input" else result
