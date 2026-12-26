# Training and evaluation configuration

## Training

The base model directory contains `editmgt/`, `text_encoder/`, `tokenizer/`, `llm_encoder/`, `vqvae/` and `scheduler/`. CLI paths override the values in the recipe. The official data mixture is 90% Inter-Edit, 5% MagicBrush and 5% MaskEdit-10K, all from their training splits. The Inter-Edit reader applies the English overlay and excludes text-editing instructions.

| Recipe | Updates | Resolution | Region and attention | Optimization |
| --- | ---: | ---: | --- | --- |
| SFT | 8,000 | 1024 | Halo 0, token-type RoPE, region-size conditioning, threshold 1.0 | 8-bit AdamW, constant LR 0.0001, batch 4 per rank, accumulation 8, per-sample masked CE |
| CBC | 4,000 Student updates | 1024 | Teacher threshold 1.0, Halo 1 for distillation, geometry-guided pseudo masks and JS weighting | AdamW, LR 0.000001 with 100 warmup updates, BF16, effective batch 256 separately for Student and Auxiliary |

CBC requires an explicit Teacher directory. When present, checkpoint metadata must report 8,000 completed steps. Legacy checkpoints without this metadata can still load with a warning. Set `--allow-historical-teacher-profile` to use a Teacher trained at a different saved prefix threshold. Each invocation records the effective options under its run's `training_configs/`.

Resume SFT with `--resume_from_checkpoint latest` or an explicit checkpoint directory. Resume CBC with `--resume latest` or an explicit checkpoint from the same run. Use a fresh output directory to start a new run.

### Ablations

Use the same data paths as in the README. Select a new output directory for each variant.

```bash
accelerate launch -m livemgt.training.sft --config configs/ablations/sft.yaml \
  --ablation no_token_type_rope --output_dir runs/ablations/sft-no-rope \
  --instance_data_dir /path/to/Inter-Edit --magicbrush_data_dir /path/to/MagicBrush \
  --maskedit_data_dir /path/to/MaskEdit-10K \
  --inter_edit_translations_dir /path/to/train-translations

accelerate launch -m livemgt.distillation.trainer --config configs/ablations/cbc_distillation.yaml \
  --variant without_w --output-dir runs/ablations/cbc-no-w \
  --teacher-dir runs/livemgt_sft/checkpoint-8000 --inter-edit-root /path/to/Inter-Edit \
  --magicbrush-root /path/to/MagicBrush --maskedit-root /path/to/MaskEdit-10K \
  --inter-edit-translations-dir /path/to/train-translations
```

SFT variants include `mask_control`, `no_region_size` and `no_token_type_rope`. CBC variants are `dimo`, `g_only`, `w_only`, `g_w`, `without_g`, `without_w` and `full_cbc`. To score a sparse model with joint attention, use the Teacher compatibility entry:

```bash
python -m evaluation.distilled --benchmark inter_edit --backend teacher \
  --checkpoint /path/to/no-condition-isolation --data-dir /path/to/Inter-Edit \
  --bf16 --alpha-clip-ckpt /path/to/alpha-clip-vit-l-14.pth --output-dir outputs/joint-attention
```

The matched dense/sparse/cache efficiency experiment is available through `scripts/ablations/run_efficiency_ablation.sh`.

## Evaluation

| Dataset | Released preset | Metrics |
| --- | --- | --- |
| Inter-Edit | Test, original English annotations. Exclude missing and empty masks from regional scoring. | AlexNet LPIPS, regional AlphaCLIP ViT-L/14, boundary distortion |
| MagicBrush | Official Test, each turn evaluated independently from its ground-truth source. | L1, L2, CLIP-I, DINO |
| PIE-Bench | Full v1 annotation set, editing instructions, score at 512×512. | Structure distance, background PSNR/LPIPS/MSE/SSIM, global and edit-region CLIP |

All three presets run BF16, batch size one per GPU, seed 42 and one warmup. Native EditMGT uses 36 steps and CFG 6 without a mask. LiveMGT uses 18 steps and CFG 6, and EMA uses one step and CFG 1. Both use the annotated mask. Latency includes tensor conversion, text and source encoding, Transformer inference and VQ decoding. Timing excludes resizing, mask setup, loading, I/O and scoring. Predictions retain the benchmark's native alignment and existing metric formulas.

The presets cover original-English Inter-Edit and single-turn MagicBrush. For the manuscript's expanded English set, supply the translation overlay with `--translations-dir`. Use `--mode both` to include sequential MagicBrush edits. Keep these outputs separate from the default presets.
