# LiveMGT: Real-Time Interactive Image Editing with Sparse Masked Generative Transformers

[Project page](https://yiyezhiqiu2077.github.io/LiveMGT/) · [Interactive demo](https://yiyezhiqiu2077.github.io/LiveMGT/assets/LiveMGT_Interactive.mp4) · [EditMGT base weights](https://huggingface.co/WeiChow/EditMGT)

LiveMGT edits an image from a text instruction and a region mask. The iterative model updates sparse target tokens while reusing text and reference attention states. LiveMGT-Distilled produces the edited token grid in a single EMA forward pass.

![LiveMGT architecture](assets/pipeline.png)

## Installation

Use Python 3.10 or later with a PyTorch build suited to your device.

```bash
pip install -e .
pip install -e '.[training]'       # SFT and CBC
bash scripts/setup_benchmark_env.sh
```

Install `.[training,tracking]` for optional WandB logging and pass `--report_to wandb` to SFT. Benchmark dependencies are optional for image inference.

## Checkpoint preparation

Download the published EditMGT base components, or point the commands below at an existing local copy.

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download("WeiChow/EditMGT", local_dir="checkpoint/EditMGT", allow_patterns=["editmgt/*", "text_encoder/*", "tokenizer/*", "llm_encoder/*", "vqvae/*", "scheduler/*"])'
```

Use a local LiveMGT SFT checkpoint for iterative editing and a local CBC checkpoint or EMA export for one-step editing. Keep the frozen EditMGT components in a separate directory if they are absent from the model directory.

## Quick start

```bash
python examples/inference.py --model-path /path/to/sft/checkpoint-8000 \
  --base-model-path checkpoint/EditMGT --image source.png --mask mask.png \
  --prompt "Make the car red." --steps 18 --output edited.png

python examples/inference.py --model-path /path/to/ema-export \
  --base-model-path checkpoint/EditMGT --image source.png --mask mask.png \
  --prompt "Make the car red." --steps 1 --output edited-ema.png
```

White mask pixels mark the region to edit. The default output has the source image dimensions. Set `--output-size model` to keep the model resolution.

```python
from PIL import Image
from livemgt import LiveMGTPipeline

editor = LiveMGTPipeline.from_pretrained(
    "/path/to/ema-export", base_model_path="checkpoint/EditMGT"
)
with Image.open("source.png") as source, Image.open("mask.png") as mask:
    editor(source, mask, "Make the car red.").save("edited.png")
```

![Representative edits from the LiveMGT manuscript](assets/qualitative.png)

## Training

Prepare local copies of the Inter-Edit, MagicBrush and MaskEdit-10K train splits and an English translation overlay for Inter-Edit. The translation script accepts a local Qwen3.5-9B model in a vLLM environment.

```bash
bash scripts/prepare_data.sh --data-dir /path/to/Inter-Edit \
  --model /path/to/Qwen3.5-9B --num-gpus 1 --output-dir /path/to/train-translations

accelerate launch -m livemgt.training.sft --config configs/sft.yaml \
  --instance_data_dir /path/to/Inter-Edit --magicbrush_data_dir /path/to/MagicBrush \
  --maskedit_data_dir /path/to/MaskEdit-10K \
  --inter_edit_translations_dir /path/to/train-translations

accelerate launch -m livemgt.distillation.trainer --config configs/cbc_distillation.yaml \
  --teacher-dir runs/livemgt_sft/checkpoint-8000 --inter-edit-root /path/to/Inter-Edit \
  --magicbrush-root /path/to/MagicBrush --maskedit-root /path/to/MaskEdit-10K \
  --inter-edit-translations-dir /path/to/train-translations

python -m livemgt.distillation.export --checkpoint runs/livemgt_cbc/checkpoint-4000 \
  --model ema --output checkpoints/livemgt-ema
```

SFT runs for 8,000 updates and CBC for 4,000 Student updates. See the [configuration guide](docs/release_configuration.md) for resume options and the 2,000-update SFT and 500-update CBC ablations.

## Evaluation

Choose `--backend vanilla`, `--backend livemgt` or `--backend livemgt_distilled` explicitly. The released YAML files set BF16, 1024-pixel generation and the dataset defaults.

```bash
python -m evaluation.inter_edit --config configs/evaluation/inter_edit.yaml --backend livemgt \
  --data-dir /path/to/Inter-Edit --checkpoint runs/livemgt_sft/checkpoint-8000 \
  --alpha-clip-ckpt /path/to/alpha-clip-vit-l-14.pth --output-dir outputs/inter_edit

python -m evaluation.magicbrush --config configs/evaluation/magicbrush.yaml --backend livemgt_distilled \
  --data-dir /path/to/MagicBrush-test --checkpoint checkpoints/livemgt-ema \
  --output-dir outputs/magicbrush

python -m evaluation.pie_bench --config configs/evaluation/pie_bench.yaml --backend vanilla \
  --data-dir /path/to/PIE-Bench --model-path checkpoint/EditMGT --output-dir outputs/pie_bench
```

The release presets use the original English Inter-Edit test subset and official single-turn MagicBrush Test. See the [evaluation notes](docs/release_configuration.md#evaluation) for scoring details and the [baseline adapters](evaluation/baselines/README.md) for the other methods.

## Citation

```bibtex
@unpublished{zhang_livemgt,
  title  = {LiveMGT: Real-Time Interactive Image Editing with Sparse Masked Generative Transformers},
  author = {Zhang, Yuyang and Shi, Qingyu and Tan, Yue and Yuan, Haobo and Xu, Shilin and
            Bai, Jinbin and Wu, Shengqiong and Wang, Kai and Tong, Yunhai and Li, Xiangtai},
  note   = {Manuscript},
  url    = {https://yiyezhiqiu2077.github.io/LiveMGT/}
}
```

## Acknowledgments

This implementation builds on [EditMGT](https://github.com/weichow23/EditMGT) and Di[M]O (*Distilling Masked Diffusion Models into One-step Generator*, ICCV 2025). See [LICENSE](LICENSE) for licensing and inherited notices.
