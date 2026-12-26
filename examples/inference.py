"""Edit one image using a local LiveMGT or distilled EMA checkpoint."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model-path", "image", "mask", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--base-model-path", type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--output-size", choices=("input", "model"), default="input")
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    args = parser.parse_args()

    import torch
    from PIL import Image
    from livemgt import LiveMGTPipeline

    pipe = LiveMGTPipeline.from_pretrained(
        args.model_path, base_model_path=args.base_model_path, device=args.device,
        dtype=torch.bfloat16 if args.dtype == "bf16" else torch.float32,
    )
    with Image.open(args.image) as source, Image.open(args.mask) as mask:
        result = pipe(source, mask, args.prompt, resolution=args.resolution,
                      seed=args.seed, num_inference_steps=args.steps, output_size=args.output_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.save(args.output)


if __name__ == "__main__":
    main()
