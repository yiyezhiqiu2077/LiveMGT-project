from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from livemgt import LiveMGTPipeline
from livemgt.models.components import prepare_cond_token
from livemgt.training.checkpoint import claim_output_directory, record_training_config, resolve_resume_checkpoint


def test_vq_chunking_preserves_order_and_partial_batch():
    model = SimpleNamespace(
        encode=lambda x: SimpleNamespace(latents=x),
        quantize=lambda x: (None, None, (None, None, x.flatten())),
    )
    pixels = torch.arange(15).reshape(5, 1, 1, 3)
    for chunk in (1, 2, 4, 8, None):
        torch.testing.assert_close(prepare_cond_token(chunk, pixels, model), pixels.reshape(5, 3))


def test_output_directory_lock_and_explicit_resume(tmp_path):
    root = tmp_path / "run"
    args = SimpleNamespace(output_dir=root, resume_from_checkpoint="latest")
    accelerator = SimpleNamespace(print=lambda message: None)
    with pytest.raises(FileNotFoundError):
        resolve_resume_checkpoint(args, accelerator)
    assert not root.exists()
    with claim_output_directory(root):
        with pytest.raises(BlockingIOError):
            claim_output_directory(root)
        record_training_config(root, {"max_train_steps": 8000}, 0)
    with pytest.raises(FileExistsError):
        claim_output_directory(root)
    checkpoint = root / "checkpoint-100"
    checkpoint.mkdir()
    with pytest.raises(FileNotFoundError, match="Incomplete"):
        resolve_resume_checkpoint(args, accelerator)
    (checkpoint / "transformer").mkdir()
    for name in ("transformer/config.json", "optimizer.bin", "scheduler.bin"):
        (checkpoint / name).touch()
    assert resolve_resume_checkpoint(args, accelerator) == str(checkpoint)
    with claim_output_directory(root, checkpoint):
        another = record_training_config(root, {"max_train_steps": 8000, "seed": 1}, 100)
        assert another.is_file()
    with pytest.raises(FileExistsError):
        claim_output_directory(root, tmp_path / "other" / "checkpoint-100")
    args.resume_from_checkpoint = str(root / "checkpoint-999")
    with pytest.raises(FileNotFoundError):
        resolve_resume_checkpoint(args, accelerator)


@pytest.mark.parametrize("distilled", [False, True])
def test_public_inference_output_size(distilled, monkeypatch):
    from livemgt.distillation import inference

    class Editor:
        def __init__(self, *args, resolution, **kwargs):
            self.resolution = resolution

        def edit(self, source, mask, prompt, *, seed, output_size):
            size = source.size if output_size == "input" else (self.resolution, self.resolution)
            return Image.new("RGB", size), {}

    monkeypatch.setattr(inference, "OneStepEditor", Editor)
    pipe = LiveMGTPipeline()
    pipe.model = SimpleNamespace(config=SimpleNamespace(sparse_target=True, condition_cache_threshold=1.0))
    pipe.pipeline = lambda **kwargs: SimpleNamespace(images=[Image.new("RGB", (kwargs["width"], kwargs["height"]))])
    pipe.device, pipe.dtype = "cpu", torch.float32
    pipe.components, pipe.origin, pipe.distilled = (), {"config": {}}, distilled
    image, mask = Image.new("RGB", (64, 32)), Image.new("L", (64, 32), 255)
    assert pipe(image, mask, "Make it red", resolution=32).size == (64, 32)
    assert pipe(image, mask, "Make it red", resolution=32, output_size="model").size == (32, 32)
