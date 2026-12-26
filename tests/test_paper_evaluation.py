from pathlib import Path
from types import SimpleNamespace

import pytest

from evaluation import inter_edit, magicbrush, pie_bench
from evaluation.config import check_prefix_profile
from evaluation.data import magicbrush_tasks


@pytest.mark.parametrize("entry", [inter_edit, magicbrush, pie_bench])
@pytest.mark.parametrize(("backend", "steps", "cfg", "mask"), [
    ("vanilla", 36, 6.0, "none"),
    ("livemgt", 18, 6.0, "provided"),
    ("livemgt_distilled", 1, 1.0, "provided"),
])
def test_paper_presets(entry, backend, steps, cfg, mask):
    argv = ["--backend", backend]
    if backend != "vanilla":
        argv += ["--checkpoint", "/example/checkpoint"]
    args = entry.parse_args(argv=argv, require_backend=True)
    assert args.bf16 and args.resolution == 1024 and args.seed == 42 and args.warmup == 1
    assert args.limit is None and args.paper_prefix_threshold == 1.0
    assert (args.num_inference_steps, args.guidance_scale, args.mask_mode) == (steps, cfg, mask)
    if entry is inter_edit:
        assert args.language == "en" and args.translations_dir is None
        assert args.metrics == "lpips,alpha-in,alpha-out,boundary"
    elif entry is magicbrush:
        assert (args.split, args.mode, args.metrics) == ("test", "single", "l1,l2,clip-i,dino")
    else:
        assert args.metric_resolution == 512 and args.prompt_field == "editing_instruction"
        assert len(args.edit_category_list) == 10


def test_config_file_is_used_and_backend_is_required(tmp_path):
    preset = tmp_path / "custom.yaml"
    preset.write_text("""benchmark: inter_edit
required_prefix_threshold: 1.0
defaults: {seed: 123, bf16: true}
backends:
  livemgt: {num_inference_steps: 18, guidance_scale: 6}
""")
    for argv in (["--config", str(preset)], ["--checkpoint", "model"]):
        with pytest.raises(SystemExit):
            inter_edit.parse_args(argv=argv, require_backend=True)
    args = inter_edit.parse_args(argv=["--config", str(preset), "--backend", "livemgt", "--checkpoint", "model"])
    assert args.seed == 123 and args.checkpoint == Path("model")
    profile = SimpleNamespace(sparse_target=True, cache_conditioning=True,
                              time_conditioning="mask_ratio", condition_cache_threshold=0.8)
    with pytest.raises(ValueError, match="prefix threshold 1.0"):
        check_prefix_profile(profile, args)
    assert profile.condition_cache_threshold == 0.8


def test_paper_magicbrush_uses_each_turn_ground_truth_source():
    args = magicbrush.parse_args(argv=["--backend", "vanilla"])
    turns = [{"session_id": "a", "turn": n, "source": f"ground-truth-{n}"} for n in (1, 2)]
    selection, _ = magicbrush_tasks({"a": turns}, args.mode)
    assert [task["source"] for task in selection] == ["ground-truth-1", "ground-truth-2"]
    assert all("input_prediction_key" not in task for task in selection)
