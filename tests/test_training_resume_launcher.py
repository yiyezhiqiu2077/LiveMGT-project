"""Exercise the release launcher's explicit resume contract without CUDA."""
import os
from pathlib import Path
import subprocess

import pytest


@pytest.fixture
def launcher(tmp_path):
    binary = tmp_path / "accelerate"
    binary.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    binary.chmod(0o755)
    env = {**os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"]}
    root = Path(__file__).resolve().parents[1]

    def invoke(script, *args):
        return subprocess.run(
            ["bash", str(root / "scripts" / script), *args],
            env=env, check=True, capture_output=True, text=True,
        ).stdout.splitlines()

    return invoke


def test_sft_default_starts_fresh(launcher):
    assert launcher("train_sft.sh") == [
        "launch", "-m", "livemgt.training.sft", "--config", "configs/sft.yaml",
    ]


@pytest.mark.parametrize("checkpoint", ["latest", "/tmp/run/checkpoint-8000"])
def test_sft_only_resumes_elected_checkpoint(launcher, checkpoint):
    args = launcher("train_sft.sh", "--resume_from_checkpoint", checkpoint, "--require_resume")
    assert args[-3:] == ["--resume_from_checkpoint", checkpoint, "--require_resume"]


def test_distillation_explicit_teacher_and_resume(launcher):
    args = launcher("train_distillation.sh", "--teacher-dir", "/tmp/teacher", "--resume", "latest")
    assert args == [
        "launch", "-m", "livemgt.distillation.trainer", "--config", "configs/cbc_distillation.yaml",
        "--teacher-dir", "/tmp/teacher", "--resume", "latest",
    ]
