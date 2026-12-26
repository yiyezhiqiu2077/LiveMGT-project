"""Compatibility checks for deliberate changes to a resumed training recipe."""
import fcntl
import hashlib
import json
import math
import os
import shutil
from tempfile import NamedTemporaryFile
from pathlib import Path


def condition_cache_transition(saved_config, current_config, allow_threshold_change=False):
    """Allow an explicit threshold migration, keeping the cache mode unchanged."""
    saved_enabled = bool(saved_config.get("cache_conditioning", False))
    current_enabled = bool(current_config.get("cache_conditioning", False))
    if saved_enabled != current_enabled:
        raise ValueError("Checkpoint cache-conditioning mode differs from this run; --cache_conditioning must match")
    if not current_enabled:
        return None
    # Missing fields in historical checkpoints denote their original 0.3
    # phase; current runs use 0.8 and record that migration explicitly.
    previous = float(saved_config.get("condition_cache_threshold", 0.3))
    current = float(current_config.get("condition_cache_threshold", 0.8))
    if any(not math.isfinite(value) or not 0 < value <= 1 for value in (previous, current)):
        raise ValueError("Checkpoint and current condition-cache thresholds must be finite and in (0,1]")
    if previous == current:
        return None
    if not allow_threshold_change:
        raise ValueError(
            f"Checkpoint condition-cache threshold {previous} differs from requested {current}. "
            "Use --allow_condition_cache_threshold_change_on_resume for intentional continued training "
            "with the new attention phase."
        )
    return {"previous_threshold": previous, "current_threshold": current}


def record_condition_cache_transition(output_dir, checkpoint, transition):
    """Keep distinct transitions without modifying the source checkpoint."""
    record = {"resume_checkpoint": str(Path(checkpoint).resolve()), **transition}
    payload = json.dumps(record, indent=2) + "\n"
    digest = hashlib.sha256(payload.encode()).hexdigest()[:16]
    directory = Path(output_dir) / "condition_cache_transitions"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{Path(checkpoint).name}_{digest}.json"
    path.write_text(payload, encoding="utf-8")
    return path


def _checkpoint_directories(output_dir):
    return sorted(
        (path for path in Path(output_dir).glob("checkpoint-*")
         if path.is_dir() and not path.is_symlink() and path.name.removeprefix("checkpoint-").isdigit()),
        key=lambda path: int(path.name.removeprefix("checkpoint-")),
    )


def save_checkpoint(args, accelerator, global_step, logger):
    save_path = Path(args.output_dir) / f"checkpoint-{global_step}"
    accelerator.save_state(save_path)
    if accelerator.is_main_process:
        (save_path / "training_state.json").write_text(
            json.dumps({"global_step": global_step}) + "\n", encoding="utf-8",
        )
        if args.checkpoints_total_limit:
            old = _checkpoint_directories(args.output_dir)[:-args.checkpoints_total_limit]
            for path in old:
                shutil.rmtree(path)
    logger.info(f"Saved state to {save_path}")


def resolve_resume_checkpoint(args, accelerator):
    request = args.resume_from_checkpoint
    if request is None:
        return None
    if request == "latest":
        candidates = _checkpoint_directories(args.output_dir)
        checkpoint = candidates[-1] if candidates else None
    else:
        checkpoint = Path(request).expanduser().resolve()
    if checkpoint is None or not checkpoint.is_dir():
        raise FileNotFoundError(f"Resume checkpoint {request!r} not found")
    if not checkpoint.name.startswith("checkpoint-") or not checkpoint.name.removeprefix("checkpoint-").isdigit():
        raise ValueError(f"Expected an SFT checkpoint-N directory: {checkpoint}")
    has_model = (checkpoint / "transformer/config.json").is_file() or (checkpoint / "lora_config.json").is_file()
    if not has_model or any(not (checkpoint / name).is_file() for name in ("optimizer.bin", "scheduler.bin")):
        raise FileNotFoundError(f"Incomplete SFT checkpoint: {checkpoint}")
    accelerator.print(f"Resuming from checkpoint {checkpoint}")
    return str(checkpoint)


def claim_output_directory(output_dir, resume_checkpoint=None):
    """Hold an exclusive output lock until the caller closes the handle."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / ".training.lock"
    lock = lock_path.open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        has_outputs = any(path != lock_path for path in root.iterdir())
        resumes_here = resume_checkpoint is not None and Path(resume_checkpoint).resolve().parent == root.resolve()
        if has_outputs and not resumes_here:
            raise FileExistsError(f"Training output is nonempty: {root}")
    except BaseException:
        lock.close()
        raise
    return lock


def record_training_config(output_dir, config, initial_step):
    """Keep an atomic snapshot of the effective options for each invocation."""
    directory = Path(output_dir) / "training_configs"
    directory.mkdir(exist_ok=True)
    payload = json.dumps(config, indent=2, sort_keys=True, default=str) + "\n"
    digest = hashlib.sha256(payload.encode()).hexdigest()[:12]
    target = directory / f"step-{initial_step}-{digest}.json"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(payload)
    try:
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target
