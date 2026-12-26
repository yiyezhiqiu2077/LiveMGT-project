"""Map documented release aliases to the existing SFT argument destinations."""
import argparse
import math
import os
import sys
from pathlib import Path

from livemgt.config import load_mapping
from livemgt.mask_schedule import validate_inference_shift
from livemgt.training.timestep_sampling import MaskRatioSampler

from livemgt.data.maskedit import MASKEDIT_CONFIGS
from livemgt.data.mixture import edit_data_probabilities


def sft_defaults(path, variant):
    settings = load_mapping(path)
    if "extends" in settings:
        parent = Path(path).parent / settings.pop("extends")
        settings = {**load_mapping(parent), **settings}
    variants = settings.pop("variants", {})
    if variant:
        if variant not in variants:
            raise ValueError(f"Unknown SFT variant {variant!r}")
        settings.update(variants[variant])
    settings.pop("base_model", None)
    datasets = settings.pop("datasets", {})
    inter = datasets.pop("inter_edit_probability", None)
    if inter is not None and not math.isclose(inter + sum(datasets.values()), 1.0):
        raise ValueError("Training data probabilities must sum to 1")
    settings.update(datasets)
    for key, target in {
        "inference_steps": "validation_num_inference_steps",
        "guidance_scale": "validation_guidance_scale",
        "reference_kv_cache_threshold": "validation_reference_kv_cache_threshold",
    }.items():
        if key in settings:
            settings[target] = settings.pop(key)
    if "token_type_rope" in settings:
        settings["disable_token_type_rope"] = not settings.pop("token_type_rope")
    for env, key in {
        "BASE_MODEL_DIR": "pretrained_model_name_or_path",
        "INTER_EDIT_ROOT": "instance_data_dir",
        "MAGICBRUSH_ROOT": "magicbrush_data_dir",
        "MASKEDIT_ROOT": "maskedit_data_dir",
        "INTER_EDIT_TRANSLATIONS_DIR": "inter_edit_translations_dir",
        "TRAIN_OUTPUT_DIR": "output_dir",
    }.items():
        if env in os.environ:
            settings[key] = os.environ[env]
    return settings


def make_mask_ratio_sampler(args):
    return MaskRatioSampler(
        distribution=args.timestep_sampling,
        logit_mean=args.timestep_logit_mean,
        logit_std=args.timestep_logit_std,
        shift=args.timestep_shift,
        cosine_mix=args.timestep_cosine_mix,
        low_noise_mix=args.timestep_low_noise_mix,
        low_noise_threshold=args.condition_cache_threshold,
        min_mask_ratio=args.min_masking_rate,
    )


def parse_args(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", help="Release YAML configuration")
    parser.add_argument("--ablation", help="Named variant from the configuration")
    parser.add_argument("--region_size_conditioning", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--preserve_unmasked_pixels", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--text_encoder_architecture",
        type=str,
        default="CLIP",
        required=False,
        help="The architecture of the text encoder. One of ['CLIP', 'open_clip', 'flan-t5-base','Qwen2-0.5B','gemini-2b',long_CLIP_T5_base','CLIP_T5_base', 'CLIP_Gemma']",
    )
    parser.add_argument(
        "--instance_dataset",
        type=str,
        default=None,
        required=False,
        help="The dataset to use for training. One of ['MSCOCO600K', 'PickaPicV2']",
    )
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default=None,
        required=False,
        help="Path to pretrained model or model identifier from huggingface.co/models.",
    ) # Collov-Labs/Monetico for 512; MeissonFlow/Meissonic for 1024
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        required=False,
        help="Revision of pretrained model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--transformer_subfolder",
        type=str,
        default="transformer",
        help="Transformer weights subfolder (use 'editmgt' to fine-tune the released editing checkpoint).",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Variant of the model files of the pretrained model identifier from huggingface.co/models, 'e.g.' fp16",
    )
    parser.add_argument(
        "--instance_data_dir",
        type=str,
        default=None,
        required=False,
        help="A folder containing the training data of instance images.",
    )
    parser.add_argument(
        "--use_8bit_adam", action=argparse.BooleanOptionalAction, default=False, help="Whether or not to use 8-bit Adam from bitsandbytes."
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=0,
        help=(
            "Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process."
        ),
    )
    parser.add_argument(
        "--allow_tf32",
        action="store_true",
        help=(
            "Whether or not to allow TF32 on Ampere GPUs. Can be used to speed up training. For more information, see"
            " https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices"
        ),
    )
    parser.add_argument("--use_ema", action="store_true", help="Whether to use EMA model.")
    parser.add_argument("--ema_decay", type=float, default=0.9999)
    parser.add_argument("--ema_update_after_step", type=int, default=0)
    parser.add_argument("--adam_beta1", type=float, default=0.9, help="The beta1 parameter for the Adam optimizer.")
    parser.add_argument("--adam_beta2", type=float, default=0.999, help="The beta2 parameter for the Adam optimizer.")
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2, help="Weight decay to use.")
    parser.add_argument("--adam_epsilon", type=float, default=1e-08, help="Epsilon value for the Adam optimizer")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="muse_training",
        help="The output directory where the model predictions and checkpoints will be written.",
    )
    parser.add_argument("--seed", type=int, default=None, help="A seed for reproducible training.")
    parser.add_argument(
        "--logging_dir",
        type=str,
        default="logs",
        help=(
            "[TensorBoard](https://www.tensorflow.org/tensorboard) log directory. Will default to"
            " *output_dir/runs/**CURRENT_DATETIME_HOSTNAME***."
        ),
    )
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform.  If provided, overrides num_train_epochs.",
    )
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=500,
        help=(
            "Save a checkpoint of the training state every X updates. Checkpoints can be used for resuming training via `--resume_from_checkpoint`. "
            "In the case that the checkpoint is better than the final trained model, the checkpoint can also be used for inference."
            "Using a checkpoint for inference requires separate loading of the original pipeline and the individual checkpointed model components."
            "See https://huggingface.co/docs/diffusers/main/en/training/dreambooth#performing-inference-using-a-saved-checkpoint for step by step"
            "instructions."
        ),
    )
    parser.add_argument(
        "--logging_steps",
        type=int,
        default=50,
    )
    parser.add_argument(
        "--checkpoints_total_limit",
        type=int,
        default=None,
        help=(
            "Max number of checkpoints to store. Passed as `total_limit` to the `Accelerator` `ProjectConfiguration`."
            " See Accelerator::save_state https://huggingface.co/docs/accelerate/package_reference/accelerator#accelerate.Accelerator.save_state"
            " for more details"
        ),
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help=(
            "Whether training should be resumed from a previous checkpoint. Use a path saved by"
            ' `--checkpointing_steps`, or `"latest"` to automatically select the last available checkpoint.'
        ),
    )
    parser.add_argument(
        "--allow_sampler_change_on_resume", action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--allow_condition_cache_threshold_change_on_resume", action=argparse.BooleanOptionalAction, default=True,
        help="Adapt the saved cache threshold while restoring full training state (enabled by default).",
    )
    parser.add_argument(
        "--require_resume", action="store_true",
        help="Require checkpoint restoration; never fall back to starting at step 0.",
    )
    parser.add_argument(
        "--fresh_start", action=argparse.BooleanOptionalAction, default=False,
        help="Start from the base model with a fresh optimizer.",
    )
    parser.add_argument(
        "--train_batch_size", type=int, default=16, help="Batch size (per device) for the training dataloader."
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=0.0003,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument(
        "--scale_lr",
        action="store_true",
        default=False,
        help="Scale the learning rate by the number of GPUs, gradient accumulation steps, and batch size.",
    )
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="constant",
        help=(
            'The scheduler type to use. Choose between ["linear", "cosine", "cosine_with_restarts", "polynomial",'
            ' "constant", "constant_with_warmup"]'
        ),
    )
    parser.add_argument(
        "--lr_warmup_steps", type=int, default=500, help="Number of steps for the warmup in the lr scheduler."
    )
    parser.add_argument(
        "--validation_steps",
        type=int,
        default=200,
        help="Save validation images every X optimizer steps; 0 disables validation.",
    )
    parser.add_argument("--validation_data_dir", type=str, default=None,
                        help="Inter-Edit root for test visualizations (defaults to the training data root).")
    parser.add_argument("--validation_translations_dir", type=str, default=None,
                        help="Optional completed TEST translation release; include translated Chinese cases in English previews.")
    parser.add_argument("--validation_num_images", type=int, default=5,
                        help="Fixed test cases, choosing different edit types first.")
    parser.add_argument("--validation_sample_indices", type=int, nargs="+", default=None,
                        help="Explicit test row indices; overrides --validation_num_images.")
    parser.add_argument("--validation_num_inference_steps", type=int, default=18)
    parser.add_argument("--validation_inference_shift", type=validate_inference_shift, default=1.0,
                        help="Compatibility option; previews always use cosine and only the value 1 is accepted.")
    parser.add_argument("--validation_guidance_scale", type=float, default=6.0)
    parser.add_argument("--validation_negative_prompt", type=str, default="",
                        help="Negative text for previews; empty uses the same empty-text condition as CFG dropout.")
    parser.add_argument("--validation_reference_strength", type=float, default=1.0)
    parser.add_argument("--validation_disable_reference_kv_cache", action="store_true",
                        help="Recompute the full reference at every validation inference step.")
    parser.add_argument("--validation_reference_kv_cache_threshold", type=float, default=0.8,
                        help="Capture reference K/V when the scheduled remaining editable mask fraction is <= this value.")
    parser.add_argument("--validation_seed", type=int, default=42)
    parser.add_argument("--validation_at_start", action="store_true",
                        help="Also visualize the initial/resumed model before training updates.")
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default=None,
        choices=["no", "fp16", "bf16"],
        help=(
            "Whether to use mixed precision. Choose between fp16 and bf16 (bfloat16). Bf16 requires PyTorch >="
            " 1.10.and an Nvidia Ampere GPU.  Default to the value of accelerate config of the current system or the"
            " flag passed with the `accelerate.launch` command. Use this argument to override the accelerate config."
        ),
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default="none",
        help=(
            'Logging integration: "wandb", "tensorboard", "comet_ml", or "all". '
            'Use "none" to disable external trackers; local validation images are still saved.'
        ),
    )
    parser.add_argument("--validation_prompts", type=str, nargs="*")
    parser.add_argument(
        "--resolution",
        type=int,
        default=512,
        help=(
            "The resolution for input images, all the images in the train/validation dataset will be resized to this"
            " resolution"
        ),
    )
    parser.add_argument("--split_vae_encode", type=int, required=False, default=None)
    parser.add_argument("--split_manifest", type=str, default=None)
    parser.add_argument("--dataset_split", choices=["train"], default="train")
    parser.add_argument(
        "--dataset_language", choices=["all", "en", "zh"], default="all",
        help="Inter-Edit prompt language for BOTH the training loader and official test visualizations.",
    )
    parser.add_argument(
        "--dataset_cache_dir", type=str, default=None,
        help="Writable tar member-index cache for InterEditDataset (default: data/inter_edit_tar_index).",
    )
    parser.add_argument(
        "--inter_edit_translations_dir", type=str, default=None,
        help="Completed Qwen translation output; replace Chinese train prompts before language filtering/tokenization.",
    )
    parser.add_argument(
        "--exclude_inter_edit_text_editing", action=argparse.BooleanOptionalAction, default=False,
        help="Exclude text-editing categories and explicit English/Chinese text-related instructions from the "
             "primary Inter-Edit training loader before image reads. Validation remains unfiltered.",
    )
    parser.add_argument(
        "--magicbrush_data_dir", type=str, default=None,
        help="Optional local MagicBrush release to mix with Inter-Edit; only train-*.parquet is used.",
    )
    parser.add_argument(
        "--magicbrush_probability", type=float, default=0.05,
        help="Per-example MagicBrush probability; Inter-Edit train receives the remaining probability.",
    )
    parser.add_argument("--magicbrush_read_batch_size", type=int, default=4,
                        help="Bound the number of image-containing parquet rows materialized together per worker.")
    parser.add_argument("--maskedit_data_dir", type=str, default=None,
                        help="Optional MaskEdit-10K train data; exclude Chinese content and instructions containing Han characters.")
    parser.add_argument("--maskedit_probability", type=float, default=0.05)
    parser.add_argument("--maskedit_configs", nargs="+", choices=MASKEDIT_CONFIGS, default=list(MASKEDIT_CONFIGS),
                        help="Non-Chinese training configurations; infographics_cn is excluded.")
    parser.add_argument("--maskedit_prompt_field", choices=("edit_instruction", "prompt"), default="edit_instruction")
    parser.add_argument("--maskedit_read_batch_size", type=int, default=4)
    parser.add_argument("--min_masking_rate", type=float, default=0.0)
    parser.add_argument(
        "--timestep_sampling", choices=["cosine"], default="cosine",
        help="All training uses r=cos(pi*u/2), u~Uniform(0,1).",
    )
    # Accept identity values from older commands/config tooling without keeping
    # lognormal, shift or mixture execution paths active.
    parser.add_argument("--timestep_logit_mean", type=float, choices=[0.0], default=0.0, help=argparse.SUPPRESS)
    parser.add_argument("--timestep_logit_std", type=float, choices=[1.0], default=1.0, help=argparse.SUPPRESS)
    parser.add_argument("--timestep_shift", type=float, choices=[1.0], default=1.0, help=argparse.SUPPRESS)
    parser.add_argument("--timestep_cosine_mix", type=float, choices=[0.0], default=0.0, help=argparse.SUPPRESS)
    parser.add_argument("--timestep_low_noise_mix", type=float, choices=[0.0], default=0.0, help=argparse.SUPPRESS)
    parser.add_argument(
        "--time_conditioning", choices=["legacy", "mask_ratio"], default="legacy",
        help="Use normalized mask ratio for matching train/infer time embeddings, or preserve old-checkpoint time units.",
    )
    parser.add_argument("--disable_micro_conditions", action="store_true",
                        help="Ablation: zero the encoded five-value micro-conditioning features.")
    parser.add_argument("--disable_token_type_rope", action="store_true",
                        help="Ablation: share RoPE type coordinates across text, reference and target branches.")
    parser.add_argument(
        "--mask_loss_reduction", choices=["token", "sample"], default="token",
        help="Average CE over all supervised tokens (legacy) or normalize each example before averaging.",
    )
    parser.add_argument("--cond_dropout_prob", type=float, default=0.0,
                        help="Probability of replacing BOTH text features with empty-prompt features per example.")
    parser.add_argument("--max_grad_norm", default=50.0, type=float, help="Max gradient norm.", required=False)
    parser.add_argument("--use_lora", action="store_true", help="Fine tune the model using LoRa")
    parser.add_argument("--lora_r", default=16, type=int)
    parser.add_argument("--lora_alpha", default=32, type=int)
    parser.add_argument("--lora_target_modules", default=["to_q", "to_k", "to_v"], type=str, nargs="+")
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Whether or not to use gradient checkpointing to save memory at the expense of slower backward pass.",
    )
    parser.add_argument(
        "--compile_model", action="store_true",
        help="Opt in to torch.compile; default is eager training for variable-length sparse targets.",
    )
    parser.add_argument(
        "--compile_backend", choices=["inductor", "aot_eager", "eager"], default="inductor",
        help="Backend used only with --compile_model. aot_eager/eager are compiler diagnostic options.",
    )
    parser.add_argument("--prompt_prefix", type=str, required=False, default=None)
    parser.add_argument("--wandb_id", default=None)
    parser.add_argument("--train_edit_model", default=False, help='Train T2I model is False; Train edit model is True')
    parser.add_argument(
        "--edit_only_diffusion",
        action="store_true",
        help="Corrupt/supervise the edit-generation region (including halo when enabled); preserve tokens come from source.",
    )
    parser.add_argument(
        "--mask_bbox_prob", type=float, default=0.0,
        help=(
            "Per-example probability of replacing the aligned training edit mask with its filled bounding box "
            "before VQ projection; requires --edit_only_diffusion/--sparse_target. Validation keeps annotation masks."
        ),
    )
    parser.add_argument(
        "--sparse_target", action=argparse.BooleanOptionalAction, default=False,
        help="Use full reference + sparse edit/halo target tokens; enables --edit_only_diffusion.",
    )
    parser.add_argument(
        "--sparse_target_halo", type=int, default=0,
        help="Target-mask dilation radius on the Transformer grid; default 0 disables dilation.",
    )
    parser.add_argument(
        "--supervise_target_halo", action=argparse.BooleanOptionalAction, default=True,
        help="Supervise halo tokens when halo>0; halo=0 uses only the VQ edit mask (after optional bbox augmentation).",
    )
    parser.add_argument(
        "--cache_conditioning", action=argparse.BooleanOptionalAction, default=False,
        help="Train low-noise target-independent text/reference prefixes with fixed modulation for joint KV reuse.",
    )
    parser.add_argument(
        "--condition_cache_threshold", type=float, default=0.8,
        help="Scheduled edit-mask ratio below which prefix isolation/fixed context modulation apply.",
    )
    parser.add_argument(
        "--mask_debug_dir",
        type=str,
        default=None,
        help="Optionally save one source/mask/token-mask alignment panel here.",
    )
    # Parse configuration selectors first so explicit CLI values win.
    selectors = argparse.ArgumentParser(add_help=False)
    selectors.add_argument("--config")
    selectors.add_argument("--ablation")
    if not any(option in ("-h", "--help") for option in argv):
        selected, _ = selectors.parse_known_args(argv)
        if selected.config:
            try:
                defaults = sft_defaults(selected.config, selected.ablation)
                unknown = set(defaults) - {action.dest for action in parser._actions}
                if unknown:
                    raise ValueError(f"Unknown SFT configuration keys: {sorted(unknown)}")
                parser.set_defaults(**defaults)
            except (ValueError, OSError) as error:
                parser.error(str(error))
    args = parser.parse_args(argv)
    if args.dataset_split != "train":
        parser.error("Training requires the train split")
    if not args.pretrained_model_name_or_path:
        parser.error("--pretrained_model_name_or_path is required")
    if args.config and args.instance_dataset == "InterEditDataset":
        required = ["instance_data_dir"]
        if args.magicbrush_probability > 0:
            required.append("magicbrush_data_dir")
        if args.maskedit_probability > 0:
            required.append("maskedit_data_dir")
        if args.dataset_language == "en":
            required.append("inter_edit_translations_dir")
        missing = [key for key in required if not getattr(args, key)]
        if missing:
            parser.error(f"Provide local data paths: {', '.join(missing)}")
    if args.fresh_start and args.resume_from_checkpoint:
        parser.error("--fresh_start cannot be combined with --resume_from_checkpoint")
    if args.require_resume and (args.fresh_start or args.resume_from_checkpoint is None):
        parser.error("--require_resume needs --resume_from_checkpoint and cannot be combined with --fresh_start")
    if args.report_to.lower() == "none":
        args.report_to = None
    if args.validation_steps < 0:
        parser.error("--validation_steps must be non-negative (0 disables validation)")
    if not 0.0 <= args.cond_dropout_prob <= 1.0:
        parser.error("--cond_dropout_prob must be between 0 and 1")
    if args.validation_num_images < 1 or args.validation_num_inference_steps < 1:
        parser.error("Validation image count and inference steps must be positive")
    if not 0.0 <= args.validation_reference_kv_cache_threshold <= 1.0:
        parser.error("--validation_reference_kv_cache_threshold must be between 0 and 1")
    if args.sparse_target_halo < 0:
        parser.error("--sparse_target_halo must be non-negative")
    if args.dataset_language != "all" and args.instance_dataset != "InterEditDataset":
        parser.error("--dataset_language is supported only for InterEditDataset")
    if args.exclude_inter_edit_text_editing and (
        args.instance_dataset != "InterEditDataset" or args.dataset_split != "train"
    ):
        parser.error("--exclude_inter_edit_text_editing requires InterEditDataset and --dataset_split train")
    if (args.magicbrush_data_dir or args.maskedit_data_dir or args.inter_edit_translations_dir) and (
        args.instance_dataset != "InterEditDataset" or args.dataset_split != "train" or not args.train_edit_model
    ):
        parser.error("Mixed Inter-Edit data require InterEditDataset, --dataset_split train and --train_edit_model")
    try:
        edit_data_probabilities(bool(args.magicbrush_data_dir), args.magicbrush_probability,
                                bool(args.maskedit_data_dir), args.maskedit_probability)
    except ValueError as exc:
        parser.error(str(exc))
    if args.magicbrush_read_batch_size < 1 or args.maskedit_read_batch_size < 1:
        parser.error("MagicBrush and MaskEdit read batch sizes must be positive")
    if args.sparse_target:
        args.edit_only_diffusion = True
    if not 0.0 <= args.mask_bbox_prob <= 1.0:
        parser.error("--mask_bbox_prob must be between 0 and 1")
    if args.mask_bbox_prob > 0.0 and not args.edit_only_diffusion:
        parser.error("--mask_bbox_prob requires --edit_only_diffusion/--sparse_target")
    if not 0.0 < args.condition_cache_threshold <= 1.0:
        parser.error("--condition_cache_threshold must be in (0,1]")
    if args.cache_conditioning and not args.train_edit_model:
        parser.error("--cache_conditioning requires --train_edit_model")
    if args.cache_conditioning and args.min_masking_rate > args.condition_cache_threshold:
        parser.error("--min_masking_rate would exclude the entire cache-conditioning phase")
    if args.edit_only_diffusion and not args.train_edit_model:
        parser.error("--edit_only_diffusion/--sparse_target requires --train_edit_model")
    try:
        make_mask_ratio_sampler(args)
    except ValueError as error:
        parser.error(str(error))

    if args.report_to == "wandb":
        from diffusers.utils import is_wandb_available

        if not is_wandb_available():
            parser.error("Install the training extra to use WandB")

    return args
