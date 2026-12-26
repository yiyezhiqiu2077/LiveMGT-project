# Copyright 2025 EditMGT Team. All rights reserved.
import copy
import logging
import math
import os
import json
from pathlib import Path
from datetime import timedelta
import torch
torch.set_float32_matmul_precision('high')
import torch.nn.functional as F
from livemgt.training.optimization import build_optimizer, build_scheduler
from livemgt.training.losses import masked_token_cross_entropy
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, InitProcessGroupKwargs, set_seed
from termcolor import cprint
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from torch.utils.data import DataLoader, default_collate
from diffusers import EMAModel
from diffusers.loaders import LoraLoaderMixin
from diffusers.utils import is_wandb_available
from livemgt.training.checkpoint import (
    claim_output_directory, record_training_config, resolve_resume_checkpoint, save_checkpoint,
)
from livemgt.training.config import make_mask_ratio_sampler, parse_args
from livemgt.models.components import prepare_cond_token
from livemgt.models.transformer import Transformer2DModel, get_text_encoder_length, load_lora_adapter
from livemgt.pipeline import _prepare_latent_image_ids
from livemgt.data.transforms import HuggingFaceDataset, HuggingFaceEditDataset, LocalEditParquetDataset
from livemgt.data.text import tokenize_prompt, encode_prompt, move_batch_prompt_device
from livemgt.models.components import init_text_encoder, init_base_model, get_pipeline
from livemgt.data.masks import (
    MAGICBRUSH_MASK_DECODING,
    prepare_edit_only_corruption,
    random_mask_to_bbox,
    resize_edit_mask_to_tokens,
    save_mask_debug_visualization,
)
from livemgt.data.inter_edit import DEFAULT_INTER_EDIT_ROOT
from livemgt.data.mixture import build_inter_edit_training_data, write_data_mixture_info
from livemgt.training.checkpoint import condition_cache_transition, record_condition_cache_transition
from livemgt.models.sparse import expand_edit_mask_for_halo
from livemgt.training.validation import (
    prepare_inter_edit_validation_cases,
    run_inter_edit_validation,
    synchronized_main_process_call,
    validation_model_state,
)

logger = get_logger(__name__, log_level="INFO")

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ['NCCL_DEBUG'] = 'ERROR'


def prepare_fresh_training_output(args):
    """Prepare step-zero initialization metadata in the requested directory."""
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    initialization = {
        "initialization": "pretrained_editmgt", "initial_global_step": 0,
        "pretrained_model_name_or_path": args.pretrained_model_name_or_path,
        "transformer_subfolder": args.transformer_subfolder,
        "resume_from_checkpoint": None, "sparse_target_halo": args.sparse_target_halo,
        "supervise_target_halo": args.supervise_target_halo,
        "timestep_sampling": args.timestep_sampling,
        "mask_bbox_prob": args.mask_bbox_prob,
        "exclude_inter_edit_text_editing": getattr(args, "exclude_inter_edit_text_editing", False),
    }
    if args.magicbrush_data_dir:
        initialization["magicbrush_data_dir"] = str(Path(args.magicbrush_data_dir).resolve())
        initialization["edit_mask_decoding"] = MAGICBRUSH_MASK_DECODING
    with (root / "run_initialization.json").open("w", encoding="utf-8") as handle:
        json.dump(initialization, handle, indent=2)


def record_resumed_training_output(args, checkpoint, global_step):
    """Record the origin of a resumed run without rewriting its initial history."""
    path = Path(args.output_dir) / "run_initialization.json"
    if path.exists():
        return
    initialization = {
        "initialization": "resumed_checkpoint", "initial_global_step": global_step,
        "resume_from_checkpoint": str(Path(checkpoint).resolve()),
        "pretrained_model_name_or_path": args.pretrained_model_name_or_path,
        "transformer_subfolder": args.transformer_subfolder,
        "sparse_target_halo": args.sparse_target_halo,
        "supervise_target_halo": args.supervise_target_halo,
        "timestep_sampling": args.timestep_sampling,
        "mask_bbox_prob": args.mask_bbox_prob,
        "exclude_inter_edit_text_editing": getattr(args, "exclude_inter_edit_text_editing", False),
    }
    if args.magicbrush_data_dir:
        initialization["magicbrush_data_dir"] = str(Path(args.magicbrush_data_dir).resolve())
        initialization["edit_mask_decoding"] = MAGICBRUSH_MASK_DECODING
    with path.open("x", encoding="utf-8") as handle:
        json.dump(initialization, handle, indent=2)


def initialize_local_cuda_device():
    """Bind each DDP worker before NCCL/Accelerator can initialize CUDA."""
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if local_rank < 0:
        return
    visible_count = torch.cuda.device_count()
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", local_rank + 1))
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")
    if local_rank >= visible_count or local_world_size > visible_count:
        # Accelerate 1.0.1 otherwise wraps local_rank modulo visible_count,
        # which can place several workers on the same GPU.
        raise RuntimeError(
            f"Invalid DDP GPU mapping: LOCAL_RANK={local_rank}, LOCAL_WORLD_SIZE={local_world_size}, "
            f"visible CUDA devices={visible_count}, CUDA_VISIBLE_DEVICES={visible_devices!r}. "
            "Launch at most one worker per visible GPU."
        )
    print(
        f"[rank {os.environ.get('RANK', local_rank)}] LOCAL_RANK={local_rank}, "
        f"device=cuda:{local_rank}, visible GPUs={visible_count}, "
        f"CUDA_VISIBLE_DEVICES={visible_devices}", flush=True,
    )
    torch.cuda.set_device(local_rank)


def initialize_models(args):
    text_encoder, tokenizer, text_att_dim, text_proj_dim = init_text_encoder(text_encoder_architecture=args.text_encoder_architecture,
                                pretrained_model_name_or_path=args.pretrained_model_name_or_path, 
                                revision=args.revision, variant=args.variant, return_dim=True)
    vq_model, scheduler = init_base_model(pretrained_model_name_or_path=args.pretrained_model_name_or_path, revision=args.revision, variant=args.variant)

    if isinstance(text_encoder, list):
        text_encoder[0].eval()
        text_encoder[0].requires_grad_(False)
        text_encoder[1].eval()
        text_encoder[1].requires_grad_(False)
    else:
        text_encoder.eval()
        text_encoder.requires_grad_(False)

    vq_model.requires_grad_(False)

    if args.text_encoder_architecture == 'CLIP':
        model = Transformer2DModel.from_pretrained(args.pretrained_model_name_or_path, 
                                        subfolder=args.transformer_subfolder, low_cpu_mem_usage=False, device_map=None)
    else:
        model = Transformer2DModel(
            patch_size = 1,
            in_channels = 64,
            num_layers = 14,
            num_single_layers = 28,
            attention_head_dim = 128,
            num_attention_heads = 8,
            joint_attention_dim = text_att_dim,
            pooled_projection_dim = text_proj_dim,
            guidance_embeds = False,
            axes_dims_rope = (16, 56, 56),
            downsample= args.resolution==1024,
            upsample= args.resolution==1024,
            text_encoder_architecture=args.text_encoder_architecture,
            connector_type='linear' if 'CLIP' != args.text_encoder_architecture else None,
        )
        model_tmp = Transformer2DModel.from_pretrained(args.pretrained_model_name_or_path, subfolder=args.transformer_subfolder,
            low_cpu_mem_usage=False, device_map=None)
        state_dict = model_tmp.state_dict()

        def load_state_dict_with_skip(model, state_dict):
            model_state_dict = model.state_dict()
            filtered_state_dict = {k: v for k, v in state_dict.items() if k in model_state_dict and v.shape == model_state_dict[k].shape}
            model.load_state_dict(filtered_state_dict, strict=False)

        load_state_dict_with_skip(model, state_dict)

        del model_tmp 

    if args.sparse_target:
        model.enable_sparse_target(halo=args.sparse_target_halo, supervise_halo=args.supervise_target_halo)
    model.register_to_config(region_size_conditioning=args.region_size_conditioning)
    if args.disable_token_type_rope:
        model.register_to_config(token_type_rope=False)
    if args.disable_micro_conditions:
        model.register_to_config(use_micro_conditions=False)
    if args.cache_conditioning:
        model.enable_condition_cache_training(threshold=args.condition_cache_threshold)
    model.set_time_conditioning(args.time_conditioning)

    return model, text_encoder, tokenizer, vq_model, scheduler


def build_training_loader(args, tokenizer, accelerator):
    if args.instance_dataset == "LocalEditParquetDataset":
        if args.split_manifest is None:
            raise ValueError("LocalEditParquetDataset requires --split_manifest")
        dataset = LocalEditParquetDataset(
            root_dir=args.instance_data_dir,
            split_manifest=args.split_manifest,
            split=args.dataset_split,
            tokenizer=tokenizer,
            size=args.resolution,
            text_encoder_architecture=args.text_encoder_architecture,
            rank=accelerator.process_index,
            world_size=accelerator.num_processes,
            require_edit_mask=args.edit_only_diffusion,
        )
    elif args.instance_dataset == "InterEditDataset":
        dataset, mixture_info = build_inter_edit_training_data(
            args, tokenizer, accelerator.process_index, accelerator.num_processes,
        )
        write_data_mixture_info(args.output_dir, mixture_info)
        logger.info("Training data on rank %s (before empty-mask exclusions): %s",
                    accelerator.process_index,
                    [(source["name"], source["sample_count"], source["probability"])
                     for source in mixture_info["sources"]])
        logger.info("Inter-Edit text-editing exclusion: enabled=%s, excluded=%s metadata samples on rank %s",
                    mixture_info["sources"][0]["exclude_text_editing"],
                    mixture_info["sources"][0]["excluded_text_editing_count"], accelerator.process_index)
    elif args.instance_dataset == 'HuggingFaceDataset':
        # Inter-Edit and local parquet readers do not depend on HF datasets.
        from datasets import load_dataset

        dataset = HuggingFaceDataset(
            hf_dataset=load_dataset(args.instance_data_dir, split="train"),
            tokenizer=tokenizer,
            image_key='image_file',
            prompt_key='edit_instruction',
            prompt_prefix=args.prompt_prefix,
            size=args.resolution,
            text_encoder_architecture=args.text_encoder_architecture,
        )
    elif args.instance_dataset == 'HuggingFaceEditDataset':
        from datasets import load_dataset

        dataset = HuggingFaceEditDataset(
            hf_dataset=load_dataset(args.instance_data_dir, split="replace"), # example: read Bin1117/AnyEdit
            tokenizer=tokenizer,
            image_key='image_file',
            prompt_key='edit_instruction',
            prompt_prefix=args.prompt_prefix,
            size=args.resolution,
            text_encoder_architecture=args.text_encoder_architecture,
            require_edit_mask=args.edit_only_diffusion,
        )
    else:
        assert False

    if args.instance_dataset in ["LocalEditParquetDataset", "InterEditDataset"]:
        train_dataloader = DataLoader(
            dataset,
            batch_size=args.train_batch_size,
            num_workers=args.dataloader_num_workers,
            collate_fn=default_collate,
            pin_memory=True,
        )
    else:
        train_dataloader = DataLoader(
            dataset,
            batch_size=args.train_batch_size,
            shuffle=True,
            num_workers=16,
            persistent_workers=True,
            collate_fn=default_collate,
            pin_memory=True,
        )

    return train_dataloader


def main(args):
    wandb = None
    mask_ratio_sampler = make_mask_ratio_sampler(args)
    timestep_sampling_config = {
        "version": 1,
        "time_conditioning": args.time_conditioning,
        "mask_loss_reduction": args.mask_loss_reduction,
        "sampler": mask_ratio_sampler.to_dict(),
    }
    mask_augmentation_config = {"mask_bbox_prob": args.mask_bbox_prob}
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    logging_dir = Path(args.output_dir, args.logging_dir)

    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)

    try:
        initialize_local_cuda_device()
        accelerator = Accelerator(
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            mixed_precision=args.mixed_precision,
            log_with=args.report_to,
            project_config=accelerator_project_config,
            # Compilation is controlled explicitly below. Do not let a launcher
            # configuration silently re-enable Inductor for the eager default.
            dynamo_backend="no",
            # Other ranks wait while rank zero reads test tar indexes or generates
            # preview images; allow a cold shared filesystem more than 10 minutes.
            kwargs_handlers=[InitProcessGroupKwargs(timeout=timedelta(minutes=30))],
        )
    except RuntimeError as error:
        if "out of memory" not in str(error).lower():
            raise
        raise RuntimeError(
            "CUDA ran out of memory during device/distributed initialization, before loading any models. "
            f"RANK={os.environ.get('RANK', '0')}, LOCAL_RANK={os.environ.get('LOCAL_RANK', '<unset>')}, "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')!r}. "
            "Check GPU memory/process ownership and worker-to-GPU mapping. "
            "Reducing the training batch size does not reduce this initialization allocation."
        ) from error

    # Rank zero holds the directory lock for the lifetime of this job.
    resume_from_checkpoint = resolve_resume_checkpoint(args, accelerator)
    output_lock = synchronized_main_process_call(
        accelerator, lambda: claim_output_directory(args.output_dir, resume_from_checkpoint),
        description="Claiming training output",
    )
    if resume_from_checkpoint is None:
        synchronized_main_process_call(
            accelerator, lambda: prepare_fresh_training_output(args),
            description="Recording training initialization",
        )

    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)

    if accelerator.is_main_process:
        tracker_init_kwargs = {}
        if args.report_to in ("wandb", "all") and is_wandb_available():
            import wandb

            wandb_kwargs = {"name": Path(args.output_dir).name}
            # Let the SDK use the account's configured default entity when
            # WANDB_ENTITY is absent; an explicit team/user remains supported.
            wandb_entity = os.environ.get("WANDB_ENTITY")
            if wandb_entity:
                wandb_kwargs["entity"] = wandb_entity
            if args.wandb_id:
                wandb_kwargs.update(id=args.wandb_id, resume="allow")
            tracker_init_kwargs["wandb"] = wandb_kwargs
        # Initialize W&B exactly once, through Accelerate, so training metrics
        # and visualization images belong to the same run and finish together.
        accelerator.init_trackers(
            os.environ.get("WANDB_PROJECT") or "editmgt",
            config=vars(copy.deepcopy(args)), init_kwargs=tracker_init_kwargs,
        )

    if args.seed is not None:
        set_seed(args.seed)

    validation_cases = None
    validation_output_dir = Path(args.output_dir) / "validation"
    if args.validation_steps > 0 and args.train_edit_model:
        validation_data_dir = args.validation_data_dir or (
            (args.instance_data_dir or DEFAULT_INTER_EDIT_ROOT) if args.instance_dataset == "InterEditDataset" else DEFAULT_INTER_EDIT_ROOT
        )
        if Path(validation_data_dir).name == "train" and (Path(validation_data_dir).parent / "test").is_dir():
            validation_data_dir = str(Path(validation_data_dir).parent)
        validation_cases = synchronized_main_process_call(
            accelerator,
            lambda: prepare_inter_edit_validation_cases(
                validation_data_dir, validation_output_dir, args.resolution,
                num_images=args.validation_num_images, sample_indices=args.validation_sample_indices,
                cache_dir=args.dataset_cache_dir, language=args.dataset_language,
                translations_dir=args.validation_translations_dir,
            ),
            description="Loading Inter-Edit test visualization cases",
        )
        if accelerator.is_main_process:
            logger.info("Fixed Inter-Edit test visualization sample IDs: %s", [case["sample_id"] for case in validation_cases])
            logger.info("Inter-Edit train/test language filter: %s", args.dataset_language)

    model, text_encoder, tokenizer, vq_model, scheduler = initialize_models(args)

    if args.use_lora:
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            target_modules=args.lora_target_modules,
            modules_to_save=["sparse_shape_embed"] if args.sparse_target else None,
        )
        model.add_adapter(lora_config)

    model.train()

    if args.gradient_checkpointing:
        model.enable_gradient_checkpointing()

    if args.use_ema:
        ema = EMAModel(
            model.parameters(),
            decay=args.ema_decay,
            update_after_step=args.ema_update_after_step,
            model_cls= Transformer2DModel,
            model_config=model.config,
        )

    if args.compile_model:
        if args.gradient_checkpointing:
            import torch._dynamo as dynamo

            dynamo.config.optimize_ddp = False
        logger.info("Opt-in torch.compile backend=%s, dynamic=True", args.compile_backend)
        model = torch.compile(model, backend=args.compile_backend, dynamic=True)
    else:
        logger.info("Training in eager mode; torch.compile is disabled")

    def unwrap_training_model(module):
        unwrapped = accelerator.unwrap_model(module)
        return getattr(unwrapped, "_orig_mod", unwrapped)

    def save_model_hook(models, weights, output_dir):
        if accelerator.is_main_process:
            with open(os.path.join(output_dir, "timestep_sampling_config.json"), "w") as f:
                json.dump(timestep_sampling_config, f, indent=2)
            with open(os.path.join(output_dir, "mask_augmentation_config.json"), "w") as f:
                json.dump(mask_augmentation_config, f, indent=2)
            transformer_lora_layers_to_save = None

            for model_ in models:
                transformer_to_save = unwrap_training_model(model_)
                if isinstance(transformer_to_save, Transformer2DModel):
                    if args.use_lora:
                        transformer_lora_layers_to_save = get_peft_model_state_dict(transformer_to_save)
                    else:
                        transformer_to_save.save_pretrained(os.path.join(output_dir, "transformer"))
                else:
                    raise ValueError(f"unexpected save model: {model_.__class__}")

                weights.pop()

            if transformer_lora_layers_to_save is not None:
                LoraLoaderMixin.save_lora_weights(
                    output_dir,
                    unet_lora_layers=transformer_lora_layers_to_save,
                    text_encoder_lora_layers=None,
                )
                class LoraConfigEncoder(json.JSONEncoder):
                    def default(self, obj):
                        if isinstance(obj, set):
                            return list(obj)
                        return super().default(obj)
                with open(os.path.join(output_dir, "lora_config.json"), 'w') as f:
                    json.dump(lora_config.to_dict(), f, indent=2, cls=LoraConfigEncoder)
                with open(os.path.join(output_dir, "time_conditioning_config.json"), "w") as f:
                    json.dump({"time_conditioning": args.time_conditioning}, f)
                if args.sparse_target:
                    with open(os.path.join(output_dir, "sparse_target_config.json"), "w") as f:
                        json.dump({
                            "sparse_target_halo": args.sparse_target_halo,
                            "supervise_target_halo": args.supervise_target_halo,
                        }, f)
                if args.cache_conditioning:
                    with open(os.path.join(output_dir, "condition_cache_config.json"), "w") as f:
                        json.dump({"condition_cache_threshold": args.condition_cache_threshold}, f)

            if args.use_ema:
                ema.save_pretrained(os.path.join(output_dir, "ema_model"))

    def load_model_hook(models, input_dir):
        transformer = None
        sampling_config_path = Path(input_dir) / "timestep_sampling_config.json"
        if sampling_config_path.is_file():
            with sampling_config_path.open() as f:
                saved_sampling_config = json.load(f)
            if saved_sampling_config != timestep_sampling_config:
                saved_objective = {key: value for key, value in saved_sampling_config.items() if key != "sampler"}
                current_objective = {key: value for key, value in timestep_sampling_config.items() if key != "sampler"}
                if saved_objective != current_objective:
                    raise ValueError(
                        "Checkpoint time conditioning, loss reduction or config version differs from this run. "
                        "These must match when resuming; migration to cosine changes only noise sampling."
                    )
                # The current training recipe is always cosine, including after
                # resuming a historical lognormal/shifted/mixed-noise run.
                logger.info("Resuming %s with a changed noise sampler: %s -> %s", input_dir,
                            saved_sampling_config["sampler"], timestep_sampling_config["sampler"])
                if accelerator.is_main_process:
                    with open(os.path.join(args.output_dir, "sampler_transition.json"), "w") as f:
                        json.dump({
                            "resume_checkpoint": str(Path(input_dir).resolve()),
                            "previous": saved_sampling_config, "current": timestep_sampling_config,
                        }, f, indent=2)
        elif (args.time_conditioning != "legacy" or args.mask_loss_reduction != "token" or
              args.timestep_sampling != "cosine" or args.timestep_shift != 1.0 or
              args.timestep_cosine_mix != 0.0 or args.timestep_low_noise_mix != 0.0):
            raise ValueError(
                "This checkpoint predates configurable time sampling. Resume it in legacy cosine/token mode, "
                "or start a separate run for normalized mask-ratio conditioning and the new sampler."
            )

        while len(models) > 0:
            model_ = unwrap_training_model(models.pop())
            if isinstance(model_, Transformer2DModel):
                if args.use_lora:
                    time_config_path = Path(input_dir) / "time_conditioning_config.json"
                    saved_time_mode = "legacy"
                    if time_config_path.is_file():
                        with time_config_path.open() as f:
                            saved_time_mode = json.load(f)["time_conditioning"]
                    if model_.config.time_conditioning != saved_time_mode:
                        raise ValueError("LoRA checkpoint time conditioning differs from --time_conditioning")
                    cache_config_path = Path(input_dir) / "condition_cache_config.json"
                    saved_cache_config = {"cache_conditioning": False}
                    if cache_config_path.is_file():
                        with cache_config_path.open() as f:
                            saved_cache_config = {**json.load(f), "cache_conditioning": True}
                    transformer = model_
                else:
                    load_model = Transformer2DModel.from_pretrained(os.path.join(input_dir, "transformer"),low_cpu_mem_usage=False,device_map=None)
                    if model_.config.time_conditioning != load_model.config.time_conditioning:
                        raise ValueError("Checkpoint time conditioning differs from --time_conditioning")
                    saved_cache_config = load_model.config
                cache_transition = condition_cache_transition(
                    saved_cache_config, model_.config,
                    allow_threshold_change=args.allow_condition_cache_threshold_change_on_resume,
                )
                if not args.use_lora:
                    # Diffusers checkpoints store the original model's keys.
                    # Load into that model regardless of compile/DDP wrappers.
                    model_.load_state_dict(load_model.state_dict())
                    del load_model
                if cache_transition is not None:
                    logger.warning(
                        "Resuming %s with condition-cache threshold %s -> %s. "
                        "Further training must adapt to the changed condition-prefix attention phase.",
                        input_dir, cache_transition["previous_threshold"], cache_transition["current_threshold"],
                    )
                    if accelerator.is_main_process:
                        record_condition_cache_transition(args.output_dir, input_dir, cache_transition)
            else:
                raise ValueError(f"unexpected save model: {model.__class__}")

        if transformer is not None:
            transformer = load_lora_adapter(transformer, input_dir)
            if args.cache_conditioning:
                # Adapter loading restores the old config; retain the explicitly
                # validated threshold requested for this continued training run.
                transformer.enable_condition_cache_training(threshold=args.condition_cache_threshold)
            if args.sparse_target:
                # Explicit training options govern the new objective even when
                # continuing a previous context-only LoRA checkpoint.
                transformer.enable_sparse_target(
                    halo=args.sparse_target_halo, supervise_halo=args.supervise_target_halo,
                )

        if args.use_ema:
            ema_model_path = os.path.join(input_dir, "ema_model")
            # If you skip loading EMA, it is equivalent to starting a new EMA. 
            # It is used for training that was not EMA before and switching to EMA training.
            if os.path.exists(ema_model_path) and os.path.isdir(ema_model_path):
                try:
                    load_from = EMAModel.from_pretrained(ema_model_path, model_cls=Transformer2DModel)
                    ema.load_state_dict(load_from.state_dict())
                    del load_from
                    cprint("EMA model loaded successfully", 'red')
                except Exception as e:
                    cprint(f"Failed to load EMA model: {e}. Continuing without EMA state.", 'red')
            else:
                cprint(f"EMA model not found at {ema_model_path}. Continuing without EMA state.", 'red')

    accelerator.register_load_state_pre_hook(load_model_hook)
    accelerator.register_save_state_pre_hook(save_model_hook)

    optimizer = build_optimizer(args, model, accelerator, logger)

    logger.info("Creating dataloaders and lr_scheduler")
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    num_trainable_params = sum(p.numel() for p in trainable_params)
    cprint(f"Number of Model parameters: {sum(p.numel() for p in model.parameters()) // 1024 // 1024} M", 'cyan')
    cprint(f"Number of trainable parameters: {num_trainable_params//1024//1024} M", 'cyan')

    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps

    train_dataloader = build_training_loader(args, tokenizer, accelerator)

    lr_scheduler = build_scheduler(args, optimizer, accelerator)

    logger.info("Preparing model, optimizer and dataloaders")

    if args.instance_dataset == "InterEditDataset":
        # Rank/worker ownership is already handled by the dataset. Preparing the
        # loader (including its optional MagicBrush mixture) again would shard
        # it a second time and lose coverage.
        # The training loop moves each input tensor to accelerator.device.
        model, optimizer, lr_scheduler = accelerator.prepare(model, optimizer, lr_scheduler)
    else:
        model, optimizer, lr_scheduler, train_dataloader = accelerator.prepare(
            model, optimizer, lr_scheduler, train_dataloader
        )

    train_dataloader.num_batches = len(train_dataloader)

    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    if isinstance(text_encoder, list):
        text_encoder[0].to(device=accelerator.device, dtype=weight_dtype)
        text_encoder[1].to(device=accelerator.device, dtype=weight_dtype)
    else:
        text_encoder.to(device=accelerator.device, dtype=weight_dtype)

    vq_model.to(device=accelerator.device)

    if args.use_ema:
        ema.to(accelerator.device)

    with torch.no_grad():
        empty_embeds, empty_clip_embeds = encode_prompt(
            text_encoder, tokenize_prompt(tokenizer, "", args.text_encoder_architecture, device=accelerator.device, non_blocking=True), args.text_encoder_architecture
        )

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(train_dataloader.num_batches / args.gradient_accumulation_steps)
    num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    logger.info("***** Running training *****")
    logger.info(f"  Num training steps = {args.max_train_steps}")
    logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
    logger.info("  Text condition dropout probability = %s", args.cond_dropout_prob)
    logger.info("  Training mask-to-bbox probability = %s", args.mask_bbox_prob)
    logger.info("  Sparse target halo = %s Transformer cell(s); supervise halo = %s",
                args.sparse_target_halo, args.supervise_target_halo)
    if args.fresh_start:
        logger.info("  Fresh initialization from %s/%s; optimizer and global step start anew",
                    args.pretrained_model_name_or_path, args.transformer_subfolder)
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info("  Timestep/noise sampling = %s", timestep_sampling_config)

    if resume_from_checkpoint is None:
        global_step = 0
        first_epoch = 0
    else:
        accelerator.load_state(resume_from_checkpoint)  # load opt and model
        global_step = int(os.path.basename(resume_from_checkpoint).split("-")[1])
        first_epoch = global_step // num_update_steps_per_epoch
        synchronized_main_process_call(
            accelerator, lambda: record_resumed_training_output(args, resume_from_checkpoint, global_step),
            description="Recording resumed training origin",
        )

    synchronized_main_process_call(
        accelerator,
        lambda: record_training_config(args.output_dir, {
            **vars(args), "resume_from_checkpoint": resume_from_checkpoint,
            "mixed_precision": accelerator.mixed_precision, "world_size": accelerator.num_processes,
            "effective_batch_size": total_batch_size,
        }, global_step),
        description="Recording effective training configuration",
    )

    if accelerator.is_main_process:
        with open(os.path.join(args.output_dir, "timestep_sampling_config.json"), "w") as f:
            json.dump(timestep_sampling_config, f, indent=2)
        with open(os.path.join(args.output_dir, "mask_augmentation_config.json"), "w") as f:
            json.dump(mask_augmentation_config, f, indent=2)

    # This is to solve the inconsistent tensor device issue
    if args.use_ema:
        ema.shadow_params = [p.to(accelerator.device) for p in ema.shadow_params]

    if args.edit_only_diffusion and not args.train_edit_model:
        raise ValueError("--edit_only_diffusion requires --train_edit_model and source/reference images")
    mask_debug_saved = False

    last_validation_step = -1

    def generate_validation(step):
        # Use the same weights without triggering a new torch.compile inference
        # graph for each sparse sequence length.
        validation_model = unwrap_training_model(model)
        logger.info("Generating validation images at optimizer step %s", step)
        pipe = None
        try:
            with validation_model_state(validation_model, ema if args.use_ema else None), accelerator.autocast():
                pipe = get_pipeline(
                    text_encoder_architecture=args.text_encoder_architecture,
                    transformer=validation_model, tokenizer=tokenizer, text_encoder=text_encoder,
                    vq_model=vq_model, scheduler=type(scheduler).from_config(scheduler.config),
                )
                if args.train_edit_model:
                    report = run_inter_edit_validation(
                        pipe, validation_cases, validation_output_dir, step,
                        num_inference_steps=args.validation_num_inference_steps,
                        inference_shift=args.validation_inference_shift,
                        guidance_scale=args.validation_guidance_scale,
                        reference_strength=args.validation_reference_strength,
                        seed=args.validation_seed, edit_only_diffusion=args.edit_only_diffusion,
                        sparse_target=args.sparse_target, sparse_target_halo=args.sparse_target_halo,
                        negative_prompt=args.validation_negative_prompt, use_ema=args.use_ema,
                        use_reference_kv_cache=not args.validation_disable_reference_kv_cache,
                        reference_kv_cache_threshold=args.validation_reference_kv_cache_threshold,
                        preserve_unmasked_pixels=args.preserve_unmasked_pixels,
                    )
                    if wandb is not None and wandb.run is not None:
                        wandb.log({
                            "validation/inter_edit": [wandb.Image(panel, caption=caption)
                                                      for panel, caption in zip(report["panels"], report["captions"])],
                            "validation/contact_sheet": wandb.Image(report["contact_sheet"]),
                            "validation/seconds": report["seconds"],
                        }, step=step)
                    logger.info("Saved Inter-Edit validation to %s (%.1fs)", report["step_dir"], report["seconds"])
                else:
                    prompts = args.validation_prompts or ["A scenic mountain landscape."]
                    pipe.set_progress_bar_config(disable=True)
                    images = pipe(
                        prompt=prompts, height=args.resolution, width=args.resolution,
                        negative_prompt=[args.validation_negative_prompt] * len(prompts),
                        guidance_scale=args.validation_guidance_scale,
                        num_inference_steps=args.validation_num_inference_steps,
                        generator=torch.Generator(device=accelerator.device).manual_seed(args.validation_seed),
                    ).images
                    step_dir = validation_output_dir / f"step_{step:06d}"
                    step_dir.mkdir(parents=True, exist_ok=True)
                    for index, image in enumerate(images):
                        image.save(step_dir / f"generated_{index:03d}.png")
                    if wandb is not None and wandb.run is not None:
                        wandb.log({"validation/generated_images": [wandb.Image(image, caption=prompt)
                                  for image, prompt in zip(images, prompts)]}, step=step)
        finally:
            del pipe
            if accelerator.device.type == "cuda":
                torch.cuda.empty_cache()

    def visualize_training_step(step):
        nonlocal last_validation_step
        if args.validation_steps > 0 and step != last_validation_step:
            synchronized_main_process_call(
                accelerator, lambda: generate_validation(step),
                description=f"Training visualization at optimizer step {step}",
            )
            last_validation_step = step

    if args.validation_at_start:
        visualize_training_step(global_step)
    
    # As stated above, we are not doing epoch based training here, but just using this for book keeping and being able to
    # reuse the same training loop with other datasets/loaders.
    for epoch in range(first_epoch, num_train_epochs):
        for batch in train_dataloader:
            torch.cuda.empty_cache()
            with torch.no_grad():
                micro_conds = batch["micro_conds"].to(accelerator.device, non_blocking=True)
                pixel_values = batch["image"].to(accelerator.device, non_blocking=True)

                image_tokens = prepare_cond_token(split_vae_encode=args.split_vae_encode, 
                                        pixel_values=pixel_values, vq_model=vq_model) # 512: [bs, 1024]

                batch_size, seq_len = image_tokens.shape

                # The reference branch remains unchanged, but its clean source tokens
                # are also used to construct preserve regions in edit-only mode.
                if args.train_edit_model:
                    reference_values = batch["reference_image"].to(accelerator.device, non_blocking=True)
                    source_tokens = prepare_cond_token(
                        split_vae_encode=args.split_vae_encode,
                        pixel_values=reference_values,
                        vq_model=vq_model,
                    )

                mask_prob = mask_ratio_sampler.sample(batch_size, device=image_tokens.device)

                mask_id = accelerator.unwrap_model(model).config.vocab_size - 1
                batch_randperm = torch.rand(batch_size, seq_len, device=image_tokens.device).argsort(dim=-1)

                if args.edit_only_diffusion:
                    token_side = int(math.isqrt(seq_len))
                    if token_side * token_side != seq_len:
                        raise ValueError(f"Expected a square VQ token grid, got {seq_len} tokens")
                    training_edit_mask, bbox_selected = random_mask_to_bbox(
                        batch["edit_mask"].to(image_tokens.device, non_blocking=True),
                        args.mask_bbox_prob,
                    )
                    token_edit_mask = resize_edit_mask_to_tokens(
                        training_edit_mask,
                        (token_side, token_side),
                    )
                    token_generation_mask = token_edit_mask
                    if args.sparse_target and args.supervise_target_halo:
                        grid_side = (token_side // 2 if unwrap_training_model(model).down_block.downsample is not None
                                     else token_side)
                        token_generation_mask = expand_edit_mask_for_halo(
                            token_edit_mask, (token_side, token_side), (grid_side, grid_side), args.sparse_target_halo,
                        )
                    edit_token_count = token_generation_mask.sum(dim=-1)
                    if (edit_token_count == 0).any():
                        raise ValueError("Encountered an empty edit mask after token-grid resizing")

                    input_ids, labels, corruption_mask, loss_mask = prepare_edit_only_corruption(
                        target_tokens=image_tokens,
                        source_tokens=source_tokens,
                        token_edit_mask=token_generation_mask,
                        mask_probability=mask_prob,
                        mask_token_id=mask_id,
                    )
                    preserve_supervised_count = (loss_mask & ~token_generation_mask).sum()
                    assert preserve_supervised_count.item() == 0

                    edit_token_ratio = token_edit_mask.float().mean()
                    generation_token_ratio = token_generation_mask.float().mean()
                    halo_supervised_count = (loss_mask & ~token_edit_mask).sum()
                    corrupted_edit_token_ratio = (
                        corruption_mask.sum() / edit_token_count.sum().clamp(min=1)
                    )
                    supervised_token_count = loss_mask.sum()

                    if args.mask_debug_dir and accelerator.is_main_process and not mask_debug_saved:
                        save_mask_debug_visualization(
                            reference_values[0], batch["edit_mask"][0], token_generation_mask[0],
                            (token_side, token_side),
                            os.path.join(args.mask_debug_dir, "mask_alignment.png"),
                        )
                        mask_debug_saved = True
                else:
                    num_token_masked = (seq_len * mask_prob).round().clamp(min=1)
                    mask = batch_randperm < num_token_masked.unsqueeze(-1)
                    input_ids = torch.where(mask, mask_id, image_tokens)
                    labels = torch.where(mask, image_tokens, -100)

                with torch.no_grad():
                    batch["prompt_input_ids"] = move_batch_prompt_device(prompts=batch["prompt_input_ids"], device=accelerator.device, 
                                                                        split=isinstance(text_encoder, list), non_blocking=True)
                    encoder_hidden_states, cond_embeds = encode_prompt(
                            text_encoder, batch["prompt_input_ids"], args.text_encoder_architecture
                    )

                condition_dropped = torch.zeros(
                    encoder_hidden_states.shape[0], device=encoder_hidden_states.device, dtype=torch.bool,
                )
                if args.cond_dropout_prob > 0.0:
                    # One shared decision per example: CFG drops the text
                    # sequence and pooled CLIP condition together, retaining
                    # the source image, edit region and other micro conditions.
                    condition_dropped = torch.rand(
                        encoder_hidden_states.shape[0], device=encoder_hidden_states.device,
                    ) < args.cond_dropout_prob
                    encoder_hidden_states = torch.where(
                        condition_dropped[:, None, None],
                        empty_embeds.expand_as(encoder_hidden_states), encoder_hidden_states,
                    )
                    cond_embeds = torch.where(
                        condition_dropped[:, None], empty_clip_embeds.expand_as(cond_embeds), cond_embeds,
                    )

                bs = input_ids.shape[0]
                vae_scale_factor = 2 ** (len(vq_model.config.block_out_channels) - 1)
                resolution = args.resolution // vae_scale_factor
                input_ids = input_ids.reshape(bs, resolution, resolution)

                # --- edit
                if args.train_edit_model:
                    reference_image_hidden_states = source_tokens.reshape(bs, resolution, resolution)
                # ----

            # Train Step
            with accelerator.accumulate(model):
                codebook_size = accelerator.unwrap_model(model).config.codebook_size
                img_ids = _prepare_latent_image_ids(input_ids.shape[-2], input_ids.shape[-1],
                                                    input_ids.device, input_ids.dtype,
                                                    up_sample=accelerator.unwrap_model(model).down_block.downsample is None)

                if not isinstance(text_encoder, list):
                    txt_ids = torch.zeros(encoder_hidden_states.shape[1], 3).to(device = input_ids.device, dtype = input_ids.dtype)
                else:
                    txt_ids = torch.zeros(get_text_encoder_length(args.text_encoder_architecture, return_main=True),3).to(device = input_ids.device, dtype = input_ids.dtype)

                if args.train_edit_model:
                    reference_image_ids = _prepare_latent_image_ids(reference_image_hidden_states.shape[-2],
                                                        reference_image_hidden_states.shape[-1],
                                                        reference_image_hidden_states.device,
                                                        reference_image_hidden_states.dtype,
                                                        up_sample=accelerator.unwrap_model(model).down_block.downsample is None)

                logits = (
                    model(
                        hidden_states=input_ids, # should be (batch size, channel, height, width)
                        encoder_hidden_states=encoder_hidden_states, # should be (batch size, sequence_len, embed_dims)
                        micro_conds=micro_conds, # 
                        pooled_projections=cond_embeds, # should be (batch_size, projection_dim)
                        img_ids = img_ids,
                        txt_ids = txt_ids,
                        timestep = mask_prob if args.time_conditioning == "mask_ratio" else mask_prob * 1000,
                        mask_ratio=mask_prob,
                        sparse_target=args.sparse_target,
                        target_edit_mask=token_edit_mask if args.sparse_target else None,
                        # ----- edit
                        **({
                            'reference_image_hidden_states': reference_image_hidden_states,
                            'reference_image_ids': reference_image_ids,
                            'lora_part_enable': True
                        } if args.train_edit_model else {})
                    )
                    .reshape(bs, codebook_size, -1)
                    .permute(0, 2, 1)
                    .reshape(-1, codebook_size)
                )

                loss = masked_token_cross_entropy(logits, labels, batch_size, args.mask_loss_reduction)

                # Gather the losses across all processes for logging (if we use distributed training).
                avg_loss = accelerator.gather(loss.repeat(args.train_batch_size)).mean()
                noise_stats = torch.stack((
                    mask_prob.mean(),
                    (mask_prob <= args.condition_cache_threshold).float().mean(),
                    condition_dropped.float().mean(),
                    bbox_selected.float().mean() if args.edit_only_diffusion else mask_prob.new_zeros(()),
                ))
                avg_noise_stats = accelerator.gather(noise_stats.unsqueeze(0)).mean(dim=0)
                avg_masking_rate = avg_noise_stats[0]
                avg_low_noise_fraction = avg_noise_stats[1]

                accelerator.backward(loss)

                if args.max_grad_norm is not None and accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)

                optimizer.step()
                lr_scheduler.step()

                optimizer.zero_grad(set_to_none=True)

            # Checks if the accelerator has performed an optimization step behind the scenes
            if accelerator.sync_gradients:
                if args.use_ema:
                    ema.step(model.parameters())

                if (global_step + 1) % args.logging_steps == 0:
                    logs = {
                        "step_loss": avg_loss.item(),
                        "lr": lr_scheduler.get_last_lr()[0],
                        "avg_masking_rate": avg_masking_rate.item(),
                        "low_noise_sample_fraction": avg_low_noise_fraction.item(),
                        "text_condition_dropout_fraction": avg_noise_stats[2].item(),
                    }
                    if args.edit_only_diffusion:
                        logs.update({
                            "mask_bbox_fraction": avg_noise_stats[3].item(),
                            "edit_token_ratio": edit_token_ratio.item(),
                            "generation_token_ratio": generation_token_ratio.item(),
                            "halo_supervised_token_count": halo_supervised_count.item(),
                            "corrupted_edit_token_ratio": corrupted_edit_token_ratio.item(),
                            "supervised_token_count": supervised_token_count.item(),
                            "preserve_supervised_token_count": preserve_supervised_count.item(),
                        })
                    accelerator.log(logs, step=global_step + 1)

                    logger.info(
                        f"Step: {global_step + 1} "
                        f"Loss: {avg_loss.item():0.4f} "
                        f"LR: {lr_scheduler.get_last_lr()[0]:0.6f}"
                        + (f" Edit ratio: {edit_token_ratio.item():0.4f} "
                           f"Corrupted edit ratio: {corrupted_edit_token_ratio.item():0.4f} "
                           f"Supervised: {supervised_token_count.item()} "
                           f"Preserve supervised: {preserve_supervised_count.item()}"
                           if args.edit_only_diffusion else "")
                    )

                if (global_step + 1) % args.checkpointing_steps == 0:
                    save_checkpoint(args, accelerator, global_step + 1, logger)

                if args.validation_steps > 0 and (global_step + 1) % args.validation_steps == 0:
                    visualize_training_step(global_step + 1)

                global_step += 1

            # Stop training if max steps is reached
            if global_step >= args.max_train_steps:
                break

            if accelerator.sync_gradients:
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        # End for

    # Also save the last trained state when the run ends between intervals.
    visualize_training_step(global_step)
    accelerator.wait_for_everyone()

    # Evaluate and save checkpoint at the end of training
    save_checkpoint(args, accelerator, global_step, logger)

    # Save the final trained checkpoint
    if accelerator.is_main_process:
        model = unwrap_training_model(model)
        if args.use_ema:
            ema.copy_to(model.parameters())
        if args.use_lora:
            save_model_hook([model], [None], args.output_dir)
        else:
            model.save_pretrained(args.output_dir)
        (Path(args.output_dir) / "training_state.json").write_text(
            json.dumps({"global_step": global_step}) + "\n", encoding="utf-8",
        )

    accelerator.end_training()
    if output_lock is not None:
        output_lock.close()

if __name__ == "__main__":
    main(parse_args())
