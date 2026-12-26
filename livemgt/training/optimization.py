import torch
import diffusers.optimization


def build_optimizer(args, model, accelerator, logger):
    if args.scale_lr:
        args.learning_rate = (
            args.learning_rate * args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps
        )

    if args.use_8bit_adam:
        from importlib.metadata import PackageNotFoundError, version
        from packaging.version import Version

        try:
            bnb_version = version("bitsandbytes")
        except PackageNotFoundError as error:
            raise ImportError(
                "8-bit AdamW requires bitsandbytes. Install bitsandbytes==0.48.2 into this "
                "environment, or use --no-use_8bit_adam for PyTorch AdamW."
            ) from error
        if (torch.version.cuda is not None and Version(torch.version.cuda) >= Version("13.0")
                and Version(bnb_version) < Version("0.48.0")):
            raise RuntimeError(
                f"bitsandbytes {bnb_version} does not provide CUDA 13 kernels, but PyTorch uses "
                f"CUDA {torch.version.cuda}. Install bitsandbytes==0.48.2, or select "
                "--no-use_8bit_adam for native PyTorch AdamW. No optimizer updates have been performed."
            )
        try:
            import bitsandbytes as bnb
            from bitsandbytes.cextension import lib as bnb_library
        except ImportError as error:
            raise ImportError(
                "Cannot import bitsandbytes CUDA optimizer support. Install bitsandbytes==0.48.2 "
                "into this environment, or select USE_8BIT_ADAM=0 for PyTorch AdamW."
            ) from error
        if bnb_library is None or getattr(bnb_library, "compiled_with_cuda", True) is False:
            raise RuntimeError(
                f"bitsandbytes {bnb_version} could not load a CUDA optimizer library for "
                f"PyTorch CUDA {torch.version.cuda}. Check its native-library loading messages "
                "and any BNB_CUDA_VERSION override, or select USE_8BIT_ADAM=0. "
                "A CPU-only bitsandbytes library cannot update this model's CUDA parameters."
            )

        optimizer_cls = bnb.optim.AdamW8bit
        optimizer_kwargs = {}
        logger.info("Optimizer: bitsandbytes AdamW8bit, bitsandbytes=%s, CUDA=%s", bnb_version, torch.version.cuda)
    else:
        optimizer_cls = torch.optim.AdamW
        # Avoid the extra parameter-sized temporary buffers of the foreach
        # implementation when using full-precision optimizer states.
        optimizer_kwargs = {"foreach": False}
        logger.info("Optimizer: torch.optim.AdamW (foreach=False)")

    # no decay on bias and layernorm and embedding
    no_decay = ["bias", "layer_norm.weight", "mlm_ln.weight", "embeddings.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": args.adam_weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]

    optimizer = optimizer_cls(
        optimizer_grouped_parameters,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
        **optimizer_kwargs,
    )

    return optimizer


def build_scheduler(args, optimizer, accelerator):
    return diffusers.optimization.get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
    )

