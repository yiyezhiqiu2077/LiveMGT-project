# Copyright 2025 EditMGT Team. All rights reserved.
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, CLIPTextModelWithProjection, CLIPTokenizer
from diffusers import VQModel
from livemgt.scheduler import Scheduler
from livemgt.models.transformer import Transformer2DModel, get_text_encoder_length
from termcolor import cprint

negative_prompt = "worst quality, low quality, low res, blurry, distortion, watermark, logo, signature, text, jpeg artifacts, signature, sketch, duplicate, ugly, identifying mark"


def init_base_model(pretrained_model_name_or_path, revision=None, variant=None):
    vq_model = VQModel.from_pretrained(
        pretrained_model_name_or_path, subfolder="vqvae", revision=revision, variant=variant
    ) 
    scheduler = Scheduler.from_pretrained(
        pretrained_model_name_or_path, subfolder="scheduler", revision=revision, variant=variant,
    )
    return vq_model, scheduler

def test_text_encoder(tokenizer, text_enc):
    text = "meissonic"
    inputs = tokenizer(text, return_tensors="pt")
    print(len(inputs))
    with torch.no_grad():
        outputs = text_enc(**inputs, return_dict=True, output_hidden_states=True)
        hidden_states = outputs.hidden_states
    for i, layer_embedding in enumerate(hidden_states):
        print(f"Layer {i} embedding shape: {layer_embedding.shape}")

def init_text_encoder(text_encoder_architecture, pretrained_model_name_or_path=None, revision=None, variant=None, return_dim=False):
    if text_encoder_architecture == "CLIP":
        text_encoder = CLIPTextModelWithProjection.from_pretrained( 
            pretrained_model_name_or_path, subfolder="text_encoder", revision=revision, variant=variant
        )
        tokenizer = CLIPTokenizer.from_pretrained(
            pretrained_model_name_or_path, subfolder="tokenizer", revision=revision, variant=variant
        )
        joint_attention_dim, pooled_projection_dim = 1024, 1024
    elif text_encoder_architecture == "open_clip":
        text_encoder = CLIPTextModelWithProjection.from_pretrained("apple/DFN5B-CLIP-ViT-H-14-384", subfolder="text_encoder")
        tokenizer = CLIPTokenizer.from_pretrained("apple/DFN5B-CLIP-ViT-H-14-384")
        joint_attention_dim, pooled_projection_dim = 1024, 1024

    elif text_encoder_architecture in ["CLIP_T5-l", "CLIP_T5-xl", "CLIP_T5-xxl"]:
        text_encoder_clip = CLIPTextModelWithProjection.from_pretrained(
            pretrained_model_name_or_path, subfolder="text_encoder", revision=revision, variant=variant
        )
        tokenizer_clip = CLIPTokenizer.from_pretrained(
            pretrained_model_name_or_path, subfolder="tokenizer", revision=revision, variant=variant
        )
        from transformers import T5Tokenizer, T5ForConditionalGeneration
        if text_encoder_architecture == "CLIP_T5-xl":
            text_encoder_t5 = T5ForConditionalGeneration.from_pretrained("google/flan-t5-xl")
            tokenizer_t5 = T5Tokenizer.from_pretrained("google/flan-t5-xl")
            joint_attention_dim, pooled_projection_dim = 2048, 1024
        elif text_encoder_architecture == "CLIP_T5-xxl":
            text_encoder_t5 = T5ForConditionalGeneration.from_pretrained("google/flan-t5-xxl")
            tokenizer_t5 = T5Tokenizer.from_pretrained("google/flan-t5-xxl")
            joint_attention_dim, pooled_projection_dim = 4096, 1024
        elif text_encoder_architecture == "CLIP_T5-l":
            text_encoder_t5 = T5ForConditionalGeneration.from_pretrained("google/flan-t5-large")
            tokenizer_t5 = T5Tokenizer.from_pretrained("google/flan-t5-large")
            joint_attention_dim, pooled_projection_dim = 1024, 1024
        text_encoder = [text_encoder_clip,text_encoder_t5]
        tokenizer = [tokenizer_clip,tokenizer_t5]
    elif text_encoder_architecture == "CLIP_Qwen2.5":
        text_encoder_clip = CLIPTextModelWithProjection.from_pretrained(
            pretrained_model_name_or_path, subfolder="text_encoder", revision=revision, variant=variant
        )
        tokenizer_clip = CLIPTokenizer.from_pretrained(
            pretrained_model_name_or_path, subfolder="tokenizer", revision=revision, variant=variant
        )

        from transformers import AutoModelForCausalLM, AutoTokenizer
        qwen_model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B")
        qwen_tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")

        text_encoder = [text_encoder_clip,qwen_model]
        tokenizer = [tokenizer_clip,qwen_tokenizer]
        joint_attention_dim, pooled_projection_dim = 896, 1024

    elif text_encoder_architecture == "CLIP_llama":
        text_encoder_clip = CLIPTextModelWithProjection.from_pretrained(
            pretrained_model_name_or_path, subfolder="text_encoder", revision=revision, variant=variant
        )
        tokenizer_clip = CLIPTokenizer.from_pretrained(
            pretrained_model_name_or_path, subfolder="tokenizer", revision=revision, variant=variant
        )

        from transformers import AutoModelForCausalLM, AutoTokenizer
        qwen_model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-1B-Instruct")
        qwen_tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B-Instruct")
        qwen_tokenizer.pad_token = qwen_tokenizer.eos_token
        qwen_tokenizer.pad_token_id = qwen_tokenizer.eos_token_id

        text_encoder = [text_encoder_clip,qwen_model]
        tokenizer = [tokenizer_clip,qwen_tokenizer]

        joint_attention_dim, pooled_projection_dim = 2048, 1024

    elif text_encoder_architecture == "Gemma":
        from transformers import AutoModel, AutoTokenizer
        model_name = "google/gemma-2-2b-it"
        text_encoder = AutoModel.from_pretrained(model_name, output_hidden_states=True)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        joint_attention_dim, pooled_projection_dim = 2304, 1024

    elif text_encoder_architecture in ["CLIP_Gemma2", "CLIP_Gemma2-raw", "CLIP_Gemma1"]:
        text_encoder_clip = CLIPTextModelWithProjection.from_pretrained(
            pretrained_model_name_or_path, subfolder="text_encoder", revision=revision, variant=variant
        )
        tokenizer_clip = CLIPTokenizer.from_pretrained(
            pretrained_model_name_or_path, subfolder="tokenizer", revision=revision, variant=variant
        )

        joint_attention_dim, pooled_projection_dim = 2304, 1024
        from transformers import AutoModel, AutoTokenizer, AutoModelForCausalLM
        if text_encoder_architecture == "CLIP_Gemma2":
            local_llm = os.path.join(pretrained_model_name_or_path, "llm_encoder")
            gemma_source = local_llm if os.path.isdir(local_llm) else "google/gemma-2-2b-it"
            model_gemma = AutoModelForCausalLM.from_pretrained(gemma_source, output_hidden_states=True)
            tokenizer_gemma = AutoTokenizer.from_pretrained(gemma_source)
        elif text_encoder_architecture == "CLIP_Gemma1":
            model_gemma = AutoModelForCausalLM.from_pretrained("google/gemma-1.1-2b-it", output_hidden_states=True)
            tokenizer_gemma = AutoTokenizer.from_pretrained("google/gemma-1.1-2b-it")
            joint_attention_dim, pooled_projection_dim = 2048, 1024

        else:
            model_gemma = AutoModelForCausalLM.from_pretrained("google/gemma-2-2b", output_hidden_states=True)
            tokenizer_gemma = AutoTokenizer.from_pretrained("google/gemma-2-2b")

        text_encoder = [text_encoder_clip,model_gemma]
        tokenizer = [tokenizer_clip,tokenizer_gemma]
    
    elif text_encoder_architecture in ["CLIP_Gemma3", "CLIP_Gemma3-raw"]:
        text_encoder_clip = CLIPTextModelWithProjection.from_pretrained(
            pretrained_model_name_or_path, subfolder="text_encoder", revision=revision, variant=variant
        )
        tokenizer_clip = CLIPTokenizer.from_pretrained(
            pretrained_model_name_or_path, subfolder="tokenizer", revision=revision, variant=variant
        )
        from transformers import AutoModel, AutoTokenizer, Gemma3ForCausalLM
        if text_encoder_architecture == "CLIP_Gemma3":
            model_gemma = Gemma3ForCausalLM.from_pretrained("google/gemma-3-1b-it", torch_dtype=torch.bfloat16, output_hidden_states=True)
            tokenizer_gemma = AutoTokenizer.from_pretrained("google/gemma-3-1b-it")
        else:
            model_gemma = Gemma3ForCausalLM.from_pretrained("google/gemma-3-1b-pt", torch_dtype=torch.bfloat16, output_hidden_states=True)
            tokenizer_gemma = AutoTokenizer.from_pretrained("google/gemma-3-1b-pt")
        text_encoder = [text_encoder_clip,model_gemma]
        tokenizer = [tokenizer_clip,tokenizer_gemma]

        joint_attention_dim, pooled_projection_dim = 1152, 1024
    else:
        raise ValueError(f"Unknown text encoder architecture: {text_encoder_architecture}")

    if return_dim:
        return text_encoder, tokenizer, joint_attention_dim, pooled_projection_dim
    else:
        return text_encoder, tokenizer

def get_pipeline(
        text_encoder_architecture, 
        transformer,
        tokenizer,
        text_encoder,
        vq_model,
        scheduler,
    ):
    from livemgt.pipeline import Pipeline

    if text_encoder_architecture == "CLIP" or text_encoder_architecture == "open_clip" or text_encoder_architecture == "Gemma":
        pipe = Pipeline(
            transformer=transformer,
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            vqvae=vq_model,
            scheduler=scheduler,
            text_encoder_t5=None,
            tokenizer_t5=None
        )
    else:
        pipe = Pipeline(
            transformer=transformer,
            tokenizer=tokenizer[0],
            text_encoder=text_encoder[0],
            vqvae=vq_model,
            scheduler=scheduler,
            text_encoder_t5=text_encoder[1],
            tokenizer_t5=tokenizer[1]
        )
    return pipe

import math


def prepare_cond_token(split_vae_encode, pixel_values, vq_model):
    batch_size = pixel_values.shape[0]
    
    split_batch_size = split_vae_encode if split_vae_encode is not None else batch_size
    num_splits = math.ceil(batch_size / split_batch_size)
    image_tokens = []
    for i in range(num_splits):
        start_idx = i * split_batch_size
        end_idx = min((i + 1) * split_batch_size, batch_size)
        image_tokens.append(
            vq_model.quantize(vq_model.encode(pixel_values[start_idx:end_idx]).latents)[2][2].reshape(
                end_idx - start_idx, -1
            )
        )
    image_tokens = torch.cat(image_tokens, dim=0)

    return image_tokens


def set_inference_cache_threshold(transformer, threshold=None):
    """Apply the requested prefix phase after loading full or LoRA weights."""
    transformer = getattr(transformer, "_orig_mod", transformer)
    if threshold is None or not getattr(transformer.config, "cache_conditioning", False):
        return
    if not hasattr(transformer, "_loaded_condition_cache_threshold"):
        transformer._loaded_condition_cache_threshold = transformer.config.condition_cache_threshold
    transformer.enable_condition_cache_training(threshold=threshold)


def init_edit_mgt(
    device,
    enable_bf16=False,
    base_model_path='WeiChow/EditMGT',
    transformer_subfolder='editmgt',
    transformer_path=None,
    condition_cache_threshold=None,
):
    from livemgt.pipeline import Pipeline

    text_encoder_clip = CLIPTextModelWithProjection.from_pretrained(
        base_model_path, subfolder="text_encoder"
    )
    tokenizer_clip = CLIPTokenizer.from_pretrained(
        base_model_path, subfolder="tokenizer"
    )
    model_gemma = AutoModelForCausalLM.from_pretrained(base_model_path, subfolder="llm_encoder", output_hidden_states=True)
    tokenizer_gemma = AutoTokenizer.from_pretrained(base_model_path, subfolder="llm_encoder")
    text_encoder = [text_encoder_clip,model_gemma]
    tokenizer = [tokenizer_clip,tokenizer_gemma]
    vq_model = VQModel.from_pretrained(
        base_model_path, subfolder="vqvae",
    ) 
    scheduler = Scheduler.from_pretrained(
        base_model_path, subfolder="scheduler",
    )
    transformer_source = transformer_path or base_model_path
    transformer_source_subfolder = None if transformer_path else transformer_subfolder
    if enable_bf16:
        text_encoder = [t.to(torch.bfloat16) for t in text_encoder]
        vq_model = vq_model.to(torch.bfloat16)
        # model = Transformer2DModel.from_pretrained(base_model_path, subfolder="transformer", torch_dtype=torch.bfloat16)
        model = Transformer2DModel.from_pretrained(
            transformer_source, subfolder=transformer_source_subfolder, torch_dtype=torch.bfloat16
        )
    else:
        # model = Transformer2DModel.from_pretrained(base_model_path, subfolder="transformer")
        model = Transformer2DModel.from_pretrained(
            transformer_source, subfolder=transformer_source_subfolder
        )
    
    # A checkpoint may still store the historical 0.3 phase. Set the runtime
    # phase before the pipeline caps capture by the model's configured phase.
    set_inference_cache_threshold(model, condition_cache_threshold)

    pipe = Pipeline(
        transformer=model,
        tokenizer=tokenizer[0],
        text_encoder=text_encoder[0],
        vqvae=vq_model,
        scheduler=scheduler,
        text_encoder_t5=text_encoder[1],
        tokenizer_t5=tokenizer[1]
    )
    pipe = pipe.to(device)

    return pipe
