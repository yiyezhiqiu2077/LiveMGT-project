# Copyright 2025 EditMGT Team. All rights reserved.
import os
import math
import shutil
from pathlib import Path
import torch
import torch.nn as nn
from typing import Any, Optional, Type, List
from collections import OrderedDict
from termcolor import cprint
from diffusers.models.attention_processor import Attention
import torch.nn.functional as F
from diffusers.models.embeddings import apply_rotary_emb
from peft.tuners.tuners_utils import BaseTunerLayer

class enable_lora:
    # for controling if lora is enable.
    def __init__(self, lora_modules: List[BaseTunerLayer], activated: bool) -> None:
        self.activated: bool = activated
        if activated:
            return
        self.lora_modules: List[BaseTunerLayer] = [
            each for each in lora_modules if isinstance(each, BaseTunerLayer)
        ]
        self.scales = [
            {
                active_adapter: lora_module.scaling[active_adapter]
                for active_adapter in lora_module.active_adapters
            }
            for lora_module in self.lora_modules
        ]

    def __enter__(self) -> None:
        if self.activated:
            return

        for lora_module in self.lora_modules:
            if not isinstance(lora_module, BaseTunerLayer):
                continue
            lora_module.scale_layer(0)

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[Any],
    ) -> None:
        if self.activated:
            return
        for i, lora_module in enumerate(self.lora_modules):
            if not isinstance(lora_module, BaseTunerLayer):
                continue
            for active_adapter in lora_module.active_adapters:
                lora_module.scaling[active_adapter] = self.scales[i][active_adapter]














def apply_branch_rotary_emb(hidden_states, rotary_emb):
    """Apply shared [N,D] or per-sample [B,N,D] real Flux RoPE."""
    cos, sin = rotary_emb
    if cos.ndim == 2:
        return apply_rotary_emb(hidden_states, rotary_emb)
    cos, sin = cos[:, None].to(hidden_states.device), sin[:, None].to(hidden_states.device)
    real, imag = hidden_states.reshape(*hidden_states.shape[:-1], -1, 2).unbind(-1)
    rotated = torch.stack((-imag, real), dim=-1).flatten(-2)
    return (hidden_states.float() * cos + rotated.float() * sin).to(hidden_states.dtype)


def condition_prefix_attention(query, key, value, attention_mask, low_noise, text_len, main_query_length):
    """Apply the block mask without allocating a dense [B,H,Q,K] mask.

    Text and reference queries share a broadcast key mask: at low noise they
    cannot read target keys. Target queries always retain full bidirectional
    access. Per-sample low_noise supports mixed-noise training batches.
    """
    if attention_mask is not None and attention_mask.dtype == torch.bool:
        attention_mask = torch.zeros_like(attention_mask, dtype=query.dtype).masked_fill(
            ~attention_mask, float("-inf")
        )
    target_mask = attention_mask
    prefix_base_mask = attention_mask
    if attention_mask is not None and attention_mask.shape[-2] != 1:
        target_mask = attention_mask[..., text_len:main_query_length, :]
        prefix_base_mask = torch.cat((attention_mask[..., :text_len, :],
                                      attention_mask[..., main_query_length:, :]), dim=-2)
    blocked = torch.zeros(query.shape[0], 1, 1, key.shape[2], device=query.device, dtype=torch.bool)
    blocked[..., text_len:main_query_length] = low_noise[:, None, None, None]
    prefix_mask = torch.zeros_like(blocked, dtype=query.dtype).masked_fill(blocked, float("-inf"))
    if prefix_base_mask is not None:
        prefix_mask = prefix_mask + prefix_base_mask
    prefix_query = torch.cat((query[:, :, :text_len], query[:, :, main_query_length:]), dim=2)
    prefix_output = F.scaled_dot_product_attention(
        prefix_query, key, value, attn_mask=prefix_mask, dropout_p=0.0, is_causal=False,
    )
    target_output = F.scaled_dot_product_attention(
        query[:, :, text_len:main_query_length], key, value,
        attn_mask=target_mask, dropout_p=0.0, is_causal=False,
    )
    return torch.cat((prefix_output[:, :, :text_len], target_output, prefix_output[:, :, text_len:]), dim=2)


class ConFluxAttnProcessor2_0:
    # Modified from diffusers.models.attention_processor import FluxAttnProcessor2_0
    def __init__(self):
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError("FluxAttnProcessor2_0 requires PyTorch 2.0, to use it, please upgrade PyTorch to 2.0.")
        
        self.attention_weights = None
        self.capture_attention = False
        self.text_seq_len = 256
        self.block_id = None
        self.target_token_indices = None
        self.target_token_valid = None
        self.target_grid_size = None

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.FloatTensor,
        encoder_hidden_states: torch.FloatTensor = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        image_rotary_emb: Optional[torch.Tensor] = None,
        # --------- edit
        reference_image_hidden_states: Optional[torch.Tensor] = None,
        reference_image_rotary_emb: Optional[torch.Tensor] = None,
        lora_part_enable: bool = False,
        reference_kv_cache=None,
        reference_cache_key: Optional[str] = None,
        condition_kv_cache=None,
        condition_prefix_mask: Optional[torch.Tensor] = None,
    ) -> torch.FloatTensor:
        reuse_condition = condition_kv_cache is not None and condition_kv_cache.ready
        batch_size, _, _ = hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape

        with enable_lora((attn.to_q, attn.to_k, attn.to_v), not lora_part_enable):
            query = attn.to_q(hidden_states)
            key = attn.to_k(hidden_states)
            value = attn.to_v(hidden_states)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads

        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        # the attention in FluxSingleTransformerBlock does not use `encoder_hidden_states`
        if encoder_hidden_states is not None:
            # `context` projections.
            encoder_hidden_states_query_proj = attn.add_q_proj(encoder_hidden_states)
            encoder_hidden_states_key_proj = attn.add_k_proj(encoder_hidden_states)
            encoder_hidden_states_value_proj = attn.add_v_proj(encoder_hidden_states)

            encoder_hidden_states_query_proj = encoder_hidden_states_query_proj.view(
                batch_size, -1, attn.heads, head_dim
            ).transpose(1, 2)
            encoder_hidden_states_key_proj = encoder_hidden_states_key_proj.view(
                batch_size, -1, attn.heads, head_dim
            ).transpose(1, 2)
            encoder_hidden_states_value_proj = encoder_hidden_states_value_proj.view(
                batch_size, -1, attn.heads, head_dim
            ).transpose(1, 2)

            if attn.norm_added_q is not None:
                encoder_hidden_states_query_proj = attn.norm_added_q(encoder_hidden_states_query_proj)
            if attn.norm_added_k is not None:
                encoder_hidden_states_key_proj = attn.norm_added_k(encoder_hidden_states_key_proj)
            
            # visualize attention weights
            text_len = encoder_hidden_states_query_proj.shape[2]
            image_len = query.shape[2]

            # attention
            query = torch.cat([encoder_hidden_states_query_proj, query], dim=2)
            key = torch.cat([encoder_hidden_states_key_proj, key], dim=2)
            value = torch.cat([encoder_hidden_states_value_proj, value], dim=2)
        else:
            # visualize attention weights
            # Single block: hidden_states is already concatenated [text+image]
            text_len = condition_kv_cache.text_length if reuse_condition else self.text_seq_len
            image_len = query.shape[2] if reuse_condition else query.shape[2] - text_len

        if image_rotary_emb is not None:
            # cprint(f'{query.shape} {image_rotary_emb[0].shape, image_rotary_emb[1].shape}', 'red')
            # torch.Size([2, 8, 1280, 128]) (torch.Size([1280, 128]), torch.Size([1280, 128]))
            query = apply_branch_rotary_emb(query, image_rotary_emb)
            key = apply_branch_rotary_emb(key, image_rotary_emb)

        # With FP32 model weights under BF16/FP16 autocast, RMSNorm can
        # promote Q/K to FP32 while the projected V stays in the autocast
        # dtype. Normalize/RoPE first, then restore the attention compute
        # dtype before cache capture or lookup. This also keeps cached and
        # uncached SDPA inputs consistent outside autocast.
        attention_dtype = value.dtype
        query = query.to(dtype=attention_dtype)
        key = key.to(dtype=attention_dtype)

        main_query_length = query.shape[2]
        main_key_length = key.shape[2]
        reference_query, reference_key, reference_value = None, None, None
        if reuse_condition:
            text_key, text_value, reference_key, reference_value = condition_kv_cache.get(reference_cache_key, query)
            # Keep the full-forward key order [text, active target, reference].
            key = torch.cat((text_key, key), dim=2)
            value = torch.cat((text_value, value), dim=2)
            main_key_length = key.shape[2]
        elif reference_image_hidden_states is not None:
            reference_query = attn.to_q(reference_image_hidden_states)
            reference_key = attn.to_k(reference_image_hidden_states)
            reference_value = attn.to_v(reference_image_hidden_states)
            reference_query = reference_query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
            reference_key = reference_key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
            reference_value = reference_value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

            if attn.norm_q is not None:
                reference_query = attn.norm_q(reference_query)
            if attn.norm_k is not None:
                reference_key = attn.norm_k(reference_key)

            if reference_image_rotary_emb is not None:
                reference_query = apply_branch_rotary_emb(reference_query, reference_image_rotary_emb)
                reference_key = apply_branch_rotary_emb(reference_key, reference_image_rotary_emb)

            reference_query = reference_query.to(dtype=attention_dtype)
            reference_key = reference_key.to(dtype=attention_dtype)
            reference_value = reference_value.to(dtype=attention_dtype)

            if reference_kv_cache is not None:
                # Store only the complete reference K/V, already normalized and
                # rotated with type=1 and original reference spatial coordinates.
                reference_kv_cache.store(reference_cache_key, reference_key, reference_value)
            if condition_kv_cache is not None:
                condition_kv_cache.store(
                    reference_cache_key, key[:, :, :text_len], value[:, :, :text_len],
                    reference_key, reference_value,
                )
            query = torch.cat([query, reference_query], dim=2)
        elif reference_kv_cache is not None:
            # Cache-only inference has text/target queries and full reference
            # keys/values. Reference has no queries, projections or MLP updates.
            reference_key, reference_value = reference_kv_cache.get(reference_cache_key, query)

        reference_length = 0 if reference_key is None else reference_key.shape[2]
        if reference_key is not None:
            key = torch.cat([key, reference_key], dim=2)
            value = torch.cat([value, reference_value], dim=2)
        
            if hasattr(attn, "reference_strength_factor"):  # to control the strength of raw image
                bias = torch.log(attn.reference_strength_factor[0].to(device=query.device, dtype=query.dtype))
                if reference_query is not None:
                    reference_bias = torch.zeros(
                        query.shape[2], key.shape[2], device=query.device, dtype=query.dtype
                    )
                    reference_bias[:main_query_length, main_key_length:] = bias
                    reference_bias[main_query_length:, :main_key_length] = bias
                else:
                    # Without reference queries, strength is a per-key bias.
                    # Broadcast it instead of allocating a Q x K matrix.
                    reference_bias = torch.zeros(1, 1, 1, key.shape[2], device=query.device, dtype=query.dtype)
                    reference_bias[..., main_key_length:] = bias
                attention_mask = reference_bias if attention_mask is None else attention_mask + reference_bias

        # ------------- visualize attention weights
        if self.capture_attention:
            if reuse_condition:
                raise ValueError("Attention visualization needs live text queries; disable condition KV reuse")
            capture_attention_mask = attention_mask
            if reference_query is not None and reference_key is not None:
                capture_query = query[:, :, :-reference_query.shape[2]]
                # Keep all keys so the extracted weights use exactly the same
                # softmax denominator as the model (text + generation + reference).
                capture_key = key
            else:
                capture_query = query
                capture_key = key

            if condition_prefix_mask is not None:
                # Analysis reads live text/target query rows only. Match the
                # structured prefix mask used by the actual attention below.
                prefix_bias = torch.zeros(query.shape[0], 1, 1, key.shape[2],
                                          device=query.device, dtype=query.dtype)
                prefix_bias[..., text_len:main_key_length] = torch.where(
                    condition_prefix_mask[:, None, None, None],
                    prefix_bias.new_tensor(float("-inf")), prefix_bias.new_tensor(0.0),
                )
            else:
                prefix_bias = None
            if capture_attention_mask is not None:
                if capture_attention_mask.dtype == torch.bool:
                    capture_attention_mask = torch.zeros_like(capture_attention_mask, dtype=query.dtype).masked_fill(
                        ~capture_attention_mask, float("-inf")
                    )
                capture_attention_mask = capture_attention_mask[..., :capture_query.shape[2], :]
 
            scale = 1.0 / (head_dim ** 0.5)
            # Analysis only needs the two cross-modal directions. Computing
            # query-row slices avoids materializing/storing the full NxN matrix.
            text_scores = torch.matmul(
                capture_query[:, :, :text_len], capture_key.transpose(-2, -1)
            ) * scale
            image_scores = torch.matmul(
                capture_query[:, :, text_len:], capture_key.transpose(-2, -1)
            ) * scale
            if prefix_bias is not None:
                text_scores = text_scores + prefix_bias
            if capture_attention_mask is not None:
                text_scores = text_scores + capture_attention_mask[..., :text_len, :]
                image_mask = capture_attention_mask if capture_attention_mask.shape[-2] == 1 else capture_attention_mask[..., text_len:, :]
                image_scores = image_scores + image_mask
            text_probabilities = F.softmax(text_scores, dim=-1)
            text_to_image = text_probabilities[:, :, :, text_len:text_len + image_len]
            image_to_text = F.softmax(image_scores, dim=-1)[:, :, :, :text_len]

            if reference_length:
                ref_cap_text_to_image = text_probabilities[:, :, :, text_len + image_len:]

            self.attention_weights = {
                'text_to_image': text_to_image.detach().cpu(),
                'image_to_text': image_to_text.detach().cpu(),
                'reference_text_to_image': ref_cap_text_to_image.detach().cpu() \
                                if reference_length else None,
                'text_len': text_len,
                'image_len': image_len,
                'reference_len': reference_length,
                'block_type': 'double' if encoder_hidden_states is not None else 'single',
                'block_id': self.block_id
            }
            self.attention_weights.update({
                'target_token_indices': self.target_token_indices.detach().cpu() if self.target_token_indices is not None else None,
                'target_token_valid': self.target_token_valid.detach().cpu() if self.target_token_valid is not None else None,
                'target_grid_size': self.target_grid_size,
            })
        # ------------- 

        if condition_prefix_mask is not None and not reuse_condition:
            hidden_states = condition_prefix_attention(
                query, key, value, attention_mask, condition_prefix_mask, text_len, main_query_length,
            )
        else:
            hidden_states = F.scaled_dot_product_attention(
                query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
            )
        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        hidden_states = hidden_states.to(query.dtype)

        if reuse_condition:
            # Double blocks have a target output projection; single blocks
            # consume raw attention output in their shared attention/MLP path.
            if attn.to_out is not None:
                with enable_lora((attn.to_out[0],), not lora_part_enable):
                    hidden_states = attn.to_out[0](hidden_states)
                    hidden_states = attn.to_out[1](hidden_states)
            return hidden_states

        if encoder_hidden_states is not None:
            if reference_image_hidden_states is not None:
                encoder_hidden_states, hidden_states, reference_image_hidden_states = (
                    hidden_states[:, :encoder_hidden_states.shape[1]],
                    hidden_states[
                        :, encoder_hidden_states.shape[1]:-reference_image_hidden_states.shape[1]
                    ],
                    hidden_states[:, -reference_image_hidden_states.shape[1]:],
                )
            else:
                encoder_hidden_states, hidden_states = (
                    hidden_states[:, : encoder_hidden_states.shape[1]],
                    hidden_states[:, encoder_hidden_states.shape[1]:],
                )

            with enable_lora((attn.to_out[0],), not lora_part_enable):
                # linear proj
                hidden_states = attn.to_out[0](hidden_states)
                # dropout
                hidden_states = attn.to_out[1](hidden_states)

            if attn.to_add_out is not None:
                encoder_hidden_states = attn.to_add_out(encoder_hidden_states)

            if reference_image_hidden_states is not None:
                reference_image_hidden_states = attn.to_out[0](reference_image_hidden_states)
                reference_image_hidden_states = attn.to_out[1](reference_image_hidden_states)
                return hidden_states, encoder_hidden_states, reference_image_hidden_states
            else:
                return hidden_states, encoder_hidden_states
        else:
            if reference_image_hidden_states is not None:   
                hidden_states, reference_image_hidden_states = (
                    hidden_states[:, : -reference_image_hidden_states.shape[1]],
                    hidden_states[:, -reference_image_hidden_states.shape[1] :],
                )
                return hidden_states, reference_image_hidden_states
            else:
                return hidden_states



