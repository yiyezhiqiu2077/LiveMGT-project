# Copyright 2025 EditMGT Team. All rights reserved.
import torch

def move_batch_prompt_device(prompts, device, split=False, non_blocking=None):
    def move(tensor):
        if non_blocking is not None:
            tensor.to(non_blocking=non_blocking)
        return tensor.to(device=device)
    if split:
        prompts[0] = move(prompts[0])
        prompts[1] = move(prompts[1])
        return prompts
    else:
        return move(prompts)


@torch.no_grad()
def tokenize_prompt(tokenizer, prompt, text_encoder_architecture='CLIP', device=None, non_blocking=None):
    def move_to_device(tensor):
        if non_blocking is not None:
            tensor.to(non_blocking=non_blocking)
        return tensor.to(device=device) if device is not None else tensor

    if text_encoder_architecture == 'CLIP' or text_encoder_architecture == 'open_clip':
        input_ids = tokenizer(
            prompt,
            truncation=True,
            padding="max_length",
            max_length=77,
            return_tensors="pt",
        ).input_ids
        return move_to_device(input_ids)
    elif text_encoder_architecture == 'Gemma':
        input_ids = tokenizer(prompt,
            truncation=True,
            padding="max_length",
            max_length=256,
            return_tensors="pt",
        ).input_ids
        return move_to_device(input_ids)
    elif isinstance(tokenizer, list):
        input_ids = []
        input_ids.append(move_to_device(tokenizer[0](
            prompt,
            truncation=True,
            padding="max_length",
            max_length=77,
            return_tensors="pt",
        ).input_ids))
        input_ids.append(move_to_device(tokenizer[1](
            prompt,
            truncation=True,
            padding="max_length",
            max_length=256,
            return_tensors="pt",
        ).input_ids))
        return input_ids
    elif text_encoder_architecture == 'flan-t5-base':
        input_ids = tokenizer(
            prompt,
            truncation=True,
            padding="max_length",
            max_length=512,
            return_tensors="pt",
        ).input_ids
        return move_to_device(input_ids)
    else:
        raise ValueError(f"Unknown text_encoder_architecture: {text_encoder_architecture}")


def get_encode_hidden_state_len(text_encoder_architecture):
    if text_encoder_architecture == "CLIP":
        return 77
    elif text_encoder_architecture == 'flan-t5-base':
        return 512
    else:
        return 256  # default


def encode_prompt(text_encoder, input_ids, text_encoder_architecture='CLIP'):
    if text_encoder_architecture == 'CLIP' or text_encoder_architecture == 'open_clip':
        outputs = text_encoder(input_ids=input_ids, return_dict=True, output_hidden_states=True)
        encoder_hidden_states = outputs.hidden_states[-2] # [2，77，1024]
        cond_embeds = outputs[0] # [2，1280]

        return encoder_hidden_states, cond_embeds
    elif text_encoder_architecture == 'Gemma':
        outputs = text_encoder(input_ids=input_ids, return_dict=True, output_hidden_states=True)
        encoder_hidden_states = outputs.hidden_states[-2]
        cond_embeds = outputs[0]
        print("encoder_hidden_states",encoder_hidden_states.shape)
        print("cond_embeds",cond_embeds.shape)
        return encoder_hidden_states, torch.mean(cond_embeds, dim=1) #output shape will be [bs, token_length, 2304]
    elif isinstance(text_encoder, list):
        if "T5" in text_encoder_architecture:
            outputs_clip = text_encoder[0](input_ids=input_ids[0], return_dict=True, output_hidden_states=True)
            cond_embeds_clip = outputs_clip[0]

            outputs_t5 = text_encoder[1](input_ids=input_ids[1], decoder_input_ids=input_ids[1],
                                return_dict=True, output_hidden_states=True)
            encoder_hidden_states_t5 = outputs_t5.encoder_hidden_states[-2]
            return encoder_hidden_states_t5, cond_embeds_clip
        else:
            outputs_clip = text_encoder[0](input_ids=input_ids[0], return_dict=True, output_hidden_states=True)
            encoder_hidden_states_clip = outputs_clip.hidden_states[-2]
            cond_embeds_clip = outputs_clip[0]   # cond_embeds_clip torch.Size([bs, 1024])
            outputs_gemma = text_encoder[1](input_ids=input_ids[1], return_dict=True, output_hidden_states=True)
            encoder_hidden_states_gemma = outputs_gemma.hidden_states[-2]
            cond_embeds_gemma = outputs_gemma[0]
            return encoder_hidden_states_gemma, cond_embeds_clip
    elif text_encoder_architecture == 'flan-t5-base': # To be finished, has bug
        outputs = text_encoder(input_ids=input_ids, decoder_input_ids=input_ids,
                               return_dict=True, output_hidden_states=True)
        encoder_hidden_states = outputs.encoder_hidden_states[-2]
        cond_embeds = outputs[0] # To be finished, has bug here, because t5 does not have global representation embedding
        return encoder_hidden_states, cond_embeds
    elif text_encoder_architecture == 'CLIP_T5_base':
        outputs_clip = text_encoder[0](input_ids=input_ids[0], return_dict=True, output_hidden_states=True)
        outputs_t5 = text_encoder[1](input_ids=input_ids[1], decoder_input_ids=torch.zeros_like(input_ids[1]),
                               return_dict=True, output_hidden_states=True)
        encoder_hidden_states = outputs_t5.encoder_hidden_states[-2]
        cond_embeds = outputs_clip[0]
        return encoder_hidden_states, cond_embeds
    else:
        raise ValueError(f"Unknown text_encoder_architecture: {text_encoder_architecture}")
