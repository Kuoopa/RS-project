# modeling_fm9g.py（最小 decoder，支持 generate + past_key_values）

import torch
import torch.nn as nn
from transformers import PreTrainedModel
from transformers.generation.utils import GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast


class FM9GForCausalLM(PreTrainedModel, GenerationMixin):
    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size)

    def forward(
        self,
        input_ids=None,
        inputs_embeds=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        **kwargs
    ):
        print("进入 forward()")

        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("必须提供 input_ids 或 inputs_embeds 之一")
            inputs_embeds = self.embed_tokens(input_ids)

        if position_ids is None:
            seq_length = inputs_embeds.shape[1]
            position_ids = torch.arange(seq_length, dtype=torch.long, device=inputs_embeds.device)
            position_ids = position_ids.unsqueeze(0).expand(inputs_embeds.size(0), -1)

        print("inputs_embeds.shape:", inputs_embeds.shape)
        logits = self.lm_head(inputs_embeds)
        print("输出 logits.shape:", logits.shape)

        dummy_cache = tuple([None] * 12)  # 占位形式的 past_key_values

        return CausalLMOutputWithPast(
            logits=logits,
            past_key_values=dummy_cache
        )

    def prepare_inputs_for_generation(
        self,
        input_ids=None,
        inputs_embeds=None,
        past_key_values=None,
        attention_mask=None,
        **kwargs,
    ):
        if past_key_values is None and inputs_embeds is not None:
            return {
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "use_cache": True,
            }
        elif input_ids is not None:
            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "past_key_values": past_key_values,
                "use_cache": True,
            }
        else:
            raise ValueError("必须提供 inputs_embeds（初始步骤）或 input_ids（后续步骤）")

    def chat(self, image=None, msgs=None, tokenizer=None, processor=None, max_new_tokens=50, stream=False,
             decode_text=True):
        prompt = msgs[0]["content"][1]
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        outputs = self.generate(input_ids=input_ids, max_new_tokens=max_new_tokens)

        if decode_text:
            return tokenizer.decode(outputs[0], skip_special_tokens=True)
        else:
            return outputs


class FM9GPreTrainedModel(PreTrainedModel):
    config_class = None


class FM9GModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, *args, **kwargs):
        raise NotImplementedError("FM9GModel 是占位类，尚未实现")