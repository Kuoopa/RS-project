
# --- modeling_fm9gv.py (fixed) ---
import os
import json
from threading import Thread
from copy import deepcopy
from typing import Optional

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import LlamaForCausalLM, BitsAndBytesConfig, TextIteratorStreamer

from configuration_fm9g import FM9GVConfig
from modeling_fm9g import FM9GPreTrainedModel
from resampler import Resampler

try:
    from transformers import SiglipVisionModel  # using HF's vision encoder
except Exception as e:
    raise

class FM9GVPreTrainedModel(FM9GPreTrainedModel):
    config_class = FM9GVConfig


class FM9GV(FM9GVPreTrainedModel):
    def __init__(self, config: FM9GVConfig, vision_model=None, llama_model_path: Optional[str] = None, device: Optional[str] = None):
        super().__init__(config)
        print("🔧 FM9GV modeling_fm9gv.py (fixed): parametric LLaMA path, safe 8-bit fallback, simple Resampler")

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._device = device

        # ---- LLaMA (8-bit if possible, else fp16/fp32) ----
        if llama_model_path is None:
            llama_model_path = getattr(config, "llama_model_path", None) or os.environ.get("LLAMA_PATH", None)
        if not llama_model_path:
            raise ValueError("请提供 llama_model_path，或在 config.llama_model_path / 环境变量 LLAMA_PATH 中指定。")

        try:
            bnb_config = BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=6.0, llm_int8_enable_fp32_cpu_offload=True)
            self.llm = LlamaForCausalLM.from_pretrained(
                llama_model_path,
                device_map="auto",
                quantization_config=bnb_config,
                ignore_mismatched_sizes=True,
            )
            print("✅ LLaMA 已以 8-bit 方式加载")
        except Exception as e:
            print("[警告] 8-bit 加载失败，改用全精度/半精度：", e)
            self.llm = LlamaForCausalLM.from_pretrained(llama_model_path).to(device)

        # ---- Vision encoder (required, provided by caller) ----
        if vision_model is None:
            raise ValueError("必须传入 vision_model（SigLIP 视觉模型实例）。")
        self.vision_model = vision_model.to(self.llm.device)
        if self.llm.device.type == "cuda":
            self.vision_model = self.vision_model.half()

        self.vision_dim = self.vision_model.config.hidden_size
        self.embed_dim = self.llm.config.hidden_size

        # ---- Simple Resampler (bridge) ----
        self.resampler = Resampler(
            num_queries=self.config.query_num,
            embed_dim=self.embed_dim,
            num_heads=8,
            kv_dim=self.vision_dim,
            adaptive=True,
        ).to(self.llm.device)
        if self.llm.device.type == "cuda":
            self.resampler = self.resampler.half()

        # ✅ Use only </s> as EOS to avoid accidental 0 id
        self.terminators = ['</s>']
        self.processor = None

    # ---- Embedding composition ----
    def get_vllm_embedding(self, data):
        # Obtain vision embeddings (or reuse precomputed)
        if 'vision_hidden_states' not in data:
            pixel_values = data['pixel_values']
            # flatten nested lists -> Tensor[B, C, H, W]
            if isinstance(pixel_values, list):
                flat = []
                def _collect(x):
                    if isinstance(x, torch.Tensor):
                        flat.append(x)
                    elif isinstance(x, (list, tuple)):
                        for y in x:
                            _collect(y)
                _collect(pixel_values)
                if len(flat) == 0:
                    raise ValueError("pixel_values 为空")
                pixel_values = torch.stack([torch.as_tensor(x) for x in flat], dim=0)
            if pixel_values.ndim == 3:
                pixel_values = pixel_values.unsqueeze(0)
            pixel_values = pixel_values.to(self.llm.device)
            if self.llm.device.type == "cuda":
                pixel_values = pixel_values.to(torch.float16)

            vision_outputs = self.vision_model(pixel_values)
            image_embeds = vision_outputs.last_hidden_state  # [B, T, C] (HF SigLIP)

            # ---- tgt_sizes normalize to Tensor[B,2] ----
            tgt_sizes = data.get('tgt_sizes', None)
            def _normalize_tgt(ts, bsz):
                if ts is None:
                    return torch.tensor([[int((image_embeds.shape[1]) ** 0.5)] * 2] * bsz, dtype=torch.int32, device=image_embeds.device)
                if isinstance(ts, torch.Tensor):
                    out = ts
                else:
                    buf = []
                    def collect(x):
                        if isinstance(x, torch.Tensor):
                            buf.append(x)
                        elif isinstance(x, (list, tuple)):
                            for y in x:
                                collect(y)
                    collect(ts)
                    if len(buf) == 0:
                        raise ValueError("tgt_sizes 为空")
                    out = torch.stack([b.view(2) for b in buf], dim=0)
                out = out.to(torch.int32).to(image_embeds.device)
                if out.ndim == 1:
                    out = out.view(1, 2)
                if out.shape[0] == 1 and bsz > 1:
                    out = out.repeat(bsz, 1)
                if out.shape[0] != bsz:
                    out = out[:bsz]
                return out

            bsz = image_embeds.shape[0]
            tgt_sizes = _normalize_tgt(tgt_sizes, bsz)

            # ---- sanity-correct tgt_sizes × tokens ----
            tokens = image_embeds.shape[1]
            _cand = tokens
            if int(round(_cand ** 0.5)) ** 2 != _cand and tokens > 1:
                if int(round((tokens - 1) ** 0.5)) ** 2 == tokens - 1:
                    _cand = tokens - 1  # drop cls-like token
            side = int(round(_cand ** 0.5))
            for i in range(bsz):
                h, w = int(tgt_sizes[i, 0].item()), int(tgt_sizes[i, 1].item())
                if h * w != _cand:
                    tgt_sizes[i] = torch.tensor([side, side], dtype=torch.int32, device=image_embeds.device)

            vision_embedding = self.resampler(image_embeds, tgt_sizes)
            if self.llm.device.type == "cuda":
                vision_embedding = vision_embedding.to(torch.float16)
            vision_hidden_states = [vision_embedding[i:i + 1] for i in range(vision_embedding.size(0))]
        else:
            vision_hidden_states = data['vision_hidden_states']

        # ---- Text token embeddings ----
        input_ids = data['input_ids'].to(self.llm.model.embed_tokens.weight.device)
        if input_ids.dtype != torch.long:
            input_ids = input_ids.long()
        vocab_size = self.llm.model.embed_tokens.num_embeddings
        if int(input_ids.max().item()) >= int(vocab_size):
            print(f"[错误] input_ids 越界: max={int(input_ids.max().item())}, vocab={int(vocab_size)}")
            input_ids = torch.clamp(input_ids, max=vocab_size - 1)

        if hasattr(self.llm.config, 'scale_emb'):
            vllm_embedding = self.llm.model.embed_tokens(input_ids) * self.llm.config.scale_emb
        else:
            vllm_embedding = self.llm.model.embed_tokens(input_ids)

        # ---- Inject visual embeddings into reserved slots ----
        bs = len(data['input_ids'])
        for i in range(bs):
            cur_vs_hs = vision_hidden_states[i]  # [1, Q, D]
            if isinstance(cur_vs_hs, torch.Tensor) and cur_vs_hs.numel() > 0:
                cur_vllm_emb = vllm_embedding[i]
                cur_image_bound = data['image_bound'][i]
                max_len = cur_vllm_emb.shape[0]
                if hasattr(cur_image_bound, "tolist"):
                    bounds = cur_image_bound.tolist()
                else:
                    bounds = list(cur_image_bound)
                if bounds:
                    # Only first image per sample is supported here
                    l, r = int(bounds[0][0]), int(bounds[0][1])
                    l = max(0, l); r = min(r, max_len)
                    indices = torch.arange(l, r, dtype=torch.long, device=cur_vllm_emb.device)
                    emb = cur_vs_hs[0].to(cur_vllm_emb.dtype).to(cur_vllm_emb.device)  # [Q, D]
                    if indices.shape[0] != emb.shape[0]:
                        m = min(indices.shape[0], emb.shape[0])
                        indices = indices[:m]
                        emb = emb[:m]
                    cur_vllm_emb.scatter_(0, indices.view(-1, 1).repeat(1, cur_vllm_emb.shape[-1]), emb)
        return vllm_embedding, vision_hidden_states

    def get_input_embeddings(self):
        return self.llm.get_input_embeddings()

    def resize_token_embeddings(self, new_num_tokens, **kwargs):
        return self.llm.resize_token_embeddings(new_num_tokens, **kwargs)

    # ---- Decode helpers ----
    def _decode(self, inputs_embeds, tokenizer, attention_mask, decode_text=False, **kwargs):
        device = inputs_embeds.device
        seq_len = inputs_embeds.shape[1]
        dummy_ids = torch.zeros((inputs_embeds.shape[0], seq_len), dtype=torch.long, device=device)

        terminators = [tokenizer.convert_tokens_to_ids(t) if isinstance(t, str) else t for t in self.terminators]
        output = self.llm.generate(
            input_ids=dummy_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            pad_token_id=tokenizer.pad_token_id or 0,
            eos_token_id=terminators,
            **kwargs,
        )
        if decode_text:
            return self._decode_text(output, tokenizer)
        return output

    def _decode_stream(self, inputs_embeds, tokenizer, **kwargs):
        terminators = [tokenizer.convert_tokens_to_ids(i) for i in self.terminators]
        streamer = TextIteratorStreamer(tokenizer=tokenizer)
        generation_kwargs = {'inputs_embeds': inputs_embeds, 'pad_token_id': 0, 'eos_token_id': terminators, 'streamer': streamer}
        generation_kwargs.update(kwargs)
        thread = Thread(target=self.llm.generate, kwargs=generation_kwargs)
        thread.start()
        return streamer

    def _decode_text(self, result_ids, tokenizer):
        terminators = [tokenizer.convert_tokens_to_ids(i) for i in self.terminators]
        result_text = []
        for result in result_ids:
            result = result[result != 0]
            if len(result) == 0:
                result_text.append("")
                continue
            if result[0] == tokenizer.bos_token_id:
                result = result[1:]
            if len(result) and result[-1] in terminators:
                result = result[:-1]
            result_text.append(tokenizer.decode(result).strip())
        return result_text

    # ---- Public generate/chat ----
    def generate(
        self,
        input_ids=None,
        pixel_values=None,
        tgt_sizes=None,
        image_bound=None,
        attention_mask=None,
        tokenizer=None,
        vision_hidden_states=None,
        return_vision_hidden_states=False,
        stream=False,
        decode_text=False,
        **kwargs
    ):
        assert input_ids is not None
        model_inputs = {"input_ids": input_ids, "image_bound": image_bound}
        if vision_hidden_states is None:
            model_inputs["pixel_values"] = pixel_values
            model_inputs['tgt_sizes'] = tgt_sizes
        else:
            model_inputs["vision_hidden_states"] = vision_hidden_states

        # Provide safer default decoding if user didn't pass sampling params
        if "do_sample" not in kwargs and "num_beams" not in kwargs:
            kwargs.update({"do_sample": True, "top_p": 0.9, "temperature": 0.2, "repetition_penalty": 1.1})

        with torch.inference_mode():
            model_inputs["inputs_embeds"], vision_hidden_states = self.get_vllm_embedding(model_inputs)
            if stream:
                result = self._decode_stream(model_inputs["inputs_embeds"], tokenizer, **kwargs)
            else:
                result = self._decode(model_inputs["inputs_embeds"], tokenizer, attention_mask, decode_text=decode_text, **kwargs)

        if return_vision_hidden_states:
            return result, vision_hidden_states
        return result

    def chat(
        self,
        image,
        msgs,
        tokenizer,
        processor=None,
        vision_hidden_states=None,
        max_new_tokens=128,
        min_new_tokens=0,
        sampling=True,
        max_inp_length=8192,
        system_prompt='',
        stream=False,
        max_slice_nums=None,
        use_image_id=None,
        **kwargs
    ):
        # Basic single-image chat; mirrors generate()
        if isinstance(msgs, str):
            import json
            msgs = json.loads(msgs)

        assert isinstance(msgs, list) and len(msgs) > 0
        if isinstance(msgs[0]["content"], str):
            msgs[0]["content"] = [image, msgs[0]["content"]]

        prompt = msgs[0]["content"][1]
        if processor is None:
            raise ValueError("请传入 processor=FM9GVProcessor(...)")

        inputs = processor(
            text=[prompt],
            images=[image],
            return_tensors="pt",
            max_slice_nums=self.config.slice_config.max_slice_nums if hasattr(self.config, "slice_config") else 1,
            use_image_id=getattr(self.config, "use_image_id", True),
        )

        if sampling:
            generation_config = {"top_p": 0.9, "temperature": 0.2, "do_sample": True, "repetition_penalty": 1.1}
        else:
            generation_config = {"num_beams": 3, "repetition_penalty": 1.2}
        if min_new_tokens > 0:
            generation_config['min_new_tokens'] = min_new_tokens
        generation_config.update((k, kwargs[k]) for k in generation_config.keys() & kwargs.keys())

        inputs.pop("image_sizes")
        with torch.inference_mode():
            res = self.generate(
                **inputs,
                tokenizer=tokenizer,
                max_new_tokens=max_new_tokens,
                vision_hidden_states=vision_hidden_states,
                stream=stream,
                decode_text=True,
                **generation_config
            )
        if stream:
            def stream_gen():
                for text in res:
                    for term in self.terminators:
                        text = text.replace(term, '')
                    yield text
            return stream_gen()
        else:
            return res[0] if isinstance(res, list) else res
