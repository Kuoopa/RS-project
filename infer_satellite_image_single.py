# --- infer_satellite_image_single.py (final) ---
import os, glob, torch
from PIL import Image
from transformers import AutoTokenizer
from processing_fm9gv import FM9GVProcessor
from image_processing_fm9gv import FM9GVImageProcessor
from configuration_fm9g import FM9GVConfig
from modeling_fm9gv import FM9GV
from transformers import SiglipVisionModel

# ================== 运行开关 ==================
RUN_MODE = "chat"   # "chat" | "generate"
PROMPT_LANG = "zh"  # "zh" | "en"
MAX_NEW_TOKENS = 128
# ============================================

# ===== 路径（按你本机） =====
LLAMA_PATH  = r"E:\Pycharm imcomplete\RS project\Llama-2-7b-hf\models--meta-llama--Llama-2-7b-hf\snapshots\01c7f73d771dfac7d292323805ebc428287df4f9"
MODEL_DIR   = r"E:\Pycharm imcomplete\RS project\FM9G4B_V"
SIGLIP_PATH = r"D:\huggingface_cache\models--google--siglip-base-patch16-224\snapshots\7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"
IMAGE_PATH  = r"E:\Pycharm imcomplete\RS project\FM9G4B_V\stella.jpg"

# ===== 可选：缓存 & 显式设置 LLAMA_PATH（双保险） =====
os.environ["HF_HOME"] = r"D:\huggingface_cache"
os.environ["TRANSFORMERS_CACHE"] = r"D:\huggingface_cache\transformers"
os.environ["LLAMA_PATH"] = LLAMA_PATH

# ===== tokenizer =====
tokenizer = AutoTokenizer.from_pretrained(LLAMA_PATH, local_files_only=True)
tokenizer.pad_token = tokenizer.eos_token

# ===== processors & config（优先 from_pretrained，不行就实例化默认）=====
try:
    image_processor = FM9GVImageProcessor.from_pretrained(MODEL_DIR, trust_remote_code=True)
    config = FM9GVConfig.from_pretrained(MODEL_DIR)
except Exception as e:
    print("⚠️ from_pretrained 失败，改为直接实例化默认配置：", e)
    image_processor = FM9GVImageProcessor(max_slice_nums=1, patch_size=16, image_feature_size=64)
    config = FM9GVConfig(query_num=64, image_size=224, use_image_id=True)
    config.patch_size = 16

# 与 SigLIP base patch16 对齐
if getattr(image_processor, "patch_size", None) != 16:
    print(f"[修正] image_processor.patch_size 从 {getattr(image_processor, 'patch_size', None)} -> 16")
    try:
        image_processor.patch_size = 16
    except Exception:
        pass

# 同步 config
try:
    config.patch_size = getattr(image_processor, "patch_size", 16)
    if hasattr(config, "slice_config") and hasattr(image_processor, "max_slice_nums"):
        config.slice_config.max_slice_nums = image_processor.max_slice_nums
    if hasattr(image_processor, "use_image_id"):
        config.use_image_id = image_processor.use_image_id
    if hasattr(image_processor, "slice_mode"):
        config.slice_mode = image_processor.slice_mode
    if hasattr(image_processor, "image_feature_size"):
        config.query_num = image_processor.image_feature_size
except Exception as e:
    print("[警告] 同步 config 失败：", e)

# ===== SigLIP 视觉（本地离线加载） =====
vision_model = SiglipVisionModel.from_pretrained(
    SIGLIP_PATH,
    trust_remote_code=True,
    use_safetensors=True,
    local_files_only=True
)

# ===== 多模态主体（显式传入 LLaMA 路径，避免找不到）=====
model = FM9GV(config, vision_model=vision_model, llama_model_path=LLAMA_PATH).eval()
print("✅ SigLIP 权重加载成功:", getattr(vision_model.config, "architectures", None))

# ===== 自动加载对齐权重（LoRA / projector / resampler）=====
def load_mm_alignments(model, model_dir):
    loaded_any = False
    missing_total, unexpected_total = [], []

    # 1) LoRA（可选）
    try:
        from peft import PeftModel
        if os.path.exists(os.path.join(model_dir, "adapter_config.json")) or \
           any(os.path.isdir(os.path.join(model_dir, d)) and os.path.exists(os.path.join(model_dir, d, "adapter_config.json"))
               for d in os.listdir(model_dir)):
            try_paths = [model_dir] + [os.path.join(model_dir, d) for d in os.listdir(model_dir)
                                       if os.path.isdir(os.path.join(model_dir, d))]
            for p in try_paths:
                if os.path.exists(os.path.join(p, "adapter_config.json")):
                    print(f"[LoRA] 尝试加载 {p}")
                    model.llm = PeftModel.from_pretrained(model.llm, p, is_trainable=False)
                    try:
                        model.llm = model.llm.merge_and_unload()
                        print("[LoRA] 已 merge 到基础模型")
                    except Exception:
                        print("[LoRA] 保持以适配器方式推理（未合并）")
                    loaded_any = True
                    break
    except Exception as e:
        print("[LoRA] 加载失败：", e)

    # 2) projector/resampler ckpt（核心）
    cand_files = []
    for pat in ["*.safetensors", "pytorch_model*.bin", "model*.safetensors", "*.bin"]:
        cand_files += glob.glob(os.path.join(model_dir, pat))
    cand_files = list(dict.fromkeys(cand_files))

    def _load_file(fp):
        if fp.endswith(".safetensors"):
            from safetensors.torch import load_file
            return load_file(fp)
        else:
            return torch.load(fp, map_location="cpu")

    allow_prefix = ("resampler.", "vision_proj", "mm_projector", "visual", "multi_modal", "proj", "ln_vision", "vision_adapter")
    for f in cand_files:
        try:
            sd = _load_file(f)
            sub = {k: v for k, v in sd.items() if k.startswith(allow_prefix)}
            if not sub:
                continue
            print(f"[CKPT] 试加载 {os.path.basename(f)}（筛选 {len(sub)} 个键）")
            missing, unexpected = model.load_state_dict(sub, strict=False)
            if isinstance(missing, (list, tuple)):
                missing_total.extend(list(missing))
                unexpected_total.extend(list(unexpected))
            loaded_any = True
        except Exception as e:
            print(f"[CKPT] 跳过 {os.path.basename(f)}：{e}")

    print(f"[对齐权重] loaded_any={loaded_any}")
    if loaded_any:
        print(f"[对齐权重] missing_keys 示例（前10）：{missing_total[:10]}")
        print(f"[对齐权重] unexpected_keys 示例（前10）：{unexpected_total[:10]}")
    return loaded_any

_ = load_mm_alignments(model, MODEL_DIR)

# ===== Processor =====
processor = FM9GVProcessor(tokenizer=tokenizer, image_processor=image_processor)

# ===== 图像 =====
image = Image.open(IMAGE_PATH).convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)

# ===== prompt =====
if PROMPT_LANG == "zh":
    prompt = "请用简洁中文识别这张卫星云图中的主要天气系统或现象（例如：台风、锋面、对流云团等），并给出1句理由。"
else:
    prompt = "Identify the main weather system in this satellite image (e.g., typhoon, frontal system, convective cluster) and give one-sentence reasoning."

# ===== 构造 inputs =====
inputs = processor(
    text=[prompt],
    images=[image],
    return_tensors="pt",
    max_slice_nums=getattr(image_processor, "max_slice_nums", 1),
    padding=True,
)

# —— 保守修正：确保 dtype / 形状 ——
inputs["input_ids"] = inputs["input_ids"].long()
pixel_values = processor.image_processor([image], return_tensors="pt")["pixel_values"]
if isinstance(pixel_values, list):
    flat_list = []
    for item in pixel_values:
        if isinstance(item, list):
            flat_list.extend(item)
        else:
            flat_list.append(item)
    pixel_values = torch.stack([torch.as_tensor(x) for x in flat_list])
pixel_values = pixel_values.to(model.llm.device).to(torch.float16)
H, W = pixel_values.shape[-2], pixel_values.shape[-1]
tgt_sizes = torch.tensor([[H // 16, W // 16]], dtype=torch.int32, device=model.llm.device)

# ===== 运行 =====
with torch.inference_mode():
    if RUN_MODE == "generate":
        out = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=pixel_values,
            tgt_sizes=tgt_sizes,
            image_bound=inputs["image_bound"],
            attention_mask=inputs["attention_mask"],
            tokenizer=tokenizer,
            max_new_tokens=MAX_NEW_TOKENS,
            decode_text=True,
            # 稳定解码
            do_sample=False,
            num_beams=4,
            no_repeat_ngram_size=4,
            repetition_penalty=1.2
        )
        print("🟢 识别结果（generate）:", out)
    else:
        msgs = [{"role": "user", "content": [image, prompt]}]
        out = model.chat(
            image=image,
            msgs=msgs,
            tokenizer=tokenizer,
            processor=processor,
            max_new_tokens=MAX_NEW_TOKENS,
            stream=False,
            decode_text=True,
            # 更稳的解码
            sampling=False,
            num_beams=4,
            no_repeat_ngram_size=4,
            repetition_penalty=1.2
        )
        print("🟢 识别结果（chat）:", out)
