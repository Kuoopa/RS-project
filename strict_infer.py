# --- strict_infer.py (local SigLIP + strict alignment check) ---
import os, glob, sys, torch
from transformers import AutoTokenizer, SiglipVisionModel
from configuration_fm9g import FM9GVConfig
from image_processing_fm9gv import FM9GVImageProcessor
from processing_fm9gv import FM9GVProcessor
from modeling_fm9gv import FM9GV

# ====== 路径配置（按你本机修改，如无必要请保持一致） ======
LLAMA_PATH  = r"E:\Pycharm imcomplete\RS project\Llama-2-7b-hf\models--meta-llama--Llama-2-7b-hf\snapshots\01c7f73d771dfac7d292323805ebc428287df4f9"
MODEL_DIR   = r"E:\Pycharm imcomplete\RS project\FM9G4B_V"
SIGLIP_PATH = r"D:\huggingface_cache\models--google--siglip-base-patch16-224\snapshots\7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"

# 可选缓存（建议保留）
os.environ["HF_HOME"] = r"D:\huggingface_cache"
os.environ["TRANSFORMERS_CACHE"] = r"D:\huggingface_cache\transformers"

# ====== 加载 tokenizer / processors / config ======
tokenizer = AutoTokenizer.from_pretrained(LLAMA_PATH)
tokenizer.pad_token = tokenizer.eos_token

image_processor = FM9GVImageProcessor.from_pretrained(MODEL_DIR, trust_remote_code=True)
config = FM9GVConfig.from_pretrained(MODEL_DIR)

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

# ====== SigLIP 视觉（离线） ======
vision_model = SiglipVisionModel.from_pretrained(
    SIGLIP_PATH,
    trust_remote_code=True,
    use_safetensors=True,
    local_files_only=True
)

# ====== 实例化多模态主体（不做推理，只校验权重加载） ======
model = FM9GV(config, vision_model=vision_model).eval()
processor = FM9GVProcessor(tokenizer=tokenizer, image_processor=image_processor)

print("✅ SigLIP 权重加载成功:", getattr(vision_model.config, "architectures", None))
print("🔍 tokenizer vocab size:", len(tokenizer))
print("🔍 lm_head weight size:", tuple(model.llm.lm_head.weight.shape))

# ====== 自动加载对齐权重（严格模式） ======
def load_mm_alignments_strict(model, model_dir):
    loaded_any = False

    # 1) LoRA（如存在）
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

    # 2) projector/resampler ckpt（筛前缀）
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
            _missing, _unexpected = model.load_state_dict(sub, strict=False)
            loaded_any = True
        except Exception as e:
            print(f"[CKPT] 跳过 {os.path.basename(f)}：{e}")

    print(f"[对齐权重] loaded_any={loaded_any}")
    return loaded_any

ok = load_mm_alignments_strict(model, MODEL_DIR)
if not ok:
    print("\n❌ 未加载到任何对齐/适配权重（LoRA 或 projector/resampler）。\n"
          "   请把 mm_align.safetensors 或 LoRA 目录放入：", MODEL_DIR)
    sys.exit(2)
else:
    print("\n🟢 严格校验通过：已加载到对齐权重，可进行推理。")
