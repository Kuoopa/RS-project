import os
from transformers import SiglipVisionModel

# ===== 设置 Hugging Face 缓存路径（防止写入 C 盘）=====
cache_root = "D:/huggingface_cache"
os.environ["HF_HOME"] = cache_root
os.environ["TRANSFORMERS_CACHE"] = os.path.join(cache_root, "transformers")

# ===== 提前确认目录存在 =====
os.makedirs(os.environ["TRANSFORMERS_CACHE"], exist_ok=True)

# ===== 下载并缓存模型 =====
model_id = "google/siglip-base-patch16-224"
print(f"📂 正在尝试从 {model_id} 下载模型到 D 盘...")

try:
    model = SiglipVisionModel.from_pretrained(model_id)
    print("✅ 模型下载成功，已缓存至 D:/huggingface_cache")

    # 检查最终缓存路径
    snapshot_dir = model.base_model_prefix if hasattr(model, 'base_model_prefix') else "<unknown>"
    print("📁 模型结构前缀：", snapshot_dir)

except Exception as e:
    print("❌ 下载失败，请检查网络或写入权限：")
    print(e)
