from transformers import SiglipVisionModel

SiglipVisionModel.from_pretrained(
    "google/siglip-base-patch16-224",
    use_safetensors=True,
    trust_remote_code=True,
    cache_dir="D:/huggingface_cache"
)
