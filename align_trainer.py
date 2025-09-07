
# --- align_trainer_fixed.py ---
"""
Resampler alignment trainer with robust, offline-friendly SigLIP preprocessing.

- Trains ONLY the Resampler to align SigLIP vision tokens to LLaMA hidden space.
- If SiglipImageProcessor.from_pretrained(PATH) fails because the local snapshot
  lacks `preprocessor_config.json`, we fall back to TinySiglipProc (224/16, mean=std=0.5).
- Outputs: resampler_align.safetensors / resampler_align.bin  (keys: resampler.*)
  -> copy either to your MODEL_DIR; your infer script will auto-load.
"""

import os
import json
import argparse
from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np

from transformers import (
    AutoTokenizer,
    SiglipVisionModel,
    SiglipImageProcessor,
    LlamaForCausalLM,
    BitsAndBytesConfig,
)

from resampler import Resampler

try:
    from safetensors.torch import save_file
except Exception:
    save_file = None


# ---------------- TinySiglipProc (fallback) ----------------
class TinySiglipProc:
    """
    Minimal drop-in replacement for SiglipImageProcessor when `preprocessor_config.json` is
    not available locally. It resizes to `size` square, converts to RGB, normalizes with
    mean=std=[0.5,0.5,0.5], and returns `pixel_values` in CHW float32.
    """
    def __init__(self, size=224):
        self.size = int(size)
        self.mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        self.std  = np.array([0.5, 0.5, 0.5], dtype=np.float32)

    def __call__(self, images: List[Image.Image], return_tensors="pt"):
        if not isinstance(images, (list, tuple)):
            images = [images]
        arrs = []
        for img in images:
            if not isinstance(img, Image.Image):
                img = Image.open(img).convert("RGB")
            img = img.convert("RGB").resize((self.size, self.size), Image.Resampling.BICUBIC)
            x = np.array(img).astype(np.float32) / 255.0
            x = (x - self.mean) / self.std
            x = np.transpose(x, (2,0,1))  # HWC->CHW
            arrs.append(x)
        px = torch.from_numpy(np.stack(arrs, axis=0))  # [B,3,H,W], fp32
        return {"pixel_values": px}


# ---------------- Config ----------------
@dataclass
class Cfg:
    llama_path: str = r"E:\Pycharm imcomplete\RS project\Llama-2-7b-hf\models--meta-llama--Llama-2-7b-hf\snapshots\01c7f73d771dfac7d292323805ebc428287df4f9"
    siglip_path: str = r"D:\huggingface_cache\models--google--siglip-base-patch16-224\snapshots\7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"
    data_jsonl: str = r"E:\Pycharm imcomplete\RS project\FM9G4B_V\data\train.jsonl"
    out_dir:    str = r"E:\Pycharm imcomplete\RS project\FM9G4B_V\mm_align_out"
    batch_size: int = 4
    lr: float   = 5e-5
    epochs: int = 1
    img_size: int = 224
    num_queries: int = 64  # must match processor.image_feature_size / config.query_num
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    max_len: int = 128
    workers: int = 0


# ---------------- Data ----------------
class CapDataset(Dataset):
    def __init__(self, jsonl: str, size: int):
        if not os.path.exists(jsonl):
            raise FileNotFoundError(f"找不到数据文件: {jsonl}")
        self.recs = []
        with open(jsonl, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if "image" not in obj or "caption" not in obj:
                    raise ValueError(f"第 {i+1} 行缺少 image/caption 字段: {line[:120]}")
                self.recs.append(obj)
        if len(self.recs) == 0:
            raise ValueError("数据为空，请在 jsonl 中至少放 1 行记录。")
        self.size = size

    def __len__(self): return len(self.recs)

    def __getitem__(self, i) -> Tuple[Image.Image, str]:
        rec = self.recs[i]
        img_path = rec["image"]
        cap = rec["caption"]
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"找不到图像: {img_path}")
        img = Image.open(img_path).convert("RGB").resize(
            (self.size, self.size), Image.Resampling.BICUBIC
        )
        return img, cap


def collate(batch: List[Tuple[Image.Image, str]]):
    imgs, caps = zip(*batch)
    return list(imgs), list(caps)


# ---------------- Train ----------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--llama_path", type=str, default=Cfg.llama_path)
    parser.add_argument("--siglip_path", type=str, default=Cfg.siglip_path)
    parser.add_argument("--data_jsonl", type=str, default=Cfg.data_jsonl)
    parser.add_argument("--out_dir", type=str, default=Cfg.out_dir)
    parser.add_argument("--batch_size", type=int, default=Cfg.batch_size)
    parser.add_argument("--epochs", type=int, default=Cfg.epochs)
    parser.add_argument("--lr", type=float, default=Cfg.lr)
    parser.add_argument("--num_queries", type=int, default=Cfg.num_queries)
    parser.add_argument("--img_size", type=int, default=Cfg.img_size)
    parser.add_argument("--max_len", type=int, default=Cfg.max_len)
    parser.add_argument("--workers", type=int, default=Cfg.workers)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.environ.setdefault("HF_HOME", r"D:\huggingface_cache")
    os.environ.setdefault("TRANSFORMERS_CACHE", r"D:\huggingface_cache\transformers")

    # 1) Vision: model + processor (with robust fallback)
    print("📦 加载 SigLIP 视觉（离线优先）...")
    vis_model = SiglipVisionModel.from_pretrained(args.siglip_path, local_files_only=True).eval()
    try:
        vis_proc = SiglipImageProcessor.from_pretrained(args.siglip_path, local_files_only=True)
        print("✅ 找到 SiglipImageProcessor（本地）")
        use_tiny = False
    except Exception as e:
        print("⚠️ 未找到 preprocessor_config.json，改用 TinySiglipProc：", e)
        vis_proc = TinySiglipProc(size=args.img_size)
        use_tiny = True

    # 2) LLaMA (just to fetch token embedding table)
    print("🔤 加载 LLaMA tokenizer + 仅取嵌入矩阵（离线）...")
    tok = AutoTokenizer.from_pretrained(args.llama_path, local_files_only=True)
    tok.pad_token = tok.eos_token
    try:
        bnb = BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=6.0, llm_int8_enable_fp32_cpu_offload=True)
        llama = LlamaForCausalLM.from_pretrained(args.llama_path, device_map="auto", quantization_config=bnb)
    except Exception as e:
        print("[警告] 8-bit 加载失败，改用全精/半精：", e)
        llama = LlamaForCausalLM.from_pretrained(args.llama_path)
    llama.eval()
    with torch.no_grad():
        txt_emb_table = llama.model.embed_tokens.weight.float()  # [vocab, hidden]
    hidden = txt_emb_table.shape[1]
    print("LLaMA hidden =", hidden)

    # 3) Resampler to train
    resampler = Resampler(num_queries=args.num_queries, embed_dim=hidden, num_heads=8, kv_dim=vis_model.config.hidden_size)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vis_model.to(device)
    resampler.to(device)

    # 4) Data
    ds = CapDataset(args.data_jsonl, args.img_size)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, collate_fn=collate)

    opt  = torch.optim.AdamW(resampler.parameters(), lr=args.lr)
    mse  = nn.MSELoss()

    print(f"🚀 开始训练 Resampler（epochs={args.epochs}，bs={args.batch_size}）")
    for epoch in range(args.epochs):
        resampler.train()
        for step, (imgs, caps) in enumerate(dl, 1):
            # vision tokens
            with torch.no_grad():
                if use_tiny:
                    batch = vis_proc(images=imgs, return_tensors="pt")
                else:
                    batch = vis_proc(images=imgs, return_tensors="pt")
                pv = batch["pixel_values"].to(device)
                v_tokens = vis_model(pixel_values=pv).last_hidden_state  # [B, T, 768]

            # text avg emb
            ids = tok(caps, return_tensors="pt", padding=True, truncation=True, max_length=args.max_len).input_ids.to(device)
            with torch.no_grad():
                t_avg = torch.nn.functional.embedding(ids, txt_emb_table.to(device)).mean(dim=1)  # [B, hidden]

            # resampler -> queries
            q = resampler(v_tokens)                    # [B, Q, hidden]
            q_avg = q.mean(dim=1)                      # [B, hidden]

            loss = mse(q_avg, t_avg)

            opt.zero_grad()
            loss.backward()
            opt.step()

            if step % 20 == 0:
                print(f"  epoch {epoch+1} step {step}: loss={loss.item():.6f}")

        print(f"✅ epoch {epoch+1}/{args.epochs} 完成")

    # 5) Save weights with prefix 'resampler.'
    state = resampler.state_dict()
    out_bin = os.path.join(args.out_dir, "resampler_align.bin")
    torch.save({f"resampler.{k}": v.cpu() for k, v in state.items()}, out_bin)
    print("💾 已保存二进制权重：", out_bin)

    if save_file is not None:
        out_safe = os.path.join(args.out_dir, "resampler_align.safetensors")
        save_file({f"resampler.{k}": v.cpu() for k, v in state.items()}, out_safe)
        print("💾 已保存 safetensors：", out_safe)

    print("👉 将其中任意一个拷贝到你的 MODEL_DIR（例如 E:\\Pycharm imcomplete\\RS project\\FM9G4B_V\\），再跑 infer 脚本。")

if __name__ == "__main__":
    main()
