from transformers import AutoTokenizer
from configuration_fm9g import FM9GConfig         # ✅ 手动导入 config 类
from modeling_fm9g import FM9GForCausalLM        # ✅ 手动导入模型类
import torch

model_path = "E:/Pycharm imcomplete/RS project/FM9G4B_V"

print("✅ 加载 tokenizer")
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

print("✅ 加载 config")
config = FM9GConfig.from_pretrained(model_path)  # ⬅️ 不再用 AutoConfig

print("✅ 加载模型")
model = FM9GForCausalLM.from_pretrained(model_path, config=config).eval()

print("✅ 准备输入并生成")
inputs = tokenizer("你好", return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=20)

print("✅ 输出结果:", tokenizer.decode(outputs[0], skip_special_tokens=True))
