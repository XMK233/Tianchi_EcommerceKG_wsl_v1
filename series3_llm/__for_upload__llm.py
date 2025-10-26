import os
os.environ['https_proxy'] = 'http://127.0.0.1:7890'
os.environ['http_proxy'] = 'http://127.0.0.1:7890'
os.environ['all_proxy'] = 'socks5://127.0.0.1:7890'
os.environ["WANDB_DISABLED"] = "true"

# 在macOS上禁用DeepSpeed重定向警告
os.environ["TORCH_DISTRIBUTED_DEBUG"] = "DETAIL"  # 设置调试级别

# 配置为全程使用CPU
import torch
device = torch.device("cuda")

from trl import SFTTrainer # trl是个很好用的库，封装了SFT的很多细节

import pandas as pd, openai, random, gc
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType

BASE_DIR = "/mnt/d/forCoding_data/Tianchi_EcommerceKG"
model_path = "/mnt/d/HuggingFaceModels"
save_dir = f"{BASE_DIR}/trained_models/lora-ckpt-tst1020/final"

# 加载处理好的数据集
dataset = load_dataset("json", data_files=f"{BASE_DIR}/preprocessedData/df_prompts.jsonl", split="train")

# 加载分词器
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen1.5-1.8B", cache_dir=model_path)
tokenizer.pad_token = tokenizer.eos_token

# 修改数据处理函数，确保正确设置标签
def tokenize(examples):
    texts = [
        f"{inst}\n{inp}\n{out}"
        for inst, inp, out in zip(
            examples["instruction"],
            examples["input"],
            examples["output"]
        )
    ]
    tokenized = tokenizer(
        texts,
        truncation=True,
        max_length=256,  # 使用优化的序列长度节省内存
        padding="max_length",  # 使用max_length填充而不是动态填充
        return_tensors="pt"  # 提前返回PyTorch张量，减少内存转换开销
    )
    # 正确设置labels，确保梯度能够流动
    tokenized["labels"] = tokenized["input_ids"].clone()
    return tokenized
dataset = dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)

# 检查tokenized后的数据集格式
print(f"Tokenized后的数据格式: {list(dataset.features.keys())}")
print(f"Input IDs示例: {dataset[0]['input_ids'][:10]}...")
print(f"Labels示例: {dataset[0]['labels'][:10]}...")

# 配置量化参数（虽然不使用，但保留代码结构）
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)
use_quantization = True  # 使用量化

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen1.5-1.8B",
    **{
        "cache_dir": model_path,
        "torch_dtype": torch.float32,  
        "device_map": None,  
        "trust_remote_code": True,
        "quantization_config": quantization_config,
    }
)

# 配置LoRA参数
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=4, lora_alpha=8, lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
    bias="none"  # 确保偏置不参与LoRA
)
model = get_peft_model(model, lora_config)

# 6. 配置训练参数
training_args = TrainingArguments(
    output_dir="./lora-ckpt-1020",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    num_train_epochs=1,
    logging_steps=10,
    save_steps=100,
    fp16=True, # 如果你的卡支持bf16，用bf16更好
)

## 使用 SFTTrainer 来训练lora模型。

trainer.train()
# 确保保存目录存在
os.makedirs(save_dir, exist_ok=True)
trainer.save_model(save_dir)