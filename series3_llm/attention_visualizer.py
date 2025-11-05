# -*- coding: utf-8 -*-
"""
Attention 权重可视化工具
用于分析 LoRA 微调后的模型在知识图谱尾实体预测任务中的注意力分布
"""

import os
import json
import torch
import numpy as np
import matplotlib
# 先配置matplotlib后端和字体，避免之后的字体设置冲突
matplotlib.use('Agg')  # 使用非交互式后端
from matplotlib.font_manager import FontProperties, fontManager
import matplotlib.pyplot as plt

# 配置SimHei字体
font_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'SimHei.ttf')
plt.rcParams['font.family'] = ['SimHei', 'sans-serif']
plt.rcParams['font.sans-serif'] = ['SimHei', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 尝试加载本地SimHei字体文件
custom_font = None
if os.path.exists(font_path):
    try:
        fontManager.addfont(font_path)
        custom_font = FontProperties(fname=font_path)
        print(f"已成功加载SimHei字体: {font_path}")
    except Exception as e:
        print(f"加载字体文件时出错: {e}")

# 确保seaborn也使用正确的字体
import seaborn as sns
# 禁用seaborn的默认字体设置以避免覆盖
# 设置seaborn使用matplotlib当前字体

from transformers import AutoModel, AutoTokenizer
from peft import PeftModel, PeftConfig

# 配置日志
import logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

class Config:
    def __init__(self):
        self.cache_dir = "/mnt/d/HuggingFaceModels"
        self.BASE_DIR = "/mnt/d/forCoding_data/Tianchi_EcommerceKG"
        self.MODEL_NAME = "Qwen/Qwen1.5-1.8B"
        self.scheme_type = "s14"
        self.LORA_CHECKPOINT_DIR = f"{self.BASE_DIR}/lora_checkpoints/{self.scheme_type}"
        self.VISUALIZATION_DIR = f"{self.BASE_DIR}/visualizations/attention/{self.scheme_type}"
        self.MAX_LEN = 128
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 创建可视化目录
        os.makedirs(self.VISUALIZATION_DIR, exist_ok=True)

config = Config()

def load_text_map(file_path):
    """加载 entity2text 或 relation2text"""
    mapping = {}
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if '\t' in line:
                    k, v = line.strip().split('\t', 1)
                    mapping[k] = v
    except Exception as e:
        logger.warning(f"加载映射文件时出错: {e}")
    return mapping

# ==================== 加载模型 ====================
def load_model_with_lora():
    """
    加载基础模型和 LoRA 权重
    """
    logger.info(f"加载基础模型: {config.MODEL_NAME}")
    
    # 加载tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        config.MODEL_NAME, 
        trust_remote_code=True,
        cache_dir=config.cache_dir,
        local_files_only=True,  # 只使用本地文件
        use_fast=False
    )
    
    if not tokenizer.pad_token:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 加载基础模型
    base_model = AutoModel.from_pretrained(
        config.MODEL_NAME,
        cache_dir=config.cache_dir,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
        output_attentions=True,
        local_files_only=True,
        offload_folder=config.cache_dir
    )
    
    # 加载LoRA权重
    model = base_model  # 默认使用基础模型
    
    if os.path.exists(config.LORA_CHECKPOINT_DIR):
        logger.info(f"尝试加载 LoRA 权重: {config.LORA_CHECKPOINT_DIR}")
        
        # 首先尝试标准PEFT格式
        try:
            model = PeftModel.from_pretrained(
                base_model,
                config.LORA_CHECKPOINT_DIR,
                device_map="auto",
                torch_dtype=torch.float16,
                local_files_only=True
            )
            logger.info("✅ 成功加载PeftModel")
        except Exception as e:
            logger.warning(f"⚠️ 加载LoRA失败，使用基础模型: {e}")
    else:
        logger.warning(f"⚠️ LoRA目录不存在: {config.LORA_CHECKPOINT_DIR}，使用基础模型")
    
    # 设置为评估模式
    model.eval()
    return model, tokenizer

# ==================== 注意力可视化函数 ====================
def visualize_attention(attention_weights, input_ids, tokenizer, layer_idx, head_idx, output_path, custom_font=None):
    """
    可视化单个注意力头的权重
    """
    # 获取 token 文本
    tokens = tokenizer.convert_ids_to_tokens(input_ids[0])
    
    # 过滤特殊 token 以提高可读性
    token_labels = []
    for token in tokens:
        if token == tokenizer.pad_token or token == "<|endoftext|>":
            token_labels.append("<PAD>")
        elif token.startswith("<") and token.endswith(">"):
            token_labels.append(token)
        else:
            # 处理中文 token
            token_labels.append(token.lstrip("_") if token.startswith("_") else token)
    
    # 获取注意力矩阵
    attn_matrix = attention_weights[layer_idx][0][head_idx].cpu().detach().numpy()
    
    # 创建热力图
    plt.figure(figsize=(12, 10))
    
    # 绘制热力图
    sns.heatmap(
        attn_matrix, 
        cmap='viridis', 
        xticklabels=token_labels, 
        yticklabels=token_labels,
        square=True,
        cbar_kws={'label': 'Attention Weight'}
    )
    
    # 设置标题和标签（使用全局字体配置）
    plt.title(f'Attention Visualization - Layer {layer_idx}, Head {head_idx}')
    plt.xlabel('Key Tokens')
    plt.ylabel('Query Tokens')
    
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"✅ 注意力热力图已保存: {output_path}")

def analyze_attention_distribution(attention_weights, input_ids, tokenizer, output_dir):
    """
    分析并可视化注意力分布统计
    """
    num_layers = len(attention_weights)
    num_heads = attention_weights[0].shape[1]
    tokens = tokenizer.convert_ids_to_tokens(input_ids[0])
    
    # 计算每层的平均注意力权重
    layer_avg_attn = []
    for layer_idx in range(num_layers):
        # 平均所有注意力头
        layer_attn = attention_weights[layer_idx][0].mean(dim=0).cpu().detach().numpy()
        layer_avg_attn.append(layer_attn)
    
    layer_avg_attn = np.array(layer_avg_attn)
    
    # 1. 可视化每一层对输入 tokens 的平均注意力
    plt.figure(figsize=(15, 8))
    for i, token in enumerate(tokens[:20]):  # 只显示前20个token
        token_label = token.lstrip("_") if token.startswith("_") else token
        plt.plot(layer_avg_attn[:, i], label=f"{i}: {token_label[:10]}")
    
    # 设置标题和标签（使用全局字体配置）
    plt.title('每层对输入Token的平均注意力权重')
    plt.xlabel('Layer')
    plt.ylabel('Average Attention Weight')
    
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/layer_token_attention.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. 可视化注意力头的多样性
    head_variances = []
    for layer_idx in range(num_layers):
        for head_idx in range(num_heads):
            # 计算注意力分布的方差作为多样性指标
            variance = np.var(attention_weights[layer_idx][0][head_idx].cpu().detach().numpy())
            head_variances.append((layer_idx, head_idx, variance))
    
    head_variances = np.array(head_variances)
    
    plt.figure(figsize=(12, 6))
    plt.scatter(head_variances[:, 0], head_variances[:, 2], c=head_variances[:, 1], cmap='tab10')
    
    # 创建colorbar对象
    cbar = plt.colorbar(label='Head Index')
    
    # 设置标题和标签（使用全局字体配置）
    plt.title('各注意力头的分布多样性（方差）')
    plt.xlabel('Layer')
    plt.ylabel('Attention Distribution Variance')
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/head_diversity.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"✅ 注意力分布分析已保存到: {output_dir}")

def find_important_heads(attention_weights, layer_idx, top_k=3):
    """找出最关注输出部分的注意力头"""
    num_heads = attention_weights[layer_idx].shape[1]
    head_scores = []
    
    for head_idx in range(num_heads):
        # 获取该头的注意力矩阵
        attn_matrix = attention_weights[layer_idx][0][head_idx].cpu().detach().numpy()
        
        # 计算对输出部分的平均注意力
        mid_point = attn_matrix.shape[0] // 2
        output_attention = np.mean(attn_matrix[:, mid_point:])
        head_scores.append((head_idx, output_attention))
    
    # 排序并返回前K个
    head_scores.sort(key=lambda x: x[1], reverse=True)
    return head_scores[:top_k]

# ==================== 主分析函数 ====================
def analyze_attention_for_example(model, tokenizer, h, r, t=None):
    """分析给定知识图谱三元组的注意力模式"""
    # 加载文本映射
    entity_text_file = f"{config.BASE_DIR}/originalData/OpenBG500/OpenBG500_entity2text.tsv"
    relation_text_file = f"{config.BASE_DIR}/originalData/OpenBG500/OpenBG500_relation2text.tsv"
    
    entity2text = load_text_map(entity_text_file)
    relation2text = load_text_map(relation_text_file)
    
    # 获取文本描述
    h_text = entity2text.get(h, h)
    r_text = relation2text.get(r, r)
    t_text = entity2text.get(t, t) if t else "[待预测]"
    
    logger.info(f"分析三元组: ({h_text}, {r_text}, {t_text})")
    
    # 构建输入文本
    instruction = "这是一个尾实体预测的知识图谱任务"
    input_text = f"头实体为{h_text}，关系为{r_text}"
    if t:
        output_text = f"尾实体为{t_text}"
        prompt = f"{instruction}\n{input_text}\n{output_text}"
    else:
        prompt = f"{instruction}\n{input_text}\n尾实体为"
    
    # 编码输入
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=config.MAX_LEN,
        padding="max_length"
    ).to(config.device)
    
    # 前向传播，获取注意力权重
    with torch.no_grad():
        outputs = model(
            input_ids=inputs['input_ids'],
            attention_mask=inputs['attention_mask'],
            output_attentions=True
        )
    
    # 获取注意力权重
    attention_weights = outputs.attentions
    if not attention_weights:
        logger.error("❌ 未能获取注意力权重")
        return None
    
    # 创建输出目录
    example_id = f"{h[:10]}_{r[:10]}"
    output_dir = f"{config.VISUALIZATION_DIR}/{example_id}"
    os.makedirs(output_dir, exist_ok=True)
    
    # 分析整体注意力分布
    analyze_attention_distribution(attention_weights, inputs['input_ids'], tokenizer, output_dir)
    
    # 找出并可视化最重要的注意力头
    layers_to_visualize = min(3, len(attention_weights))
    for layer_idx in range(layers_to_visualize):
        important_heads = find_important_heads(attention_weights, layer_idx)
        for head_idx, score in important_heads:
            output_path = f"{output_dir}/layer_{layer_idx}_head_{head_idx}.png"
            visualize_attention(
                attention_weights, 
                inputs['input_ids'], 
                tokenizer, 
                layer_idx, 
                head_idx, 
                output_path,
                custom_font=custom_font
            )
    
    logger.info(f"✅ 分析完成，结果保存到: {output_dir}")
    return output_dir

def batch_analyze(model, tokenizer, examples):
    """批量分析多个三元组的注意力模式"""
    results = {}
    
    for idx, (h, r, t) in enumerate(examples):
        logger.info(f"\n=== 分析示例 {idx+1}/{len(examples)} ===")
        try:
            result_dir = analyze_attention_for_example(model, tokenizer, h, r, t)
            results[(h, r, t)] = result_dir
        except Exception as e:
            logger.error(f"❌ 分析示例 ({h}, {r}, {t}) 时出错: {e}")
    
    # 保存结果汇总
    with open(f"{config.VISUALIZATION_DIR}/analysis_summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    logger.info("\n✅ 批量分析完成，汇总结果已保存")

# ==================== 主函数 ====================
def main():
    """主函数"""
    logger.info("🚀 启动 Attention 权重可视化分析...")
    
    # 加载模型
    try:
        model, tokenizer = load_model_with_lora()
        logger.info("✅ 模型加载成功")
    except Exception as e:
        logger.error(f"❌ 模型加载失败: {e}")
        return
    
    # 示例三元组
    sample_examples = [
        ("ent_166749", "rel_0236", None),
        ("ent_320256", "rel_0175", None),
        ("ent_261308", "rel_0189", None)
    ]
    
    # 批量分析
    batch_analyze(model, tokenizer, sample_examples)

if __name__ == "__main__":
    main()