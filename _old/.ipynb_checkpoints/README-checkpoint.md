# PyTorch + DeepSpeed 深度学习分类框架

这是一个简单的基于PyTorch和DeepSpeed的深度学习分类任务框架，适用于快速原型开发和实验。

## 功能特点

- ✅ 简单的全连接神经网络分类器
- ✅ 集成DeepSpeed优化加速
- ✅ 支持ZeRO优化和FP16训练
- ✅ 自动生成模拟分类数据
- ✅ 支持单GPU和多GPU训练
- ✅ 完整的训练和评估流程

## 项目结构

```
.
├── model.py              # 模型定义
├── data_loader.py        # 数据加载器
├── train.py             # 主训练脚本
├── ds_config.json       # DeepSpeed配置文件
├── requirements.txt     # 依赖包
├── run_train.sh         # Linux训练脚本
├── run_train.bat        # Windows训练脚本
└── README.md           # 说明文档
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 开始训练

**Linux/Mac:**
```bash
chmod +x run_train.sh
./run_train.sh
```

**Windows:**
```bash
run_train.bat
```

或者直接使用DeepSpeed命令：
```bash
deepspeed train.py --deepspeed --deepspeed_config ds_config.json --epochs 10
```

## 配置说明

### DeepSpeed配置 (ds_config.json)

- **batch_size**: 总批次大小为64
- **micro_batch_size**: 每个GPU的批次大小为16
- **gradient_accumulation_steps**: 梯度累积步数为4
- **optimizer**: AdamW优化器
- **scheduler**: WarmupLR学习率调度器
- **zero_optimization**: ZeRO Stage 2优化
- **fp16**: 启用FP16混合精度训练

### 模型架构

简单的三层全连接网络：
- 输入层: 784维 (模拟28x28图像展平)
- 隐藏层1: 128维 + ReLU + Dropout
- 隐藏层2: 64维 + ReLU + Dropout
- 输出层: 10维 (10分类)

### 数据集

使用scikit-learn生成模拟分类数据：
- 样本数: 10,000
- 特征数: 784
- 类别数: 10
- 训练/测试划分: 80%/20%

## 自定义修改

### 修改模型
编辑 `model.py` 文件，可以自定义网络架构。

### 修改数据
编辑 `data_loader.py` 文件，可以加载自己的数据集。

### 修改训练参数
编辑 `ds_config.json` 文件，可以调整DeepSpeed的各种优化参数。

## 性能优化建议

1. **调整批次大小**: 根据GPU内存调整`train_micro_batch_size_per_gpu`
2. **优化ZeRO配置**: 可以尝试ZeRO Stage 1/2/3
3. **启用CPU卸载**: 在内存不足时启用`offload_optimizer`
4. **调整FP16设置**: 根据模型稳定性调整损失缩放参数

## 注意事项

- 确保CUDA和PyTorch版本兼容
- 多GPU训练需要正确配置NCCL环境
- FP16训练可能需要调整损失缩放参数以避免梯度下溢

## 许可证

MIT License