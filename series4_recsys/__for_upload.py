# -*- coding: utf-8 -*-
"""
推荐系统多模型实现：DeepFM, 双塔, TransE-inspired
支持：训练 → 评估 → 融合预测 → 结果打包
进度条：tqdm
评估指标：Hit@1, Hit@3, Hit@10, MRR
输出：TSV + ZIP
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F
import numpy as np
import pandas as pd
import os
from tqdm import tqdm
import zipfile
import faiss
import random

# ==================== 固定随机种子 ====================
torch.backends.cudnn.deterministic = True
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

# ==================== 配置 ====================
scheme_type = "DeepFM_TwinTower_TransERec"
BASE_DIR = "/mnt/d/forCoding_data/Tianchi_EcommerceKG"  # 修改为你自己的路径  # 修改为你自己的路径
os.makedirs(BASE_DIR, exist_ok=True)

# 模拟数据路径（可用真实数据替换）
TRAIN_FILE_PATH = f"{BASE_DIR}/originalData/OpenBG500/OpenBG500_train.tsv"
DEV_FILE_PATH = f"{BASE_DIR}/originalData/OpenBG500/OpenBG500_dev.tsv"
TEST_FILE_PATH = f"{BASE_DIR}/originalData/OpenBG500/OpenBG500_test.tsv"
OUTPUT_FILE_PATH = f"{BASE_DIR}/preprocessedData/OpenBG500_test.tsv"
MODEL_DIR = f"{BASE_DIR}/trained_models/{scheme_type}"
os.makedirs(MODEL_DIR, exist_ok=True)

TRAINED_MODEL_PATHS = {
    'DeepFM': f"{MODEL_DIR}/deepfm.pth",
    'TwinTower': f"{MODEL_DIR}/twin_tower.pth",
    'TransERec': f"{MODEL_DIR}/transE_rec.pth"
}

# 超参数
EMBEDDING_DIM = 64
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-5
EPOCHS = 5
BATCH_SIZE = 1024
NEGATIVE_SAMPLES = 4
MAX_HEAD_ENTITIES = 1000  # 测试集限制
LR_DECAY_STEP = 3
LR_DECAY_FACTOR = 0.5
FORCE_RETRAIN = False

# ==================== 数据集 ====================
class RecDataset(Dataset):
    def __init__(self, file_path, is_test=False, max_lines=None):
        self.data = []
        self.is_test = is_test
        self._load_data(file_path, max_lines)
    
    def _load_data(self, file_path, max_lines):
        print(f"📊 加载数据: {file_path}")
        df = pd.read_csv(file_path, sep='\t', header=None)
        if max_lines:
            df = df.iloc[:max_lines]
        if self.is_test:
            df.columns = ['user', 'behavior']
            df['item'] = "<UNK>"
        else:
            df.columns = ['user', 'behavior', 'item']
        self.data = df.values.tolist()
        print(f"✅ 共加载 {len(self.data)} 条记录")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

# ==================== 映射器 ====================
class UserItemMapper:
    def __init__(self):
        self.user_to_id = {}
        self.id_to_user = {}
        self.item_to_id = {}
        self.id_to_item = {}
        self.behavior_to_id = {}
        self.id_to_behavior = {}
        self.user_count = 0
        self.item_count = 0
        self.behavior_count = 0
        self.train_triples = []

    def build_mappings(self, train_data, dev_data, test_data):
        users = set()
        items = set()
        behaviors = set()

        for dataset in [train_data, dev_data]:
            for row in dataset.data:
                u, b, i = row
                users.add(u)
                items.add(i)
                behaviors.add(b)
                if dataset is train_data:
                    self.train_triples.append((u, b, i))

        for u in sorted(users):
            self.user_to_id[u] = self.user_count
            self.id_to_user[self.user_count] = u
            self.user_count += 1
        for i in sorted(items):
            self.item_to_id[i] = self.item_count
            self.id_to_item[self.item_count] = i
            self.item_count += 1
        for b in sorted(behaviors):
            self.behavior_to_id[b] = self.behavior_count
            self.id_to_behavior[self.behavior_count] = b
            self.behavior_count += 1

# ==================== 模型定义 ====================

# --- 1. DeepFM ---
class DeepFM(nn.Module):
    def __init__(self, user_count, item_count, behavior_count, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim
        self.user_emb = nn.Embedding(user_count, embed_dim)
        self.item_emb = nn.Embedding(item_count, embed_dim)
        self.behavior_emb = nn.Embedding(behavior_count, embed_dim)
        
        # FM 二阶交互
        self.fm_linear = nn.Linear(user_count + item_count + behavior_count, 1)
        # DNN
        self.dnn = nn.Sequential(
            nn.Linear(3 * embed_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)
        nn.init.xavier_uniform_(self.behavior_emb.weight)

    def forward(self, u, b, i):
        # 线性部分
        u_onehot = F.one_hot(u, self.user_emb.num_embeddings)
        i_onehot = F.one_hot(i, self.item_emb.num_embeddings)
        b_onehot = F.one_hot(b, self.behavior_emb.num_embeddings)
        linear_out = self.fm_linear(torch.cat([u_onehot, b_onehot, i_onehot], dim=1).float())

        # FM 二阶 & DNN
        u_e = self.user_emb(u)
        b_e = self.behavior_emb(b)
        i_e = self.item_emb(i)
        vec = torch.cat([u_e, b_e, i_e], dim=1)  # [B, 3D]
        
        # FM 二阶
        square_of_sum = torch.sum(vec, dim=1) ** 2
        sum_of_square = torch.sum(vec ** 2, dim=1)
        fm_part = 0.5 * (square_of_sum - sum_of_square).sum(dim=1, keepdim=True)

        # DNN
        dnn_out = self.dnn(vec)
        return linear_out + fm_part + dnn_out

# --- 2. 双塔模型 ---
class TwinTower(nn.Module):
    def __init__(self, user_count, item_count, behavior_count, embed_dim):
        super().__init__()
        self.user_proj = nn.Sequential(
            nn.Embedding(user_count, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )
        self.item_proj = nn.Sequential(
            nn.Embedding(item_count, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )
        self.behavior_emb = nn.Embedding(behavior_count, embed_dim)
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.user_proj[0].weight)
        nn.init.xavier_uniform_(self.item_proj[0].weight)
        nn.init.xavier_uniform_(self.behavior_emb.weight)

    def forward(self, u, b, i):
        u_emb = self.user_proj(u)
        i_emb = self.item_proj(i)
        b_emb = self.behavior_emb(b)
        query = u_emb + b_emb
        return -torch.sum((query - i_emb) ** 2, dim=1, keepdim=True)  # 相似度

# --- 3. TransE 风格推荐模型 ---
class TransERec(nn.Module):
    def __init__(self, user_count, item_count, behavior_count, embed_dim):
        super().__init__()
        self.user_emb = nn.Embedding(user_count, embed_dim)
        self.item_emb = nn.Embedding(item_count, embed_dim)
        self.behavior_emb = nn.Embedding(behavior_count, embed_dim)
        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)
        nn.init.xavier_uniform_(self.behavior_emb.weight)

    def forward(self, u, b, i):
        u_e = self.user_emb(u)
        b_e = self.behavior_emb(b)
        i_e = self.item_emb(i)
        return torch.norm(u_e + b_e - i_e, p=2, dim=1, keepdim=True)

# ==================== 训练函数 ====================
def train_model(model, model_name, train_loader, val_loader, mapper, device):
    if os.path.exists(TRAINED_MODEL_PATHS[model_name]) and not FORCE_RETRAIN:
        print(f"[{model_name}] 已存在，跳过训练")
        return torch.load(TRAINED_MODEL_PATHS[model_name], map_location=device)['model']
    
    print(f"[{model_name}] 开始训练...")
    model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=LR_DECAY_STEP, gamma=LR_DECAY_FACTOR)

    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0.0
        pbar = tqdm(train_loader, desc=f"{model_name} Epoch {epoch+1}")
        for batch in pbar:
            u, b, i = batch
            u = torch.tensor([mapper.user_to_id[x] for x in u], device=device)
            b = torch.tensor([mapper.behavior_to_id[x] for x in b], device=device)
            i = torch.tensor([mapper.item_to_id[x] for x in i], device=device)

            # 负样本
            neg_i = torch.randint(0, mapper.item_count, (len(u), NEGATIVE_SAMPLES), device=device)
            pos_score = model(u, b, i)
            neg_score = model(u.unsqueeze(1), b.unsqueeze(1), neg_i).squeeze()

            loss = -torch.log(torch.sigmoid(pos_score - neg_score + 1e-8)).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            pbar.set_postfix(loss=loss.item())
        scheduler.step()
        print(f"[{model_name}] Epoch {epoch+1} Loss: {epoch_loss / len(pbar):.4f}")

    # 保存
    torch.save({'model': model.state_dict()}, TRAINED_MODEL_PATHS[model_name])
    print(f"[{model_name}] 模型已保存")
    return model

# ==================== 评估函数 ====================
def evaluate_model(model, model_name, dataset, mapper, device, k_list=(1, 3, 10)):
    print(f"📊 评估 {model_name} ...")
    model.eval()
    hits = {k: 0.0 for k in k_list}
    mrr = 0.0
    count = 0

    item_embs = model.item_proj[2](model.item_proj[0].weight).detach().cpu().numpy() \
        if hasattr(model, 'item_proj') else model.item_emb.weight.detach().cpu().numpy()
    
    index = faiss.IndexFlatL2(item_embs.shape[1])
    index.add(item_embs.astype(np.float32))

    with torch.no_grad():
        for u, b, i in tqdm(dataset.data, desc="Evaluating"):
            if u not in mapper.user_to_id or i not in mapper.item_to_id:
                continue
            u_id = torch.tensor([mapper.user_to_id[u]], device=device)
            b_id = torch.tensor([mapper.behavior_to_id[b]], device=device)
            gt_id = mapper.item_to_id[i]

            if hasattr(model, 'user_proj'):
                q = (model.user_proj(u_id) + model.behavior_emb(b_id)).detach().cpu().numpy()
            else:
                q = (model.user_emb(u_id) + model.behavior_emb(b_id)).detach().cpu().numpy()

            _, I = index.search(q, 1000)
            rank = np.where(I[0] == gt_id)[0]
            r = rank[0] + 1 if len(rank) > 0 else 1000
            for k in k_list:
                if r <= k:
                    hits[k] += 1
            mrr += 1.0 / r
            count += 1

    for k in hits:
        hits[k] /= count
    mrr /= count
    print(f"{model_name} - HITS@1: {hits[1]:.4f}, HITS@3: {hits[3]:.4f}, HITS@10: {hits[10]:.4f}, MRR: {mrr:.4f}")
    return hits, mrr

# ==================== 融合预测 ====================
def predict_ensemble(models_with_weights, test_data, mapper, device, k=10, rrf_k=60):
    print("🔍 开始融合预测 (RRF) ...")
    results = []
    
    # 选一个模型获取 item embedding
    sample_model = list(models_with_weights.values())[0][0]
    item_embs = sample_model.item_emb.weight.detach().cpu().numpy()
    index = faiss.IndexFlatL2(item_embs.shape[1])
    index.add(item_embs.astype(np.float32))

    with torch.no_grad():
        for u, b, _ in tqdm(test_data.data, desc="Predict"):
            if u not in mapper.user_to_id or b not in mapper.behavior_to_id:
                preds = [u] * k
                results.append('\t'.join([u, b] + preds))
                continue

            u_id = torch.tensor([mapper.user_to_id[u]], device=device)
            b_id = torch.tensor([mapper.behavior_to_id[b]], device=device)
            rrf_scores = np.zeros(mapper.item_count)

            for name, (model, weight) in models_with_weights.items():
                if hasattr(model, 'user_proj'):
                    q = (model.user_proj(u_id) + model.behavior_emb(b_id)).detach().cpu().numpy()
                else:
                    q = (model.user_emb(u_id) + model.behavior_emb(b_id)).detach().cpu().numpy()
                _, I = index.search(q, 1000)
                for rank, idx in enumerate(I[0]):
                    rrf_scores[idx] += weight / (rrf_k + rank + 1)

            top_k_ids = np.argsort(rrf_scores)[::-1][:k]
            preds = [mapper.id_to_item[i] for i in top_k_ids]
            results.append('\t'.join([u, b] + preds))

    # 保存结果
    os.makedirs(os.path.dirname(OUTPUT_FILE_PATH), exist_ok=True)
    with open(OUTPUT_FILE_PATH, 'w', encoding='utf-8') as f:
        f.write('\n'.join(results) + '\n')
    print(f"✅ 预测结果已保存至: {OUTPUT_FILE_PATH}")

    # 打包
    zip_path = OUTPUT_FILE_PATH.replace(".tsv", "") + f"__{scheme_type}.zip"
    with zipfile.ZipFile(zip_path, 'w') as zf:
        zf.write(OUTPUT_FILE_PATH, arcname=os.path.basename(OUTPUT_FILE_PATH))
    print(f"✅ 已打包为: {zip_path}")

# ==================== 主函数 ====================
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 使用设备: {device}")

    train_data = RecDataset(TRAIN_FILE_PATH)
    dev_data = RecDataset(DEV_FILE_PATH)
    test_data = RecDataset(TEST_FILE_PATH, is_test=True)

    mapper = UserItemMapper()
    mapper.build_mappings(train_data, dev_data, test_data)
    print(f"用户数: {mapper.user_count}, 物品数: {mapper.item_count}, 行为类型数: {mapper.behavior_count}")

    def collate_fn(batch):
        return list(zip(*batch))

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

    # --- 1. DeepFM ---
    deepfm = DeepFM(mapper.user_count, mapper.item_count, mapper.behavior_count, EMBEDDING_DIM)
    trained_deepfm = train_model(deepfm, 'DeepFM', train_loader, None, mapper, device)
    evaluate_model(trained_deepfm, 'DeepFM', dev_data, mapper, device)

    # --- 2. Twin Tower ---
    twin_tower = TwinTower(mapper.user_count, mapper.item_count, mapper.behavior_count, EMBEDDING_DIM)
    trained_twin = train_model(twin_tower, 'TwinTower', train_loader, None, mapper, device)
    evaluate_model(trained_twin, 'TwinTower', dev_data, mapper, device)

    # --- 3. TransERec ---
    transe_rec = TransERec(mapper.user_count, mapper.item_count, mapper.behavior_count, EMBEDDING_DIM)
    trained_transe = train_model(transe_rec, 'TransERec', train_loader, None, mapper, device)
    evaluate_model(trained_transe, 'TransERec', dev_data, mapper, device)

    # --- 融合预测 ---
    models_with_weights = {
        'DeepFM': (trained_deepfm, 1.0),
        'TwinTower': (trained_twin, 1.2),
        'TransERec': (trained_transe, 1.5),
    }
    predict_ensemble(models_with_weights, test_data, mapper, device, k=10)

    print("🎉 推荐系统多模型训练、评估、融合预测完成！")

if __name__ == "__main__":
    main()