import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import random
import numpy as np
import os
from tqdm import tqdm
import zipfile
import faiss  # 加速 Top-K 搜索
import networkx as nx

# 设置随机种子
torch.backends.cudnn.deterministic = True
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

scheme_type = "s7_grpfea"
# 数据路径（请根据你的实际路径修改）
BASE_DIR = "/mnt/d/forCoding_data/Tianchi_EcommerceKG"
TRAIN_FILE_PATH = f"{BASE_DIR}/originalData/OpenBG500/OpenBG500_train.tsv"
TEST_FILE_PATH = f"{BASE_DIR}/originalData/OpenBG500/OpenBG500_test.tsv"
DEV_FILE_PATH = f"{BASE_DIR}/originalData/OpenBG500/OpenBG500_dev.tsv"
OUTPUT_FILE_PATH = f"{BASE_DIR}/preprocessedData/OpenBG500_test.tsv"

# 模型保存路径
MODEL_DIR = f"{BASE_DIR}/trained_models/{scheme_type}"
os.makedirs(MODEL_DIR, exist_ok=True)

# 模型路径 
TRAINED_MODEL_PATHS = {
    'TransE': f"{MODEL_DIR}/transE.pth",
    'TransH': f"{MODEL_DIR}/transH.pth",
    'TransD': f"{MODEL_DIR}/transD.pth"
}

# 超参数
EMBEDDING_DIM = 100
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-5
EPOCHS = 10  # 【TODO】可增加
BATCH_SIZE = 256
NEGATIVE_SAMPLES = 10
MAX_LINES = None
MAX_HEAD_ENTITIES = None
LR_DECAY_STEP = 5
LR_DECAY_FACTOR = 0.1
FORCE_RETRAIN = False  # 【TODO】根据情况设置

# ==================== 数据集 ====================
class KnowledgeGraphDataset(torch.utils.data.Dataset):
    def __init__(self, file_path, is_test=False, max_lines=None, is_train=False):
        self.triples = []
        self.is_train = is_train
        self._load_data(file_path, is_test, max_lines)
    def _load_data(self, file_path, is_test, max_lines):
        print(f"加载数据: {file_path}")
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            if max_lines:
                lines = lines[:max_lines]
            for line in lines:
                parts = line.strip().split()
                if len(parts) == 3:
                    h, r, t = parts
                    self.triples.append((h, r, t))
                elif is_test and len(parts) == 2:
                    h, r = parts
                    self.triples.append((h, r, "<UNK>"))
        print(f"共加载 {len(self.triples)} 个三元组")
    def __len__(self):
        return len(self.triples)
    def __getitem__(self, idx):
        return self.triples[idx]

def collate_fn(batch):
    h_list, r_list, t_list = zip(*batch)
    return list(h_list), list(r_list), list(t_list)

# ==================== 图特征计算器 ====================
class GraphFeatureCalculator:
    """
    图特征计算器，用于计算实体的各种图特征（不包括PageRank）
    """
    def __init__(self, mapper):
        self.mapper = mapper
        self.G = None  # 无向图
        self.D = None  # 有向图
        self.feature_cache = {}
        self.relation_weights = {}
        self._build_graphs()
        self._calculate_relation_frequencies()
    
    def _build_graphs(self):
        """
        从训练三元组构建图
        """
        print("🏗️  构建知识图谱...")
        self.G = nx.Graph()  # 无向图
        self.D = nx.DiGraph()  # 有向图
        
        # 添加所有实体作为节点
        for entity in self.mapper.entity_to_id:
            self.G.add_node(entity)
            self.D.add_node(entity)
        
        # 添加所有关系作为边（对于无向图，方向不重要；对于有向图，保持原始方向）
        for h, r, t in self.mapper.all_train_triples:
            # 无向图
            self.G.add_edge(h, t, relation=r)
            # 有向图
            self.D.add_edge(h, t, relation=r)
        
        print(f"✅ 图构建完成: 节点数={len(self.G.nodes)}, 边数={len(self.G.edges)}")
    
    def _calculate_relation_frequencies(self):
        """
        计算每种关系的频率，用于加权度中心性
        """
        relation_counts = {}
        for h, r, t in self.mapper.all_train_triples:
            relation_counts[r] = relation_counts.get(r, 0) + 1
        
        # 归一化作为权重
        total = sum(relation_counts.values())
        for r in relation_counts:
            self.relation_weights[r] = relation_counts[r] / total
    
    def compute_degree_centrality(self):
        """
        计算度中心性
        """
        print("📊 计算度中心性...")
        centrality = nx.degree_centrality(self.G)
        max_centrality = max(centrality.values()) if centrality else 1
        # 归一化到 [0, 1]
        for node in centrality:
            centrality[node] = centrality[node] / max_centrality
        return centrality
    
    def compute_weighted_degree_centrality(self):
        """
        计算加权度中心性（基于关系频率）
        """
        print("📊 计算加权度中心性...")
        weighted_degree = {}
        for node in self.G.nodes:
            weight = 0
            for neighbor in self.G.neighbors(node):
                # 获取边的关系类型
                relations = set()
                for _, _, data in self.G.edges([(node, neighbor), (neighbor, node)], data=True):
                    if 'relation' in data:
                        relations.add(data['relation'])
                # 对每种关系累加其权重
                for r in relations:
                    weight += self.relation_weights.get(r, 0)
            weighted_degree[node] = weight
        
        # 归一化，避免除零错误
        max_weight = max(weighted_degree.values()) if weighted_degree else 1
        if max_weight == 0:
            max_weight = 1  # 确保不会除零
        for node in weighted_degree:
            weighted_degree[node] = weighted_degree[node] / max_weight
        return weighted_degree
    
    def compute_closeness_centrality(self):
        """
        计算接近中心性
        """
        print("📊 计算接近中心性...")
        # 为了效率，仅对有向图的一部分连通组件计算
        # 注意：对于大型图，这可能会非常慢
        try:
            centrality = nx.closeness_centrality(self.D)
            # 处理可能的孤立节点（closeness为0）
            return centrality
        except Exception as e:
            print(f"⚠️  计算接近中心性时出错: {e}，使用简化计算")
            # 简化计算：平均邻居距离的倒数
            centrality = {}
            for node in self.D.nodes:
                neighbors = list(self.D.neighbors(node))
                if not neighbors:
                    centrality[node] = 0
                    continue
                centrality[node] = 1.0 / (len(neighbors) + 1e-6)
            return centrality
    
    def compute_clustering_coefficient(self):
        """
        计算聚类系数
        """
        print("📊 计算聚类系数...")
        # 使用无向图计算聚类系数
        try:
            clustering = nx.clustering(self.G)
            return clustering
        except Exception as e:
            print(f"⚠️  计算聚类系数时出错: {e}，返回默认值")
            # 返回默认值
            return {node: 0 for node in self.G.nodes}
    
    def compute_k_core(self):
        """
        计算K-Core分解
        """
        print("📊 计算K-Core分解...")
        try:
            # 使用无向图计算K-Core
            k_core = nx.core_number(self.G)
            # 归一化
            max_core = max(k_core.values()) if k_core else 1
            for node in k_core:
                k_core[node] = k_core[node] / max_core
            return k_core
        except Exception as e:
            print(f"⚠️  计算K-Core时出错: {e}，返回默认值")
            # 返回默认值
            return {node: 0 for node in self.G.nodes}
    
    def compute_entity_popularity(self):
        """
        计算实体流行度（出现在三元组中的频率）
        """
        print("📊 计算实体流行度...")
        popularity = {}
        for h, r, t in self.mapper.all_train_triples:
            popularity[h] = popularity.get(h, 0) + 1
            popularity[t] = popularity.get(t, 0) + 1
        
        # 归一化
        max_pop = max(popularity.values()) if popularity else 1
        for node in popularity:
            popularity[node] = popularity[node] / max_pop
        
        # 为所有节点设置默认值
        for node in self.G.nodes:
            if node not in popularity:
                popularity[node] = 0
        
        return popularity
    
    def compute_all_features(self):
        """
        计算所有图特征并缓存（不包括PageRank）
        """
        print("🔄 计算所有图特征...")
        self.feature_cache = {
            'degree_centrality': self.compute_degree_centrality(),
            'weighted_degree_centrality': self.compute_weighted_degree_centrality(),
            'closeness_centrality': self.compute_closeness_centrality(),
            'clustering_coefficient': self.compute_clustering_coefficient(),
            'k_core': self.compute_k_core(),
            'entity_popularity': self.compute_entity_popularity()
        }
        print("✅ 所有图特征计算完成并缓存")
    
    def get_entity_features(self, entity):
        """
        获取实体的所有图特征
        """
        # 如果缓存为空，先计算所有特征
        if not self.feature_cache:
            self.compute_all_features()
        
        # 获取所有特征值
        features = {}
        for feature_name, feature_dict in self.feature_cache.items():
            if entity in feature_dict:
                features[feature_name] = feature_dict[entity]
            else:
                # 未在训练集中出现的实体，特征值设为0
                features[feature_name] = 0.0
        
        return features
    
    def get_feature_vector(self, entity, embedding_dim):
        """
        获取实体的图特征向量
        """
        features = self.get_entity_features(entity)
        # 转换为向量
        feature_values = list(features.values())
        # 标准化特征向量
        feature_vector = np.array(feature_values)
        # 归一化
        norm = np.linalg.norm(feature_vector)
        if norm > 0:
            feature_vector = feature_vector / norm
        # 扩展到嵌入维度
        extended_vector = np.zeros(embedding_dim)
        # 将特征值分配到嵌入向量的前几个维度
        min_len = min(len(feature_vector), embedding_dim)
        extended_vector[:min_len] = feature_vector[:min_len]
        return extended_vector

# ==================== 映射器 ====================
class EntityRelationMapper:
    def __init__(self):
        self.entity_to_id = {}
        self.id_to_entity = {}
        self.relation_to_id = {}
        self.id_to_relation = {}
        self.entity_count = 0
        self.relation_count = 0
        self.all_train_triples = []
        self.graph_calculator = None

    def build_mappings(self, train_data, dev_data, test_data):
        # 先处理训练数据，收集所有实体和关系
        for h, r, t in train_data.triples:
            self.all_train_triples.append((h, r, t))
            
            if h not in self.entity_to_id:
                self.entity_to_id[h] = self.entity_count
                self.id_to_entity[self.entity_count] = h
                self.entity_count += 1
            
            if t not in self.entity_to_id:
                self.entity_to_id[t] = self.entity_count
                self.id_to_entity[self.entity_count] = t
                self.entity_count += 1
            
            if r not in self.relation_to_id:
                self.relation_to_id[r] = self.relation_count
                self.id_to_relation[self.relation_count] = r
                self.relation_count += 1
        
        # 再处理验证集和测试集，只添加新的实体（不添加新的关系）
        for dataset in [dev_data, test_data]:
            for h, r, t in dataset.triples:
                if h not in self.entity_to_id:
                    self.entity_to_id[h] = self.entity_count
                    self.id_to_entity[self.entity_count] = h
                    self.entity_count += 1
                
                if t not in self.entity_to_id and t != '<UNK>':
                    self.entity_to_id[t] = self.entity_count
                    self.id_to_entity[self.entity_count] = t
                    self.entity_count += 1
        
        # 创建图特征计算器并计算图特征
        print("\n🌟 初始化图特征计算器...")
        self.graph_calculator = GraphFeatureCalculator(self)
        self.graph_calculator.compute_all_features()
        print("✅ 图特征计算器初始化完成")

# ==================== TransE （已优化）====================
class TransE(nn.Module):
    def __init__(self, num_entities, num_relations, dim):
        super().__init__()
        self.E = nn.Embedding(num_entities, dim)
        self.R = nn.Embedding(num_relations, dim)
        nn.init.xavier_uniform_(self.E.weight)
        nn.init.xavier_uniform_(self.R.weight)
    def forward(self, h, r, t):
        return torch.norm(self.E(h) + self.R(r) - self.E(t), p=1, dim=1)
    def get_query_embedding(self, h, r):
        return self.E(h) + self.R(r)
    def normalize_entities(self):
        """归一化实体嵌入"""
        with torch.no_grad():
            self.E.weight.data.div_(torch.norm(self.E.weight.data, dim=1, keepdim=True) + 1e-9)

# ==================== TransH （已修复）====================
class TransH(nn.Module):
    def __init__(self, num_entities, num_relations, dim):
        super().__init__()
        self.E = nn.Embedding(num_entities, dim)
        self.R = nn.Embedding(num_relations, dim)      # 关系向量 d_r
        self.W = nn.Embedding(num_relations, dim)     # 法向量 W (用于超平面)
        nn.init.xavier_uniform_(self.E.weight)
        nn.init.xavier_uniform_(self.R.weight)
        nn.init.xavier_uniform_(self.W.weight)
    
    def project(self, emb, w):  # 将实体投影到关系超平面上
        norm_w = torch.nn.functional.normalize(w, p=2, dim=1)
        scale = torch.sum(emb * norm_w, dim=1, keepdim=True)
        return emb - scale * norm_w

    def forward(self, h, r, t):
        h_emb = self.E(h)
        t_emb = self.E(t)
        r_vec = self.R(r)
        W = self.W(r)
        h_proj = self.project(h_emb, W)
        t_proj = self.project(t_emb, W)
        return torch.norm(h_proj + r_vec - t_proj, p=1, dim=1)
    
    def get_query_embedding(self, h, r):
        h_emb = self.E(h)
        r_vec = self.R(r)
        W = self.W(r)
        h_proj = self.project(h_emb, W)
        return h_proj + r_vec
    
    def normalize_entities(self):
        with torch.no_grad():
            self.E.weight.data.div_(torch.norm(self.E.weight.data, dim=1, keepdim=True) + 1e-9)

# ==================== TransD （已修复 + 优化）====================
class TransD(nn.Module):
    def __init__(self, num_entities, num_relations, dim):
        super().__init__()
        self.dim = dim
        self.E = nn.Embedding(num_entities, dim)
        self.R = nn.Embedding(num_relations, dim)
        self.E_proj = nn.Embedding(num_entities, dim)  # 实体投影向量
        self.R_proj = nn.Embedding(num_relations, dim)  # 关系投影向量
        # 初始化
        nn.init.xavier_uniform_(self.E.weight)
        nn.init.xavier_uniform_(self.R.weight)
        nn.init.xavier_uniform_(self.E_proj.weight)
        nn.init.xavier_uniform_(self.R_proj.weight)
    
    def project(self, e, e_proj, r_proj):
        return e + torch.sum(e * e_proj, dim=1, keepdim=True) * r_proj

    def forward(self, h, r, t):
        h_emb = self.project(self.E(h), self.E_proj(h), self.R_proj(r))
        t_emb = self.project(self.E(t), self.E_proj(t), self.R_proj(r))
        r_vec = self.R(r)
        return torch.norm(h_emb + r_vec - t_emb, p=1, dim=1)
    
    def get_query_embedding(self, h, r):
        h_emb = self.project(self.E(h), self.E_proj(h), self.R_proj(r))
        r_vec = self.R(r)
        return h_emb + r_vec
    
    def normalize_entities(self):
        with torch.no_grad():
            self.E.weight.data.div_(torch.norm(self.E.weight.data, dim=1, keepdim=True) + 1e-9)

# ==================== 训练函数（支持多级初始化）====================
def train_model(model, model_name, train_dataset, mapper, device, pretrained_E=None, pretrained_R=None):
    if os.path.exists(TRAINED_MODEL_PATHS[model_name]) and not FORCE_RETRAIN:
        print(f"[{model_name}] 已存在训练好的模型，跳过训练")
        return
    print(f"[{model_name}] 开始训练...")

    # ========== 初始化：从上游模型加载 E 和 R ==========
    if pretrained_E is not None and hasattr(model, 'E'):
        print(f"✅ 使用上游模型的实体嵌入初始化 {model_name}.E")
        with torch.no_grad():
            model.E.weight.data.copy_(pretrained_E)
    
    if pretrained_R is not None and hasattr(model, 'R'):
        print(f"✅ 使用上游模型的关系嵌入初始化 {model_name}.R")
        with torch.no_grad():
            model.R.weight.data.copy_(pretrained_R)

    # ========== 正常训练流程 ==========
    loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=LR_DECAY_STEP, gamma=LR_DECAY_FACTOR)
    model.to(device)
    model.train()

    for epoch in range(EPOCHS):
        epoch_loss = 0
        progress = tqdm(loader, desc=f"{model_name} Epoch {epoch+1}")
        for h_list, r_list, t_list in progress:
            h = torch.tensor([mapper.entity_to_id[h] for h in h_list], device=device)
            r = torch.tensor([mapper.relation_to_id[r] for r in r_list], device=device)
            t = torch.tensor([mapper.entity_to_id[t] for t in t_list], device=device)

            # 负样本生成
            neg_t = torch.randint(0, mapper.entity_count, (len(h), NEGATIVE_SAMPLES), device=device)
            pos_t_expanded = t.unsqueeze(1).expand(-1, NEGATIVE_SAMPLES)
            mask = (neg_t == pos_t_expanded)
            while mask.any():
                neg_t[mask] = torch.randint(0, mapper.entity_count, (mask.sum(),), device=device)
                mask = (neg_t == pos_t_expanded)

            # 前向
            pos_score = model(h, r, t)
            neg_score = model(
                h.unsqueeze(1).expand(-1, NEGATIVE_SAMPLES).reshape(-1),
                r.unsqueeze(1).expand(-1, NEGATIVE_SAMPLES).reshape(-1),
                neg_t.reshape(-1)
            ).reshape(-1, NEGATIVE_SAMPLES)

            loss = torch.mean(torch.relu(pos_score.unsqueeze(1) - neg_score + 1.0))

            # 反向
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 归一化
            if hasattr(model, 'normalize_entities'):
                model.normalize_entities()

            epoch_loss += loss.item()
            progress.set_postfix(loss=loss.item())

        scheduler.step()
        print(f"[{model_name}] Epoch {epoch+1} Loss: {epoch_loss / len(loader):.4f}")

    # 保存模型
    torch.save({
        'model_state_dict': model.state_dict(),
        'entity_count': mapper.entity_count,
        'relation_count': mapper.relation_count,
        'embedding_dim': EMBEDDING_DIM,
        'entity_to_id': mapper.entity_to_id,
        'relation_to_id': mapper.relation_to_id,
    }, TRAINED_MODEL_PATHS[model_name])
    print(f"[{model_name}] 模型已保存")

# ==================== 加载与评估 ====================
def load_model(model_class, model_path, mapper, device):
    checkpoint = torch.load(model_path, map_location=device)
    model = model_class(checkpoint['entity_count'], checkpoint['relation_count'], EMBEDDING_DIM)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    return model

def evaluate_model(model, dataset, mapper, device, k_list=(1, 3, 10)):
    print("🔍 开始在开发集上评估模型性能（仅尾实体预测）...")
    model.eval()
    hits_at = {k: 0.0 for k in k_list}
    mrr = 0.0
    count = 0
    entity_emb = model.E.weight.data.cpu().numpy()
    index = faiss.IndexFlatL2(entity_emb.shape[1])
    index.add(entity_emb)
    with torch.no_grad():
        for h, r, t in tqdm(dataset.triples, desc="Evaluating"):
            try:
                h_id = torch.tensor([mapper.entity_to_id[h]], device=device)
                r_id = torch.tensor([mapper.relation_to_id[r]], device=device)
                t_id = mapper.entity_to_id[t]
            except KeyError:
                continue
            query = model.get_query_embedding(h_id, r_id).detach().cpu().numpy()
            _, indices = index.search(query, 1000)
            pred_ids = indices[0]
            filtered_tails = [tail for head, rel, tail in mapper.all_train_triples if head == h and rel == r and tail != t]
            filter_ids = [mapper.entity_to_id[tail] for tail in filtered_tails if tail in mapper.entity_to_id]
            for fid in filter_ids:
                if fid in pred_ids:
                    mask = pred_ids == fid
                    pred_ids = np.concatenate([pred_ids[~mask], pred_ids[mask]])
            rank = np.where(pred_ids == t_id)[0]
            final_rank = rank[0] + 1 if len(rank) > 0 else 10000
            for k in k_list:
                if final_rank <= k:
                    hits_at[k] += 1
            mrr += 1.0 / final_rank
            count += 1
    for k in hits_at:
        hits_at[k] /= count
    mrr /= count
    print("✅ 评估完成！")
    print(f"📊 HITS@1:  {hits_at[1]:.4f}")
    print(f"📊 HITS@3:  {hits_at[3]:.4f}")
    print(f"📊 HITS@10: {hits_at[10]:.4f}")
    print(f"📊 MRR:     {mrr:.4f}")
    return hits_at, mrr

def evaluate_ensemble(models_with_weights, dev_dataset, mapper, device, k_list=(1, 3, 10), rrf_k=60):
    print("\n" + "="*50)
    print("🚀 开始评估融合模型 (RRF 融合) - Top10 外答案得分为 0")
    print("="*50)
    hits_at = {k: 0.0 for k in k_list}
    mrr_scores = []
    count = 0
    sample_model = next(iter(models_with_weights.values()))[0]
    entity_emb = sample_model.E.weight.data.cpu().numpy()
    index = faiss.IndexFlatL2(entity_emb.shape[1])
    index.add(entity_emb)
    with torch.no_grad():
        for h, r, t in tqdm(dev_dataset.triples, desc="RRF Eval"):
            try:
                h_id = torch.tensor([mapper.entity_to_id[h]], device=device)
                r_id = torch.tensor([mapper.relation_to_id[r]], device=device)
                t_id = mapper.entity_to_id[t]
            except KeyError:
                continue
            rrf_scores = np.zeros(mapper.entity_count)
            for name, (model, weight) in models_with_weights.items():
                q = model.get_query_embedding(h_id, r_id).detach().cpu().numpy()
                _, indices = index.search(q, 1000)
                candidate_ids = indices[0]
                for rank, idx in enumerate(candidate_ids):
                    rrf_scores[idx] += weight / (rrf_k + rank + 1)
            filtered_tails = [
                tail for head, rel, tail in mapper.all_train_triples
                if head == h and rel == r and tail != t
            ]
            for tail in filtered_tails:
                if tail in mapper.entity_to_id:
                    rrf_scores[mapper.entity_to_id[tail]] = -1e9
            ranked_indices = np.argsort(rrf_scores)[::-1]
            top10_ids = ranked_indices[:10]
            if t_id in top10_ids:
                rank = np.where(ranked_indices == t_id)[0][0] + 1
                mrr_score = 1.0 / rank
            else:
                mrr_score = 0.0
            for k in k_list:
                if t_id in top10_ids[:k]:
                    hits_at[k] += 1
            mrr_scores.append(mrr_score)
            count += 1
    for k in hits_at:
        hits_at[k] /= count
    mrr = np.mean(mrr_scores) if mrr_scores else 0.0
    print("✅ RRF 融合评估完成！")
    print(f"📊 RRF HITS@1:  {hits_at[1]:.4f}")
    print(f"📊 RRF HITS@3:  {hits_at[3]:.4f}")
    print(f"📊 RRF HITS@10: {hits_at[10]:.4f}")
    print(f"📊 RRF MRR:     {mrr:.4f}")
    return hits_at, mrr

def predict_ensemble(models_with_weights, test_dataset, mapper, device, max_head_entities=None, rrf_k=60):
    print("🔍 开始融合预测 (RRF 融合 + FAISS 加速) ...")
    results = []
    sample_model = next(iter(models_with_weights.values()))[0]
    entity_emb = sample_model.E.weight.data.cpu().numpy()
    index = faiss.IndexFlatL2(entity_emb.shape[1])
    index.add(entity_emb)
    triples = test_dataset.triples
    if max_head_entities:
        triples = triples[:max_head_entities]
    with torch.no_grad():
        for h, r, _ in tqdm(triples, desc="RRF Predict"):
            try:
                h_id = torch.tensor([mapper.entity_to_id[h]], device=device)
                r_id = torch.tensor([mapper.relation_to_id[r]], device=device)
            except KeyError:
                preds = [h] * 10
                results.append('\t'.join([h, r] + preds))
                continue
            rrf_scores = np.zeros(mapper.entity_count)
            for name, (model, weight) in models_with_weights.items():
                q = model.get_query_embedding(h_id, r_id).detach().cpu().numpy()
                _, indices = index.search(q, 1000)
                candidate_ids = indices[0]
                for rank, idx in enumerate(candidate_ids):
                    rrf_scores[idx] += weight / (rrf_k + rank + 1)
            ranked_indices = np.argsort(rrf_scores)[::-1]
            top10_ids = ranked_indices[:10]
            preds = [mapper.id_to_entity[i] for i in top10_ids]
            results.append('\t'.join([h, r] + preds))
    os.makedirs(os.path.dirname(OUTPUT_FILE_PATH), exist_ok=True)
    with open(OUTPUT_FILE_PATH, 'w', encoding='utf-8') as f:
        f.write('\n'.join(results) + '\n')
    print(f"✅ RRF 融合结果已保存至: {OUTPUT_FILE_PATH}")
    zip_path = OUTPUT_FILE_PATH.replace(".tsv", "") + f"__{scheme_type}.zip"
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        zf.write(OUTPUT_FILE_PATH, arcname=os.path.basename(OUTPUT_FILE_PATH))
    print(f"✅ 已压缩为: {zip_path}")

# ==================== 主函数 ====================
def main():
    device = torch.device('cuda') if torch.cuda.is_available() else \
             torch.device('mps') if torch.backends.mps.is_available() else \
             torch.device('cpu')
    print(f"🚀 使用设备: {device}")

    train_data = KnowledgeGraphDataset(TRAIN_FILE_PATH, max_lines=MAX_LINES, is_train=True)
    dev_data = KnowledgeGraphDataset(DEV_FILE_PATH, max_lines=MAX_LINES, is_test=False, is_train=False)
    test_data = KnowledgeGraphDataset(TEST_FILE_PATH, max_lines=MAX_LINES, is_test=True, is_train=False)

    mapper = EntityRelationMapper()
    mapper.build_mappings(train_data, dev_data, test_data)
    print(f"实体数: {mapper.entity_count}, 关系数: {mapper.relation_count}")

    # ==================== 第一步：使用图特征初始化 TransE ====================
    print("\n" + "="*50)
    print("🚀 第一步：使用图特征初始化并训练 TransE")
    print("="*50)
    transE_model = TransE(mapper.entity_count, mapper.relation_count, EMBEDDING_DIM)
    
    # 使用图特征初始化实体嵌入
    print("✨ 使用图特征初始化实体嵌入...")
    with torch.no_grad():
        for entity, entity_id in mapper.entity_to_id.items():
            # 获取图特征向量
            feature_vector = mapper.graph_calculator.get_feature_vector(entity, EMBEDDING_DIM)
            # 转换为PyTorch张量并设置到实体嵌入中
            transE_model.E.weight.data[entity_id] = torch.tensor(feature_vector, device=device)
    print("✅ TransE 实体嵌入初始化完成")
    
    # 训练 TransE
    train_model(transE_model, 'TransE', train_data, mapper, device)

    # 提取 E 和 R 用于 TransH
    transE_checkpoint = torch.load(TRAINED_MODEL_PATHS['TransE'], map_location=device)
    transE_E_weight = transE_checkpoint['model_state_dict']['E.weight']
    transE_R_weight = transE_checkpoint['model_state_dict']['R.weight']
    print(f"✅ TransE 训练完成，提取 E({transE_E_weight.shape}) 和 R({transE_R_weight.shape}) 用于初始化 TransH")

    # ==================== 第二步：训练 TransH（复用 TransE 的 E 和 R）====================
    print("\n" + "="*50)
    print("🚀 第二步：训练 TransH（使用 TransE 的 E 和 R 初始化）")
    print("="*50)
    transH_model = TransH(mapper.entity_count, mapper.relation_count, EMBEDDING_DIM)
    train_model(
        model=transH_model,
        model_name='TransH',
        train_dataset=train_data,
        mapper=mapper,
        device=device,
        pretrained_E=transE_E_weight,
        pretrained_R=transE_R_weight
    )

    # 提取 E 和 R 用于 TransD（来自 TransH，也可以用回 TransE，这里用最新）
    transH_checkpoint = torch.load(TRAINED_MODEL_PATHS['TransH'], map_location=device)
    transH_E_weight = transH_checkpoint['model_state_dict']['E.weight']
    transH_R_weight = transH_checkpoint['model_state_dict']['R.weight']
    print(f"✅ TransH 训练完成，提取 E({transH_E_weight.shape}) 和 R({transH_R_weight.shape}) 用于初始化 TransD")

    # ==================== 第三步：训练 TransD（复用 TransH 的 E 和 R）====================
    print("\n" + "="*50)
    print("🚀 第三步：训练 TransD（使用 TransH 的 E 和 R 初始化）")
    print("="*50)
    transD_model = TransD(mapper.entity_count, mapper.relation_count, EMBEDDING_DIM)
    train_model(
        model=transD_model,
        model_name='TransD',
        train_dataset=train_data,
        mapper=mapper,
        device=device,
        pretrained_E=transH_E_weight,
        pretrained_R=transH_R_weight
    )

    # ==================== 评估 ====================
    print("\n" + "="*50)
    print("📈 开始评估")
    print("="*50)

    transE_model_eval = load_model(TransE, TRAINED_MODEL_PATHS['TransE'], mapper, device)
    transH_model_eval = load_model(TransH, TRAINED_MODEL_PATHS['TransH'], mapper, device)
    transD_model_eval = load_model(TransD, TRAINED_MODEL_PATHS['TransD'], mapper, device)

    print(f"\n📊 评估 TransE (图特征初始化)")
    evaluate_model(transE_model_eval, dev_data, mapper, device)

    print(f"\n📊 评估 TransH (warm-start)")
    evaluate_model(transH_model_eval, dev_data, mapper, device)

    print(f"\n📊 评估 TransD (warm-start)")
    evaluate_model(transD_model_eval, dev_data, mapper, device)

    # ==================== 融合预测 ====================
    loaded_models_with_weight = {
        'TransE': (transE_model_eval, 1.0),
        'TransH': (transH_model_eval, 1.2),
        'TransD': (transD_model_eval, 1.5),
    }

    evaluate_ensemble(loaded_models_with_weight, dev_data, mapper, device)
    predict_ensemble(loaded_models_with_weight, test_data, mapper, device, MAX_HEAD_ENTITIES)

    print("🎉 三阶段串行训练完成！TransE (图特征初始化) → TransH → TransD 迁移成功。")

if __name__ == "__main__":
    main()