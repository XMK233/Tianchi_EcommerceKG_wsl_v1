import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch_geometric.nn import SAGEConv
from torch_geometric.data import Data
import random
import numpy as np
import os
from tqdm import tqdm
import zipfile
import faiss
import networkx as nx

# ==================== 固定随机种子 ====================
torch.backends.cudnn.deterministic = True
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

# ==================== 配置 ====================
scheme_type = "s12_newfea" ## 
BASE_DIR = "/mnt/d/forCoding_data/Tianchi_EcommerceKG"
TRAIN_FILE_PATH = f"{BASE_DIR}/originalData/OpenBG500/OpenBG500_train.tsv"
DEV_FILE_PATH = f"{BASE_DIR}/originalData/OpenBG500/OpenBG500_dev.tsv"
TEST_FILE_PATH = f"{BASE_DIR}/originalData/OpenBG500/OpenBG500_test.tsv"
OUTPUT_FILE_PATH = f"{BASE_DIR}/preprocessedData/OpenBG500_test.tsv"

MODEL_DIR = f"{BASE_DIR}/trained_models/{scheme_type}"
os.makedirs(MODEL_DIR, exist_ok=True)

TRAINED_MODEL_PATHS = {
    'GraphSAGE': f"{MODEL_DIR}/graphsage.pth",
    'TransE': f"{MODEL_DIR}/transE.pth",
    'TransH': f"{MODEL_DIR}/transH.pth",
    'TransD': f"{MODEL_DIR}/transD.pth"
}

# 超参数
EMBEDDING_DIM = 100
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-5
EPOCHS = 1
BATCH_SIZE = 256
NEGATIVE_SAMPLES = 10
MAX_LINES = None
LR_DECAY_STEP = 5
LR_DECAY_FACTOR = 0.1
FORCE_RETRAIN = True

EPOCHS_gnn = EPOCHS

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

# ==================== 映射器 ====================
class GraphFeatureCalculator:
    """
    图特征计算器，用于计算实体的各种图特征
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
    
    def compute_pagerank(self):
        """
        计算PageRank
        """
        print("📊 计算PageRank...")
        try:
            # 使用有向图计算PageRank
            pagerank = nx.pagerank(self.D, alpha=0.85, max_iter=100)
            # 归一化
            max_pr = max(pagerank.values()) if pagerank else 1
            if max_pr == 0:
                max_pr = 1  # 避免除零
            for node in pagerank:
                pagerank[node] = pagerank[node] / max_pr
            return pagerank
        except Exception as e:
            print(f"⚠️  计算PageRank时出错: {e}，返回默认值")
            # 返回默认值
            return {node: 0 for node in self.D.nodes}
    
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
        计算所有图特征并缓存
        """
        print("🔄 计算所有图特征...")
        self.feature_cache = {
            'degree_centrality': self.compute_degree_centrality(),
            'weighted_degree_centrality': self.compute_weighted_degree_centrality(),
            'closeness_centrality': self.compute_closeness_centrality(),
            'clustering_coefficient': self.compute_clustering_coefficient(),
            'pagerank': self.compute_pagerank(),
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
        print("✅ 图特征计算器初始化完成")

# ==================== GraphSAGE 模型 ====================
class GraphSAGE(nn.Module):
    def __init__(self, num_entities, num_relations, dim):
        super().__init__()
        self.ent_emb = nn.Embedding(num_entities, dim)
        self.rel_emb = nn.Embedding(num_relations * 2, dim)  # 显式关系嵌入
        self.conv1 = SAGEConv(dim, dim, aggr='mean')
        self.conv2 = SAGEConv(dim, dim, aggr='mean')
        self.dropout = nn.Dropout(0.3)
        # 初始化
        nn.init.xavier_uniform_(self.ent_emb.weight)
        nn.init.xavier_uniform_(self.rel_emb.weight)

    def forward(self, x, edge_index):
        x = self.ent_emb(x)
        x = self.dropout(torch.relu(self.conv1(x, edge_index)))
        x = x + self.dropout(self.conv2(x, edge_index))  # residual
        return x

    def get_entity_embeddings(self, device):
        x = torch.arange(self.ent_emb.num_embeddings, device=device, dtype=torch.long)
        return self.forward(x, self.edge_index)

    def get_relation_embeddings(self):
        return self.rel_emb.weight.detach().cpu()

# ==================== TransE ====================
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
        with torch.no_grad():
            self.E.weight.data.div_(torch.norm(self.E.weight.data, dim=1, keepdim=True) + 1e-9)

# ==================== TransH ====================
class TransH(nn.Module):
    def __init__(self, num_entities, num_relations, dim):
        super().__init__()
        self.E = nn.Embedding(num_entities, dim)
        self.R = nn.Embedding(num_relations, dim)
        self.W = nn.Embedding(num_relations, dim)
        nn.init.xavier_uniform_(self.E.weight)
        nn.init.xavier_uniform_(self.R.weight)
        nn.init.xavier_uniform_(self.W.weight)

    def project(self, emb, w):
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

# ==================== TransD ====================
class TransD(nn.Module):
    def __init__(self, num_entities, num_relations, dim):
        super().__init__()
        self.E = nn.Embedding(num_entities, dim)
        self.R = nn.Embedding(num_relations, dim)
        self.E_proj = nn.Embedding(num_entities, dim)
        self.R_proj = nn.Embedding(num_relations, dim)
        nn.init.xavier_uniform_(self.E.weight)
        nn.init.xavier_uniform_(self.R.weight)
        nn.init.xavier_uniform_(self.E_proj.weight)
        nn.init.xavier_uniform_(self.R_proj.weight)

    def project(self, e, r_proj, e_proj):
        return e + torch.sum(e * e_proj, dim=1, keepdim=True) * r_proj

    def forward(self, h, r, t):
        h_emb = self.E(h)
        t_emb = self.E(t)
        r_vec = self.R(r)
        h_proj = self.project(h_emb, self.R_proj(r), self.E_proj(h))
        t_proj = self.project(t_emb, self.R_proj(r), self.E_proj(t))
        return torch.norm(h_proj + r_vec - t_proj, p=1, dim=1)

    def get_query_embedding(self, h, r):
        h_emb = self.E(h)
        r_vec = self.R(r)
        h_proj = self.project(h_emb, self.R_proj(r), self.E_proj(h))
        return h_proj + r_vec

    def normalize_entities(self):
        with torch.no_grad():
            self.E.weight.data.div_(torch.norm(self.E.weight.data, dim=1, keepdim=True) + 1e-9)

# ==================== GraphSAGE 训练 ====================
# def train_graphsage(triples, mapper, device):
def train_gnn_model(ModelClass, model_name, train_triples, mapper, device):
    path = TRAINED_MODEL_PATHS[model_name]
    if os.path.exists(path) and not FORCE_RETRAIN:
        print(f"[{model_name}] 模型已存在，跳过训练")
        ckpt = torch.load(path, map_location=device)
        return ckpt['entity_emb'], ckpt['rel_emb']

    print(f"[{model_name}] 开始训练...")

    # 构建图（带逆关系）
    edge_list = []
    edge_type_list = []

    for h, r, t in train_triples:
        if h in mapper.entity_to_id and r in mapper.relation_to_id and t in mapper.entity_to_id:
            h_id = mapper.entity_to_id[h]
            t_id = mapper.entity_to_id[t]
            r_id = mapper.relation_to_id[r]

            # 正向
            edge_list.append([h_id, t_id])
            edge_type_list.append(r_id)
            # 逆向
            edge_list.append([t_id, h_id])
            edge_type_list.append(r_id + mapper.relation_count)

    if len(edge_list) == 0:
        raise ValueError("No valid edges.")

    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous().to(device)
    edge_type = torch.tensor(edge_type_list, dtype=torch.long).to(device)

    # 初始化模型
    model = ModelClass(mapper.entity_count, mapper.relation_count, EMBEDDING_DIM).to(device)
    model.edge_index = edge_index
    if model_name == 'RGCN':
        model.edge_type = edge_type
        
    ent_emb = model.get_entity_embeddings(device).cpu().detach()
    rel_emb = model.get_relation_embeddings()
    print(ent_emb.shape, rel_emb.shape)

    # DataLoader
    dataset = list(range(len(train_triples)))
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=LR_DECAY_STEP, gamma=LR_DECAY_FACTOR)
    model.train()

    for epoch in range(EPOCHS):
        epoch_loss = 0.0
        pbar = tqdm(loader, desc=f"{model_name} Epoch {epoch+1}", total=len(loader))

        for batch_idx, _ in enumerate(pbar):
            optimizer.zero_grad()

            # 构造正样本
            pos_batch = train_triples[batch_idx*BATCH_SIZE : (batch_idx+1)*BATCH_SIZE]
            h_ids = [mapper.entity_to_id[h] for h, r, t in pos_batch if h in mapper.entity_to_id]
            r_ids = [mapper.relation_to_id[r] for h, r, t in pos_batch if r in mapper.relation_to_id]
            t_ids = [mapper.entity_to_id[t] for h, r, t in pos_batch if t in mapper.entity_to_id]

            if len(h_ids) == 0:
                continue

            h_ids = torch.tensor(h_ids, device=device)
            r_ids = torch.tensor(r_ids, device=device)
            t_ids = torch.tensor(t_ids, device=device)

            # 获取嵌入
            z = model.get_entity_embeddings(device)
            h_emb = z[h_ids]
            t_emb = z[t_ids]
            r_emb = model.rel_emb(r_ids)

            # TransE 打分
            pos_score = -torch.norm(h_emb + r_emb - t_emb, p=2, dim=1)

            # In-batch 负采样（替换尾实体）
            neg_t_ids = t_ids.roll(shifts=1, dims=0)
            neg_t_emb = z[neg_t_ids]
            neg_score = -torch.norm(h_emb + r_emb - neg_t_emb, p=2, dim=1)

            # Margin-based loss
            margin = 1.0
            loss = (margin + neg_score - pos_score).clamp(min=0).mean()

            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

        scheduler.step()
        print(f"[{model_name}] Epoch {epoch+1} Loss: {epoch_loss / len(pbar):.4f}")

    # 保存
    with torch.no_grad():
        ent_emb = model.get_entity_embeddings(device).cpu().detach()
        rel_emb = model.get_relation_embeddings()
        torch.save({
            'entity_emb': ent_emb,
            'rel_emb': rel_emb
        }, path)
        print(f"[{model_name}] 模型已保存")
    print(ent_emb.shape, rel_emb.shape)
    return ent_emb, rel_emb

# ==================== 训练函数 ====================
def train_model(model, model_name, train_dataset, mapper, device, pretrained_E=None, pretrained_R=None):
    if os.path.exists(TRAINED_MODEL_PATHS[model_name]) and not FORCE_RETRAIN:
        print(f"[{model_name}] 模型已存在，跳过训练")
        return
    print(f"[{model_name}] 开始训练...")

    if pretrained_E is not None and hasattr(model, 'E'):
        print(f"✅ 使用上游 E 初始化 {model_name}.E")
        with torch.no_grad():
            model.E.weight.data.copy_(pretrained_E)
    if pretrained_R is not None and hasattr(model, 'R'):
        print(f"✅ 使用上游 R 初始化 {model_name}.R")
        with torch.no_grad():
            model.R.weight.data.copy_(pretrained_R)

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

            neg_t = torch.randint(0, mapper.entity_count, (len(h), NEGATIVE_SAMPLES), device=device)
            pos_t_expanded = t.unsqueeze(1).expand(-1, NEGATIVE_SAMPLES)
            mask = (neg_t == pos_t_expanded)
            while mask.any():
                neg_t[mask] = torch.randint(0, mapper.entity_count, (mask.sum(),), device=device)
                mask = (neg_t == pos_t_expanded)

            pos_score = model(h, r, t)
            neg_score = model(
                h.unsqueeze(1).expand(-1, NEGATIVE_SAMPLES).reshape(-1),
                r.unsqueeze(1).expand(-1, NEGATIVE_SAMPLES).reshape(-1),
                neg_t.reshape(-1)
            ).reshape(-1, NEGATIVE_SAMPLES)

            loss = torch.mean(torch.relu(pos_score.unsqueeze(1) - neg_score + 1.0))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if hasattr(model, 'normalize_entities'):
                model.normalize_entities()

            epoch_loss += loss.item()
            progress.set_postfix(loss=loss.item())

        scheduler.step()
        print(f"[{model_name}] Epoch {epoch+1} Loss: {epoch_loss / len(loader):.4f}")

    torch.save({
        'model_state_dict': model.state_dict(),
        'entity_count': mapper.entity_count,
        'relation_count': mapper.relation_count,
        'embedding_dim': EMBEDDING_DIM,
        'entity_to_id': mapper.entity_to_id,
        'relation_to_id': mapper.relation_to_id,
    }, TRAINED_MODEL_PATHS[model_name])
    print(f"[{model_name}] 模型已保存")



# ==================== 加载模型 ====================
def load_model(model_class, path, mapper, device):
    ckpt = torch.load(path, map_location=device)
    model = model_class(ckpt['entity_count'], ckpt['relation_count'], EMBEDDING_DIM)
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device)
    model.eval()
    return model

# ==================== 图特征增强的评估函数 ====================
def evaluate_model_with_graph_features(model, dataset, mapper, device, graph_weight=0.3, k_list=(1, 3, 10)):
    """
    评估模型时整合图特征
    graph_weight: 图特征的权重，模型特征权重为 1-graph_weight
    """
    print(f"📊 评估 {model.__class__.__name__} (带图特征增强) ...")
    print(f"  - 图特征权重: {graph_weight}")
    model.eval()
    hits_at = {k: 0.0 for k in k_list}
    mrr = 0.0
    count = 0
    
    # 准备嵌入和FAISS索引
    entity_emb = model.E.weight.data.cpu().numpy()
    index = faiss.IndexFlatL2(entity_emb.shape[1])
    index.add(entity_emb)
    
    # 获取图特征计算器
    graph_calc = mapper.graph_calculator
    
    with torch.no_grad():
        for h, r, t in tqdm(dataset.triples, desc="Evaluating with Graph Features"):
            if t == "<UNK>":
                continue  # 跳过无标签样本
            
            # 检查实体和关系是否在映射中
            if h not in mapper.entity_to_id or r not in mapper.relation_to_id or t not in mapper.entity_to_id:
                continue
            
            try:
                h_id = torch.tensor([mapper.entity_to_id[h]], device=device)
                r_id = torch.tensor([mapper.relation_to_id[r]], device=device)
                t_id = mapper.entity_to_id[t]
            except KeyError:
                continue
            
            # 获取查询嵌入
            query = model.get_query_embedding(h_id, r_id).cpu().numpy()
            _, pred_ids = index.search(query, 1000)  # 获取候选实体ID
            pred_ids = pred_ids[0]
            
            # 过滤训练集中已存在的相同 (h,r,t') 的尾实体
            filtered_tails = [tail for head, rel, tail in mapper.all_train_triples 
                             if head == h and rel == r and tail != t]
            filter_ids = [mapper.entity_to_id[tail] for tail in filtered_tails 
                         if tail in mapper.entity_to_id]
            for fid in filter_ids:
                if fid in pred_ids:
                    mask = pred_ids == fid
                    pred_ids = np.concatenate([pred_ids[~mask], pred_ids[mask]])
            
            # 计算每个候选实体的综合得分
            scores = {}
            for rank, e_id in enumerate(pred_ids):
                # 跳过无效的实体ID
                if e_id == -1 or e_id not in mapper.id_to_entity:
                    continue
                    
                entity = mapper.id_to_entity[e_id]
                
                # 1. 模型嵌入相似度得分 (RRF 风格)
                model_score = 1.0 / (60 + rank + 1)
                
                # 2. 图特征得分
                try:
                    # 计算多个图特征的加权和
                    features = graph_calc.get_entity_features(entity)
                    
                    # 对不同特征赋予不同权重
                    feature_weights = {
                        'degree_centrality': 0.2,
                        'weighted_degree_centrality': 0.25,  # 关系加权的度更重要
                        'closeness_centrality': 0.15,
                        'clustering_coefficient': 0.1,
                        'pagerank': 0.2,  # 流行度指标
                        'k_core': 0.05,
                        'entity_popularity': 0.05
                    }
                    
                    # 计算加权特征得分
                    total_feature_score = 0
                    for feature_name, weight in feature_weights.items():
                        total_feature_score += weight * features.get(feature_name, 0.0)
                    
                    # 归一化特征得分
                    feature_score = total_feature_score / sum(feature_weights.values())
                except Exception as e:
                    # 如果获取图特征失败，使用默认值
                    feature_score = 0.0
                
                # 3. 综合得分 (加权融合)
                combined_score = (1 - graph_weight) * model_score + graph_weight * feature_score
                scores[e_id] = combined_score
            
            # 按综合得分排序
            sorted_items = sorted(scores.items(), key=lambda x: -x[1])
            
            # 找到目标实体的排名
            final_rank = None
            for rank, (e_id, _) in enumerate(sorted_items):
                if e_id == t_id:
                    final_rank = rank + 1
                    break
            final_rank = final_rank or 10000  # 未找到则视为第 10000 名
            
            # 计算指标
            for k in hits_at:
                if final_rank <= k:
                    hits_at[k] += 1
            mrr += 1.0 / final_rank
            count += 1
    
    # 归一化指标
    for k in hits_at:
        hits_at[k] /= count if count > 0 else 1
    mrr /= count if count > 0 else 1
    
    print(f"📊 图特征增强评估结果 (N={count}):")
    print(f"  HITS@1: {hits_at[1]:.4f}, HITS@3: {hits_at[3]:.4f}, "
          f"HITS@10: {hits_at[10]:.4f}, MRR: {mrr:.4f}")
    return hits_at, mrr

# ==================== 图特征增强的融合评估函数 ====================
def evaluate_ensemble_with_graph_features(models_with_weights, dataset, mapper, device, 
                                          graph_weight=0.3, rrf_k=60):
    """
    评估融合模型时整合图特征
    models_with_weights: {model_name: (model, weight)}
    graph_weight: 图特征权重，模型特征权重为 1-graph_weight
    """
    print(f"📊 评估融合模型 (RRF + 图特征增强) ...")
    print(f"  - 图特征权重: {graph_weight}")
    hits_at = {1: 0.0, 3: 0.0, 10: 0.0}
    mrr = 0.0
    count = 0
    
    # 准备嵌入和FAISS索引
    sample_model = next(iter(models_with_weights.values()))[0]
    entity_emb = sample_model.E.weight.data.cpu().numpy()
    index = faiss.IndexFlatL2(entity_emb.shape[1])
    index.add(entity_emb)
    
    # 获取图特征计算器
    graph_calc = mapper.graph_calculator
    
    with torch.no_grad():
        for h, r, t in tqdm(dataset.triples, desc="Ensemble Eval with Graph Features"):
            if t == "<UNK>":
                continue  # 跳过无标签样本
            try:
                h_id = torch.tensor([mapper.entity_to_id[h]], device=device)
                r_id = torch.tensor([mapper.relation_to_id[r]], device=device)
                t_id = mapper.entity_to_id[t]
            except KeyError:
                continue
            
            # Step 1: 收集所有候选实体
            all_candidates = set()
            model_ranks = {}
            
            for name, (model, weight) in models_with_weights.items():
                q = model.get_query_embedding(h_id, r_id).cpu().numpy()
                _, indices = index.search(q, 1000)
                pred_ids = indices[0]
                
                # 过滤训练集中已存在的相同 (h,r,t') 的尾实体
                filtered_tails = [tail for head, rel, tail in mapper.all_train_triples 
                                 if head == h and rel == r and tail != t]
                filter_ids = [mapper.entity_to_id[tail] for tail in filtered_tails 
                             if tail in mapper.entity_to_id]
                for fid in filter_ids:
                    if fid in pred_ids:
                        mask = pred_ids == fid
                        pred_ids = np.concatenate([pred_ids[~mask], pred_ids[mask]])
                
                # 记录每个模型的排名
                model_ranks[name] = {e_id: rank for rank, e_id in enumerate(pred_ids)}
                all_candidates.update(pred_ids)
            
            # Step 2: 计算每个候选实体的综合得分
            scores = {}
            for e_id in all_candidates:
                # 跳过无效的实体ID
                if e_id == -1 or e_id not in mapper.id_to_entity:
                    continue
                    
                entity = mapper.id_to_entity[e_id]
                
                # 1. 计算模型融合得分 (RRF)
                model_score = 0
                for name, (_, weight) in models_with_weights.items():
                    rank = model_ranks[name].get(e_id, 1000)  # 未找到的实体给一个大的rank
                    model_score += weight / (rrf_k + rank + 1)
                
                # 2. 计算图特征得分
                try:
                    features = graph_calc.get_entity_features(entity)
                    
                    # 对不同特征赋予不同权重
                    feature_weights = {
                        'degree_centrality': 0.2,
                        'weighted_degree_centrality': 0.25,
                        'closeness_centrality': 0.15,
                        'clustering_coefficient': 0.1,
                        'pagerank': 0.2,
                        'k_core': 0.05,
                        'entity_popularity': 0.05
                    }
                    
                    # 计算加权特征得分
                    total_feature_score = 0
                    for feature_name, weight in feature_weights.items():
                        total_feature_score += weight * features.get(feature_name, 0.0)
                    
                    # 归一化特征得分
                    sum_weights = sum(feature_weights.values())
                    feature_score = total_feature_score / sum_weights if sum_weights > 0 else 0
                except Exception as e:
                    # 如果获取图特征失败，使用默认值
                    feature_score = 0.0
                
                # 3. 综合得分
                combined_score = (1 - graph_weight) * model_score + graph_weight * feature_score
                scores[e_id] = combined_score
            
            # Step 3: 排序并获取最终排名
            sorted_items = sorted(scores.items(), key=lambda x: -x[1])
            final_rank = None
            for rank, (e_id, _) in enumerate(sorted_items):
                if e_id == t_id:
                    final_rank = rank + 1
                    break
            final_rank = final_rank or 10000  # 未找到则视为第 10000 名
            
            # Step 4: 计算指标
            for k in hits_at:
                if final_rank <= k:
                    hits_at[k] += 1
            mrr += 1.0 / final_rank
            count += 1
    
    # 归一化指标
    for k in hits_at:
        hits_at[k] /= count if count > 0 else 1
    mrr /= count if count > 0 else 1
    
    print(f"✅ 图特征增强融合评估完成 (N={count}):")
    print(f"  HITS@1: {hits_at[1]:.4f}, HITS@3: {hits_at[3]:.4f}, "
          f"HITS@10: {hits_at[10]:.4f}, MRR: {mrr:.4f}")
    return hits_at, mrr

# ==================== 图特征增强的融合预测函数 ====================
def predict_ensemble_with_graph_features(models_with_weights, test_dataset, mapper, device, 
                                         graph_weight=0.3, rrf_k=60):
    """
    融合预测时整合图特征
    """
    print(f"🔍 开始融合预测 (RRF + 图特征增强) ...")
    print(f"  - 图特征权重: {graph_weight}")
    results = []
    
    # 准备嵌入和FAISS索引
    sample_model = next(iter(models_with_weights.values()))[0]
    entity_emb = sample_model.E.weight.data.cpu().numpy()
    index = faiss.IndexFlatL2(entity_emb.shape[1])
    index.add(entity_emb)
    
    # 获取图特征计算器
    graph_calc = mapper.graph_calculator
    
    with torch.no_grad():
        for h, r, _ in tqdm(test_dataset.triples, desc="Predict with Graph Features"):
            try:
                h_id = torch.tensor([mapper.entity_to_id[h]], device=device)
                r_id = torch.tensor([mapper.relation_to_id[r]], device=device)
            except KeyError:
                preds = [h] * 10
                results.append('\t'.join([h, r] + preds))
                continue
            
            # 收集所有候选实体
            all_candidates = set()
            model_ranks = {}
            
            for name, (model, weight) in models_with_weights.items():
                q = model.get_query_embedding(h_id, r_id).cpu().numpy()
                _, indices = index.search(q, 1000)
                pred_ids = indices[0]
                
                # 记录每个模型的排名
                model_ranks[name] = {e_id: rank for rank, e_id in enumerate(pred_ids)}
                all_candidates.update(pred_ids)
            
            # 计算每个候选实体的综合得分
            scores = {}
            for e_id in all_candidates:
                # 跳过无效的实体ID
                if e_id == -1 or e_id not in mapper.id_to_entity:
                    continue
                    
                entity = mapper.id_to_entity[e_id]
                
                # 1. 模型融合得分 (RRF)
                model_score = 0
                for name, (_, weight) in models_with_weights.items():
                    rank = model_ranks[name].get(e_id, 1000)
                    model_score += weight / (rrf_k + rank + 1)
                
                # 2. 图特征得分
                feature_weights = {
                    'degree_centrality': 0.2,
                    'weighted_degree_centrality': 0.25,
                    'closeness_centrality': 0.15,
                    'clustering_coefficient': 0.1,
                    'pagerank': 0.2,
                    'k_core': 0.05,
                    'entity_popularity': 0.05
                }
                
                features = graph_calc.get_entity_features(entity)
                total_feature_score = 0
                for feature_name, weight in feature_weights.items():
                    total_feature_score += weight * features.get(feature_name, 0.0)
                feature_score = total_feature_score / sum(feature_weights.values())
                
                # 3. 综合得分
                combined_score = (1 - graph_weight) * model_score + graph_weight * feature_score
                scores[e_id] = combined_score
            
            # 排序并选择前10个
            sorted_items = sorted(scores.items(), key=lambda x: -x[1])[:10]
            preds = [mapper.id_to_entity[e_id] for e_id, _ in sorted_items]
            results.append('\t'.join([h, r] + preds))
    
    # 保存结果
    os.makedirs(os.path.dirname(OUTPUT_FILE_PATH), exist_ok=True)
    # 使用不同的文件名避免覆盖原有结果
    graph_output_path = OUTPUT_FILE_PATH.replace(".tsv", "_graph_features.tsv")
    with open(graph_output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(results) + '\n')
    
    # 压缩结果
    zip_path = graph_output_path.replace(".tsv", f"__{scheme_type}.zip")
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        zf.write(graph_output_path, arcname=os.path.basename(graph_output_path))
    print(f"✅ 图特征增强预测结果已保存: {zip_path}")

# ==================== 评估函数 ====================
def evaluate_model(model, dataset, mapper, device, k_list=(1, 3, 10)):
    print(f"📊 评估 {model.__class__.__name__} ...")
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
            query = model.get_query_embedding(h_id, r_id).cpu().numpy()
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
    print(f"HITS@1: {hits_at[1]:.4f}, HITS@3: {hits_at[3]:.4f}, HITS@10: {hits_at[10]:.4f}, MRR: {mrr:.4f}")
    return hits_at, mrr

# ==================== 评估融合模型 (Ensemble Evaluation) ====================
def evaluate_ensemble(models_with_weights, dev_dataset, mapper, device, rrf_k=60):
    """
    对 RRF 融合后的排名进行评估 (Hits@K, MRR)
    Args:
        models_with_weights: dict, {name: (model, weight)}
        dev_dataset: KnowledgeGraphDataset, 包含 (h, r, t) 的验证集
        mapper: EntityRelationMapper
        device: torch.device
        rrf_k: int, RRF 参数
    Returns:
        hits_at: dict, {1: ..., 3: ..., 10: ...}
        mrr: float
    """
    print("📊 开始评估融合模型 (RRF Ensemble) ...")
    hits_at = {1: 0.0, 3: 0.0, 10: 0.0}
    mrr = 0.0
    count = 0

    # 使用任意一个模型获取 entity embedding 空间（用于 FAISS 检索）
    sample_model = next(iter(models_with_weights.values()))[0]
    entity_emb = sample_model.E.weight.data.cpu().numpy()
    index = faiss.IndexFlatL2(entity_emb.shape[1])
    index.add(entity_emb)

    with torch.no_grad():
        for h, r, t in tqdm(dev_dataset.triples, desc="Ensemble Eval"):
            if t == "<UNK>":
                continue  # 跳过无标签样本
            try:
                h_id = torch.tensor([mapper.entity_to_id[h]], device=device)
                r_id = torch.tensor([mapper.relation_to_id[r]], device=device)
                t_id = mapper.entity_to_id[t]
            except KeyError:
                continue

            # === Step 1: 收集每个模型的排序列表 ===
            all_ranks = []
            for name, (model, weight) in models_with_weights.items():
                q = model.get_query_embedding(h_id, r_id).cpu().numpy()
                _, indices = index.search(q, 1000)
                pred_ids = indices[0]
                # 过滤训练集中已存在的相同 (h,r,t') 的尾实体（避免泄露）
                filtered_tails = [tail for head, rel, tail in mapper.all_train_triples if head == h and rel == r and tail != t]
                filter_ids = [mapper.entity_to_id[tail] for tail in filtered_tails if tail in mapper.entity_to_id]
                for fid in filter_ids:
                    mask = pred_ids == fid
                    pred_ids = np.concatenate([pred_ids[~mask], pred_ids[mask]])
                all_ranks.append((weight, list(pred_ids)))

            # === Step 2: RRF 融合 ===
            score_dict = {}
            for weight, ranked_list in all_ranks:
                for rank, e_id in enumerate(ranked_list):
                    score_dict[e_id] = score_dict.get(e_id, 0) + weight / (rrf_k + rank + 1)

            # === Step 3: 排序并获取最终排名 ===
            sorted_items = sorted(score_dict.items(), key=lambda x: -x[1])
            final_rank = None
            for rank, (e_id, _) in enumerate(sorted_items):
                if e_id == t_id:
                    final_rank = rank + 1
                    break
            final_rank = final_rank or 10000  # 未找到则视为第 10000 名

            # === Step 4: 计算指标 ===
            for k in hits_at:
                if final_rank <= k:
                    hits_at[k] += 1
            mrr += 1.0 / final_rank
            count += 1

    # === 归一化 ===
    for k in hits_at:
        hits_at[k] /= count
    mrr /= count

    print(f"✅ 融合模型评估完成 (N={count}): HITS@1: {hits_at[1]:.4f}, HITS@3: {hits_at[3]:.4f}, "
          f"HITS@10: {hits_at[10]:.4f}, MRR: {mrr:.4f}")
    return hits_at, mrr

# ==================== RRF 融合预测 ====================
def predict_ensemble(models_with_weights, test_dataset, mapper, device, rrf_k=60):
    print("🔍 开始融合预测 (RRF) ...")
    results = []
    sample_model = next(iter(models_with_weights.values()))[0]
    entity_emb = sample_model.E.weight.data.cpu().numpy()
    index = faiss.IndexFlatL2(entity_emb.shape[1])
    index.add(entity_emb)

    with torch.no_grad():
        for h, r, _ in tqdm(test_dataset.triples, desc="Predict"):
            try:
                h_id = torch.tensor([mapper.entity_to_id[h]], device=device)
                r_id = torch.tensor([mapper.relation_to_id[r]], device=device)
            except KeyError:
                preds = [h] * 10
                results.append('\t'.join([h, r] + preds))
                continue

            rrf_scores = np.zeros(mapper.entity_count)
            for name, (model, weight) in models_with_weights.items():
                q = model.get_query_embedding(h_id, r_id).cpu().numpy()
                _, indices = index.search(q, 1000)
                for rank, idx in enumerate(indices[0]):
                    rrf_scores[idx] += weight / (rrf_k + rank + 1)

            ranked = np.argsort(rrf_scores)[::-1][:10]
            preds = [mapper.id_to_entity[i] for i in ranked]
            results.append('\t'.join([h, r] + preds))

    os.makedirs(os.path.dirname(OUTPUT_FILE_PATH), exist_ok=True)
    with open(OUTPUT_FILE_PATH, 'w', encoding='utf-8') as f:
        f.write('\n'.join(results) + '\n')

    zip_path = OUTPUT_FILE_PATH.replace(".tsv", "") + f"__{scheme_type}.zip"
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        zf.write(OUTPUT_FILE_PATH, arcname=os.path.basename(OUTPUT_FILE_PATH))
    print(f"✅ 预测结果已保存: {zip_path}")

# ==================== 主函数 ====================
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 使用设备: {device}")

    train_data = KnowledgeGraphDataset(TRAIN_FILE_PATH, max_lines=MAX_LINES, is_train=True)
    dev_data = KnowledgeGraphDataset(DEV_FILE_PATH, max_lines=MAX_LINES, is_test=False, is_train=False)
    test_data = KnowledgeGraphDataset(TEST_FILE_PATH, max_lines=MAX_LINES, is_test=True, is_train=False)

    mapper = EntityRelationMapper()
    mapper.build_mappings(train_data, dev_data, test_data)
    print(f"实体数: {mapper.entity_count}, 关系数: {mapper.relation_count}")

    # Step 1: GraphSAGE
    # graphsage_E = train_graphsage(train_data.triples, mapper, device)
    graphsage_E, graphsage_R = train_gnn_model(GraphSAGE, "GraphSAGE", train_data.triples, mapper, device)
    
    # Step 2: TransE
    transE_model = TransE(mapper.entity_count, mapper.relation_count, EMBEDDING_DIM)
    train_model(transE_model, 'TransE', train_data, mapper, device, 
                pretrained_E=graphsage_E, 
                pretrained_R=graphsage_R[:graphsage_R.size(0) // 2, :]
               )

    # Step 3: TransH ← TransE.E & TransE.R
    transE_ckpt = torch.load(TRAINED_MODEL_PATHS['TransE'], map_location=device)
    transE_E = transE_ckpt['model_state_dict']['E.weight']
    transE_R = transE_ckpt['model_state_dict']['R.weight']
    transH_model = TransH(mapper.entity_count, mapper.relation_count, EMBEDDING_DIM)
    train_model(transH_model, 'TransH', train_data, mapper, device, pretrained_E=transE_E, pretrained_R=transE_R)

    # Step 4: TransD ← TransH.E & TransH.R
    transH_ckpt = torch.load(TRAINED_MODEL_PATHS['TransH'], map_location=device)
    transH_E = transH_ckpt['model_state_dict']['E.weight']
    transH_R = transH_ckpt['model_state_dict']['R.weight']
    transD_model = TransD(mapper.entity_count, mapper.relation_count, EMBEDDING_DIM)
    train_model(transD_model, 'TransD', train_data, mapper, device, pretrained_E=transH_E, pretrained_R=transH_R)

    # 评估
    transE_eval = load_model(TransE, TRAINED_MODEL_PATHS['TransE'], mapper, device)
    transH_eval = load_model(TransH, TRAINED_MODEL_PATHS['TransH'], mapper, device)
    transD_eval = load_model(TransD, TRAINED_MODEL_PATHS['TransD'], mapper, device)

    print("\n" + "="*50)
    print("🚀 原始模型评估结果")
    print("="*50)
    evaluate_model(transE_eval, dev_data, mapper, device)
    evaluate_model(transH_eval, dev_data, mapper, device)
    evaluate_model(transD_eval, dev_data, mapper, device)

    # 融合预测
    models_with_weight = {
        'TransE': (transE_eval, 1.0),
        'TransH': (transH_eval, 1.5),
        'TransD': (transD_eval, 1.0),
    }
    # 先评估融合效果
    evaluate_ensemble(models_with_weight, dev_data, mapper, device)

    ## 再给出预测结果
    predict_ensemble(models_with_weight, test_data, mapper, device)
    
    print("\n" + "="*50)
    print("✨ 图特征增强评估结果")
    print("="*50)
    # 图特征增强的单一模型评估
    evaluate_model_with_graph_features(transE_eval, dev_data, mapper, device, graph_weight=0.3)
    evaluate_model_with_graph_features(transH_eval, dev_data, mapper, device, graph_weight=0.3)
    evaluate_model_with_graph_features(transD_eval, dev_data, mapper, device, graph_weight=0.3)
    
    # 图特征增强的融合评估（测试不同图特征权重）
    print("\n🔍 测试不同图特征权重的融合效果...")
    for graph_weight in [0.2, 0.3, 0.4]:
        print(f"\n图特征权重: {graph_weight}")
        evaluate_ensemble_with_graph_features(models_with_weight, dev_data, mapper, device, graph_weight=graph_weight)
    
    # 使用最佳权重（0.3）进行图特征增强的融合预测
    print("\n💡 使用图特征权重 0.3 进行最终预测")
    predict_ensemble_with_graph_features(models_with_weight, test_data, mapper, device, graph_weight=0.3)

    print("🎉 四阶段训练完成：GraphSAGE → TransE → TransH → TransD")

if __name__ == "__main__":
    main()