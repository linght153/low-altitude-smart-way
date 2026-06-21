"""GNN 边权重预测模块 — 学习边的相对排序，引导求解器选择更优路径。

两种训练模式：
  1. 分类模式（BCE）：预测边是否在最优解中
  2. 排序模式（Ranking）：学习边的相对排序，更适合距离优化
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, global_mean_pool

from .models import Customer, Depot, Drone, ProblemInstance


class PairwiseRankingLoss(nn.Module):
    """成对排序损失。

    对于每对边 (e_pos, e_neg)，要求 s(e_pos) > s(e_neg) + margin。
    """

    def __init__(self, margin: float = 1.0):
        super().__init__()
        self.margin = margin

    def forward(self, scores: Tensor, labels: Tensor) -> Tensor:
        """计算排序损失。

        Args:
            scores: (num_edges,) 边得分
            labels: (num_edges,) 标签（1=正样本，0=负样本）

        Returns:
            loss: 标量
        """
        pos_mask = labels == 1
        neg_mask = labels == 0

        if pos_mask.sum() == 0 or neg_mask.sum() == 0:
            return torch.tensor(0.0, device=scores.device)

        pos_scores = scores[pos_mask]  # (num_pos,)
        neg_scores = scores[neg_mask]  # (num_neg,)

        # 随机采样配对，避免组合爆炸
        num_pairs = min(len(pos_scores) * len(neg_scores), 1000)
        pos_idx = torch.randint(0, len(pos_scores), (num_pairs,), device=scores.device)
        neg_idx = torch.randint(0, len(neg_scores), (num_pairs,), device=scores.device)

        pos_s = pos_scores[pos_idx]  # (num_pairs,)
        neg_s = neg_scores[neg_idx]  # (num_pairs,)

        # hinge loss: max(0, margin - (s_pos - s_neg))
        loss = F.relu(self.margin - (pos_s - neg_s)).mean()
        return loss


class GATEdgePredictor(nn.Module):
    """GAT 边权重预测模型。

    输入：节点特征图
    输出：每条边属于最优解的概率
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 128,
        heads: int = 8,
        num_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.dropout = dropout

        # GAT 编码器
        self.layers = nn.ModuleList()
        self.layers.append(GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout))
        for _ in range(num_layers - 2):
            self.layers.append(GATConv(hidden_channels * heads, hidden_channels, heads=heads, dropout=dropout))
        self.layers.append(GATConv(hidden_channels * heads, hidden_channels, heads=1, concat=False, dropout=dropout))

        # 边预测头：双线性层
        self.edge_src = nn.Linear(hidden_channels, hidden_channels)
        self.edge_dst = nn.Linear(hidden_channels, hidden_channels)
        self.edge_out = nn.Linear(hidden_channels, 1)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        """前向传播。

        Args:
            x: (num_nodes, in_channels) 节点特征
            edge_index: (2, num_edges) 边索引

        Returns:
            edge_logits: (num_edges,) 边权重 logits
        """
        # GAT 编码
        for layer in self.layers[:-1]:
            x = layer(x, edge_index)
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.layers[-1](x, edge_index)

        # 边预测
        src, dst = edge_index
        h_src = self.edge_src(x[src])
        h_dst = self.edge_dst(x[dst])
        edge_logits = self.edge_out(h_src * h_dst).squeeze(-1)

        return edge_logits


def build_complete_edge_index(num_nodes: int) -> Tensor:
    """构建完全图的边索引（无自环）。"""
    edges = [[], []]
    for i in range(num_nodes):
        for j in range(num_nodes):
            if i != j:
                edges[0].append(i)
                edges[1].append(j)
    return torch.tensor(edges, dtype=torch.long)


def generate_random_instance(
    num_customers: int = 20,
    num_depots: int = 3,
    drones_per_depot: int = 3,
    coord_range: tuple = (117.18, 117.35, 31.78, 31.87),
) -> ProblemInstance:
    """生成随机配送问题实例。"""
    lng_min, lng_max, lat_min, lat_max = coord_range
    depots = []
    for i in range(num_depots):
        lng = random.uniform(lng_min + 0.02, lng_max - 0.02)
        lat = random.uniform(lat_min + 0.02, lat_max - 0.02)
        depots.append(Depot(depot_id=f"S{i}", name=f"Depot {i}", lng=lng, lat=lat))

    customers = []
    for i in range(num_customers):
        lng = random.uniform(lng_min, lng_max)
        lat = random.uniform(lat_min, lat_max)
        demand = round(random.uniform(0.3, 2.0), 1)
        earliest = random.randint(0, 10)
        latest = earliest + random.randint(25, 40)
        customers.append(
            Customer(
                customer_id=f"C{i}",
                lng=lng, lat=lat,
                demand_kg=demand,
                earliest_min=earliest,
                latest_min=min(latest, 45),
            )
        )

    drones = []
    for i in range(num_depots):
        for j in range(drones_per_depot):
            drones.append(
                Drone(drone_id=f"D{j}_S{i}", depot_id=f"S{i}",
                      max_payload_kg=8.0, max_range_km=25.0, speed_kmh=36.0)
            )

    return ProblemInstance(depots=depots, customers=customers, drones=drones)


def _build_node_features(instance: ProblemInstance) -> Tensor:
    """构建节点特征矩阵。"""
    all_lng = [d.lng for d in instance.depots] + [c.lng for c in instance.customers]
    all_lat = [d.lat for d in instance.depots] + [c.lat for c in instance.customers]
    lng_center = (min(all_lng) + max(all_lng)) / 2
    lat_center = (min(all_lat) + max(all_lat)) / 2
    lng_range = max(max(all_lng) - min(all_lng), 0.01)
    lat_range = max(max(all_lat) - min(all_lat), 0.01)

    features = []
    # 起降站节点
    for d in instance.depots:
        norm_lng = (d.lng - lng_center) / lng_range * 2
        norm_lat = (d.lat - lat_center) / lat_range * 2
        features.append([norm_lng, norm_lat, 0.0, 0.0, 1.0, 0.0])

    # 顾客节点
    for c in instance.customers:
        norm_lng = (c.lng - lng_center) / lng_range * 2
        norm_lat = (c.lat - lat_center) / lat_range * 2
        norm_demand = c.demand_kg / 3.0
        norm_early = c.earliest_min / 30.0
        norm_late = c.latest_min / 30.0
        # 到最近 depot 的距离
        min_dist = min(
            ((c.lng - d.lng) * 94) ** 2 + ((c.lat - d.lat) * 111) ** 2
            for d in instance.depots
        )
        norm_dist = min(min_dist / 100.0, 1.0)
        features.append([norm_lng, norm_lat, norm_demand, norm_early, norm_late, norm_dist])

    return torch.tensor(features, dtype=torch.float)


def _build_edge_labels(instance: ProblemInstance, solution_routes: list) -> Tensor:
    """从求解结果构建边标签（1=在最优解中，0=不在）。"""
    S = instance.num_depots
    N = instance.num_customers
    V = S + N
    num_edges = V * (V - 1)
    labels = torch.zeros(num_edges, dtype=torch.float)

    # 构建边到索引的映射
    edge_to_idx = {}
    idx = 0
    for i in range(V):
        for j in range(V):
            if i != j:
                edge_to_idx[(i, j)] = idx
                idx += 1

    # 标记最优解中的边
    depot_map = {d.depot_id: i for i, d in enumerate(instance.depots)}
    cust_map = {c.customer_id: i + S for i, c in enumerate(instance.customers)}

    for route in solution_routes:
        if not route.customer_ids:
            continue
        depot_idx = depot_map[route.depot_id]
        # depot → first customer
        first_cust = cust_map[route.customer_ids[0]]
        labels[edge_to_idx[(depot_idx, first_cust)]] = 1.0
        # customer → customer
        for k in range(len(route.customer_ids) - 1):
            i = cust_map[route.customer_ids[k]]
            j = cust_map[route.customer_ids[k + 1]]
            labels[edge_to_idx[(i, j)]] = 1.0
        # last customer → depot
        last_cust = cust_map[route.customer_ids[-1]]
        labels[edge_to_idx[(last_cust, depot_idx)]] = 1.0

    return labels


def generate_training_data(
    num_samples: int = 3000,
    num_customers_range: tuple = (50, 200),
    num_depots: int = 3,
    save_path: Optional[str | Path] = None,
) -> list[Data]:
    """生成 GNN 边权重预测训练数据（使用启发式标签，快速）。"""
    from .distance import build_distance_matrix

    graphs = []
    for i in range(num_samples):
        n = random.randint(*num_customers_range)
        instance = generate_random_instance(num_customers=n, num_depots=num_depots)

        # 构建图
        node_features = _build_node_features(instance)
        V = instance.num_depots + instance.num_customers
        edge_index = build_complete_edge_index(V)

        # 启发式标签：距离近 + 载荷兼容 + 时间窗兼容 → 正样本
        dist_matrix = build_distance_matrix(instance.depots, instance.customers)
        labels = _build_heuristic_labels(instance, dist_matrix, V)

        data = Data(x=node_features, edge_index=edge_index, y=labels)
        graphs.append(data)

        if (i + 1) % 500 == 0:
            print(f"  Generated {i + 1}/{num_samples} samples")

    print(f"  Total: {len(graphs)} samples")

    if save_path:
        torch.save(graphs, save_path)
        print(f"  Saved to {save_path}")

    return graphs


def _build_heuristic_labels(
    instance: ProblemInstance, dist_matrix: np.ndarray, V: int
) -> Tensor:
    """使用启发式规则构建边标签（快速，无需求解）。

    正样本条件：
    1. 距离在前 30% 的边
    2. depot → customer 边（出发/返回）
    3. customer → depot 边（返回）
    """
    from .distance import build_distance_matrix

    # 计算距离阈值（前 30%）
    all_dists = []
    for i in range(V):
        for j in range(V):
            if i != j:
                all_dists.append(dist_matrix[i][j])
    all_dists.sort()
    threshold = all_dists[int(len(all_dists) * 0.3)]

    num_edges = V * (V - 1)
    labels = torch.zeros(num_edges, dtype=torch.float)

    idx = 0
    for i in range(V):
        for j in range(V):
            if i != j:
                # 条件 1：距离近
                if dist_matrix[i][j] <= threshold:
                    labels[idx] = 1.0
                # 条件 2/3：depot ↔ customer
                elif i < instance.num_depots or j < instance.num_depots:
                    if dist_matrix[i][j] <= threshold * 2:
                        labels[idx] = 1.0
                idx += 1

    return labels


def train_edge_predictor(
    graphs: list[Data],
    hidden_channels: int = 128,
    heads: int = 8,
    num_layers: int = 3,
    epochs: int = 80,
    lr: float = 5e-4,
    weight_decay: float = 1e-4,
    patience: int = 15,
    save_path: Optional[str | Path] = None,
) -> GATEdgePredictor:
    """训练边权重预测模型。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    in_channels = graphs[0].x.shape[1]
    model = GATEdgePredictor(
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        heads=heads,
        num_layers=num_layers,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # 处理正负样本不平衡
    all_labels = torch.cat([g.y for g in graphs])
    pos_weight = (all_labels == 0).sum() / (all_labels == 1).sum()
    pos_weight = min(pos_weight.item(), 10.0)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))

    # 划分训练集/验证集
    split = int(len(graphs) * 0.8)
    train_data = graphs[:split]
    val_data = graphs[split:]

    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None

    for epoch in range(1, epochs + 1):
        # 训练
        model.train()
        random.shuffle(train_data)
        total_loss = 0.0
        num_batches = 0

        for data in train_data:
            data = data.to(device)
            optimizer.zero_grad()
            out = model(data.x, data.edge_index)
            loss = criterion(out, data.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            num_batches += 1

        # 验证
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for data in val_data:
                data = data.to(device)
                out = model(data.x, data.edge_index)
                val_loss += criterion(out, data.y).item()
                pred = (torch.sigmoid(out) > 0.5).float()
                val_correct += (pred == data.y).sum().item()
                val_total += data.y.size(0)

        val_loss /= max(len(val_data), 1)
        val_acc = val_correct / max(val_total, 1)

        if epoch % 10 == 0:
            print(
                f"  Epoch {epoch:3d} | "
                f"Train Loss: {total_loss / max(num_batches, 1):.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_acc:.2%}"
            )

        # 早停
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch}")
                break

    if best_state:
        model.load_state_dict(best_state)

    if save_path:
        torch.save(model.state_dict(), save_path)
        print(f"  Model saved to {save_path}")

    return model


def train_edge_predictor_ranking(
    graphs: list[Data],
    hidden_channels: int = 128,
    heads: int = 8,
    num_layers: int = 3,
    epochs: int = 80,
    lr: float = 5e-4,
    weight_decay: float = 1e-4,
    patience: int = 15,
    margin: float = 1.0,
    save_path: Optional[str | Path] = None,
) -> GATEdgePredictor:
    """训练边权重预测模型（排序学习模式）。

    使用 Pairwise Ranking Loss，学习边的相对排序。
    比分类模式更贴近实际目标：让 OR-Tools 优先选择排名高的边。
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    in_channels = graphs[0].x.shape[1]
    model = GATEdgePredictor(
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        heads=heads,
        num_layers=num_layers,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = PairwiseRankingLoss(margin=margin)

    # 划分训练集/验证集
    split = int(len(graphs) * 0.8)
    train_data = graphs[:split]
    val_data = graphs[split:]

    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None

    for epoch in range(1, epochs + 1):
        # 训练
        model.train()
        random.shuffle(train_data)
        total_loss = 0.0
        num_batches = 0

        for data in train_data:
            data = data.to(device)
            optimizer.zero_grad()
            scores = model(data.x, data.edge_index)
            loss = criterion(scores, data.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            num_batches += 1

        # 验证
        model.eval()
        val_loss = 0.0
        val_rank_correct = 0
        val_rank_total = 0

        with torch.no_grad():
            for data in val_data:
                data = data.to(device)
                scores = model(data.x, data.edge_index)
                val_loss += criterion(scores, data.y).item()

                # 计算排序准确率：正样本得分 > 负样本得分的比例
                pos_mask = data.y == 1
                neg_mask = data.y == 0
                if pos_mask.sum() > 0 and neg_mask.sum() > 0:
                    pos_mean = scores[pos_mask].mean()
                    neg_mean = scores[neg_mask].mean()
                    if pos_mean > neg_mean:
                        val_rank_correct += 1
                    val_rank_total += 1

        val_loss /= max(len(val_data), 1)
        val_rank_acc = val_rank_correct / max(val_rank_total, 1)

        if epoch % 10 == 0:
            print(
                f"  Epoch {epoch:3d} | "
                f"Train Loss: {total_loss / max(num_batches, 1):.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Rank Acc: {val_rank_acc:.2%}"
            )

        # 早停
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch}")
                break

    if best_state:
        model.load_state_dict(best_state)

    if save_path:
        torch.save(model.state_dict(), save_path)
        print(f"  Model saved to {save_path}")

    return model


def predict_edge_weights(
    model: GATEdgePredictor,
    instance: ProblemInstance,
) -> np.ndarray:
    """用训练好的模型预测边权重，返回修正后的距离矩阵。

    Returns:
        modified_dist: (V, V) 修正后的距离矩阵
    """
    model.eval()
    device = next(model.parameters()).device

    node_features = _build_node_features(instance).to(device)
    V = instance.num_depots + instance.num_customers
    edge_index = build_complete_edge_index(V).to(device)

    with torch.no_grad():
        logits = model(node_features, edge_index)
        probs = torch.sigmoid(logits).cpu().numpy()

    # 构建距离矩阵
    from .distance import build_distance_matrix
    dist_matrix = build_distance_matrix(instance.depots, instance.customers)

    # 修正距离：高概率边距离缩短（乘法缩放，保持相对顺序）
    edge_to_idx = {}
    idx = 0
    for i in range(V):
        for j in range(V):
            if i != j:
                edge_to_idx[(i, j)] = idx
                idx += 1

    modified_dist = dist_matrix.copy()
    for i in range(V):
        for j in range(V):
            if i != j and (i, j) in edge_to_idx:
                p = probs[edge_to_idx[(i, j)]]
                # 修正：d' = d * (0.3 + 0.7 * (1-p))，高概率边距离缩短 70%
                scale = 0.3 + 0.7 * (1 - p)
                modified_dist[i][j] = dist_matrix[i][j] * scale

    return modified_dist
