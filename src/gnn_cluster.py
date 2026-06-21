"""GNN 聚类模块 — GAT 驱动的顾客→站点分配。

流程：
  1. 随机生成配送实例
  2. 用 OR-Tools 求解，提取最优站点分配作为标签
  3. 训练 GAT 模型预测顾客→站点分配
  4. 推理时直接预测，跳过 OR-Tools 求解
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.nn import GATConv

from .models import Customer, Depot, Drone, ProblemInstance

# 默认参数
DEFAULT_NUM_DEPOTS = 3
DEFAULT_NUM_DRONES_PER_DEPOT = 3
DEFAULT_MAX_PAYLOAD = 8.0
DEFAULT_MAX_RANGE = 25.0
DEFAULT_SPEED = 36.0
COORD_RANGE = (117.10, 117.40, 31.75, 31.90)  # 合肥政务区经纬度范围


class GATCluster(torch.nn.Module):
    """图注意力网络聚类模型。

    输入：顾客特征图 + k-NN 邻接矩阵
    输出：每个顾客分配到各站点的概率
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        heads: int = 8,
        num_depots: int = 3,
        dropout: float = 0.6,
    ):
        super().__init__()
        self.dropout = dropout
        self.conv1 = GATConv(
            in_channels, hidden_channels, heads=heads, dropout=dropout
        )
        self.conv2 = GATConv(
            hidden_channels * heads, num_depots, heads=1, concat=False, dropout=dropout
        )

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x  # (num_customers, num_depots)


def generate_random_instance(
    num_customers: int = 20,
    num_depots: int = DEFAULT_NUM_DEPOTS,
    drones_per_depot: int = DEFAULT_NUM_DRONES_PER_DEPOT,
    max_payload: float = DEFAULT_MAX_PAYLOAD,
    max_range: float = DEFAULT_MAX_RANGE,
    speed: float = DEFAULT_SPEED,
    coord_range: tuple = COORD_RANGE,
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
        latest = earliest + random.randint(15, 30)
        customers.append(
            Customer(
                customer_id=f"C{i}",
                lng=lng,
                lat=lat,
                demand_kg=demand,
                earliest_min=earliest,
                latest_min=min(latest, 45),
            )
        )

    drones = []
    for i, depot in enumerate(depots):
        for j in range(drones_per_depot):
            drones.append(
                Drone(
                    drone_id=f"D{j}_S{i}",
                    depot_id=depot.depot_id,
                    max_payload_kg=max_payload,
                    max_range_km=max_range,
                    speed_kmh=speed,
                )
            )

    return ProblemInstance(depots=depots, customers=customers, drones=drones)


def generate_training_data(
    num_samples: int = 5000,
    num_customers_range: tuple = (10, 50),
    num_depots: int = DEFAULT_NUM_DEPOTS,
    save_path: Optional[str | Path] = None,
) -> tuple[list[Data], list[ProblemInstance]]:
    """生成 GNN 训练数据。

    使用最近站点分配作为标签（快速生成，适用于大规模训练）。
    GNN 学习空间聚类模式，后续可通过 OR-Tools 结果微调。

    Returns:
        graphs: PyG Data 列表
        instances: 对应的 ProblemInstance 列表
    """
    graphs = []
    instances = []

    for i in range(num_samples):
        n = random.randint(*num_customers_range)
        instance = generate_random_instance(num_customers=n, num_depots=num_depots)

        # 标签：最近站点分配（基于欧氏距离）
        labels = []
        for c in instance.customers:
            min_dist = float("inf")
            best_idx = 0
            for j, d in enumerate(instance.depots):
                dist = ((c.lng - d.lng) * 94) ** 2 + ((c.lat - d.lat) * 111) ** 2
                if dist < min_dist:
                    min_dist = dist
                    best_idx = j
            labels.append(best_idx)

        # 构建图
        data = _build_graph_data(instance, labels)
        graphs.append(data)
        instances.append(instance)

        if (i + 1) % 500 == 0:
            print(f"  Generated {i + 1}/{num_samples} samples")

    print(f"  Total: {len(graphs)} samples")

    if save_path:
        torch.save((graphs, instances), save_path)
        print(f"  Saved to {save_path}")

    return graphs, instances


def _build_graph_data(instance: ProblemInstance, labels: list[int]) -> Data:
    """将 ProblemInstance 转换为 PyG Data 对象。"""
    num_depots = instance.num_depots
    num_customers = instance.num_customers

    # 节点特征：归一化坐标 + 需求 + 时间窗 + 到各站点的归一化距离
    # 计算实例的坐标中心和范围
    all_lng = [c.lng for c in instance.customers] + [d.lng for d in instance.depots]
    all_lat = [c.lat for c in instance.customers] + [d.lat for d in instance.depots]
    lng_center = (min(all_lng) + max(all_lng)) / 2
    lat_center = (min(all_lat) + max(all_lat)) / 2
    lng_range = max(max(all_lng) - min(all_lng), 0.01)
    lat_range = max(max(all_lat) - min(all_lat), 0.01)

    x = []
    for c in instance.customers:
        # 归一化坐标（-1 到 1）
        norm_lng = (c.lng - lng_center) / lng_range * 2
        norm_lat = (c.lat - lat_center) / lat_range * 2
        # 需求归一化
        norm_demand = c.demand_kg / 3.0
        # 时间窗归一化
        norm_early = c.earliest_min / 30.0
        norm_late = c.latest_min / 30.0
        # 到各站点的归一化距离
        depot_dists = []
        for d in instance.depots:
            dist = ((c.lng - d.lng) * 94) ** 2 + ((c.lat - d.lat) * 111) ** 2
            depot_dists.append(min(dist / 100.0, 1.0))  # 归一化到 0-1

        features = [norm_lng, norm_lat, norm_demand, norm_early, norm_late] + depot_dists
        x.append(features)

    x = torch.tensor(x, dtype=torch.float)

    # k-NN 图（k=6）
    positions = np.array([[c.lng, c.lat] for c in instance.customers])
    edge_index = _build_knn_edges(positions, k=min(6, num_customers - 1))

    # 标签
    y = torch.tensor(labels, dtype=torch.long)

    return Data(x=x, edge_index=edge_index, y=y)


def _build_knn_edges(positions: np.ndarray, k: int = 6) -> Tensor:
    """构建 k-NN 图的边索引。"""
    n = len(positions)
    edges = [[], []]

    for i in range(n):
        dists = np.sqrt(np.sum((positions - positions[i]) ** 2, axis=1))
        dists[i] = float("inf")
        neighbors = np.argsort(dists)[:k]
        for j in neighbors:
            edges[0].append(i)
            edges[1].append(j)

    return torch.tensor(edges, dtype=torch.long)


def train_gat(
    graphs: list[Data],
    num_depots: int = 3,
    hidden_channels: int = 64,
    heads: int = 8,
    epochs: int = 200,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    batch_size: int = 32,
    patience: int = 20,
    save_path: Optional[str | Path] = None,
) -> GATCluster:
    """训练 GAT 聚类模型。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    in_channels = graphs[0].x.shape[1]
    model = GATCluster(
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        heads=heads,
        num_depots=num_depots,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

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

        for i in range(0, len(train_data), batch_size):
            batch = train_data[i : i + batch_size]
            optimizer.zero_grad()

            loss = torch.tensor(0.0, device=device)
            for data in batch:
                data = data.to(device)
                out = model(data.x, data.edge_index)
                loss = loss + F.cross_entropy(out, data.y)

            loss = loss / len(batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            num_batches += 1

        # 验证
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for data in val_data:
                data = data.to(device)
                out = model(data.x, data.edge_index)
                val_loss += F.cross_entropy(out, data.y).item()
                pred = out.argmax(dim=1)
                correct += (pred == data.y).sum().item()
                total += data.y.size(0)

        val_loss /= max(len(val_data), 1)
        val_acc = correct / max(total, 1)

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


def predict_clusters(
    model: GATCluster,
    instance: ProblemInstance,
) -> list[str]:
    """用训练好的 GAT 模型预测顾客→站点分配。

    Returns:
        每个顾客对应的 depot_id 列表
    """
    model.eval()
    device = next(model.parameters()).device

    # 构建图（无标签）
    dummy_labels = [0] * instance.num_customers
    data = _build_graph_data(instance, dummy_labels).to(device)

    with torch.no_grad():
        out = model(data.x, data.edge_index)
        pred = out.argmax(dim=1).cpu().tolist()

    depot_ids = [instance.depots[i].depot_id for i in pred]
    return depot_ids


def apply_clustering(
    instance: ProblemInstance,
    assignments: list[str],
) -> ProblemInstance:
    """根据聚类结果重新组织问题实例。

    将顾客按分配结果分组，每组只保留对应站点的无人机。
    """
    depot_id_set = set(assignments)
    new_drones = []
    for depot_id in depot_id_set:
        depot_drones = instance.get_drones_for_depot(depot_id)
        new_drones.extend(depot_drones)

    return ProblemInstance(
        depots=instance.depots,
        customers=instance.customers,
        drones=new_drones,
    )
