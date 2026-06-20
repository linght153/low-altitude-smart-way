"""距离矩阵计算。

当前使用欧氏距离（经纬度 → 公里），后续可替换为高德地图 API 真实路网距离。
"""

import math

import numpy as np

from .models import Customer, Depot


# 合肥地区：1度经度 ≈ 94km，1度纬度 ≈ 111km
KM_PER_DEG_LNG = 94.0
KM_PER_DEG_LAT = 111.0


def haversine_km(lng1: float, lat1: float, lng2: float, lat2: float) -> float:
    """Haversine 公式计算两点间球面距离（km）。"""
    R = 6371.0
    lat1_r, lat2_r = math.radians(lat1), math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlng = math.radians(lng2 - lng1)
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1_r) * math.cos(lat2_r) * math.sin(dlng / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def euclidean_km(lng1: float, lat1: float, lng2: float, lat2: float) -> float:
    """欧氏距离近似（km），适用于小范围区域。"""
    dx = (lng2 - lng1) * KM_PER_DEG_LNG
    dy = (lat2 - lat1) * KM_PER_DEG_LAT
    return math.sqrt(dx * dx + dy * dy)


def build_distance_matrix(
    depots: list[Depot],
    customers: list[Customer],
    method: str = "euclidean",
) -> np.ndarray:
    """构建 (S+N) × (S+N) 距离矩阵（km）。

    节点顺序：[depot_0, ..., depot_{S-1}, customer_0, ..., customer_{N-1}]

    Args:
        depots: 起降站列表
        customers: 顾客列表
        method: "euclidean" 或 "haversine"

    Returns:
        距离矩阵，单位 km
    """
    dist_fn = euclidean_km if method == "euclidean" else haversine_km

    nodes = [(d.lng, d.lat) for d in depots] + [(c.lng, c.lat) for c in customers]
    n = len(nodes)
    matrix = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        for j in range(n):
            if i != j:
                matrix[i][j] = dist_fn(
                    nodes[i][0], nodes[i][1],
                    nodes[j][0], nodes[j][1],
                )

    return matrix


def build_time_matrix(
    distance_matrix: np.ndarray,
    speed_kmh: float,
    service_time_min: float = 2.0,
) -> np.ndarray:
    """构建时间矩阵（分钟）。

    时间 = 飞行时间 + 到达后的服务时间。

    Args:
        distance_matrix: 距离矩阵（km）
        speed_kmh: 巡航速度（km/h）
        service_time_min: 每个客户的服务时间（min）

    Returns:
        时间矩阵，单位 min
    """
    flight_time = (distance_matrix / speed_kmh) * 60.0  # 转换为分钟
    n = distance_matrix.shape[0]
    service = np.full((n, n), service_time_min)
    np.fill_diagonal(service, 0)
    return flight_time + service
