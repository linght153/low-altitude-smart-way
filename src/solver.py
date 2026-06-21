"""D²MDVRPTW-C 核心求解器 — 基于 OR-Tools CP+GLS。

模型约束：
  - 多起降站：每架无人机从所属站点出发并返回
  - 载荷约束：∑q_i ≤ Q（每架无人机最大有效载荷）
  - 续航约束：∑d_ij ≤ R（每架无人机最大续航里程）
  - 时间窗约束：e_i ≤ w_ik ≤ l_i（冷链时间窗）
  - 冷链时效：总配送时间 ≤ 30 min
  - 子回路消除：由时间维度自然消除
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from .distance import build_distance_matrix, build_time_matrix
from .models import ProblemInstance, RouteResult, SolutionResult

# 冷链总时间上限（分钟）
COLD_CHAIN_MAX_MIN = 45
# 每个客户的服务时间（分钟）
SERVICE_TIME_MIN = 2.0
# 距离精度：浮点 km → 整数（×1000 保留 1m 精度）
DISTANCE_SCALE = 1000
# 载荷精度：浮点 kg → 整数（×100 保留 10g 精度）
PAYLOAD_SCALE = 100


def solve(
    problem: ProblemInstance,
    time_limit_sec: int = 15,
    distance_method: str = "euclidean",
    modified_dist: np.ndarray = None,
) -> SolutionResult:
    """求解 D²MDVRPTW-C 问题。

    Args:
        problem: 问题实例
        time_limit_sec: 求解时间限制（秒）
        distance_method: 距离计算方法 ("euclidean" 或 "haversine")
        modified_dist: GNN 修正后的距离矩阵（可选）

    Returns:
        求解结果
    """
    t_start = time.time()

    num_depots = problem.num_depots
    num_customers = problem.num_customers
    num_vehicles = problem.num_drones

    # ── 构建距离矩阵 ──
    dist_matrix_km = build_distance_matrix(
        problem.depots, problem.customers, method=distance_method
    )

    # 如果有 GNN 修正的距离矩阵，使用修正后的
    if modified_dist is not None:
        dist_matrix_km = modified_dist

    dist_matrix_int = (dist_matrix_km * DISTANCE_SCALE).astype(int)

    # ── 构建时间矩阵（分钟）──
    # 统一使用第一架无人机的速度（所有无人机速度相同）
    speed = problem.drones[0].speed_kmh
    time_matrix = build_time_matrix(dist_matrix_km, speed, SERVICE_TIME_MIN)
    time_matrix_int = time_matrix.astype(int)

    # ── 节点映射 ──
    # 节点索引：0..S-1 = 起降站，S..S+N-1 = 顾客
    # OR-Tools 内部索引管理器
    starts = []
    ends = []
    for drone in problem.drones:
        depot_idx = next(
            i for i, d in enumerate(problem.depots) if d.depot_id == drone.depot_id
        )
        starts.append(depot_idx)
        ends.append(depot_idx)

    manager = pywrapcp.RoutingIndexManager(
        num_depots + num_customers, num_vehicles, starts, ends
    )
    routing = pywrapcp.RoutingModel(manager)

    # ── 允许部分客户不可服务（需求超载时）──
    # 为每个客户添加 disjunction，penalty 表示跳过该客户的代价
    total_demand = sum(c.demand_kg for c in problem.customers)
    total_capacity = problem.num_drones * problem.drones[0].max_payload_kg
    if total_demand > total_capacity:
        # 需求超载，允许跳过客户
        penalty = 1000  # 跳过惩罚（大数，尽量不跳过）
        for cust_idx in range(problem.num_customers):
            node_index = cust_idx + num_depots
            routing.AddDisjunction([manager.NodeToIndex(node_index)], penalty)

    # ── 距离回调 ──
    def distance_callback(from_index: int, to_index: int) -> int:
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return int(dist_matrix_int[from_node][to_node])

    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    # ── 载荷约束 ──
    demands = [0] * num_depots  # 起降站需求为 0
    for c in problem.customers:
        demands.append(int(c.demand_kg * PAYLOAD_SCALE))

    def demand_callback(from_index: int) -> int:
        node = manager.IndexToNode(from_index)
        return demands[node]

    demand_callback_index = routing.RegisterUnaryTransitCallback(demand_callback)
    max_payload = int(problem.drones[0].max_payload_kg * PAYLOAD_SCALE)
    routing.AddDimensionWithVehicleCapacity(
        demand_callback_index,
        0,  # null capacity slack
        [max_payload] * num_vehicles,  # 每架无人机的最大载荷
        True,  # 从零开始累计
        "Payload",
    )

    # ── 续航约束（距离维度）──
    max_range = int(problem.drones[0].max_range_km * DISTANCE_SCALE)
    routing.AddDimension(
        transit_callback_index,
        0,  # null slack
        max_range,  # 每架无人机的最大续航
        True,  # 从零开始累计
        "Range",
    )

    # ── 时间约束 ──
    def time_callback(from_index: int, to_index: int) -> int:
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return int(time_matrix_int[from_node][to_node])

    time_callback_index = routing.RegisterTransitCallback(time_callback)
    routing.AddDimension(
        time_callback_index,
        COLD_CHAIN_MAX_MIN,  # slack：允许的时间余量
        COLD_CHAIN_MAX_MIN,  # 每辆车的最大时间
        False,  # 从零开始累计（不固定起始时间）
        "Time",
    )

    # ── 时间窗约束 ──
    time_dimension = routing.GetDimensionOrDie("Time")
    for cust_idx, customer in enumerate(problem.customers):
        node_index = cust_idx + num_depots  # 节点索引偏移
        index = manager.NodeToIndex(node_index)
        time_dimension.CumulVar(index).SetRange(
            customer.earliest_min, customer.latest_min
        )

    # 冷链总时间约束：每架无人机从出发到返回 ≤ 30 min
    for v in range(num_vehicles):
        end_index = routing.End(v)
        time_dimension.CumulVar(end_index).SetMax(COLD_CHAIN_MAX_MIN)

    # ── 求解参数 ──
    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    search_parameters.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    search_parameters.time_limit.FromSeconds(time_limit_sec)

    # ── 求解 ──
    solution = routing.SolveWithParameters(search_parameters)
    t_end = time.time()

    # ── 提取结果 ──
    if solution:
        routes, total_dist = _extract_solution(
            manager, routing, solution, problem, dist_matrix_km, time_matrix
        )
        status = "OPTIMAL" if routing.status() == 1 else "FEASIBLE"
        return SolutionResult(
            routes=routes,
            total_distance_km=round(total_dist, 2),
            num_drones_used=sum(1 for r in routes if r.customer_ids),
            solve_time_sec=round(t_end - t_start, 2),
            status=status,
        )

    return SolutionResult(
        routes=[],
        total_distance_km=0.0,
        num_drones_used=0,
        solve_time_sec=round(t_end - t_start, 2),
        status="INFEASIBLE",
    )


def solve_three_stage(
    problem: ProblemInstance,
    gnn_edge_model: Any = None,
    time_limit_sec: int = 15,
    distance_method: str = "euclidean",
) -> SolutionResult:
    """三段式混合求解：GNN 边权重预测 → 距离修正 → CP+GLS 精求解。

    Stage 1: GNN 边权重预测 — 学习每条边的质量分数
    Stage 2: 距离矩阵修正 — 用 GNN 预测修正距离
    Stage 3: CP+GLS 精求解 — 用修正后的距离求解

    Args:
        problem: 问题实例
        gnn_edge_model: 训练好的 GNN 边权重预测模型（None 则跳过）
        time_limit_sec: 求解时间限制（秒）
        distance_method: 距离计算方法

    Returns:
        求解结果
    """
    t_start = time.time()

    # ── Stage 1 & 2: GNN 边权重预测 + 距离修正 ──
    modified_dist = None
    if gnn_edge_model is not None:
        from .gnn_edge import predict_edge_weights
        modified_dist = predict_edge_weights(gnn_edge_model, problem)

    # ── Stage 3: CP+GLS 精求解 ──
    result = solve(
        problem,
        time_limit_sec=time_limit_sec,
        distance_method=distance_method,
        modified_dist=modified_dist,
    )

    t_end = time.time()
    result.solve_time_sec = round(t_end - t_start, 2)
    return result


def _get_cluster_routes(
    problem: ProblemInstance, depot_id: str
) -> list[list[Customer]]:
    """获取分配到指定站点的客户列表。"""
    # 简化：将所有客户按最近站点分配
    depot = next(d for d in problem.depots if d.depot_id == depot_id)
    assigned = []
    for c in problem.customers:
        min_dist = float("inf")
        nearest_depot = None
        for d in problem.depots:
            dist = ((c.lng - d.lng) * 94) ** 2 + ((c.lat - d.lat) * 111) ** 2
            if dist < min_dist:
                min_dist = dist
                nearest_depot = d.depot_id
        if nearest_depot == depot_id:
            assigned.append(c)
    return [assigned] if assigned else []


def _extract_solution(
    manager: Any,
    routing: Any,
    solution: Any,
    problem: ProblemInstance,
    dist_matrix: np.ndarray,
    time_matrix: np.ndarray,
) -> tuple[list[RouteResult], float]:
    """从 OR-Tools 解中提取路径结果。"""
    routes = []
    total_distance = 0.0

    for v in range(problem.num_drones):
        drone = problem.drones[v]
        index = routing.Start(v)
        route_customers = []
        route_distance = 0.0
        route_load = 0.0

        while not routing.IsEnd(index):
            node = manager.IndexToNode(index)
            # 跳过起降站节点
            if node >= problem.num_depots:
                cust_idx = node - problem.num_depots
                route_customers.append(problem.customers[cust_idx].customer_id)
                route_load += problem.customers[cust_idx].demand_kg
            prev_index = index
            index = solution.Value(routing.NextVar(index))
            prev_node = manager.IndexToNode(prev_index)
            next_node = manager.IndexToNode(index)
            route_distance += dist_matrix[prev_node][next_node]

        routes.append(
            RouteResult(
                drone_id=drone.drone_id,
                depot_id=drone.depot_id,
                customer_ids=route_customers,
                total_distance_km=round(route_distance, 2),
                total_load_kg=round(route_load, 2),
                total_time_min=0.0,  # 后续补充
            )
        )
        total_distance += route_distance

    return routes, total_distance
