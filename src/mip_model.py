"""D²MDVRPTW-C 显式 MIP 建模 — PuLP 实现。

完整写出申报书 3.3 节的数学模型，包括：
  - 目标函数：min ∑∑∑ d_ij * x_ijk
  - 顾客服务唯一性
  - 起降约束（路径闭合）
  - 流量守恒
  - 载荷约束
  - 续航约束
  - 时间窗约束
  - 子回路消除（MTZ 线性化）
  - 冷链时效约束

与 solver.py（OR-Tools Routing 高层 API）对比，本文件显式建模每个变量和约束。
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import pulp
import numpy as np

from .distance import build_distance_matrix, build_time_matrix
from .models import ProblemInstance, RouteResult, SolutionResult

# 常量
COLD_CHAIN_MAX_MIN = 30
SERVICE_TIME_MIN = 2.0
BIG_M = 1000  # MTZ 子回路消除的大 M


@dataclass
class MIPResult:
    """MIP 求解结果（包含详细变量值）。"""
    solution: SolutionResult
    x_vars: dict  # x[i,j,k] 的值
    w_vars: dict  # w[i,k] 的值
    status: int  # PuLP 状态码


def build_and_solve(
    problem: ProblemInstance,
    time_limit_sec: int = 60,
    solver_name: str = "CBC",
    gap_rel: float = 0.05,
    distance_method: str = "euclidean",
) -> MIPResult:
    """构建并求解 D²MDVRPTW-C MIP 模型。

    Args:
        problem: 问题实例
        time_limit_sec: 求解时间限制（秒）
        solver_name: 求解器名称（"CBC" 或 "GLPK"）
        gap_rel: 允许的相对间隙（0.05 = 5%）
        distance_method: 距离计算方法

    Returns:
        MIPResult 包含求解结果和变量值
    """
    t_start = time.time()

    S = problem.num_depots
    N = problem.num_customers
    K = problem.num_drones
    V = S + N  # 总节点数

    # ── 参数准备 ──
    dist_km = build_distance_matrix(problem.depots, problem.customers, distance_method)
    speed = problem.drones[0].speed_kmh
    time_min = build_time_matrix(dist_km, speed, SERVICE_TIME_MIN)

    # 节点索引映射
    # 0..S-1 = 起降站, S..S+N-1 = 顾客
    depot_of = {}  # drone_id → depot_index
    for k, drone in enumerate(problem.drones):
        depot_idx = next(i for i, d in enumerate(problem.depots) if d.depot_id == drone.depot_id)
        depot_of[k] = depot_idx

    demands = [0.0] * S + [c.demand_kg for c in problem.customers]
    e = [0] * S + [c.earliest_min for c in problem.customers]  # 时间窗下界
    l = [COLD_CHAIN_MAX_MIN] * S + [c.latest_min for c in problem.customers]  # 时间窗上界

    Q = problem.drones[0].max_payload_kg
    R = problem.drones[0].max_range_km

    # ── PuLP 模型 ──
    model = pulp.LpProblem("D2MDVRPTW_C", pulp.LpMinimize)

    # ── 决策变量 ──
    # x[i,j,k] = 1 当无人机 k 从节点 i 直接飞往节点 j
    x = {}
    for k in range(K):
        for i in range(V):
            for j in range(V):
                if i != j:
                    x[i, j, k] = pulp.LpVariable(
                        f"x_{i}_{j}_{k}", cat=pulp.LpBinary
                    )

    # w[i,k] = 无人机 k 在节点 i 的开始服务时刻
    w = {}
    for k in range(K):
        for i in range(V):
            w[i, k] = pulp.LpVariable(
                f"w_{i}_{k}", lowBound=0, upBound=COLD_CHAIN_MAX_MIN, cat=pulp.LpContinuous
            )

    # ── 目标函数 (1)：最小化总飞行距离 ──
    model += pulp.lpSum(
        dist_km[i][j] * x[i, j, k]
        for k in range(K)
        for i in range(V)
        for j in range(V)
        if i != j
    ), "TotalDistance"

    # ── 约束 (2)：顾客服务唯一性 ──
    # 每个顾客恰好被一架无人机服务一次
    for j in range(S, V):
        model += (
            pulp.lpSum(
                x[i, j, k]
                for k in range(K)
                for i in range(V)
                if i != j
            ) == 1,
            f"CustomerServed_{j}",
        )

    # ── 约束 (3)：起降约束（路径闭合）──
    # 无人机 k 从其所属站点出发
    for k in range(K):
        d = depot_of[k]
        # 从 depot 出发：∑_j x[d,j,k] ≤ 1（可以不出发）
        model += (
            pulp.lpSum(x[d, j, k] for j in range(V) if j != d) <= 1,
            f"Depart_{k}",
        )
        # 返回 depot：∑_i x[i,d,k] = ∑_j x[d,j,k]
        model += (
            pulp.lpSum(x[i, d, k] for i in range(V) if i != d)
            == pulp.lpSum(x[d, j, k] for j in range(V) if j != d),
            f"Return_{k}",
        )

    # ── 约束 (4)：流量守恒 ──
    # 进入节点 j 的边数 = 离开节点 j 的边数
    for k in range(K):
        for j in range(S, V):  # 仅对顾客节点
            model += (
                pulp.lpSum(x[i, j, k] for i in range(V) if i != j)
                == pulp.lpSum(x[j, i, k] for i in range(V) if i != j),
                f"Flow_{j}_{k}",
            )

    # ── 约束 (5)：载荷约束 ──
    # 无人机 k 的总载荷 ≤ Q
    for k in range(K):
        model += (
            pulp.lpSum(
                demands[j] * pulp.lpSum(x[i, j, k] for i in range(V) if i != j)
                for j in range(S, V)
            )
            <= Q,
            f"Payload_{k}",
        )

    # ── 约束 (6)：续航约束 ──
    # 无人机 k 的总飞行距离 ≤ R
    for k in range(K):
        model += (
            pulp.lpSum(
                dist_km[i][j] * x[i, j, k]
                for i in range(V)
                for j in range(V)
                if i != j
            )
            <= R,
            f"Range_{k}",
        )

    # ── 约束 (7)：时间窗约束 ──
    # e_i ≤ w[i,k] ≤ l_i
    for k in range(K):
        for i in range(V):
            model += (w[i, k] >= e[i], f"TW_Lower_{i}_{k}")
            model += (w[i, k] <= l[i], f"TW_Upper_{i}_{k}")

    # ── 约束 (8)：子回路消除（MTZ 线性化）+ 时序连续性 ──
    # w[i,k] + s_i + t[i,j] - M*(1 - x[i,j,k]) ≤ w[j,k]
    for k in range(K):
        for i in range(V):
            for j in range(S, V):  # 仅对顾客节点
                if i != j:
                    model += (
                        w[i, k] + SERVICE_TIME_MIN + time_min[i][j]
                        - BIG_M * (1 - x[i, j, k])
                        <= w[j, k],
                        f"MTZ_{i}_{j}_{k}",
                    )

    # ── 约束 (9)：冷链时效 ──
    # 每架无人机从出发到返回 ≤ 30 min
    for k in range(K):
        d = depot_of[k]
        # w[d,k] 是出发时间，需要约束返回时间 ≤ 30
        # 返回时间 = 出发时间 + 路径总时间
        # 简化：约束每个客户的服务完成时间 ≤ 出发时间 + 30
        for j in range(S, V):
            if j != d:
                # 如果 x[d,j,k] = 1（从 depot 出发到 j），则 w[j,k] ≤ w[d,k] + 30
                model += (
                    w[j, k] <= w[d, k] + COLD_CHAIN_MAX_MIN + BIG_M * (1 - x[d, j, k]),
                    f"ColdChain_{j}_{k}",
                )

    # ── 对称性破缺：同站点无人机有序分配 ──
    # 同一站点的无人机按编号顺序使用（D0 在 D1 之前出发）
    depot_drones: dict[int, list[int]] = {}
    for k, drone in enumerate(problem.drones):
        d = depot_of[k]
        depot_drones.setdefault(d, []).append(k)

    for d, drones_list in depot_drones.items():
        for idx in range(len(drones_list) - 1):
            k1, k2 = drones_list[idx], drones_list[idx + 1]
            # k1 的出发时间 ≤ k2 的出发时间
            model += (w[d, k1] <= w[d, k2], f"SymDepot_{d}_{k1}_{k2}")

    # ── 求解 ──
    solver = pulp.PULP_CBC_CMD(
        timeLimit=time_limit_sec,
        gapRel=gap_rel,
        msg=0,
    )
    model.solve(solver)

    t_end = time.time()

    # ── 提取结果 ──
    status_str = pulp.LpStatus.get(model.status, "UNKNOWN")

    if model.status in (pulp.LpStatusOptimal, 0):  # 0 = Not Solved (may have feasible solution)
        try:
            routes = _extract_routes(problem, x, w, depot_of, dist_km)
        except Exception:
            routes = []
        total_dist = sum(r.total_distance_km for r in routes)
        sol = SolutionResult(
            routes=routes,
            total_distance_km=round(total_dist, 2),
            num_drones_used=sum(1 for r in routes if r.customer_ids),
            solve_time_sec=round(t_end - t_start, 2),
            status=status_str,
        )
    else:
        sol = SolutionResult(
            routes=[],
            total_distance_km=0.0,
            num_drones_used=0,
            solve_time_sec=round(t_end - t_start, 2),
            status=status_str,
        )

    # 收集变量值
    x_vals = {(i, j, k): pulp.value(x[i, j, k]) for (i, j, k) in x}
    w_vals = {(i, k): pulp.value(w[i, k]) for (i, k) in w}

    return MIPResult(solution=sol, x_vars=x_vals, w_vars=w_vals, status=model.status)


def _extract_routes(
    problem: ProblemInstance,
    x: dict,
    w: dict,
    depot_of: dict,
    dist_km: np.ndarray,
) -> list[RouteResult]:
    """从 MIP 变量值中提取路径。"""
    S = problem.num_depots
    V = S + problem.num_customers
    routes = []

    for k in range(problem.num_drones):
        drone = problem.drones[k]
        d = depot_of[k]

        # 构建路径：从 depot 出发，沿着 x=1 的边走
        route_customers = []
        current = d
        visited = set()
        route_dist = 0.0
        route_load = 0.0

        while True:
            next_node = None
            for j in range(V):
                if j != current and pulp.value(x.get((current, j, k), 0)) > 0.5:
                    next_node = j
                    break

            if next_node is None or next_node == d:
                # 返回 depot
                if next_node is not None:
                    route_dist += dist_km[current][d]
                break

            route_dist += dist_km[current][next_node]
            if next_node >= S:
                cust_idx = next_node - S
                route_customers.append(problem.customers[cust_idx].customer_id)
                route_load += problem.customers[cust_idx].demand_kg

            visited.add(next_node)
            current = next_node

            if len(visited) > V:
                break  # 防止死循环

        routes.append(
            RouteResult(
                drone_id=drone.drone_id,
                depot_id=drone.depot_id,
                customer_ids=route_customers,
                total_distance_km=round(route_dist, 2),
                total_load_kg=round(route_load, 2),
                total_time_min=round(pulp.value(w.get((d, k), 0) or 0), 2),
            )
        )

    return routes


def print_formulation_summary(problem: ProblemInstance) -> None:
    """打印 MIP 模型的规模摘要。"""
    S = problem.num_depots
    N = problem.num_customers
    K = problem.num_drones
    V = S + N

    num_x = K * V * (V - 1)  # 二进制变量
    num_w = K * V  # 连续变量
    num_constraints = (
        N  # 顾客唯一性
        + K * 2  # 起降约束（出发 + 返回）
        + K * N  # 流量守恒
        + K  # 载荷约束
        + K  # 续航约束
        + K * V * 2  # 时间窗约束（上下界）
        + K * V * N  # MTZ 子回路消除
        + K * N  # 冷链时效
    )

    print(f"MIP Model Summary:")
    print(f"  Depots (S):    {S}")
    print(f"  Customers (N): {N}")
    print(f"  Drones (K):    {K}")
    print(f"  Nodes (V):     {V}")
    print(f"  Binary vars:   {num_x}")
    print(f"  Continuous:    {num_w}")
    print(f"  Constraints:   ~{num_constraints}")
