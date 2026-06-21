"""Benchmark 实验 — 对比三种方法的求解质量。

方法：
  1. Greedy 贪心基线（最近邻 + 容量截断）
  2. OR-Tools CP+GLS
  3. GNN 聚类 + CP+GLS

输出：
  - 对比表格
  - 可视化图片
"""

import sys
import time
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import Customer, Depot, Drone, ProblemInstance, RouteResult, SolutionResult
from src.data_loader import load_problem
from src.distance import build_distance_matrix, build_time_matrix
from src.solver import solve


# ── Greedy Baseline ──

def greedy_solve(problem: ProblemInstance) -> SolutionResult:
    """贪心最近邻求解：按容量截断的最近邻启发式。"""
    t_start = time.time()
    dist_matrix = build_distance_matrix(problem.depots, problem.customers)
    routes = []
    total_dist = 0.0

    # 全局已访问客户集合
    global_visited = set()

    for drone in problem.drones:
        depot = next(d for d in problem.depots if d.depot_id == drone.depot_id)
        depot_idx = problem.depots.index(depot)

        current = depot_idx
        load = 0.0
        dist = 0.0
        route_customers = []

        while True:
            # 找最近的未访问客户
            best_j = None
            best_d = float("inf")
            for j in range(problem.num_depots, problem.num_depots + problem.num_customers):
                cust_idx = j - problem.num_depots
                cid = problem.customers[cust_idx].customer_id
                if cid in global_visited:
                    continue
                # 检查载荷
                if load + problem.customers[cust_idx].demand_kg > drone.max_payload_kg:
                    continue
                # 检查续航（往返距离）
                round_dist = dist + dist_matrix[current][j] + dist_matrix[j][depot_idx]
                if round_dist > drone.max_range_km:
                    continue
                if dist_matrix[current][j] < best_d:
                    best_d = dist_matrix[current][j]
                    best_j = j

            if best_j is None:
                break

            cust_idx = best_j - problem.num_depots
            cid = problem.customers[cust_idx].customer_id
            load += problem.customers[cust_idx].demand_kg
            dist += dist_matrix[current][best_j]
            current = best_j
            route_customers.append(cid)
            global_visited.add(cid)

        dist += dist_matrix[current][depot_idx]
        routes.append(RouteResult(
            drone_id=drone.drone_id,
            depot_id=drone.depot_id,
            customer_ids=route_customers,
            total_distance_km=round(dist, 2),
            total_load_kg=round(load, 2),
            total_time_min=0.0,
        ))
        total_dist += dist

    t_end = time.time()
    return SolutionResult(
        routes=routes,
        total_distance_km=round(total_dist, 2),
        num_drones_used=sum(1 for r in routes if r.customer_ids),
        solve_time_sec=round(t_end - t_start, 2),
        status="HEURISTIC",
    )


# ── Run Benchmark ──

def run_benchmark(
    depots_csv: str,
    customers_csv: str,
    drones_csv: str,
) -> dict:
    """运行三种方法的对比实验。"""
    print("=" * 70)
    print("  Benchmark: Greedy vs CP+GLS vs GNN+CP+GLS")
    print("=" * 70)
    print()

    problem = load_problem(depots_csv, customers_csv, drones_csv)
    print(f"Instance: {problem.num_depots} depots x {problem.num_customers} customers x {problem.num_drones} drones")
    print()

    results = {}

    # 1. Greedy
    print("[1/3] Greedy baseline...")
    greedy = greedy_solve(problem)
    results["Greedy"] = greedy
    print(f"  Distance: {greedy.total_distance_km}km | Drones: {greedy.num_drones_used} | Time: {greedy.solve_time_sec}s")

    # 2. OR-Tools CP+GLS
    print("[2/3] OR-Tools CP+GLS...")
    ortools = solve(problem, time_limit_sec=30)
    results["CP+GLS"] = ortools
    print(f"  Distance: {ortools.total_distance_km}km | Drones: {ortools.num_drones_used} | Time: {ortools.solve_time_sec}s")

    # 3. GNN + CP+GLS
    print("[3/3] GNN + CP+GLS...")
    t_start = time.time()
    from src.gnn_cluster import generate_training_data, train_gat, predict_clusters, apply_clustering
    import torch

    # 训练 GNN
    print("  Training GNN (1000 samples, 30 epochs)...")
    graphs, instances = generate_training_data(num_samples=1000, num_customers_range=(15, 50))
    gnn_model = train_gat(graphs, epochs=30, patience=10)

    # 聚类
    assignments = predict_clusters(gnn_model, problem)
    print(f"  Cluster distribution: {dict(Counter(assignments))}")

    # 聚类后各站独立求解
    clustered_problem = apply_clustering(problem, assignments)
    gnn_result = solve(clustered_problem, time_limit_sec=30)
    t_gnn = time.time() - t_start

    results["GNN+CP+GLS"] = gnn_result
    print(f"  Distance: {gnn_result.total_distance_km}km | Drones: {gnn_result.num_drones_used} | Time: {gnn_result.solve_time_sec + t_gnn:.1f}s")

    # 对比表
    print()
    print("=" * 70)
    print("  Benchmark Results")
    print("=" * 70)
    print()
    print(f"{'Method':<15} {'Distance(km)':<15} {'Drones':<10} {'Time(s)':<10} {'Coverage':<10}")
    print("-" * 60)
    for name, r in results.items():
        coverage = sum(len(r2.customer_ids) for r2 in r.routes) / problem.num_customers * 100
        total_time = r.solve_time_sec + (t_gnn if "GNN" in name else 0)
        print(f"{name:<15} {r.total_distance_km:<15} {r.num_drones_used:<10} {total_time:<10.1f} {coverage:<10.0f}%")

    return {"problem": problem, "results": results}


if __name__ == "__main__":
    run_benchmark(
        depots_csv="data/sim_depots.csv",
        customers_csv="data/sim_customers.csv",
        drones_csv="data/sim_drones.csv",
    )
