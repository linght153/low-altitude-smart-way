"""CLI entry - D2MDVRPTW-C solver.

Usage:
    python solve.py
    python solve.py --depots data/sample_depots.csv --customers data/sample_customers.csv --drones data/sample_drones.csv
    python solve.py --time-limit 30
"""

import argparse
import sys
from pathlib import Path

from src.data_loader import load_problem
from src.solver import solve


def main() -> None:
    parser = argparse.ArgumentParser(
        description="D2MDVRPTW-C Drone Delivery Path Optimization Solver"
    )
    parser.add_argument(
        "--depots",
        type=str,
        default="data/sample_depots.csv",
        help="Depots CSV path",
    )
    parser.add_argument(
        "--customers",
        type=str,
        default="data/sample_customers.csv",
        help="Customers CSV path",
    )
    parser.add_argument(
        "--drones",
        type=str,
        default="data/sample_drones.csv",
        help="Drones CSV path",
    )
    parser.add_argument(
        "--time-limit",
        type=int,
        default=15,
        help="Solver time limit in seconds (default: 15)",
    )
    parser.add_argument(
        "--distance-method",
        type=str,
        default="euclidean",
        choices=["euclidean", "haversine"],
        help="Distance method (default: euclidean)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  D2MDVRPTW-C Drone Delivery Solver")
    print("=" * 60)
    print()

    try:
        problem = load_problem(args.depots, args.customers, args.drones)
    except Exception as e:
        print(f"Data loading failed: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Depots:   {problem.num_depots}")
    print(f"Customers: {problem.num_customers}")
    print(f"Drones:   {problem.num_drones}")
    print(f"Time limit: {args.time_limit}s")
    print()

    print("Solving...")
    result = solve(problem, time_limit_sec=args.time_limit, distance_method=args.distance_method)

    print()
    print("-" * 60)
    print(f"Status:   {result.status}")
    print(f"Solve time: {result.solve_time_sec}s")
    print(f"Drones used: {result.num_drones_used} / {problem.num_drones}")
    print(f"Total distance: {result.total_distance_km} km")
    print("-" * 60)
    print()

    for route in result.routes:
        if route.customer_ids:
            path = " -> ".join(
                [route.depot_id] + route.customer_ids + [route.depot_id]
            )
            print(f"  {route.drone_id}: {path}")
            print(f"    Distance: {route.total_distance_km} km | Load: {route.total_load_kg} kg")
        else:
            print(f"  {route.drone_id}: idle")

    print()

    active = [r for r in result.routes if r.customer_ids]
    if active:
        loads = [r.total_load_kg for r in active]
        dists = [r.total_distance_km for r in active]
        max_payload = problem.drones[0].max_payload_kg
        print("Statistics:")
        print(f"  Avg payload utilization: {sum(loads) / len(loads) / max_payload * 100:.1f}%")
        print(f"  Avg route distance:     {sum(dists) / len(dists):.2f} km")
        print(f"  Max route distance:     {max(dists):.2f} km")


if __name__ == "__main__":
    main()
