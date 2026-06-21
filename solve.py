"""CLI entry - D2MDVRPTW-C solver.

Usage:
    python solve.py solve
    python solve.py solve --three-stage --gnn-model models/gat_edge.pt
    python solve.py train-gnn --samples 300 --epochs 60
"""

import argparse
import sys
from pathlib import Path

from src.data_loader import load_problem
from src.solver import solve, solve_three_stage


def cmd_solve(args: None) -> None:
    """Run solver."""
    print("=" * 60)
    print("  D2MDVRPTW-C Solver")
    print("=" * 60)
    print()

    try:
        problem = load_problem(args.depots, args.customers, args.drones)
    except Exception as e:
        print(f"Data loading failed: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Depots:    {problem.num_depots}")
    print(f"Customers: {problem.num_customers}")
    print(f"Drones:    {problem.num_drones}")
    print()

    if args.three_stage:
        print("Mode: GNN + CP+GLS")
        gnn_model = None

        if args.gnn_model:
            import torch
            from src.gnn_edge import GATEdgePredictor
            gnn_model = GATEdgePredictor(in_channels=6)
            gnn_model.load_state_dict(torch.load(args.gnn_model, weights_only=True))
            gnn_model.eval()
            print(f"  GNN model: {args.gnn_model}")

        result = solve_three_stage(
            problem,
            gnn_edge_model=gnn_model,
            time_limit_sec=args.time_limit,
        )
    else:
        print("Mode: CP+GLS only")
        result = solve(problem, time_limit_sec=args.time_limit)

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


def cmd_train_gnn(args: None) -> None:
    """Train GNN edge predictor model."""
    print("=" * 60)
    print("  Training GNN Edge Predictor (GAT)")
    print("=" * 60)
    print()

    from src.gnn_edge import generate_training_data, train_edge_predictor

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    data_path = save_dir / "gnn_edge_data.pt"

    print(f"[1/2] Generating {args.samples} training samples...")
    if data_path.exists():
        import torch
        graphs = torch.load(data_path, weights_only=False)
        print(f"  Loaded existing data: {len(graphs)} samples")
    else:
        graphs = generate_training_data(
            num_samples=args.samples,
            save_path=data_path,
        )

    print()
    print(f"[2/2] Training GAT (epochs={args.epochs})...")
    model = train_edge_predictor(
        graphs,
        epochs=args.epochs,
        save_path=save_dir / "gat_edge.pt",
    )

    print()
    print(f"Done. Model saved to {save_dir / 'gat_edge.pt'}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="D2MDVRPTW-C Drone Delivery Solver"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # solve
    p_solve = subparsers.add_parser("solve", help="Run solver")
    p_solve.add_argument("--depots", default="data/sample_depots.csv")
    p_solve.add_argument("--customers", default="data/sample_customers.csv")
    p_solve.add_argument("--drones", default="data/sample_drones.csv")
    p_solve.add_argument("--time-limit", type=int, default=15)
    p_solve.add_argument("--three-stage", action="store_true", help="Use GNN + CP+GLS")
    p_solve.add_argument("--gnn-model", type=str, help="GNN edge predictor model path")
    p_solve.set_defaults(func=cmd_solve)

    # train-gnn
    p_gnn = subparsers.add_parser("train-gnn", help="Train GNN edge predictor")
    p_gnn.add_argument("--samples", type=int, default=300, help="Training samples")
    p_gnn.add_argument("--epochs", type=int, default=60, help="Training epochs")
    p_gnn.add_argument("--save-dir", default="models", help="Save directory")
    p_gnn.set_defaults(func=cmd_train_gnn)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
