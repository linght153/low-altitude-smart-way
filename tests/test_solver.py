"""基础测试 - 验证求解器核心功能。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_loader import load_problem
from src.solver import solve


def test_basic_solve():
    """测试基础求解流程。"""
    problem = load_problem(
        "data/sample_depots.csv",
        "data/sample_customers.csv",
        "data/sample_drones.csv",
    )
    result = solve(problem, time_limit_sec=15)

    assert result.status in ("OPTIMAL", "FEASIBLE"), f"Status: {result.status}"
    assert result.total_distance_km > 0, "Distance should be positive"
    assert result.num_drones_used > 0, "At least one drone should be used"

    # 检查约束
    for route in result.routes:
        if route.customer_ids:
            assert route.total_load_kg <= 8.0, f"{route.drone_id} overloaded: {route.total_load_kg}kg"
            assert route.total_distance_km <= 25.0, f"{route.drone_id} over range: {route.total_distance_km}km"


def test_data_loader():
    """测试数据加载。"""
    problem = load_problem(
        "data/sample_depots.csv",
        "data/sample_customers.csv",
        "data/sample_drones.csv",
    )
    assert problem.num_depots == 3
    assert problem.num_customers == 20
    assert problem.num_drones == 9


if __name__ == "__main__":
    test_data_loader()
    print("test_data_loader: PASSED")
    test_basic_solve()
    print("test_basic_solve: PASSED")
    print("All tests passed!")
