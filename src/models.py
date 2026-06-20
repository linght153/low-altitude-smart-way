"""数据模型定义 - D²MDVRPTW-C 问题实体。"""

from dataclasses import dataclass


@dataclass
class Depot:
    """起降站。"""
    depot_id: str
    name: str
    lng: float
    lat: float


@dataclass
class Customer:
    """顾客节点。"""
    customer_id: str
    lng: float
    lat: float
    demand_kg: float
    earliest_min: int
    latest_min: int


@dataclass
class Drone:
    """无人机。"""
    drone_id: str
    depot_id: str
    max_payload_kg: float
    max_range_km: float
    speed_kmh: float


@dataclass
class ProblemInstance:
    """D²MDVRPTW-C 问题实例。"""
    depots: list[Depot]
    customers: list[Customer]
    drones: list[Drone]

    @property
    def num_depots(self) -> int:
        return len(self.depots)

    @property
    def num_customers(self) -> int:
        return len(self.customers)

    @property
    def num_drones(self) -> int:
        return len(self.drones)

    def get_drones_for_depot(self, depot_id: str) -> list[Drone]:
        return [d for d in self.drones if d.depot_id == depot_id]


@dataclass
class RouteResult:
    """单条路径求解结果。"""
    drone_id: str
    depot_id: str
    customer_ids: list[str]
    total_distance_km: float
    total_load_kg: float
    total_time_min: float


@dataclass
class SolutionResult:
    """完整求解结果。"""
    routes: list[RouteResult]
    total_distance_km: float
    num_drones_used: int
    solve_time_sec: float
    status: str

    @property
    def unused_drones(self) -> int:
        return sum(1 for r in self.routes if len(r.customer_ids) == 0)
