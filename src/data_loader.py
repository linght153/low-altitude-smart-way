"""CSV 数据加载与校验。"""

from pathlib import Path

import pandas as pd

from .models import Customer, Depot, Drone, ProblemInstance


def load_depots(path: str | Path) -> list[Depot]:
    """加载起降站数据。"""
    df = pd.read_csv(path)
    required = {"depot_id", "name", "lng", "lat"}
    _validate_columns(df, required, "depots")
    return [
        Depot(
            depot_id=row["depot_id"],
            name=row["name"],
            lng=float(row["lng"]),
            lat=float(row["lat"]),
        )
        for _, row in df.iterrows()
    ]


def load_customers(path: str | Path) -> list[Customer]:
    """加载顾客数据。"""
    df = pd.read_csv(path)
    required = {"customer_id", "lng", "lat", "demand_kg", "earliest_min", "latest_min"}
    _validate_columns(df, required, "customers")
    return [
        Customer(
            customer_id=row["customer_id"],
            lng=float(row["lng"]),
            lat=float(row["lat"]),
            demand_kg=float(row["demand_kg"]),
            earliest_min=int(row["earliest_min"]),
            latest_min=int(row["latest_min"]),
        )
        for _, row in df.iterrows()
    ]


def load_drones(path: str | Path) -> list[Drone]:
    """加载无人机数据。"""
    df = pd.read_csv(path)
    required = {"drone_id", "depot_id", "max_payload_kg", "max_range_km", "speed_kmh"}
    _validate_columns(df, required, "drones")
    return [
        Drone(
            drone_id=row["drone_id"],
            depot_id=row["depot_id"],
            max_payload_kg=float(row["max_payload_kg"]),
            max_range_km=float(row["max_range_km"]),
            speed_kmh=float(row["speed_kmh"]),
        )
        for _, row in df.iterrows()
    ]


def load_problem(
    depots_path: str | Path,
    customers_path: str | Path,
    drones_path: str | Path,
) -> ProblemInstance:
    """加载完整问题实例。"""
    depots = load_depots(depots_path)
    customers = load_customers(customers_path)
    drones = load_drones(drones_path)

    # 校验无人机的 depot_id 是否存在于起降站中
    depot_ids = {d.depot_id for d in depots}
    for drone in drones:
        if drone.depot_id not in depot_ids:
            raise ValueError(
                f"无人机 {drone.drone_id} 的起降站 {drone.depot_id} 不存在于 depots 数据中"
            )

    # 校验客户时间窗
    for c in customers:
        if c.earliest_min < 0:
            raise ValueError(f"客户 {c.customer_id} 的 earliest_min 不能为负")
        if c.latest_min <= c.earliest_min:
            raise ValueError(
                f"客户 {c.customer_id} 的 latest_min 必须大于 earliest_min"
            )
        if c.demand_kg <= 0:
            raise ValueError(f"客户 {c.customer_id} 的 demand_kg 必须为正")

    return ProblemInstance(depots=depots, customers=customers, drones=drones)


def _validate_columns(df: pd.DataFrame, required: set[str], name: str) -> None:
    """校验 DataFrame 是否包含必需列。"""
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{name} CSV 缺少列: {missing}")
