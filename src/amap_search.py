"""高德地图 API 搜索 — 获取真实门店和社区数据。

搜索合肥政务区的：
  - 生鲜超市 / 农贸市场 → 起降站（前置仓）
  - 居民小区 / 住宅区 → 客户节点

输出 CSV 文件，格式与现有数据接口一致。
"""

from __future__ import annotations

import csv
import os
import time
import urllib.request
import urllib.parse
import json
from pathlib import Path

API_KEY = os.environ.get("AMAP_API_KEY", "")
BASE_URL = "https://restapi.amap.com/v3/place/text"

# 合肥政务区搜索中心点（控制范围在 5-10km²）
SEARCH_CENTERS = [
    (117.28, 31.82),   # 政务区中心
    (117.27, 31.83),   # 北
    (117.29, 31.81),   # 东南
    (117.27, 31.81),   # 西南
]
SEARCH_RADIUS = 2000  # 每个中心点 2km 范围


def search_poi(keywords: str, city: str = "合肥", types: str = "",
               center_lng: float = None, center_lat: float = None,
               page: int = 1, offset: int = 20) -> list[dict]:
    """搜索 POI。

    Args:
        keywords: 搜索关键词
        city: 城市
        types: POI 类型代码
        center_lng: 搜索中心经度
        center_lat: 搜索中心纬度
        page: 页码
        offset: 每页结果数

    Returns:
        POI 列表
    """
    params = {
        "key": API_KEY,
        "keywords": keywords,
        "city": city,
        "output": "json",
        "offset": offset,
        "page": page,
        "extensions": "all",
    }
    if types:
        params["types"] = types

    # 搜索中心点
    clng = center_lng or SEARCH_CENTERS[0][0]
    clat = center_lat or SEARCH_CENTERS[0][1]
    params["location"] = f"{clng},{clat}"
    params["sortrule"] = "distance"

    query = urllib.parse.urlencode(params)
    url = f"{BASE_URL}?{query}"

    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            data = json.loads(resp.read().decode())
            if data.get("status") == "1":
                return data.get("pois", [])
            else:
                print(f"  API error: {data.get('info', 'unknown')}")
                return []
    except Exception as e:
        print(f"  Request failed: {e}")
        return []


def search_depots(num: int = 5) -> list[dict]:
    """搜索生鲜超市/农贸市场作为起降站（多中心点搜索）。"""
    print(f"Searching depots (target: {num})...")

    keywords_list = ["生鲜超市", "农贸市场", "前置仓", "冷链仓库", "商超"]
    results = []
    seen = set()

    for center_lng, center_lat in SEARCH_CENTERS:
        for kw in keywords_list[:2]:  # 每个中心点搜前2个关键词
            for page in range(1, 4):
                pois = search_poi(kw, page=page, offset=20,
                                  center_lng=center_lng, center_lat=center_lat)
                for p in pois:
                    pid = p.get("id", "")
                    if pid in seen:
                        continue
                    seen.add(pid)
                    lng, lat = p.get("location", "0,0").split(",")
                    results.append({
                        "id": pid,
                        "name": p.get("name", ""),
                        "lng": float(lng),
                        "lat": float(lat),
                        "address": p.get("address", ""),
                        "type": p.get("type", ""),
                    })
                time.sleep(0.2)
                if len(results) >= num * 5:
                    break
        if len(results) >= num * 5:
            break

    # 空间均匀选择：确保车场分布覆盖整个区域
    if len(results) < num:
        return results

    # 按坐标分桶，从不同区域各选一个
    all_lngs = [r["lng"] for r in results]
    all_lats = [r["lat"] for r in results]
    lng_min, lng_max = min(all_lngs), max(all_lngs)
    lat_min, lat_max = min(all_lats), max(all_lats)

    # 2x2 网格，每个区域选 1 个
    grid_lng = (lng_min + lng_max) / 2
    grid_lat = (lat_min + lat_max) / 2

    buckets = {0: [], 1: [], 2: [], 3: []}
    for r in results:
        gi = 0 if r["lng"] < grid_lng else 1
        gj = 0 if r["lat"] < grid_lat else 2
        buckets[gi + gj].append(r)

    import random
    random.seed(42)
    selected = []
    for key in sorted(buckets.keys()):
        if buckets[key]:
            selected.append(random.choice(buckets[key]))

    # 如果不够，从剩余中补充最远的
    if len(selected) < num:
        remaining = [r for r in results if r not in selected]
        remaining.sort(key=lambda p: -sum(
            ((p["lng"] - s["lng"]) * 94) ** 2 + ((p["lat"] - s["lat"]) * 111) ** 2
            for s in selected
        ))
        for r in remaining:
            if len(selected) >= num:
                break
            selected.append(r)

    return selected[:num]


def search_customers(num: int = 50) -> list[dict]:
    """搜索居民小区作为客户节点（多中心点搜索，空间分布均匀）。"""
    print(f"Searching customers (target: {num})...")

    keywords_list = ["小区", "住宅", "花园", "公寓", "家园"]
    results = []
    seen = set()

    for center_lng, center_lat in SEARCH_CENTERS:
        print(f"  Searching around ({center_lng}, {center_lat})...")
        for kw in keywords_list[:3]:  # 每个中心点搜前3个关键词
            for page in range(1, 6):
                pois = search_poi(kw, page=page, offset=20,
                                  center_lng=center_lng, center_lat=center_lat)
                for p in pois:
                    pid = p.get("id", "")
                    if pid in seen:
                        continue
                    seen.add(pid)
                    lng, lat = p.get("location", "0,0").split(",")
                    results.append({
                        "id": pid,
                        "name": p.get("name", ""),
                        "lng": float(lng),
                        "lat": float(lat),
                        "address": p.get("address", ""),
                    })
                time.sleep(0.2)
                if len(results) >= num * 3:
                    break
        if len(results) >= num * 3:
            break

    print(f"  Total unique: {len(results)}")

    # 空间均匀采样：将区域分成网格，从每个网格中采样
    import random
    random.seed(42)

    if len(results) <= num:
        return results

    # 按坐标分桶
    all_lngs = [r["lng"] for r in results]
    all_lats = [r["lat"] for r in results]
    lng_min, lng_max = min(all_lngs), max(all_lngs)
    lat_min, lat_max = min(all_lats), max(all_lats)

    # 4x4 网格
    grid_size = 4
    lng_step = (lng_max - lng_min) / grid_size or 0.01
    lat_step = (lat_max - lat_min) / grid_size or 0.01

    buckets = {}
    for r in results:
        gi = min(int((r["lng"] - lng_min) / lng_step), grid_size - 1)
        gj = min(int((r["lat"] - lat_min) / lat_step), grid_size - 1)
        key = (gi, gj)
        buckets.setdefault(key, []).append(r)

    # 从每个桶中均匀采样
    selected = []
    per_bucket = max(1, num // len(buckets))
    for key, items in buckets.items():
        n = min(per_bucket, len(items))
        selected.extend(random.sample(items, n))

    # 如果不够，随机补充
    remaining = [r for r in results if r not in selected]
    if len(selected) < num and remaining:
        extra = random.sample(remaining, min(num - len(selected), len(remaining)))
        selected.extend(extra)

    random.shuffle(selected)
    return selected[:num]


def save_depot_csv(depots: list[dict], path: str | Path) -> None:
    """保存起降站 CSV。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["depot_id", "name", "lng", "lat"])
        for i, d in enumerate(depots):
            w.writerow([f"S{i}", d["name"], round(d["lng"], 4), round(d["lat"], 4)])
    print(f"  Saved {len(depots)} depots to {path}")


def save_customer_csv(customers: list[dict], path: str | Path) -> None:
    """保存客户 CSV。"""
    import random
    random.seed(42)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["customer_id", "lng", "lat", "demand_kg", "earliest_min", "latest_min"])
        for i, c in enumerate(customers):
            demand = round(random.uniform(0.3, 2.0), 1)
            earliest = random.randint(0, 10)
            latest = earliest + random.randint(25, 40)
            w.writerow([
                f"C{i}",
                round(c["lng"], 4),
                round(c["lat"], 4),
                demand,
                earliest,
                min(latest, 45),
            ])
    print(f"  Saved {len(customers)} customers to {path}")


def save_drone_csv(num_depots: int, drones_per_depot: int, path: str | Path) -> None:
    """保存无人机 CSV。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["drone_id", "depot_id", "max_payload_kg", "max_range_km", "speed_kmh"])
        for i in range(num_depots):
            for j in range(drones_per_depot):
                w.writerow([f"D{j}_S{i}", f"S{i}", 8.0, 25.0, 36.0])
    print(f"  Saved {num_depots * drones_per_depot} drones to {path}")


def generate_instance(
    instance_dir: str | Path,
    num_depots: int = 3,
    num_customers: int = 50,
    drones_per_depot: int = 3,
) -> None:
    """从高德 API 生成完整实例。"""
    instance_dir = Path(instance_dir)
    instance_dir.mkdir(parents=True, exist_ok=True)

    # 搜索
    depots = search_depots(num_depots)
    customers = search_customers(num_customers)

    # 保存（只取前 num_depots 个站点）
    depots = depots[:num_depots]
    save_depot_csv(depots, instance_dir / "depots.csv")
    save_customer_csv(customers, instance_dir / "customers.csv")
    save_drone_csv(num_depots, drones_per_depot, instance_dir / "drones.csv")

    print(f"\nInstance generated: {instance_dir}")
    print(f"  Depots: {num_depots}")
    print(f"  Customers: {len(customers)}")
    print(f"  Drones: {num_depots * drones_per_depot}")


if __name__ == "__main__":
    import sys

    num = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    instance_dir = f"data/instance_{num}"
    generate_instance(instance_dir, num_customers=num)
