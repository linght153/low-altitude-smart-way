"""可视化模块 — 生成仿真地图图片（真实地图背景）。

使用 contextily 加载 OpenStreetMap 底图，在地图上绘制：
  - 起降站（红色三角形）
  - 顾客点（蓝色圆形）
  - 无人机路径（彩色线段）
  - 标注距离和载荷

输出 PNG 图片，可直接插入申报书。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import contextily as ctx
from pyproj import Transformer

from .models import ProblemInstance, SolutionResult


ROUTE_COLORS = [
    "#E6194B", "#3CB44B", "#4363D8", "#F58231", "#911EB4",
    "#42D4F4", "#F032E6", "#BFEF45", "#FABED4", "#469990",
    "#DCBEFF", "#9A6324", "#FFFAC8", "#800000", "#AAFFC3",
    "#808000", "#FFD8B1", "#000075", "#A9A9A9", "#000000",
]

# WGS84 (lon/lat) → Web Mercator
_to_mercator = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)


def _to_web_mercator(lngs, lats):
    """经纬度转 Web Mercator 坐标。"""
    xs, ys = _to_mercator.transform(np.array(lngs), np.array(lats))
    return xs, ys


def plot_solution(
    problem: ProblemInstance,
    result: SolutionResult,
    save_path: str | Path,
    title: str = "D2MDVRPTW-C Solution",
    figsize: tuple = (14, 11),
    dpi: int = 150,
    zoom: int = 13,
) -> str:
    """绘制求解结果并保存为 PNG 图片（真实地图背景）。

    Args:
        problem: 问题实例
        result: 求解结果
        save_path: 保存路径（.png）
        title: 图表标题
        figsize: 图片尺寸
        dpi: 分辨率
        zoom: 地图缩放级别

    Returns:
        保存路径字符串
    """
    fig, ax = plt.subplots(1, 1, figsize=figsize)

    # 收集坐标
    all_lng = [d.lng for d in problem.depots] + [c.lng for c in problem.customers]
    all_lat = [d.lat for d in problem.depots] + [c.lat for c in problem.customers]

    # 转换为 Web Mercator
    cx, cy = _to_web_mercator(all_lng, all_lat)
    margin = max(cx.max() - cx.min(), cy.max() - cy.min()) * 0.15

    # 绘制顾客点
    cust_lng = [c.lng for c in problem.customers]
    cust_lat = [c.lat for c in problem.customers]
    cxs, cys = _to_web_mercator(cust_lng, cust_lat)
    ax.scatter(cxs, cys, c="#4A90D9", s=110, zorder=5, edgecolors="white",
               linewidths=1.5, label="Customers")

    for c in problem.customers:
        x, y = _to_web_mercator([c.lng], [c.lat])
        ax.annotate(c.customer_id, (x[0], y[0]),
                    textcoords="offset points", xytext=(6, 6),
                    fontsize=7, color="#222222", zorder=6)

    # 绘制起降站
    depot_lng = [d.lng for d in problem.depots]
    depot_lat = [d.lat for d in problem.depots]
    dxs, dys = _to_web_mercator(depot_lng, depot_lat)
    ax.scatter(dxs, dys, c="#E74C3C", s=280, marker="^", zorder=10,
               edgecolors="white", linewidths=1.8, label="Depots")

    for d in problem.depots:
        x, y = _to_web_mercator([d.lng], [d.lat])
        ax.annotate(d.name, (x[0], y[0]),
                    textcoords="offset points", xytext=(8, -14),
                    fontsize=10, fontweight="bold", color="#C0392B", zorder=11)

    # 绘制路径
    depot_map = {d.depot_id: d for d in problem.depots}
    cust_map = {c.customer_id: c for c in problem.customers}
    color_idx = 0

    for route in result.routes:
        if not route.customer_ids:
            continue

        color = ROUTE_COLORS[color_idx % len(ROUTE_COLORS)]
        color_idx += 1

        depot = depot_map[route.depot_id]
        path_lng = [depot.lng]
        path_lat = [depot.lat]
        for cid in route.customer_ids:
            c = cust_map[cid]
            path_lng.append(c.lng)
            path_lat.append(c.lat)
        path_lng.append(depot.lng)
        path_lat.append(depot.lat)

        px, py = _to_web_mercator(path_lng, path_lat)
        # 白色描边让线路在地图背景上更清晰
        ax.plot(px, py, color="white", linewidth=4.5, alpha=1.0, zorder=2, solid_capstyle="round")
        ax.plot(px, py, color=color, linewidth=2.5, alpha=1.0, zorder=3, solid_capstyle="round")

        # 方向箭头
        for i in range(len(px) - 1):
            mx = (px[i] + px[i + 1]) / 2
            my = (py[i] + py[i + 1]) / 2
            ddx = px[i + 1] - px[i]
            ddy = py[i + 1] - py[i]
            if abs(ddx) > 1e-3 or abs(ddy) > 1e-3:
                ax.annotate("",
                    xy=(mx + ddx * 0.02, my + ddy * 0.02),
                    xytext=(mx - ddx * 0.02, my - ddy * 0.02),
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.5),
                    zorder=4)

        # 路径标注
        mid = len(px) // 2
        ax.annotate(
            f"{route.drone_id}\n{route.total_distance_km}km | {route.total_load_kg}kg",
            (px[mid], py[mid]),
            textcoords="offset points", xytext=(10, 10),
            fontsize=7, color=color, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.85, edgecolor=color),
            zorder=7,
        )

    # 设置范围
    ax.set_xlim(cx.min() - margin, cx.max() + margin)
    ax.set_ylim(cy.min() - margin, cy.max() + margin)

    # 加载底图
    try:
        ctx.add_basemap(
            ax,
            source=ctx.providers.OpenStreetMap.Mapnik,
            zoom=zoom,
            attribution_size=60,
        )
    except Exception as e:
        print(f"Warning: Could not load basemap: {e}")

    # 标题和图例
    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_axis_off()

    # 统计信息
    stats_text = (
        f"Status: {result.status}\n"
        f"Drones: {result.num_drones_used}/{problem.num_drones}\n"
        f"Total: {result.total_distance_km}km\n"
        f"Time: {result.solve_time_sec}s"
    )
    ax.text(
        0.02, 0.98, stats_text,
        transform=ax.transAxes, fontsize=9,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.9, edgecolor="gray"),
        zorder=12,
    )

    plt.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close()

    return str(save_path)
