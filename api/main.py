"""FastAPI 后端 — 无人机配送路径优化 API。

端点：
  POST /solve：求解配送路径
  POST /visualize：生成可视化图片
  GET /instances：列出可用算例
  GET /health：健康检查
"""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_loader import load_problem
from src.solver import solve
from src.gnn_edge import GATEdgePredictor, predict_edge_weights

app = FastAPI(
    title="低空智途 — 无人机配送路径优化 API",
    description="D²MDVRPTW-C 求解器 + GNN 排序学习",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 静态文件
STATIC_DIR = Path(__file__).parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index():
    """返回前端页面。"""
    html_path = STATIC_DIR / "index.html"
    if html_path.exists():
        return FileResponse(str(html_path))
    return {"message": "API is running. Visit /docs for API documentation."}

# 模型路径
MODEL_DIR = Path(__file__).parent.parent / "models"
DATA_DIR = Path(__file__).parent.parent / "data"

# 加载 GNN 模型
gnn_model = None
if (MODEL_DIR / "gat_edge_ranking.pt").exists():
    gnn_model = GATEdgePredictor(in_channels=6)
    import torch
    gnn_model.load_state_dict(
        torch.load(MODEL_DIR / "gat_edge_ranking.pt", weights_only=True)
    )
    gnn_model.eval()


class SolveRequest(BaseModel):
    instance: str = "instance_50"
    time_limit: int = 60
    use_gnn: bool = True


class SolveResponse(BaseModel):
    status: str
    total_distance: float
    num_drones_used: int
    coverage: int
    total_customers: int
    solve_time: float
    routes: list[dict]


@app.get("/health")
def health():
    return {
        "status": "ok",
        "gnn_loaded": gnn_model is not None,
    }


@app.get("/instances")
def list_instances():
    """列出可用的算例。"""
    instances = []
    for d in DATA_DIR.iterdir():
        if d.is_dir() and (d / "depots.csv").exists():
            depots_path = d / "depots.csv"
            customers_path = d / "customers.csv"
            drones_path = d / "drones.csv"
            if customers_path.exists() and drones_path.exists():
                import csv
                with open(customers_path, encoding="utf-8") as f:
                    n_customers = sum(1 for _ in csv.DictReader(f))
                with open(drones_path, encoding="utf-8") as f:
                    n_drones = sum(1 for _ in csv.DictReader(f))
                instances.append({
                    "name": d.name,
                    "customers": n_customers,
                    "drones": n_drones,
                })
    return {"instances": instances}


@app.post("/solve", response_model=SolveResponse)
def solve_instance(req: SolveRequest):
    """求解指定算例。"""
    instance_dir = DATA_DIR / req.instance
    if not instance_dir.exists():
        raise HTTPException(404, f"Instance '{req.instance}' not found")

    try:
        problem = load_problem(
            instance_dir / "depots.csv",
            instance_dir / "customers.csv",
            instance_dir / "drones.csv",
        )
    except Exception as e:
        raise HTTPException(400, f"Data loading failed: {e}")

    # GNN 修正距离矩阵
    modified_dist = None
    if req.use_gnn and gnn_model is not None:
        modified_dist = predict_edge_weights(gnn_model, problem)

    # 求解
    result = solve(
        problem,
        time_limit_sec=req.time_limit,
        modified_dist=modified_dist,
    )

    served = sum(len(r.customer_ids) for r in result.routes)

    routes = []
    for r in result.routes:
        routes.append({
            "drone_id": r.drone_id,
            "depot_id": r.depot_id,
            "customers": r.customer_ids,
            "distance_km": r.total_distance_km,
            "load_kg": r.total_load_kg,
        })

    return SolveResponse(
        status=result.status,
        total_distance=result.total_distance_km,
        num_drones_used=result.num_drones_used,
        coverage=served,
        total_customers=problem.num_customers,
        solve_time=result.solve_time_sec,
        routes=routes,
    )


@app.post("/visualize")
def visualize_instance(req: SolveRequest):
    """求解并返回可视化图片（base64）。"""
    instance_dir = DATA_DIR / req.instance
    if not instance_dir.exists():
        raise HTTPException(404, f"Instance '{req.instance}' not found")

    try:
        problem = load_problem(
            instance_dir / "depots.csv",
            instance_dir / "customers.csv",
            instance_dir / "drones.csv",
        )
    except Exception as e:
        raise HTTPException(400, f"Data loading failed: {e}")

    modified_dist = None
    if req.use_gnn and gnn_model is None:
        modified_dist = predict_edge_weights(gnn_model, problem)

    result = solve(
        problem,
        time_limit_sec=req.time_limit,
        modified_dist=modified_dist,
    )

    # 生成可视化
    from src.visualize import plot_solution
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        tmp_path = f.name

    plot_solution(
        problem, result,
        save_path=tmp_path,
        title=f"{req.instance} ({problem.num_customers} Customers)",
        zoom=12,
    )

    # 读取为 base64
    with open(tmp_path, "rb") as f:
        img_base64 = base64.b64encode(f.read()).decode()

    os.unlink(tmp_path)

    served = sum(len(r.customer_ids) for r in result.routes)
    return {
        "image": img_base64,
        "status": result.status,
        "total_distance": result.total_distance_km,
        "coverage": f"{served}/{problem.num_customers}",
        "solve_time": result.solve_time_sec,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
