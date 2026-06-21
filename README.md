# 低空智途 — 城市低空生鲜无人机配送路径优化系统


## 项目简介

"低空智途"是一套 **AI 驱动**的无人机生鲜配送路径优化系统。采用 **图神经网络（GNN）排序学习 + 约束规划（CP）+ 引导式局部搜索（GLS）** 混合架构，实现多起降站、多无人机场景下的实时路径优化。

**核心创新：**
- GNN 通过 Pairwise Ranking Loss 学习边的相对排序，修正距离矩阵
- GNN 推理仅需 0.25 秒（200 节点），5 秒时间限制下提升解质量 32%+
- 基于高德地图 API 获取合肥政务区真实数据，验证 200 客户规模

## 系统架构

```
Stage 1: GNN 边权重预测 → 修正距离矩阵（学习哪些边更优）
Stage 2: CP+GLS 精求解 → 保证硬约束（OR-Tools 精确求解）
```

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 命令行使用

```bash
# 基础求解
python solve.py solve

# 使用 GNN 加速
python solve.py solve --three-stage --gnn-model models/gat_edge_ranking.pt

# 训练 GNN 模型
python solve.py train-gnn --samples 300 --epochs 60
```

### Web 服务

```bash
# 启动 Web 服务
python run_web.py

# 访问 http://localhost:8000
```

### API 调用

```bash
# 求解
curl -X POST http://localhost:8000/solve \
  -H "Content-Type: application/json" \
  -d '{"instance": "instance_200", "time_limit": 60, "use_gnn": true}'

# 可视化
curl -X POST http://localhost:8000/visualize \
  -H "Content-Type: application/json" \
  -d '{"instance": "instance_200", "time_limit": 60, "use_gnn": true}'
```

## 项目结构

```
d:\创新比赛\
├── api/                        # Web API 服务
│   ├── main.py                 # FastAPI 后端
│   └── static/index.html       # 前端页面
├── src/                        # 核心代码
│   ├── models.py               # 数据模型
│   ├── data_loader.py          # CSV 数据加载
│   ├── distance.py             # 距离矩阵计算
│   ├── solver.py               # CP+GLS 求解器
│   ├── gnn_edge.py             # GNN 边权重预测（排序学习）
│   ├── mip_model.py            # 显式 MIP 建模（PuLP）
│   └── visualize.py            # 可视化（真实地图背景）
├── data/                       # 算例数据
│   ├── instance_50/            # 50 客户算例
│   ├── instance_100/           # 100 客户算例
│   └── instance_200/           # 200 客户算例
├── models/                     # 训练模型
│   └── gat_edge_ranking.pt     # GNN 排序学习模型
├── output/                     # 可视化图片
├── experiments/                # 实验脚本
├── solve.py                    # CLI 入口
├── run_web.py                  # Web 服务启动
└── requirements.txt            # 依赖列表
```

## 数据格式

### 起降站 (depots.csv)

| 字段 | 说明 |
|------|------|
| depot_id | 起降站 ID |
| name | 起降站名称 |
| lng | 经度 |
| lat | 纬度 |

### 顾客 (customers.csv)

| 字段 | 说明 |
|------|------|
| customer_id | 顾客 ID |
| lng | 经度 |
| lat | 纬度 |
| demand_kg | 需求重量（kg） |
| earliest_min | 最早服务时间（min） |
| latest_min | 最晚服务时间（min） |

### 无人机 (drones.csv)

| 字段 | 说明 |
|------|------|
| drone_id | 无人机 ID |
| depot_id | 所属起降站 |
| max_payload_kg | 最大载荷（kg） |
| max_range_km | 最大续航里程（km） |
| speed_kmh | 巡航速度（km/h） |

## Benchmark 结果

| 实例 | 时间 | CP+GLS 基线 | GNN+CP+GLS | 提升 |
|------|------|------------|------------|------|
| 50 客户 | 5s | 26.2 km | 16.47 km | +37.1% |
| 100 客户 | 5s | 95.48 km | 60.95 km | +36.2% |
| 200 客户 | 5s | 174.66 km | 117.66 km | +32.6% |

## 结果截图

### 50 客户（合肥政务区）

| CP+GLS 基线 | GNN+CP+GLS |
|------------|------------|
| ![50客户基线](output/instance_50_baseline.png) | ![50客户GNN](output/instance_50_gnn.png) |

### 100 客户（合肥市区）

| CP+GLS 基线 | GNN+CP+GLS |
|------------|------------|
| ![100客户基线](output/instance_100_baseline.png) | ![100客户GNN](output/instance_100_gnn.png) |

### 200 客户（合肥全市）

| CP+GLS 基线 | GNN+CP+GLS |
|------------|------------|
| ![200客户基线](output/instance_200_baseline.png) | ![200客户GNN](output/instance_200_gnn.png) |


## 技术栈

- **Python 3.12+**
- **PyTorch** + **PyTorch Geometric** — GNN 模型
- **Google OR-Tools** — CP+GLS 求解器
- **PuLP** — 显式 MIP 建模
- **FastAPI** — Web API 服务
- **高德地图 API** — 真实地理数据

## 许可证

MIT License

