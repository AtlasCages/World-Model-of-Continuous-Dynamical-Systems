<p align="center">
  <img src="https://img.shields.io/badge/status-experimental-orange" alt="Status">
  <img src="https://img.shields.io/badge/python-3.11-blue" alt="Python">
  <img src="https://img.shields.io/badge/framework-PyTorch-red" alt="PyTorch">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="License">
</p>

# World Model of Continuous Dynamical Systems

**状态机驱动的认知动力系统 — 用可变曲率 Poincaré 球对混沌系统进行异常检测与参数漂移预测**

本项目基于 MiniAtlasV10 纯状态机架构，对 Lorenz 混沌系统进行**参数漂移检测 + 自驱预测**。核心范式：**检测 → 干预 → 预测** 闭环。

我们从 Lorenz 系统的 ρ 参数漂移检测出发，经历了从 RPⁿ 球面归一化到**可变曲率 Poincaré 球**的完整攻坚过程，最终实现了预测精度、几何分化、自驱稳定性的 **Pareto 前沿突破**。

---

## 🔬 研究背景

### 问题

混沌系统的参数漂移检测是一个经典难题：系统对初值极度敏感，传统的 MSE 时序指标在小漂移下信噪比不足。我们的核心问题是：

> **能否用一个纯状态机内部的几何信号（而非外部 MSE）来检测混沌系统的参数漂移？**

### 从 RPⁿ 到 Poincaré 球的攻坚历程

#### 🚧 瓶颈：RPⁿ 归一化系统性吞噬偏移

实验发现，Attractor 内部使用的 RPⁿ（实投影空间）球面归一化会**系统性抹平**所有参数偏移信息：

- 无论 Lorenz 系统的 ρ = 10 还是 ρ = 50，状态在 RPⁿ 归一化后被压缩到几乎相同的分布
- `z_mean` 几何分化指标在不同 ρ 下几乎没有差异
- 本质原因：RPⁿ 的投影运算 `x / ||x||` 丢失了径向信息

#### 💡 突破：可变曲率 Poincaré 球

放弃 RPⁿ，切换到完整 Poincaré 球（双曲几何），并引入**每样本可变曲率**：

- `exp_map(s, delta, R)` — 指数映射，沿测地线演化
- `mobius_add(x, y, R)` — 莫比乌斯加法
- 曲率 **c = -1/R²**，其中 **R = 1 + 0.5·Tanh(MLP(state_param))**

这样，不同 ρ → 不同 state_param → 不同 R → 不同的几何曲率 → 可分辨的状态轨迹。

#### 🏆 Pareto 突破：端到端协同精调

最关键的发现：**交替训练**（curvature_v2）中，Cycle 2B 达到几何信号峰值但预测精度不足；Cycle 3B 精度提升但几何信号萎缩。系统在"几何模式"和"补偿模式"间振荡。

从 Cycle 2B 出发，用 **lr=1e-5 全模型端到端精调**，让算子和曲率协同收敛而非交替追赶——实现了首次同时满足所有指标。

---

## 🧠 模型架构

### MiniAtlasV10 — 纯状态机认知动力系统

```
                          ┌──────────────────────────────────┐
                          │           Poincaré Ball          │
                          │       (curvature c = -1/R²)      │
                          │                                  │
输入 ──► sensor_proj ──► state ◄── K 步思考循环 ──► predict ──► 输出
                           │     │
                           │     ├── AttractorOperator (符号基 + 软分配拉力)
                           │     ├── IdentityOperator (持久自我引力)
                           │     ├── GoalOperator (偏好方向)
                           │     └── ResidualGate (残差修正)
                           │
                      state_param ◄── param_encoder
                           │
                      curvature_net ──► R ∈ (0.5, 1.5)
                      rho_predictor ──► ρ 预测
```

### 核心组件

| 组件 | 说明 |
|:-----|:-----|
| **MobiusHilbertSpace** | 可变曲率 Poincaré 球 — exp_map, mobius_add, project_poincare, 测地距离 |
| **Neuromodulator** | 状态依赖的算子竞争控制器，softmax → (w_a, w_i, w_g) |
| **AttractorOperator** | 符号基向量 + 软分配拉力 + 重建；支持 state_radius 条件化偏移 |
| **IdentityOperator** | 持久自我引力，EMA 更新 |
| **GoalOperator** | 偏好驱动的方向拉力 |
| **ResidualGate** | 残差门 w = w₀ + range·tanh(MLP(s)) |
| **curvature_net** | MLP(state_param) → Tanh → R ∈ (0.5, 1.5) |

### 损失函数

四支柱设计：

| 损失 | 作用 |
|:-----|:-----|
| **L_pred** | MSE 预测误差（主要监督信号） |
| **L_rich** | 弧长正则化（禁止静止） |
| **L_smooth** | 加速度正则化（禁止混乱） |
| **L_lyapunov** | Lyapunov 稳定性（保持收敛） |
| **L_rho** | 动力学参数预测（双流辅助） |
| **L_R_anchor** | R-ρ 单调映射监督（可选） |

---

## 📊 关键结果

### Pareto 前沿突破（Ep 27 检查点）

| 指标 | 值 | 说明 |
|:----|:---|:-----|
| **val Pred** | **0.2752** | 🏆 历史最佳 |
| **val Rho** | 0.0602 | 🏆 历史最佳 |
| **z_mean 范围** | **9.5 点** | 接近峰值 10.6 |
| **R-ρ 单调** | ✅ | 首次实现 |
| **自驱报警率** | **0.0%** | 远优于 Cycle 3B 的 99.7% |
| **干预检测** | t=2 | 近瞬时 |

这是第一个同时满足：
1. ✅ **高预测精度**（val Pred 0.275）
2. ✅ **宽几何分化**（z_mean 范围 9.5 点）
3. ✅ **自驱稳定性**（报警率 0%）
4. ✅ **R-ρ 单调映射**的检查点

---

## 🧪 实验系列

| # | 实验 | 文件 | 说明 |
|:-:|:-----|:-----|:-----|
| 1 | Lorenz 异常检测 | `experiment_drive.py` | AttractorOperator 内部 trio（Recon Error, Gate, Probs Entropy）检测 ρ 漂移 |
| 2 | 闭环实验框架 | `experiment_drive.py` | 检测到漂移 → 切断输入 → 自驱模式 |
| 3 | 参数化投影 | 归档 | 发现 RPⁿ 归一化吞噬偏移（第一次根因定位） |
| 4 | 残差流形条件化 | 归档 | 符号基竞争被 softmax 抹平 |
| 5 | g_only | 归档 | 锁死竞争验证根因 |
| 6 | 全秩偏移 | 归档 | 删除秩 1 门控 |
| 7 | **curvature_v1** ⭐ | `experiment_curvature_v1.py` | **可变曲率 Poincaré 球首次实现**，Phase 1-4 验证 |
| 8 | **curvature_v2** | `experiment_curvature_v2.py` | 交替训练 A↔B，Cycle 2B 达几何信号峰值 |
| 9 | **end2end_from_2B** 🏆 | `experiment_end2end_from_2B.py` | **端到端协同精调 Pareto 突破** |

（实验 3-6 是 RPⁿ 时代的历史实验，在 v11 清理中归档，核心教训已融入当前架构。）

---

## 🚀 快速开始

### 环境要求

- Python 3.10+
- PyTorch 2.0+
- NumPy, Matplotlib

### 安装

```bash
# 克隆仓库
git clone https://github.com/AtlasCages/World-Model-of-Continuous-Dynamical-Systems.git
cd World-Model-of-Continuous-Dynamical-Systems

# 安装依赖
pip install torch numpy matplotlib
```

### 运行烟雾测试

```bash
python MiniAtlasV10.py
```

预期输出：
```
=== AtlasV10 连续信号烟雾测试 ===
输入 x: torch.Size([4, 10, 6])
预测 predictions: torch.Size([4, 10, 6])
...
反向传播测试...
参数梯度正常, 总参数量: XX,XXX
✓ 通过
```

### 运行完整实验

```bash
# 端到端精调实验（Pareto 突破）
python experiment_end2end_from_2B.py --epochs 30 --lr 1e-5

# 曲率实验
python experiment_curvature_v1.py      # Phase 1-4
python experiment_curvature_v2.py      # 交替训练

# 驱动实验
python experiment_drive.py
```

### 加载检查点

```bash
python -c "
import torch
from MiniAtlasV10 import AtlasV10

model = AtlasV10(dim=128, sensor_dim=6, pred_dim=6, num_symbols=16, K=8, param_dim=1)
checkpoint = torch.load('output_curvature/end2end_best.pt', map_location='cpu')
model.load_state_dict(checkpoint['model_state_dict'])
print(f'Epoca: {checkpoint.get(\"epoch\", \"?\")}, 验证分数: {checkpoint.get(\"score\", \"?\")}')
"
```

---

## 📈 实验输出

实验产出自 `output_curvature/`：

- `end2end_best.pt` — 最佳检查点（Ep 30, score=1.063）
- `end2end_final.pt` — 最终检查点
- `closed_loop.png` — 闭环实验结果可视化
- `baseline_self_driven.png` — 自驱基线对比

---

## 🗺️ 项目结构

```
.
├── MiniAtlasV10.py                          # 模型核心
│   ├── MobiusHilbertSpace                   # 可变曲率 Poincaré 球
│   ├── Neuromodulator                       # 算子竞争控制器
│   ├── AttractorOperator                    # 吸引子算子
│   ├── IdentityOperator                     # 持久自我算子
│   ├── GoalOperator                         # 偏好方向算子
│   ├── ResidualGate                         # 残差门
│   ├── AtlasV10                             # 主模型
│   └── TrajectoryLoss                       # 轨迹几何损失
├── experiment_drive.py                      # 驱动/闭环实验框架
├── experiment_curvature_v1.py               # 曲率实验 Phase 1-4
├── experiment_curvature_v2.py               # 交替训练 A↔B
├── experiment_end2end_from_2B.py            # 端到端协同精调
├── output_curvature/                        # 实验产物（.gitignored）
│   ├── end2end_best.pt                      #   ~ 检查点
│   ├── closed_loop.png                      #   ~ 可视化
│   └── ...
├── README.md                                # 本文件
└── .gitignore
```

---

## 📜 许可证

[MIT License](LICENSE)

---

## 📚 引用

如果你觉得这个项目有帮助，欢迎引用：

```bibtex
@software{world_model_continuous_dynamical_systems,
  author = {AtlasCages},
  title = {World Model of Continuous Dynamical Systems},
  year = {2026},
  url = {https://github.com/AtlasCages/World-Model-of-Continuous-Dynamical-Systems}
}
```

---

<p align="center">
  <sub>从 RPⁿ 归一化瓶颈到可变曲率 Poincaré 球 — 一段关于几何直觉与实验耐心的故事</sub>
</p>
