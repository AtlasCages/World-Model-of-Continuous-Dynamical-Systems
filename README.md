# Ep 27 — H3 突破性检查点

**日期：** 2026-06-26
**来源：** `D:\v11` 端到端协同精调实验
**基线：** `output_curvature/curvature_v2_cycle2B.pt` (Cycle 2B)

## 核心指标

| 指标 | 值 | 说明 |
|:----|:---|:----|
| **val Pred** | **0.2752** | 历史最佳（Cycle 3B: 0.304） |
| **val Rho** | 0.0602 | 历史最佳 |
| **z_mean 范围** | **9.5 点** | 接近 Cycle 2B 的 10.6 点峰值 |
| **R-ρ 单调** | ✅ | 首次在保持预测精度下实现 |
| **自驱报警率** | **0.0%** | 远优于 Cycle 3B 的 99.7% |
| **干预检测** | t=2 | 近瞬时 |

## 意义

**Pareto 前沿突破。** 这是第一次有一个检查点同时满足：
1. ✅ 高预测精度（val Pred 0.275）
2. ✅ 宽几何分化（z_mean 范围 9.5 点）
3. ✅ 自驱稳定性（报警率 0%）
4. ✅ R-ρ 单调

## 文件清单

| 文件 | 说明 |
|:----|:----|
| `MiniAtlasV10.py` | 模型核心（Poincaré 球 + curvature_net） |
| `experiment_drive.py` | 驱动实验框架 |
| `experiment_curvature_v1.py` | 曲率实验 Phase 1-4 |
| `experiment_curvature_v2.py` | 交替训练实验 |
| `experiment_end2end_from_2B.py` | **本实验脚本**（端到端协同精调） |
| `output_curvature/end2end_best.pt` | **最佳检查点（Ep 30，score=1.063）** |
| `output_curvature/end2end_final.pt` | 最终检查点 |
| `output_curvature/closed_loop.png` | 闭环实验结果 |
| `output_curvature/baseline_self_driven.png` | 自驱基线对比 |

## 实验策略

从 Cycle 2B（z_mean 范围 10.6 点峰值）出发，用 **lr=1e-5 全模型端到端精调**，让算子和曲率协同收敛而非交替追赶。关键发现：系统在"几何模式"和"补偿模式"间振荡，Ep 27 和 Ep 30 是振荡窗口中的协同收敛点。

## 复现

```bash
cd D:\Ep27
python experiment_end2end_from_2B.py --epochs 30 --lr 1e-5
```

**注意：** 脚本需要 `output_curvature/curvature_v2_cycle2B.pt` 作为基线，需从原 `D:\v11` 实验目录获取。
