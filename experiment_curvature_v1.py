"""
实验 v6（系列终结篇）：参数化流形曲率 — 可变曲率 Poincaré 球

背景：
  P0.75 + P0.8 共 9 轮实验全部失败，根因锁定为 RPⁿ 归一化系统性吞噬所有偏移。
  state_radius 全系列（v1-v5）都是在"投影之后的世界"做功，本质是观测空间的线性后处理。
  曲率方案直接改变"投影所在的世界本身"——从 RPⁿ 切换到可变曲率 Poincaré 球。

核心改动：
  1. MobiusHilbertSpace：从 RPⁿ（L2 归一化+符号对齐）→ 完整 Poincaré 球
     - exp_map(s, delta, R)：切向量 → 流形上一点（替代欧氏加法+归一化）
     - mobius_add(x, y, R)：莫比乌斯加法（带缩放因子的向量加法）
     - project_poincare(x, R)：软钳制到半径 R 的球内
     - curvature(Rp)：c = -1/R²，R = 1 + 0.5·Tanh(MLP(state_param))
  2. K 步更新从欧氏加法切换为 exp_map，曲率梯度全链路穿透（乘法累积非加法稀释）
  3. AttractorOperator 不再接收 state_radius，纯符号基演化

实验流程（四阶段）：
  Phase 1 [固定曲率基线验证]：R=1 全微调，验证 Poincaré 算子正确性
  Phase 2 [单步梯度有效性]：K=1，验证曲率→z_mean 单调变化
  Phase 3 [全 K 消融微调]：仅训练 param_encoder + curvature_net
  Phase 4 [端到端全训]：全参数训练，优化 H3 拓扑与预测精度

用法：
  python experiment_curvature_v1.py --phase 1   # 固定曲率基线
  python experiment_curvature_v1.py --phase 2   # K=1 梯度验证
  python experiment_curvature_v1.py --phase 3   # 全 K 消融
  python experiment_curvature_v1.py --phase 4   # 端到端全训
"""

import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')
warnings.filterwarnings('ignore', category=FutureWarning)

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
import sys, time, argparse

sys.path.insert(0, str(Path(__file__).parent))
from MiniAtlasV10 import AtlasV10, TrajectoryLoss, build_optimizer
from experiment_drive import (
    create_dataset_multi_rho, normalize_data, run_drive_experiment,
    LorenzDataset, step_model, run_baseline_self_driven,
    plot_drive_results, plot_baseline_comparison)

# =======================================================================
# 工具函数
# =======================================================================

def train_one_epoch(model, loader, loss_fn, optimizer, device, has_rho=True):
    model.train()
    total = total_pred = total_rho = 0
    n = 0
    all_R = []
    for batch in loader:
        if has_rho:
            x, rho_lbl = batch
            rho_lbl = rho_lbl.to(device)
        else:
            x = batch
            rho_lbl = None
        x = x.to(device)
        preds, traj = model(x)
        targs = x[:, 1:, :]
        rho_t = rho_lbl[:, :-1, :] if rho_lbl is not None else None
        losses = loss_fn(preds[:, :-1, :], targs, traj, rho_targets=rho_t)
        optimizer.zero_grad()
        losses['total'].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += losses['total']
        total_pred += losses['pred']
        total_rho += losses['rho']
        n += 1
        if 'R' in traj:
            all_R.append(traj['R'].detach())
    metrics = {'loss': total/n, 'pred': total_pred/n, 'rho': total_rho/n}
    if all_R:
        Rs = torch.cat(all_R, dim=0)
        metrics['R_mean'] = Rs.mean().item()
        metrics['R_std'] = Rs.std().item()
    return metrics


@torch.no_grad()
def eval_model(model, loader, loss_fn, device, has_rho=True):
    model.eval()
    vp = vr = 0
    n = 0
    for batch in loader:
        if has_rho:
            x, rho_lbl = batch
            rho_lbl = rho_lbl.to(device)
        else:
            x = batch
            rho_lbl = None
        x = x.to(device)
        preds, traj = model(x)
        targs = x[:, 1:, :]
        rho_t = rho_lbl[:, :-1, :] if rho_lbl is not None else None
        losses = loss_fn(preds[:, :-1, :], targs, traj, rho_targets=rho_t)
        vp += losses['pred']
        vr += losses['rho']
        n += 1
    return vp/n, vr/n


@torch.no_grad()
def measure_z_mean(model, device, mean_arr, std_arr, dt=0.02):
    """运行闭环实验并返回自驱段 z_mean。"""
    record = run_drive_experiment(
        model, device, mean_arr, std_arr, dt=dt,
        total_steps=400, drift_start=50, drift_end=50,
        rho_final=12.0, gate_threshold_ratio=2.0,
        freeze_identity=False, trigger_signal='recon', force_intervene_t=None)
    it = record['intervene_t']
    self_valid = ~np.isnan(record['pred_self'][:, 0])
    if self_valid.any():
        z_mean = record['pred_self'][self_valid][:, 2].mean()
        return z_mean, it
    return None, None


@torch.no_grad()
def eval_R_by_rho(model, device, mean_arr, std_arr, rhos, n_trajs=10):
    """按 ρ 分组测量 R（庞加莱球半径）。"""
    model.eval()
    result = {}
    for rho in rhos:
        data, labels = create_dataset_multi_rho(n_trajs=n_trajs, n_steps=80, dt=0.02, rhos=[rho])
        data_norm = (data - mean_arr) / (std_arr + 1e-8)
        rho_norm = (labels - 27.5) / 7.5
        loader = torch.utils.data.DataLoader(
            LorenzDataset(data_norm, seq_len=40, stride=20, rho_labels=rho_norm),
            batch_size=16, shuffle=False)
        all_R = []
        for x, rl in loader:
            x, rl = x.to(device), rl.to(device)
            _, traj = model(x)
            if 'R' in traj:
                all_R.append(traj['R'].cpu())
        if all_R:
            R_all = torch.cat(all_R, dim=0)
            result[rho] = {'mean': R_all.mean().item(), 'std': R_all.std().item()}
    return result


@torch.no_grad()
def measure_z_mean_by_rho(model, device, mean_arr, std_arr, rhos, n_steps=300):
    """不同 ρ 下运行纯外驱，测量预测 z_mean。越大的 ρ → 越大的 R → 越大的 z_mean。"""
    model.eval()
    result = {}
    for rho in rhos:
        data = create_dataset_multi_rho(n_trajs=3, n_steps=n_steps, dt=0.02, rhos=[rho])[0]
        data_norm = (data - mean_arr) / (std_arr + 1e-8)
        with torch.no_grad():
            preds, traj = model(torch.from_numpy(data_norm).float().to(device))
            z_pred = preds[..., 2].cpu().numpy()
            z_mean = z_pred.mean()
            z_std = z_pred.std()
        result[rho] = {'z_mean': float(z_mean * std_arr[2] + mean_arr[2]),
                       'z_std': float(z_std * std_arr[2])}
    return result


# =======================================================================
# 模型加载（从 v3 checkpoint 做手术）
# =======================================================================

def build_model(device, param_dim=8):
    """创建 Poincaré 版模型。"""
    model = AtlasV10(dim=48, sensor_dim=3, pred_dim=3, num_symbols=8, K=8,
                     rho_dim=1, window_size=32, param_dim=param_dim)
    model.to(device)
    return model


def load_surgically(model, ckpt_path, device, predict_col_init=0.1):
    """从 v3 checkpoint 加载，做模型手术适配 Poincaré 架构。

    v3 → 新架构的映射：
      - radius_net.*        → curvature_net.*（相同架构！）
      - predict.weight     [3,49] → [3,48]（去掉 state_radius 通道）
      - rho_predictor      [1,9]  → [1,param_dim]（随机重新初始化）
      - state_radius_net.*  → 丢弃
      - attractor.sym_offset → 保留（虽然不再使用）
    """
    state_dict = torch.load(ckpt_path, map_location=device)
    model_state = model.state_dict()
    load_summary = []

    # === 映射字典：旧键 → 新键 ===
    rename_map = {}
    for k in list(state_dict.keys()):
        if k.startswith('radius_net.'):
            new_k = k.replace('radius_net.', 'curvature_net.')
            rename_map[k] = new_k

    # 应用重命名
    for old_k, new_k in rename_map.items():
        state_dict[new_k] = state_dict.pop(old_k)
        load_summary.append(f"  ↳ {old_k} → {new_k}")

    # === 处理 predict（[3,49] → [3,48]）===
    if 'predict.weight' in state_dict:
        old_w = state_dict.pop('predict.weight')
        old_b = state_dict.pop('predict.bias')
        with torch.no_grad():
            model.predict.weight[:, :48] = old_w[:, :48]  # 保留前48列
            model.predict.weight[:, 48:] = predict_col_init  # 应不存在，安全处理
            model.predict.bias.copy_(old_b)
        load_summary.append(f"  ↳ predict.weight: {list(old_w.shape)} → columns 0-47 copied")
        load_summary.append(f"  ↳ predict.bias: {list(old_b.shape)} → copied")

    # === 处理 rho_predictor（[1,9] → [1,param_dim]，随机重初始化）===
    if 'rho_predictor.weight' in state_dict:
        state_dict.pop('rho_predictor.weight', None)
        state_dict.pop('rho_predictor.bias', None)
        load_summary.append("  ↳ rho_predictor: 随机重初始化（维度变化）")

    # === 丢弃 state_radius_net ===
    for k in list(state_dict.keys()):
        if 'state_radius_net' in k:
            state_dict.pop(k)
            load_summary.append(f"  ✗ {k}: 丢弃（新架构无此层）")

    # === 加载剩余参数（strict=False）===
    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    for k in missing:
        if k not in [f'curvature_net.{i}.weight' for i in [0, 2]] + \
                     [f'curvature_net.{i}.bias' for i in [0, 2]]:
            load_summary.append(f"  ? {k}: missing but non-curvature (did we drop something?)")
    for k in unexpected:
        if 'state_radius_net' not in k and 'radius_net' not in k:
            load_summary.append(f"  ! {k}: unexpected")

    print("Checkpoint 手术报告:")
    for line in load_summary:
        print(line)
    return model


# =======================================================================
# 各阶段实验
# =======================================================================

def run_phase1(model, device, mean_arr, std_arr, RHO_MEAN, RHO_STD, args):
    """Phase 1: 固定曲率基线验证（R=1）。

    全微调使算子适应 Poincaré 几何，验证 Poincaré 版能否达到与 RPⁿ 版
    相当的预测性能。
    """
    print("\n" + "=" * 60)
    print("Phase 1: 固定曲率基线验证（R=1，全微调）")
    print("=" * 60)

    # 冻结 curvature_net 输出为 R=1（强制归零 → R=1）
    with torch.no_grad():
        for p in model.curvature_net.parameters():
            p.zero_()
    for name, param in model.named_parameters():
        if 'curvature_net' in name:
            param.requires_grad = False
    print("  curvature_net 归零并冻结（R=1 精确）")

    # 所有其他层可训练
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  可训练: {trainable:,} / {total:,}")

    # --- 数据 ---
    RHOS = [20, 25, 28, 35]
    train_raw, train_rho = create_dataset_multi_rho(n_trajs=80, n_steps=200, dt=0.02, rhos=RHOS)
    val_raw, val_rho = create_dataset_multi_rho(n_trajs=20, n_steps=200, dt=0.02, rhos=RHOS)
    train_norm = (train_raw - mean_arr) / (std_arr + 1e-8)
    val_norm = (val_raw - mean_arr) / (std_arr + 1e-8)
    train_rho_norm = (train_rho - RHO_MEAN) / RHO_STD
    val_rho_norm = (val_rho - RHO_MEAN) / RHO_STD

    train_loader = torch.utils.data.DataLoader(
        LorenzDataset(train_norm, seq_len=40, stride=5, rho_labels=train_rho_norm),
        batch_size=32, shuffle=True, drop_last=True)
    val_loader = torch.utils.data.DataLoader(
        LorenzDataset(val_norm, seq_len=40, stride=10, rho_labels=val_rho_norm),
        batch_size=32, shuffle=False)

    # --- Loss ---
    loss_fn = TrajectoryLoss(rich_target=0.05)
    loss_fn.lambda_pred = 1.0
    loss_fn.lambda_rich = 0.1
    loss_fn.lambda_smooth = 0.001
    loss_fn.lambda_lyap = 0.05
    loss_fn.lambda_rho = 0.1
    loss_fn.lambda_param_smooth = 0.0

    optimizer = build_optimizer(model, lr=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # --- 初始评估 ---
    vp0, vr0 = eval_model(model, val_loader, loss_fn, device)
    z0, _ = measure_z_mean(model, device, mean_arr, std_arr)
    print(f"\n  初始: val Pred={vp0:.4f}, val Rho={vr0:.4f}, z_mean={z0:.2f}")

    # --- 训练 ---
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_metrics = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        vp, vr = eval_model(model, val_loader, loss_fn, device)
        scheduler.step()
        dt = time.time() - t0

        print(f"  Ep {epoch:2d}/{args.epochs} | "
              f"train loss={train_metrics['loss']:.4f} pred={train_metrics['pred']:.4f} | "
              f"val pred={vp:.4f} rho={vr:.4f} | {dt:.0f}s")

        if epoch % 10 == 0:
            z, _ = measure_z_mean(model, device, mean_arr, std_arr)
            print(f"  --- z_mean={z:.2f} (ep {epoch}) ---")

    total_time = time.time() - t_start
    print(f"\n  训练结束 (总用时 {total_time:.0f}s)")

    # --- 最终评估 ---
    vp1, vr1 = eval_model(model, val_loader, loss_fn, device)
    z1, _ = measure_z_mean(model, device, mean_arr, std_arr)
    print(f"\n  val Pred: {vp0:.4f} → {vp1:.4f} (Δ={vp1-vp0:+.4f})")
    print(f"  z_mean:   {z0:.2f} → {z1:.2f} (Δ={z1-z0:+.2f})")

    # --- 保存 ---
    Path("output_curvature").mkdir(exist_ok=True)
    ckpt = "output_curvature/curvature_phase1.pt"
    torch.save(model.state_dict(), ckpt)
    print(f"\nCheckpoint: {ckpt}")

    return model


def run_phase2(model, device, mean_arr, std_arr, RHO_MEAN, RHO_STD, args):
    """Phase 2: K=1 单步曲率梯度有效性验证。

    冻结所有层，只训练 curvature_net，K=1 → 单步梯度直通无衰减。
    验证 z_mean 是否随 R 单调变化（ρ 越大 → R 越大 → z_mean 越大）。
    """
    print("\n" + "=" * 60)
    print("Phase 2: 单步曲率梯度有效性（K=1, 仅 curvature_net）")
    print("=" * 60)

    # 解冻 curvature_net
    for name, param in model.named_parameters():
        if 'curvature_net' in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

    # 特殊处理：rho_predictor 需要一起训练提供梯度信号
    for name, param in model.named_parameters():
        if 'rho_predictor' in name:
            param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  可训练: {trainable:,} / {total:,}")
    for n, p in model.named_parameters():
        if p.requires_grad:
            print(f"    ✓ {n}")

    # 设置 K=1（单步思考）
    model.K = 1

    # --- 数据 ---
    RHOS = [20, 25, 28, 35]
    train_raw, train_rho = create_dataset_multi_rho(n_trajs=100, n_steps=200, dt=0.02, rhos=RHOS)
    val_raw, val_rho = create_dataset_multi_rho(n_trajs=20, n_steps=200, dt=0.02, rhos=RHOS)
    train_norm = (train_raw - mean_arr) / (std_arr + 1e-8)
    val_norm = (val_raw - mean_arr) / (std_arr + 1e-8)
    train_rho_norm = (train_rho - RHO_MEAN) / RHO_STD
    val_rho_norm = (val_rho - RHO_MEAN) / RHO_STD

    train_loader = torch.utils.data.DataLoader(
        LorenzDataset(train_norm, seq_len=40, stride=5, rho_labels=train_rho_norm),
        batch_size=32, shuffle=True, drop_last=True)
    val_loader = torch.utils.data.DataLoader(
        LorenzDataset(val_norm, seq_len=40, stride=10, rho_labels=val_rho_norm),
        batch_size=32, shuffle=False)

    # --- Loss with R_anchor supervision ---
    loss_fn = TrajectoryLoss(rich_target=0.05)
    loss_fn.lambda_pred = 1.0
    loss_fn.lambda_rich = 0.0
    loss_fn.lambda_smooth = 0.0
    loss_fn.lambda_lyap = 0.0
    loss_fn.lambda_rho = 2.0   # ρ 预测强化梯度信号
    loss_fn.lambda_param_smooth = 0.05
    # ★ ★ R_anchor: 显式监督 R-ρ 单调映射
    #    高 ρ → 大 R（缓和曲率，更大球半径 → 更舒展的空间 → 更大 z_mean）
    #    ρ_norm ∈ [-1, 1] (20→35), R ∈ [0.5, 1.5]
    #    R_target = R₀ + slope × ρ_norm, slope > 0 保证正相关
    loss_fn.lambda_R_anchor = 3.0
    loss_fn.R_anchor_slope = 0.3    # R ≈ 1.0 ± 0.3 × ρ_norm
    loss_fn.R_anchor_intercept = 1.0  # R=1 at ρ=27.5 (ρ_norm=0)

    optimizer = build_optimizer(model, lr=3e-4)

    # --- 初始 R-ρ 映射 ---
    print("\n初始 R-ρ 映射:")
    rho_R_init = eval_R_by_rho(model, device, mean_arr, std_arr, [12, 20, 25, 28, 35])
    for r in sorted(rho_R_init.keys()):
        print(f"  ρ={r:2d}: R = {rho_R_init[r]['mean']:.4f} ± {rho_R_init[r]['std']:.4f}")

    vp0, vr0 = eval_model(model, val_loader, loss_fn, device, has_rho=True)
    print(f"  val Pred={vp0:.4f}, val Rho={vr0:.4f}")

    # --- 训练 ---
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_metrics = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        vp, vr = eval_model(model, val_loader, loss_fn, device)

        epoch_info = ""
        if 'R_mean' in train_metrics:
            epoch_info = f" | R μ={train_metrics['R_mean']:.4f}±{train_metrics['R_std']:.4f}"

        print(f"  Ep {epoch:2d}/{args.epochs} | "
              f"train loss={train_metrics['loss']:.4f} pred={train_metrics['pred']:.4f} "
              f"rho={train_metrics['rho']:.4f}{epoch_info} | "
              f"val pred={vp:.4f} rho={vr:.4f} | {time.time()-t0:.0f}s")

        if epoch % 5 == 0:
            print(f"  --- R by ρ (ep {epoch}) ---")
            rho_R = eval_R_by_rho(model, device, mean_arr, std_arr, [12, 20, 25, 28, 35], n_trajs=5)
            for r in sorted(rho_R.keys()):
                print(f"    ρ={r:2d}: R = {rho_R[r]['mean']:.4f} ± {rho_R[r]['std']:.4f}")

    total_time = time.time() - t_start
    print(f"\n  训练结束 (总用时 {total_time:.0f}s)")

    # --- 最终评估 ---
    print("\n最终 R-ρ 映射:")
    rho_R_final = eval_R_by_rho(model, device, mean_arr, std_arr, [12, 20, 25, 28, 35])
    for r in sorted(rho_R_final.keys()):
        print(f"  ρ={r:2d}: R = {rho_R_final[r]['mean']:.4f} ± {rho_R_final[r]['std']:.4f}")

    # z_mean by ρ
    print("\nz_mean by ρ:")
    z_rho = measure_z_mean_by_rho(model, device, mean_arr, std_arr, [12, 20, 25, 28, 35])
    for r in sorted(z_rho.keys()):
        print(f"  ρ={r:2d}: z_mean = {z_rho[r]['z_mean']:.1f} ± {z_rho[r]['z_std']:.1f}")

    # 验证单调性
    rho_vals = sorted(rho_R_final.keys())
    R_vals = [rho_R_final[r]['mean'] for r in rho_vals]
    z_vals = [z_rho[r]['z_mean'] for r in rho_vals]
    R_mono = all(R_vals[i] <= R_vals[i+1] for i in range(len(R_vals)-1))
    z_mono = all(z_vals[i] <= z_vals[i+1] for i in range(len(z_vals)-1))
    print(f"\n  R-ρ 单调: {'✅' if R_mono else '❌'}")
    print(f"  z_mean-ρ 单调: {'✅' if z_mono else '❌'}")

    # --- 保存 ---
    Path("output_curvature").mkdir(exist_ok=True)
    ckpt = "output_curvature/curvature_phase2.pt"
    torch.save(model.state_dict(), ckpt)
    print(f"\nCheckpoint: {ckpt}")

    return model


def run_phase3(model, device, mean_arr, std_arr, RHO_MEAN, RHO_STD, args):
    """Phase 3: 全 K 消融（两阶段：先冻 param_encoder，再解冻）。

    诊断（Phase 3v1 失败）：
      R_anchor 梯度通过共享 param_encoder 被 L_pred+L_rho 主导。
      curvature_net 无法从 state_param 提取 ρ 特异信号 → R 对所有 ρ 相同。

    修复策略（两阶段）：
      Stage 1: 冻结 param_encoder，仅训 curvature_net + rho_predictor
               λ_R_anchor=10.0 确保 R-ρ 监督主导梯度
      Stage 2: 解冻 param_encoder，降 λ_R_anchor，精调
    """
    print("\n" + "=" * 60)
    print("Phase 3: 全 K 消融（两阶段：先冻 param_encoder 训 curvature，再解冻）")
    print("=" * 60)

    # ★ 从 Phase 1 checkpoint 加载（Poincaré 适配后的权重）
    if Path("output_curvature/curvature_phase1.pt").exists():
        print("  从 Phase 1 checkpoint 加载 Poincaré 适配权重...")
        sd = torch.load("output_curvature/curvature_phase1.pt", map_location=device)
        for k in list(sd.keys()):
            if 'curvature_net' in k:
                sd.pop(k)
        model.load_state_dict(sd, strict=False)
        print("  → 已加载 (curvature_net 将重新初始化)")

    model.K = 8
    # ★ 关键：重置 curvature_net 为小随机值（非全零！）
    #   全零初始化会阻断梯度（W1=0→ReLU=0→W2=0→∂/∂W1=0）
    #   小随机 W1, W2 确保梯度畅通，同时 R≈1
    model.curvature_net[0].reset_parameters()
    model.curvature_net[2].reset_parameters()
    with torch.no_grad():
        model.curvature_net[0].weight *= 0.01
        model.curvature_net[2].weight *= 0.01
        model.curvature_net[2].bias.zero_()
    print("  curvature_net: 小随机初始化（W1,W2 ~ N(0,0.01²), b2=0）")

    # --- 数据 ---
    RHOS = [20, 22, 25, 28, 30, 35]
    train_raw, train_rho = create_dataset_multi_rho(n_trajs=120, n_steps=200, dt=0.02, rhos=RHOS)
    val_raw, val_rho = create_dataset_multi_rho(n_trajs=30, n_steps=200, dt=0.02, rhos=RHOS)
    train_norm = (train_raw - mean_arr) / (std_arr + 1e-8)
    val_norm = (val_raw - mean_arr) / (std_arr + 1e-8)
    train_rho_norm = (train_rho - RHO_MEAN) / RHO_STD
    val_rho_norm = (val_rho - RHO_MEAN) / RHO_STD
    train_loader = torch.utils.data.DataLoader(
        LorenzDataset(train_norm, seq_len=40, stride=5, rho_labels=train_rho_norm),
        batch_size=32, shuffle=True, drop_last=True)
    val_loader = torch.utils.data.DataLoader(
        LorenzDataset(val_norm, seq_len=40, stride=10, rho_labels=val_rho_norm),
        batch_size=32, shuffle=False)

    # ================================================================
    # Stage 1: 冻结 param_encoder，仅训 curvature_net + rho_predictor
    # ================================================================
    print("\n" + "-" * 50)
    print("Stage 1: 冻结 param_encoder，仅训 curvature_net + rho_predictor")
    print("-" * 50)

    for p in model.parameters():
        p.requires_grad = False
    for p in model.curvature_net.parameters():
        p.requires_grad = True
    for p in model.rho_predictor.parameters():
        p.requires_grad = True

    trainable_s1 = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  可训练: {trainable_s1:,}")
    for n, p in model.named_parameters():
        if p.requires_grad:
            print(f"    ✓ {n}")

    # Loss（λ_R_anchor = 10 主导梯度）
    loss_fn = TrajectoryLoss(rich_target=0.05)
    loss_fn.lambda_pred = 1.0
    loss_fn.lambda_rich = 0.0
    loss_fn.lambda_smooth = 0.0
    loss_fn.lambda_lyap = 0.0
    loss_fn.lambda_rho = 1.0
    loss_fn.lambda_param_smooth = 0.0
    # R_target = 1.0 + 0.15 × ρ_norm  → 全在 [0.85, 1.15] 内可达
    loss_fn.lambda_R_anchor = 10.0
    loss_fn.R_anchor_slope = 0.15
    loss_fn.R_anchor_intercept = 1.0

    optimizer = build_optimizer(model, lr=3e-4)

    vp0, vr0 = eval_model(model, val_loader, loss_fn, device)
    z0, _ = measure_z_mean(model, device, mean_arr, std_arr)
    print(f"\n  初始: val Pred={vp0:.4f}, Rho={vr0:.4f}, z_mean={z0:.2f}")

    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tm = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        vp, vr = eval_model(model, val_loader, loss_fn, device)
        info = f" | R μ={tm['R_mean']:.4f}±{tm['R_std']:.4f}" if 'R_mean' in tm else ""
        print(f"  S1 Ep {epoch:2d}/{args.epochs} | "
              f"loss={tm['loss']:.4f} pred={tm['pred']:.4f} rho={tm['rho']:.4f}{info} | "
              f"val pred={vp:.4f} rho={vr:.4f} | {time.time()-t0:.0f}s", flush=True)
        if epoch % 5 == 0:
            rho_R = eval_R_by_rho(model, device, mean_arr, std_arr, [12, 20, 25, 28, 35], n_trajs=5)
            print(f"  --- R by ρ (S1 ep {epoch}) ---")
            for r in sorted(rho_R.keys()):
                print(f"    ρ={r:2d}: R = {rho_R[r]['mean']:.4f} ± {rho_R[r]['std']:.4f}")

    # ================================================================
    # Stage 2: 解冻 param_encoder，降 λ_R_anchor，精调
    # ================================================================
    print("\n" + "-" * 50)
    print("Stage 2: 解冻 param_encoder，降 λ_R_anchor，精调")
    print("-" * 50)

    for p in model.param_encoder.parameters():
        p.requires_grad = True

    loss_fn.lambda_R_anchor = 2.0
    loss_fn.lambda_rho = 0.5
    loss_fn.lambda_pred = 1.0
    loss_fn.lambda_param_smooth = 0.05

    optimizer = build_optimizer(model, lr=1e-4)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tm = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        vp, vr = eval_model(model, val_loader, loss_fn, device)
        info = f" | R μ={tm['R_mean']:.4f}±{tm['R_std']:.4f}" if 'R_mean' in tm else ""
        print(f"  S2 Ep {epoch:2d}/{args.epochs} | "
              f"loss={tm['loss']:.4f} pred={tm['pred']:.4f} rho={tm['rho']:.4f}{info} | "
              f"val pred={vp:.4f} rho={vr:.4f} | {time.time()-t0:.0f}s", flush=True)
        if epoch % 5 == 0:
            rho_R = eval_R_by_rho(model, device, mean_arr, std_arr, [12, 20, 25, 28, 35], n_trajs=5)
            print(f"  --- R by ρ (S2 ep {epoch}) ---")
            for r in sorted(rho_R.keys()):
                print(f"    ρ={r:2d}: R = {rho_R[r]['mean']:.4f} ± {rho_R[r]['std']:.4f}")

    total_time = time.time() - t_start
    print(f"\n  训练结束 (总用时 {total_time:.0f}s)")

    # --- 最终评估 ---
    rho_R_final = eval_R_by_rho(model, device, mean_arr, std_arr, [12, 20, 25, 28, 35])
    print("\n最终 R-ρ 映射:")
    for r in sorted(rho_R_final.keys()):
        print(f"  ρ={r:2d}: R = {rho_R_final[r]['mean']:.4f} ± {rho_R_final[r]['std']:.4f}")

    z_rho = measure_z_mean_by_rho(model, device, mean_arr, std_arr, [12, 20, 25, 28, 35])
    print("\nz_mean by ρ:")
    for r in sorted(z_rho.keys()):
        print(f"  ρ={r:2d}: z_mean = {z_rho[r]['z_mean']:.1f} ± {z_rho[r]['z_std']:.1f}")

    vp1, vr1 = eval_model(model, val_loader, loss_fn, device)
    z1, _ = measure_z_mean(model, device, mean_arr, std_arr)
    R_keys = sorted(rho_R_final.keys())
    R_mono = all(rho_R_final[R_keys[i]]['mean'] <= rho_R_final[R_keys[i+1]]['mean'] for i in range(len(R_keys)-1)) if len(R_keys) > 1 else False
    z_keys = sorted(z_rho.keys())
    z_mono = all(z_rho[z_keys[i]]['z_mean'] <= z_rho[z_keys[i+1]]['z_mean'] for i in range(len(z_keys)-1)) if len(z_keys) > 1 else False
    print(f"\n  val Pred: {vp0:.4f} → {vp1:.4f}") if vp1 is not None else None
    print(f"  z_mean:   {z0:.2f} → {z1:.2f}") if z1 is not None else None
    print(f"  R-ρ 单调: {'✅' if R_mono else '❌'}  z_mean-ρ 单调: {'✅' if z_mono else '❌'}")

    if R_mono:
        print("\n  ✅ R-ρ 单调！曲率已学会根据 ρ 调整空间几何。")
    else:
        print("\n  ⚠ R-ρ 未单调。曲率梯度路径可能仍有问题。")

    Path("output_curvature").mkdir(exist_ok=True)
    torch.save(model.state_dict(), "output_curvature/curvature_phase3.pt")
    print("\nCheckpoint: output_curvature/curvature_phase3.pt")
    return model


def run_phase4(model, device, mean_arr, std_arr, RHO_MEAN, RHO_STD, args):
    """Phase 4: 端到端全训（从 Phase 3 checkpoint 加载）。

    解冻全部参数，完整损失 + R_anchor 保持曲率，优化 H3 拓扑与预测精度。
    """
    print("\n" + "=" * 60)
    print("Phase 4: 端到端全训（从 Phase 3 启动，全部解冻）")
    print("=" * 60)

    # ★ 从 Phase 3 checkpoint 加载（含已训练的 curvature_net）
    if Path("output_curvature/curvature_phase3.pt").exists():
        print("  从 Phase 3 checkpoint 加载...")
        model.load_state_dict(torch.load("output_curvature/curvature_phase3.pt",
                                          map_location=device))

    model.K = 8

    for p in model.parameters():
        p.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  可训练: {trainable:,} / {total:,}")

    # --- 数据 ---
    RHOS = [20, 22, 25, 28, 30, 35]
    train_raw, train_rho = create_dataset_multi_rho(n_trajs=150, n_steps=200, dt=0.02, rhos=RHOS)
    val_raw, val_rho = create_dataset_multi_rho(n_trajs=30, n_steps=200, dt=0.02, rhos=RHOS)
    train_norm = (train_raw - mean_arr) / (std_arr + 1e-8)
    val_norm = (val_raw - mean_arr) / (std_arr + 1e-8)
    train_rho_norm = (train_rho - RHO_MEAN) / RHO_STD
    val_rho_norm = (val_rho - RHO_MEAN) / RHO_STD

    train_loader = torch.utils.data.DataLoader(
        LorenzDataset(train_norm, seq_len=40, stride=5, rho_labels=train_rho_norm),
        batch_size=32, shuffle=True, drop_last=True)
    val_loader = torch.utils.data.DataLoader(
        LorenzDataset(val_norm, seq_len=40, stride=10, rho_labels=val_rho_norm),
        batch_size=32, shuffle=False)

    # --- Loss（完整损失 + R_anchor 保持曲率）---
    loss_fn = TrajectoryLoss(rich_target=0.05)
    loss_fn.lambda_pred = 1.0
    loss_fn.lambda_rich = 0.1
    loss_fn.lambda_smooth = 0.001
    loss_fn.lambda_lyap = 0.05
    loss_fn.lambda_rho = 1.0
    loss_fn.lambda_param_smooth = 0.05
    # ★ R_anchor 保持曲率分化（λ=2 防止全训冲掉 R-ρ 映射）
    loss_fn.lambda_R_anchor = 2.0
    loss_fn.R_anchor_slope = 0.15
    loss_fn.R_anchor_intercept = 1.0

    optimizer = build_optimizer(model, lr=5e-5)

    # --- 初始评估 ---
    vp0, vr0 = eval_model(model, val_loader, loss_fn, device)
    z0, it0 = measure_z_mean(model, device, mean_arr, std_arr)
    print(f"\n  初始: val Pred={vp0:.4f}, Rho={vr0:.4f}, z_mean={z0:.2f}")

    # --- 训练 ---
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_metrics = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        vp, vr = eval_model(model, val_loader, loss_fn, device)

        R_str = ""
        if 'R_mean' in train_metrics:
            R_str = f" | R μ={train_metrics['R_mean']:.4f}±{train_metrics['R_std']:.4f}"

        print(f"  Ep {epoch:2d}/{args.epochs} | "
              f"train loss={train_metrics['loss']:.4f} pred={train_metrics['pred']:.4f} "
              f"rho={train_metrics['rho']:.4f}{R_str} | "
              f"val pred={vp:.4f} rho={vr:.4f} | {time.time()-t0:.0f}s")

        if epoch % 10 == 0:
            print(f"  --- R by ρ & z_mean (ep {epoch}) ---")
            rho_R = eval_R_by_rho(model, device, mean_arr, std_arr, [12, 20, 25, 28, 35], n_trajs=5)
            for r in sorted(rho_R.keys()):
                print(f"    ρ={r:2d}: R = {rho_R[r]['mean']:.4f}")
            z, _ = measure_z_mean(model, device, mean_arr, std_arr)
            print(f"    z_mean={z:.2f}")

    total_time = time.time() - t_start
    print(f"\n  训练结束 (总用时 {total_time:.0f}s)")

    # --- 最终评估 ---
    print("\n最终 R-ρ 映射:")
    rho_R_final = eval_R_by_rho(model, device, mean_arr, std_arr, [12, 20, 25, 28, 35])
    for r in sorted(rho_R_final.keys()):
        print(f"  ρ={r:2d}: R = {rho_R_final[r]['mean']:.4f} ± {rho_R_final[r]['std']:.4f}")

    z_rho = measure_z_mean_by_rho(model, device, mean_arr, std_arr, [12, 20, 25, 28, 35])
    print("\nz_mean by ρ:")
    for r in sorted(z_rho.keys()):
        print(f"  ρ={r:2d}: z_mean = {z_rho[r]['z_mean']:.1f} ± {z_rho[r]['z_std']:.1f}")

    vp1, vr1 = eval_model(model, val_loader, loss_fn, device)
    z1, _ = measure_z_mean(model, device, mean_arr, std_arr)
    print(f"\n  val Pred: {vp0:.4f} → {vp1:.4f} (Δ={vp1-vp0:+.4f})")
    print(f"  z_mean:   {z0:.2f} → {z1:.2f} (Δ={z1-z0:+.2f})")

    # 验收
    rho_keys = sorted(rho_R_final.keys())
    R_vals = [rho_R_final[r]['mean'] for r in rho_keys]
    z_vals = [z_rho[r]['z_mean'] for r in rho_keys]
    R_mono = all(R_vals[i] <= R_vals[i+1] for i in range(len(R_vals)-1))
    z_mono = all(z_vals[i] <= z_vals[i+1] for i in range(len(z_vals)-1))
    print(f"\n  R-ρ 单调: {'✅' if R_mono else '❌'}")
    print(f"  z_mean-ρ 单调: {'✅' if z_mono else '❌'}")

    if z1 is not None and z0 is not None:
        z_delta = z0 - z1
        if z_delta > 5:
            print(f"\n  🎉 z_mean 暴跌 {z_delta:.1f}（{z0:.1f} → {z1:.1f}）")
        elif z_delta > 2:
            print(f"\n  ✅ z_mean 显著改善（{z0:.1f} → {z1:.1f}, Δ=-{z_delta:.1f}）")
        else:
            print(f"\n  ⚠ z_mean 变化不足（{z0:.1f} → {z1:.1f}, Δ={z_delta:+.1f}）")

    # --- 闭环实验 ---
    print("\n" + "=" * 55)
    print("★ 闭环实验: 检测 → 干预 → 预测")
    print("=" * 55)
    record = run_drive_experiment(
        model, device, mean_arr, std_arr, dt=0.02,
        total_steps=400, drift_start=50, drift_end=50,
        rho_final=12.0, gate_threshold_ratio=2.0,
        freeze_identity=False, trigger_signal='recon')
    plot_drive_results(record, save_dir='output_curvature')

    print("\n纯自驱基线实验:")
    self_traj, self_gates = run_baseline_self_driven(
        model, device, mean_arr, std_arr, dt=0.02, total_steps=300)
    plot_baseline_comparison(self_traj, self_gates, save_dir='output_curvature')

    # --- 保存 ---
    ckpt = "output_curvature/curvature_phase4.pt"
    torch.save(model.state_dict(), ckpt)
    print(f"\nCheckpoint: {ckpt}")

    return model


# =======================================================================
# 主流程
# =======================================================================

def main():
    parser = argparse.ArgumentParser(description='实验 v6: 参数化流形曲率')
    parser.add_argument('--phase', type=int, default=1, choices=[1, 2, 3, 4],
                        help='实验阶段 (1=固定曲率基线, 2=单步梯度, 3=全K消融, 4=端到端)')
    parser.add_argument('--epochs', type=int, default=30,
                        help='训练轮次')
    parser.add_argument('--load', type=str,
                        default='output_param_proj/param_proj_v3_ep20.pt',
                        help='起始 checkpoint (v3 基座)')
    parser.add_argument('--param-dim', type=int, default=8,
                        help='state_param 维度')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"设备: {device}")
    print(f"实验阶段: {args.phase}")
    print(f"起始 checkpoint: {args.load}")
    print("=" * 60)

    # --- 标准化常量 ---
    ref_raw, _ = create_dataset_multi_rho(n_trajs=50, n_steps=200, dt=0.02)
    _, mean_arr, std_arr = normalize_data(ref_raw)
    RHO_MEAN, RHO_STD = 27.5, 7.5
    print(f"  标准化: mean={mean_arr}, std={std_arr}")

    # --- 模型 ---
    if args.load and Path(args.load).exists():
        print(f"\n从 {args.load} 加载 ...")
        model = build_model(device, param_dim=args.param_dim)
        model = load_surgically(model, args.load, device)
    else:
        print(f"\n从头初始化 ...")
        model = build_model(device, param_dim=args.param_dim)

    # 初始 R-ρ 映射
    if model.param_dim > 0:
        print("\n初始 R-ρ 映射:")
        rho_R = eval_R_by_rho(model, device, mean_arr, std_arr, [12, 20, 25, 28, 35])
        for r in sorted(rho_R.keys()):
            print(f"  ρ={r:2d}: R = {rho_R[r]['mean']:.4f} ± {rho_R[r]['std']:.4f}")

    # --- 运行指定阶段 ---
    phase_fns = {1: run_phase1, 2: run_phase2, 3: run_phase3, 4: run_phase4}
    fn = phase_fns[args.phase]

    model = fn(model, device, mean_arr, std_arr, RHO_MEAN, RHO_STD, args)

    print(f"\nPhase {args.phase} 完成。")
    print("输出目录: output_curvature/")


if __name__ == '__main__':
    main()
