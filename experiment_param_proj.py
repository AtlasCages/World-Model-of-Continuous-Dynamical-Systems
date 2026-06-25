"""
实验：参数化投影 — 让投影半径 R = f(state_param)

核心假设：
  mobius.project() 固定 R=1 是 RP^n 钉死一切偏移的根因。
  让 R 从 state_param 解码，不同 ρ → 不同 R → 状态分布在可变半径球面上。

核心理念：
  对于 ρ=28: R ≈ 1.0（保持原有动力学）
  对于 ρ=12: R ≈ 0.5-0.6（收缩球面半径，匹配低能量系统）

训练策略：
  - 冻结全部，仅训练 radius_net + param_encoder
  - 多 ρ 数据 [20, 25, 28, 35]
  - 目标：让 L_rho 最小化

验证：
  训练后运行 z_mean 测量 → 如果 R 有效，z_mean 应显著下降（原 RP^n 牢笼被打破）
"""

import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')
warnings.filterwarnings('ignore', category=FutureWarning)

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
import sys, time

sys.path.insert(0, str(Path(__file__).parent))
from MiniAtlasV10 import AtlasV10, TrajectoryLoss, build_optimizer
from experiment_drive import (
    generate_lorenz_trajectory, lorenz_dynamics, rk4_step,
    normalize_data, run_drive_experiment, create_dataset_multi_rho,
    LorenzDataset)

# =======================================================================
# 工具函数
# =======================================================================

def train_one_epoch(model, loader, loss_fn, optimizer, device):
    model.train()
    total_loss = total_pred = total_rho = 0
    all_radii = []
    n = 0
    for x, rho_lbl in loader:
        x, rho_lbl = x.to(device), rho_lbl.to(device)
        preds, traj = model(x)
        targs = x[:, 1:, :]
        losses = loss_fn(preds[:, :-1, :], targs, traj, rho_targets=rho_lbl[:, :-1, :])
        optimizer.zero_grad()
        losses['total'].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += losses['total'].item()
        total_pred += losses['pred']
        total_rho += losses['rho']
        n += 1
        if 'radius' in traj:
            all_radii.append(traj['radius'].detach())
    metrics = {
        'loss': total_loss / n,
        'pred': total_pred / n,
        'rho': total_rho / n,
    }
    if all_radii:
        radii = torch.cat(all_radii, dim=0)
        metrics['R_mean'] = radii.mean().item()
        metrics['R_std'] = radii.std().item()
        metrics['R_min'] = radii.min().item()
        metrics['R_max'] = radii.max().item()
    return metrics


@torch.no_grad()
def eval_model(model, loader, loss_fn, device):
    model.eval()
    total_pred = total_rho = 0
    n = 0
    for x, rho_lbl in loader:
        x, rho_lbl = x.to(device), rho_lbl.to(device)
        preds, traj = model(x)
        targs = x[:, 1:, :]
        losses = loss_fn(preds[:, :-1, :], targs, traj, rho_targets=rho_lbl[:, :-1, :])
        total_pred += losses['pred']
        total_rho += losses['rho']
        n += 1
    return total_pred / n, total_rho / n


@torch.no_grad()
def measure_z_mean(model, device, mean_arr, std_arr, dt=0.02):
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
def eval_by_rho(model, device, mean_arr, std_arr, rhos, n_trajs=10):
    """按 ρ 分组评估半径值，验证 R(ρ=35) > R(ρ=20)"""
    model.eval()
    radii_by_rho = {}
    for rho in rhos:
        data, labels = create_dataset_multi_rho(n_trajs=n_trajs, n_steps=100, dt=0.02, rhos=[rho])
        data_norm = (data - mean_arr) / (std_arr + 1e-8)
        rho_norm = (labels - 27.5) / 7.5
        loader = torch.utils.data.DataLoader(
            LorenzDataset(data_norm, seq_len=40, stride=20, rho_labels=rho_norm),
            batch_size=16, shuffle=False)
        all_R = []
        for x, rho_lbl in loader:
            x, rho_lbl = x.to(device), rho_lbl.to(device)
            _, traj = model(x)
            if 'radius' in traj:
                all_R.append(traj['radius'].cpu())
        if all_R:
            R_all = torch.cat(all_R, dim=0)
            radii_by_rho[rho] = {
                'mean': R_all.mean().item(),
                'std': R_all.std().item(),
            }
    return radii_by_rho


# =======================================================================
# 主流程
# =======================================================================

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"设备: {device}")
print("=" * 60)
print("参数化投影实验：R = f(state_param)，目标最小化 L_rho")
print("=" * 60)

# --- 标准化 ---
ref_raw, _ = create_dataset_multi_rho(n_trajs=50, n_steps=200, dt=0.02)
_, mean_arr, std_arr = normalize_data(ref_raw)
RHO_MEAN, RHO_STD = 27.5, 7.5

# --- 模型 ---
LOAD = "checkpoints/drive_dual_stream_param8_dual_rho_probs.pt"
print(f"\n基座: {LOAD}")
model = AtlasV10(dim=48, sensor_dim=3, pred_dim=3, num_symbols=8, K=8,
                 rho_dim=1, window_size=32, param_dim=8, cond_z_dim=3)
state_dict = torch.load(LOAD, map_location=device)
model.load_state_dict(state_dict, strict=False)  # radius_net 不在 ckpt → 零初始化
model.to(device)

# 验证 radius_net 初始输出
sp_test = torch.randn(4, 8, device=device)
R_init = (1.0 + 0.7 * model.radius_net(sp_test)).squeeze(-1)
print(f"  radius_net 初始 R: μ={R_init.mean().item():.4f}, "
      f"范围 [{R_init.min().item():.4f}, {R_init.max().item():.4f}]")
assert abs(R_init.mean().item() - 1.0) < 0.01, "radius_net 初始值应 ≈ 1.0"

# --- 冻结策略 ---
# 冻结所有参数，再解冻 radius_net + param_encoder
for p in model.parameters():
    p.requires_grad = False
for n, p in model.named_parameters():
    if 'radius_net' in n or 'param_encoder' in n:
        p.requires_grad = True

trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in model.parameters())
print(f"  可训练参数: {trainable_params:,} / {total_params:,} "
      f"(radius_net + param_encoder)")

# 列出可训练参数的名称
print("  可训练层:")
for n, p in model.named_parameters():
    if p.requires_grad:
        print(f"    - {n} ({p.numel()} params)")

# --- 数据 ---
RHOS = [20, 25, 28, 35]
print(f"\n训练 ρ 值: {RHOS}")
train_raw, train_rho = create_dataset_multi_rho(
    n_trajs=80, n_steps=200, dt=0.02, rhos=RHOS)
val_raw, val_rho = create_dataset_multi_rho(
    n_trajs=20, n_steps=200, dt=0.02, rhos=RHOS)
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
loss_fn.lambda_pred = 1.0        # 保留预测梯度（唯一能传回 radius_net 的路径）
loss_fn.lambda_rich = 0.0        # 冻结层已学到流形
loss_fn.lambda_smooth = 0.001    # 微量平滑
loss_fn.lambda_lyap = 0.0        # 冻结层已稳定
loss_fn.lambda_rho = 2.0         # ★ 主要目标
loss_fn.lambda_param_smooth = 0.5  # state_param 慢变量平滑

optimizer = build_optimizer(model, lr=1e-4)

print(f"\nLoss 配置:")
print(f"  λ_pred={loss_fn.lambda_pred}, λ_rho={loss_fn.lambda_rho}")
print(f"  λ_smooth={loss_fn.lambda_smooth}, λ_param_smooth={loss_fn.lambda_param_smooth}")

# ================================================================
# 训练前评估
# ================================================================

print("\n" + "=" * 60)
print("训练前评估")
print("=" * 60)

# 按 ρ 的半径分布
print("\n按 ρ 分组的初始半径分布:")
rho_R = eval_by_rho(model, device, mean_arr, std_arr, RHOS, n_trajs=10)
for rho in sorted(rho_R.keys()):
    info = rho_R[rho]
    print(f"  ρ={rho:2d}: R = {info['mean']:.4f} ± {info['std']:.4f}")

# L_rho
val_pred0, val_rho0 = eval_model(model, val_loader, loss_fn, device)
print(f"\n  val Pred = {val_pred0:.4f}, val Rho = {val_rho0:.4f}")

# z_mean
print("\nz_mean 测量...")
z0, it0 = measure_z_mean(model, device, mean_arr, std_arr)
print(f"  z_mean = {z0:.2f}, intervene_t = {it0}")

# 梯度检查
sp_check = torch.randn(4, 8, device=device)
R_check = (1.0 + 0.7 * model.radius_net(sp_check))
R_check.sum().backward()
r_grad = sum(p.grad.norm().item() for p in model.radius_net.parameters()
             if p.grad is not None)
print(f"\n  radius_net 梯度检查: {r_grad:.8f} {'✅' if r_grad > 0 else '❌ 检查梯度路径'}")

pe_grad = sum(p.grad.norm().item() for p in model.param_encoder.parameters()
              if p.grad is not None)
print(f"  param_encoder 梯度检查: {pe_grad:.8f} {'✅' if pe_grad > 0 else '❌'}")

# ================================================================
# 训练
# ================================================================

N_EPOCHS = 15
print(f"\n{'=' * 60}")
print(f"训练 {N_EPOCHS} 轮")
print("=" * 60)

t_start = time.time()
for epoch in range(1, N_EPOCHS + 1):
    t0 = time.time()
    train_metrics = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
    vp, vr = eval_model(model, val_loader, loss_fn, device)
    t_elapsed = time.time() - t0

    stats = (f"Epoch {epoch:2d}/{N_EPOCHS} | "
             f"train loss={train_metrics['loss']:.4f} pred={train_metrics['pred']:.4f} "
             f"rho={train_metrics['rho']:.4f} | "
             f"R μ={train_metrics.get('R_mean', 0):.4f} "
             f"[{train_metrics.get('R_min', 0):.3f},{train_metrics.get('R_max', 0):.3f}] | "
             f"val pred={vp:.4f} rho={vr:.4f} | {t_elapsed:.0f}s")
    print(stats)

    # 每 5 轮输出按 ρ 的半径分布
    if epoch % 5 == 0 or epoch == N_EPOCHS:
        print("  按 ρ 分组的半径分布:")
        rho_R = eval_by_rho(model, device, mean_arr, std_arr, RHOS, n_trajs=5)
        for rho in sorted(rho_R.keys()):
            info = rho_R[rho]
            print(f"    ρ={rho:2d}: R = {info['mean']:.4f} ± {info['std']:.4f}")

total_time = time.time() - t_start
print(f"\n训练完成（{total_time:.0f}s）")

# ================================================================
# 训练后评估
# ================================================================

print("\n" + "=" * 60)
print("训练后评估")
print("=" * 60)

# 按 ρ 的半径分布
print("\n按 ρ 分组的最终半径分布:")
rho_R_final = eval_by_rho(model, device, mean_arr, std_arr, [12, 20, 25, 28, 35], n_trajs=10)
for rho in sorted(rho_R_final.keys()):
    info = rho_R_final[rho]
    print(f"  ρ={rho:2d}: R = {info['mean']:.4f} ± {info['std']:.4f}")

# L_rho
val_pred1, val_rho1 = eval_model(model, val_loader, loss_fn, device)
print(f"\n  val Pred: {val_pred0:.4f} → {val_pred1:.4f} (Δ={val_pred1-val_pred0:+.4f})")
print(f"  val Rho:  {val_rho0:.4f} → {val_rho1:.4f} (Δ={val_rho1-val_rho0:+.4f})")

# z_mean
print("\nz_mean 测量...")
z1, it1 = measure_z_mean(model, device, mean_arr, std_arr)
print(f"  z_mean = {z1:.2f} (之前 {z0:.2f}, Δ={z1-z0:+.2f})")
print(f"  intervene_t = {it1} (之前 {it0})")

# ================================================================
# 结论判断
# ================================================================

print("\n" + "=" * 60)
print("结论")
print("=" * 60)

# 检查 R 是否按 ρ 分离（H1）
if len(rho_R_final) >= 2:
    rho_keys = sorted(rho_R_final.keys())
    R_diff = rho_R_final[rho_keys[-1]]['mean'] - rho_R_final[rho_keys[0]]['mean']
    if R_diff > 0.05:
        print(f"  ✅ H1: R 已按 ρ 分离（ΔR={R_diff:.4f} 从 ρ={rho_keys[0]} 到 ρ={rho_keys[-1]}）")
    else:
        print(f"  ⚠ H1: R 未显著分离（ΔR={R_diff:.4f}）")
else:
    print(f"  ⚠ 缺少多 ρ 数据")

# 检查 L_rho 是否下降
rho_delta = val_rho0 - val_rho1
if rho_delta > 0:
    print(f"  ✅ L_rho 下降 {rho_delta:.4f} ✓")
else:
    print(f"  ⚠ L_rho 未改善（{rho_delta:+.4f}）")

# 检查 z_mean 是否下降
if z1 is not None and z0 is not None:
    z_delta = z0 - z1
    if z_delta > 3:
        print(f"\n  🎉 实锤！z_mean 暴跌 {z_delta:.1f}（{z0:.1f} → {z1:.1f}）")
        print(f"  RP^n 归一化牢笼已被参数化投影彻底击穿！")
    elif z_delta > 1:
        print(f"\n  ✅ z_mean 显著改善（{z0:.1f} → {z1:.1f}, Δ=-{z_delta:.1f}）")
    elif z_delta > 0:
        print(f"\n  🔄 z_mean 略有改善（{z0:.1f} → {z1:.1f}, Δ=-{z_delta:.1f}），需要更多训练？")
    else:
        print(f"\n  ⚠ z_mean 未改善（{z0:.1f} → {z1:.1f}, Δ={z_delta:+.1f}）")
        print(f"  R 有分离但不足以影响 z_mean，可能需要重新设计 radius_net")
else:
    print("\n  ⚠ z_mean 测量失败")

# --- 保存 checkpoint ---
CHECKPOINT_DIR = Path("output_param_proj")
CHECKPOINT_DIR.mkdir(exist_ok=True)
cp_path = CHECKPOINT_DIR / "param_proj_ep15.pt"
torch.save(model.state_dict(), cp_path)
print(f"\nCheckpoint 保存至: {cp_path}")

print(f"\n完毕。（总用时 {total_time:.0f}s）")
