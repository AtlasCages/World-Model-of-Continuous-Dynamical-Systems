"""
实验：强制 w_g=1.0 锁死结论（极简版）

架构怀疑链：
  cond_bias 被有效激活（max=0.228）→ 但 w_g ≈ 0.33 稀释 2/3 → z_mean 不动

    如果 本实验 z_mean 跌 → 实锤：根因就是 softmax 竞争稀释
    如果 本实验 z_mean 不动 → 根因更深（RP^n 归一化等）

实验设计：
  - 设置 model._force_g_only = True → w_g=1.0, w_a=w_i=0
  - 关闭算子竞争，单走 GoalOperator + 残差偏置
  - 冻结全部，仅训练 cond_bias（960 params）
  - 10 轮训练，λ_ρ=2.0
  - 训练前后各测一次 z_mean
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
    return total_loss/n, total_pred/n, total_rho/n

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
    return total_pred/n, total_rho/n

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
        gate_mean = record['gate'][it+1:].mean()
        return z_mean, gate_mean
    return None, None

# =======================================================================
# 主流程
# =======================================================================

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"设备: {device}")
print("=" * 55)
print("强制 w_g=1.0 锁死结论实验")
print("=" * 55)

# --- 标准化 ---
ref_raw, _ = create_dataset_multi_rho(n_trajs=50, n_steps=200, dt=0.02)
_, mean_arr, std_arr = normalize_data(ref_raw)
RHO_MEAN, RHO_STD = 27.5, 7.5

# --- 模型 ---
LOAD = "checkpoints/drive_dual_stream_param8_dual_rho_probs.pt"
model = AtlasV10(dim=48, sensor_dim=3, pred_dim=3, num_symbols=8, K=8,
                 rho_dim=1, window_size=32, param_dim=8, cond_z_dim=3)
state_dict = torch.load(LOAD, map_location=device)
model.load_state_dict(state_dict, strict=False)
model.to(device)

# ★ 强制 w_g=1.0，关闭竞争
model._force_g_only = True
print("\n★ 强制 w_g=1.0, w_a=w_i=0 — 关闭算子竞争")

# --- 冻结：仅 cond_bias ---
for p in model.parameters():
    p.requires_grad = False
for n, p in model.named_parameters():
    if 'goal_op.cond_bias' in n:
        p.requires_grad = True
n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"  可训练参数: {n_trainable:,}（仅 cond_bias）")

# --- 数据 ---
train_raw, train_rho = create_dataset_multi_rho(
    n_trajs=80, n_steps=200, dt=0.02, rhos=[20,22,25,28,30,35])
val_raw, val_rho = create_dataset_multi_rho(
    n_trajs=20, n_steps=200, dt=0.02, rhos=[20,22,25,28,30,35])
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
loss_fn.lambda_rho = 2.0

optimizer = build_optimizer(model, lr=1e-4)

# ================================================================
# 训练 + 测量
# ================================================================

# 训练前
print("\n训练前 z_mean 测量...")
z0, g0 = measure_z_mean(model, device, mean_arr, std_arr)
print(f"  z_mean = {z0:.2f}, Gate = {g0:.4f}")

val_pred0, val_rho0 = eval_model(model, val_loader, loss_fn, device)
print(f"  val Pred = {val_pred0:.4f}, val Rho = {val_rho0:.4f}")

# 验证 cond_bias 梯度路径通畅
sp = torch.randn(4, 8, device=device)
bias0 = model.goal_op.cond_bias(sp)
print(f"  cond_bias 初始输出: μ={bias0.abs().mean().item():.4f}")
bias0.sum().backward()
grad_norm = sum(p.grad.norm().item() for p in model.goal_op.cond_bias.parameters() if p.grad is not None)
print(f"  cond_bias 梯度范数: {grad_norm:.6f}  {'✅' if grad_norm > 0 else '❌'}")

# 训练
print(f"\n训练 10 轮...")
for epoch in range(1, 11):
    t0 = time.time()
    tl, tp, tr = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
    vp, vr = eval_model(model, val_loader, loss_fn, device)
    bias_mu = model.goal_op.cond_bias(sp).abs().mean().item()
    print(f"  Epoch {epoch:2d}/10 | train {tl:.4f} (pred={tp:.4f} rho={tr:.4f}) | "
          f"val pred={vp:.4f} rho={vr:.4f} | bias μ={bias_mu:.4f} | {time.time()-t0:.0f}s")

# 训练后
print("\n训练后 z_mean 测量...")
z1, g1 = measure_z_mean(model, device, mean_arr, std_arr)
print(f"  z_mean = {z1:.2f}, Gate = {g1:.4f}")

val_pred1, val_rho1 = eval_model(model, val_loader, loss_fn, device)
print(f"  val Pred = {val_pred1:.4f}, val Rho = {val_rho1:.4f}")

# ================================================================
# 结论
# ================================================================
print("\n" + "=" * 55)
print("结果")
print("=" * 55)
print(f"\n  z_mean: {z0:.2f} → {z1:.2f} (Δ={z1-z0:+.2f})")
print(f"  Pred:   {val_pred0:.4f} → {val_pred1:.4f}")
print(f"  Rho:    {val_rho0:.4f} → {val_rho1:.4f}")

if z1 is not None and z0 is not None:
    delta = z0 - z1
    if delta > 3:
        print(f"\n  ✅ 实锤！w_g=1.0 下 z_mean 暴跌 {delta:.1f}")
        print(f"    根因就是 softmax 竞争稀释条件信号")
        print(f"    接下来改架构有明确的收益预期")
    elif delta > 1:
        print(f"\n  ✅ 有效改善（z_mean ↓{delta:.1f}），竞争稀释是重要因素但不是全部")
    else:
        print(f"\n  ⚠ z_mean 变化 {delta:+.1f} —— 根因比竞争加权更深")
        print(f"    可能是 RP^n 归一化抹平所有偏移，或 cond_bias 本身不够强")
        print(f"    需要重新思考状态空间设计")

print(f"\n完毕。")
