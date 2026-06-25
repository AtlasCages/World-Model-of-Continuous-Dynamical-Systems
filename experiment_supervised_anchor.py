"""
实验：监督式符号基重排（Supervised Symbol Base Rearrangement）

问题诊断：
  L_rho 的梯度经 K=8 步循环展开 + 三层神经调制器竞争加权后，
  到达 cond_proj 时已极度微弱（可能仅为 L_pred 梯度的 1/100）。
  在 30 轮内移动 z_mean 5+ 个单位，相当于"愚公移山"。

核心方案（诊断加速器）：
  直接告诉符号基"ρ=28 的轨迹和 ρ=12 的轨迹，应该对应完全不同的符号配置"，
  用外部监督信号强制拉大表征距离，绕过 L_rho 的间接梯度路径。

  冻结 cond_proj，只训练 compressor（param_dim → z_dim 的压缩映射）。
  梯度路径：L_anchor → symbol_rep → cond_offset → frozen cond_proj → z → compressor

实验假设：
  - 成功（z_mean 从 22.4→<18）：瓶颈在训练策略，应转向优化 L_rho 梯度传递效率
  - 失败（z_mean 不动）：符号基机制无法承载连续流形变形，需架构重构

锚点损失设计：
  - MarginLoss：ρ=12 和 ρ=28 的 symbol_rep 质心距 ≥ margin
  - 保序约束：质心在主方向上的投影顺序与 ρ 值顺序一致
  - ρ ∈ [12, 14, 20, 24, 28] 五个值，确保中间 ρ 的表征也不混淆

监控指标：
  1. z_mean（自驱轨迹 z 分量均值）— 主目标
  2. 符号基利用均匀性（softmax 熵）— 检查符号崩塌
  3. Pred loss 稳定性 — 检查重排是否破坏动力学
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import sys, time, argparse
from copy import deepcopy

sys.path.insert(0, str(Path(__file__).parent))
from MiniAtlasV10 import AtlasV10, TrajectoryLoss, build_optimizer
from experiment_drive import (
    generate_lorenz_trajectory, lorenz_dynamics, rk4_step,
    normalize_data, run_drive_experiment, create_dataset_multi_rho,
    LorenzDataset, train_model)


# =======================================================================
# 1. 锚点损失函数
# =======================================================================

def compute_anchor_loss(centroids, rhos, margin=1.0, lambda_order=0.5):
    """计算 symbol_rep 质心之间的 MarginLoss + 保序约束。

    参数
    ----------
    centroids : [N, dim]  — N 个 ρ 值各自的 symbol_rep 质心
    rhos : [N]            — 对应的 ρ 值（已排序）
    margin : float        — 质心间最小距离
    lambda_order : float  — 保序损失权重

    返回
    -------
    losses : dict
    """
    N = centroids.shape[0]
    device = centroids.device

    # --- 分离损失：所有 ρ 对 ≥ margin ---
    D = torch.cdist(centroids, centroids)  # [N, N]
    mask = ~torch.eye(N, dtype=torch.bool, device=device)
    L_sep = F.relu(margin - D[mask]).mean()

    # --- 保序约束：质心距离应与 ρ 差异成比例 ---
    rho_diff = torch.abs(rhos.unsqueeze(0) - rhos.unsqueeze(1))  # [N, N]
    # 归一化到 [0, 1]
    D_norm = D / (D[mask].max() + 1e-8)
    R_norm = rho_diff / (rho_diff[mask].max() + 1e-8)
    L_order = F.mse_loss(D_norm[mask], R_norm[mask])

    # --- 监控：是否有符号崩塌（质心间最小距离）---
    min_dist = D[mask].min().item()

    return {
        'total': L_sep + lambda_order * L_order,
        'sep': L_sep,
        'order': L_order,
        'min_dist': min_dist,
        'mean_dist': D[mask].mean().item(),
    }


# =======================================================================
# 2. 锚点数据集生成
# =======================================================================

def generate_anchor_data(rhos, n_per_rho, n_steps, dt,
                          mean_arr, std_arr, seed=None):
    """生成监督式符号基重排的训练数据。

    对每个 ρ 值，用相同的初始条件生成轨迹（消除初始条件干扰，纯化 ρ 效应）。
    返回标准化后的数据。

    参数
    ----------
    rhos : list[float]
    n_per_rho : int
    n_steps : int
    mean_arr, std_arr : 标准化常量

    返回
    -------
    data : [B, L, 3]   标准化传感器值
    rho_labels : [B]   每个轨迹对应的 ρ 值
    """
    if seed is not None:
        np.random.seed(seed)
    rng = np.random.RandomState(seed if seed is not None else 42)

    # 固定初始条件（跨 ρ 共享）
    init_conditions = []
    for _ in range(n_per_rho):
        init = np.array([1.0, 1.0, 1.0]) + rng.uniform(-3, 3, size=3)
        init_conditions.append(init)

    all_trajs = []
    all_rhos = []

    for rho in rhos:
        for init in init_conditions:
            traj = generate_lorenz_trajectory(n_steps, dt, init.copy(), rho=rho)
            norm_traj = (traj - mean_arr) / (std_arr + 1e-8)
            all_trajs.append(norm_traj)
            all_rhos.append(rho)

    data = np.stack(all_trajs, axis=0).astype(np.float32)       # [B, L, 3]
    rho_labels = np.array(all_rhos, dtype=np.float32)            # [B]
    return data, rho_labels


# =======================================================================
# 3. 监控工具
# =======================================================================

def compute_symbol_entropy(probs):
    """计算符号基利用均匀性（高熵 = 均匀利用，低熵 = 崩塌）。

    参数
    ----------
    probs : [B, L, K, num_sym]

    返回
    -------
    entropy : float  对所有 (B, L, K) 平均的熵（以 bit 为单位）
    """
    # 对所有时间步平均
    p = probs.mean(dim=(0, 1, 2))  # [num_sym]
    entropy = -(p * (p + 1e-10).log2()).sum().item()
    return entropy / np.log2(probs.shape[-1])  # 归一化到 [0, 1]


def compute_pred_loss(model, val_loader, device):
    """在验证集上计算 Pred loss（监控动力学稳定性）。"""
    model.eval()
    total_pred_loss = 0.0
    n_batches = 0
    with torch.no_grad():
        for batch in val_loader:
            x = batch.to(device)
            predictions, traj = model(x)
            targets = x[:, 1:, :]
            preds = predictions[:, :-1, :]
            loss = F.mse_loss(preds, targets)
            total_pred_loss += loss.item()
            n_batches += 1
    return total_pred_loss / n_batches if n_batches > 0 else 0.0


def run_z_mean_measurement(model, device, mean_arr, std_arr, dt=0.02,
                            rho_final=12.0, total_steps=400):
    """运行闭环实验并返回 z_mean。"""
    record = run_drive_experiment(
        model, device, mean_arr, std_arr, dt=dt,
        total_steps=total_steps,
        drift_start=50, drift_end=50,
        rho_final=rho_final,
        gate_threshold_ratio=2.0,
        freeze_identity=False,
        trigger_signal='recon',
        force_intervene_t=None)

    it = record['intervene_t']
    self_valid = ~np.isnan(record['pred_self'][:, 0])
    if self_valid.any():
        self_part = record['pred_self'][self_valid]
        z_mean = self_part[:, 2].mean()
        gate_mean = record['gate'][it+1:].mean()
        return z_mean, gate_mean, record
    return None, None, record


# =======================================================================
# 4. 冻结／解冻工具
# =======================================================================

def set_trainable_cond_symbols(model, unfreeze_cond_proj=False):
    """冻结所有参数，仅解冻 ConditionedSymbols。

    参数
    ----------
    unfreeze_cond_proj : bool
        False = 仅 compressor（用于诊断秩瓶颈）
        True  = compressor + cond_proj 全解冻（完整 ConditionedSymbols）
    """
    # 先全部冻结
    for param in model.parameters():
        param.requires_grad = False

    trainable_names = []
    for name, param in model.named_parameters():
        if 'attractor.cond.compressor' in name:
            param.requires_grad = True
            trainable_names.append(name)
        if unfreeze_cond_proj and 'attractor.cond.cond_proj' in name:
            param.requires_grad = True
            trainable_names.append(name)

    trainable_count = len(trainable_names)
    for n in trainable_names:
        print(f"  ✓ {n} — 可训练")

    frozen_count = sum(1 for p in model.parameters() if not p.requires_grad)

    mode = "compressor+cond_proj（完整 ConditionedSymbols）" if unfreeze_cond_proj else "仅 compressor"
    print(f"\n  冻结 {frozen_count} 组参数，解冻 {trainable_count} 组参数（{mode}）")

    if not unfreeze_cond_proj:
        # 确认 cond_proj 确实被冻结
        for name, param in model.named_parameters():
            if 'attractor.cond.cond_proj' in name and param.requires_grad:
                print(f"  ⚠ {name} 本应冻结但实际可训练！")
        print("  ✓ cond_proj 确认冻结")

    return trainable_count


# =======================================================================
# 5. 可视化
# =======================================================================

def plot_centroid_evolution(all_centroids, rhos, save_dir='output_anchor'):
    """绘制质心距离矩阵和投影随 epochs 的变化。"""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    n_epochs = len(all_centroids)
    n_rhos = len(rhos)
    dim = all_centroids[0].shape[-1]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # (0,0): 质心距离矩阵（最后一个 epoch）
    ax = axes[0, 0]
    D = np.zeros((n_rhos, n_rhos))
    for i in range(n_rhos):
        for j in range(n_rhos):
            D[i, j] = np.linalg.norm(all_centroids[-1][i] - all_centroids[-1][j])
    im = ax.imshow(D, cmap='viridis')
    ax.set_xticks(range(n_rhos))
    ax.set_xticklabels([f'ρ={r:.0f}' for r in rhos])
    ax.set_yticks(range(n_rhos))
    ax.set_yticklabels([f'ρ={r:.0f}' for r in rhos])
    ax.set_title(f'质心距离矩阵（epoch {n_epochs}）')
    plt.colorbar(im, ax=ax)

    # (0,1): 质心 PCA 投影（首个 epoch vs 最后一个）
    ax = axes[0, 1]
    # Stack all centroids across epochs and compute PCA
    all_flat = np.concatenate(all_centroids, axis=0)  # [n_epochs * n_rhos, dim]
    mean_cent = all_flat.mean(axis=0, keepdims=True)
    centered = all_flat - mean_cent
    U, S, Vt = np.linalg.svd(centered, full_matrices=False)
    pc1 = Vt[0]  # 第一主方向

    for idx, epoch_cent in enumerate(all_centroids):
        proj = (epoch_cent - mean_cent) @ pc1
        alpha = (idx + 1) / n_epochs
        ax.scatter(rhos, proj, color='blue', alpha=alpha * 0.5 + 0.2, s=10)

    # 标记最后一个 epoch
    final_proj = (all_centroids[-1] - mean_cent) @ pc1
    ax.scatter(rhos, final_proj, color='red', s=40, zorder=5, label='最后')
    ax.plot(rhos, final_proj, 'r--', alpha=0.5)
    ax.set_xlabel('ρ')
    ax.set_ylabel('PC1 投影')
    ax.set_title('质心在 PC1 方向的演化（蓝→红 = 早期→晚期）')
    ax.legend()
    ax.grid(True, alpha=0.2)

    # (1,0): 最小 / 平均质心距离 vs epoch
    ax = axes[1, 0]
    min_dists = []
    mean_dists = []
    for ep_cent in all_centroids:
        D_ep = np.zeros((n_rhos, n_rhos))
        for i in range(n_rhos):
            for j in range(n_rhos):
                D_ep[i, j] = np.linalg.norm(ep_cent[i] - ep_cent[j])
        triu = np.triu_indices(n_rhos, k=1)
        min_dists.append(D_ep[triu].min())
        mean_dists.append(D_ep[triu].mean())
    epochs = np.arange(1, n_epochs + 1)
    ax.plot(epochs, min_dists, 'r-', label='最小距离')
    ax.plot(epochs, mean_dists, 'b-', label='平均距离')
    ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5, label='margin')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Centroid Distance')
    ax.set_title('质心分离程度演化')
    ax.legend()
    ax.grid(True, alpha=0.2)

    # (1,1): 保序相关性
    ax = axes[1, 1]
    order_corrs = []
    for ep_cent in all_centroids:
        D_ep = np.zeros((n_rhos, n_rhos))
        for i in range(n_rhos):
            for j in range(n_rhos):
                D_ep[i, j] = np.linalg.norm(ep_cent[i] - ep_cent[j])
        triu = np.triu_indices(n_rhos, k=1)
        D_flat = D_ep[triu]
        R_flat = np.abs(np.subtract.outer(rhos, rhos))[triu]
        corr = np.corrcoef(D_flat, R_flat)[0, 1] if len(D_flat) > 2 else 0
        order_corrs.append(corr)
    ax.plot(epochs, order_corrs, 'g-', linewidth=1.5)
    ax.axhline(y=0.8, color='gray', linestyle='--', alpha=0.5, label='理想')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('D ~ |Δρ| 相关性')
    ax.set_title('保序约束满足度')
    ax.legend()
    ax.grid(True, alpha=0.2)

    fig.tight_layout()
    fig.savefig(save_dir / 'centroid_evolution.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\n质心演化图已保存至 {save_dir}/centroid_evolution.png")


# =======================================================================
# 6. 主流程
# =======================================================================

def main():
    parser = argparse.ArgumentParser(description='监督式符号基重排实验')
    parser.add_argument('--load', type=str, default='checkpoints/drive_dual_stream_param8_dual_rho_probs.pt',
                        help='加载基础 checkpoint')
    parser.add_argument('--save-dir', type=str, default='output_anchor',
                        help='输出目录')
    parser.add_argument('--epochs', type=int, default=25,
                        help='锚点损失训练轮次')
    parser.add_argument('--lr', type=float, default=5e-4,
                        help='compressor 学习率')
    parser.add_argument('--margin', type=float, default=1.0,
                        help='MarginLoss 最小质心距')
    parser.add_argument('--lambda-order', type=float, default=0.5,
                        help='保序损失权重')
    parser.add_argument('--n-per-rho', type=int, default=6,
                        help='每个 ρ 的轨迹数')
    parser.add_argument('--n-steps', type=int, default=100,
                        help='轨迹长度（步数）')
    parser.add_argument('--z-measure-interval', type=int, default=3,
                        help='每隔多少轮测量一次 z_mean')
    parser.add_argument('--dim', type=int, default=48)
    parser.add_argument('--num-symbols', type=int, default=8)
    parser.add_argument('--K', type=int, default=8)
    parser.add_argument('--param-dim', type=int, default=8)
    parser.add_argument('--cond-z-dim', type=int, default=3)
    parser.add_argument('--unfreeze-cond-proj', action='store_true',
                        help='解冻 cond_proj（完整 ConditionedSymbols 训练；默认仅 compressor）')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"设备: {device}")
    print("=" * 60)
    print("监督式符号基重排实验（Supervised Symbol Base Rearrangement）")
    print("=" * 60)
    print(f"\n配置:")
    print(f"  ρ 值集: {[12, 14, 20, 24, 28]}")
    print(f"  每 ρ 轨迹数: {args.n_per_rho}")
    print(f"  轨迹长度: {args.n_steps} 步")
    print(f"  MarginLoss margin: {args.margin}")
    print(f"  保序损失权重: {args.lambda_order}")
    print(f"  compressor LR: {args.lr}")
    print(f"  训练轮次: {args.epochs}")
    print(f"  z_mean 测量间隔: {args.z_measure_interval} 轮")

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # --- 标准化常量 ---
    print("\n计算数据标准化常量...")
    # 用多 ρ 训练数据的标准化
    ref_raw, _ = create_dataset_multi_rho(n_trajs=50, n_steps=200, dt=0.02)
    _, mean_arr, std_arr = normalize_data(ref_raw)
    print(f"  mean={mean_arr}, std={std_arr}")

    # --- 模型 ---
    print(f"\n加载模型: {args.load}")
    model = AtlasV10(dim=args.dim, sensor_dim=3, pred_dim=3,
                     num_symbols=args.num_symbols, K=args.K,
                     rho_dim=1, window_size=32,
                     param_dim=args.param_dim,
                     cond_z_dim=args.cond_z_dim)

    state_dict = torch.load(args.load, map_location=device)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"  新增参数（随机初始化）: {missing}")
    if unexpected:
        print(f"  未使用的参数: {unexpected}")

    model.to(device)

    # --- 冻结策略 ---
    print("\n" + "=" * 55)
    freeze_mode = "完整 ConditionedSymbols（compressor + cond_proj）" if args.unfreeze_cond_proj else "仅 compressor（cond_proj 冻结）"
    print(f"冻结策略：{freeze_mode}")
    print("=" * 55)
    n_trainable = set_trainable_cond_symbols(model, unfreeze_cond_proj=args.unfreeze_cond_proj)

    compressor_params = [p for p in model.attractor.cond.compressor.parameters() if p.requires_grad]
    n_compressor_params = sum(p.numel() for p in compressor_params)
    print(f"  compressor 参数量: {n_compressor_params:,}")
    assert n_trainable > 0, "错误：没有可训练的参数！"

    # --- 验证集（监控 Pred loss 稳定性）---
    val_raw, _ = create_dataset_multi_rho(n_trajs=20, n_steps=200, dt=0.02, rhos=[28])
    val_norm = (val_raw - mean_arr) / (std_arr + 1e-8)
    val_dataset = LorenzDataset(val_norm, seq_len=50, stride=10)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=16, shuffle=False)

    # 初始 Pred loss
    initial_pred_loss = compute_pred_loss(model, val_loader, device)
    print(f"\n  初始 Pred loss (ρ=28 验证集): {initial_pred_loss:.6f}")

    # --- 优化器 ---
    optimizer = build_optimizer(model, lr=args.lr, weight_decay=1e-5)
    # 验证只有 compressor 参数在优化器中
    opt_param_names = set()
    for group in optimizer.param_groups:
        for p in group['params']:
            for name, param in model.named_parameters():
                if param is p:
                    opt_param_names.add(name)
    print(f"  优化器包含 {len(opt_param_names)} 组参数")
    for n in sorted(opt_param_names):
        print(f"    {n}")

    # --- 实验记录 ---
    rhos = [12.0, 14.0, 20.0, 24.0, 28.0]
    DT = 0.02

    history = {
        'epoch': [],
        'anchor_total': [],
        'anchor_sep': [],
        'anchor_order': [],
        'min_dist': [],
        'mean_dist': [],
        'symbol_entropy': [],
        'pred_loss': [],
        'z_mean': [],
        'self_gate': [],
    }
    all_centroids = []  # 存每个 epoch 的质心，用于可视化

    # 初始 z_mean
    print("\n" + "=" * 55)
    print("初始 z_mean 测量（锚点训练前）")
    print("=" * 55)
    init_z_mean, init_gate, init_record = run_z_mean_measurement(
        model, device, mean_arr, std_arr, dt=DT, rho_final=12.0)
    print(f"  z_mean (自驱): {init_z_mean:.2f}" if init_z_mean else "  z_mean: N/A")
    history['z_mean'].append(init_z_mean)
    history['self_gate'].append(init_gate)

    # ================================================================
    # 锚点训练循环
    # ================================================================
    print("\n" + "=" * 55)
    print(f"开始 {args.epochs} 轮锚点损失训练")
    print("=" * 55)

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_start = time.time()

        # 生成锚点数据集（每轮新鲜生成，防过拟合特定初始条件）
        data, rho_labels_np = generate_anchor_data(
            rhos, args.n_per_rho, args.n_steps, DT,
            mean_arr, std_arr, seed=epoch * 17 + 42)
        data_t = torch.from_numpy(data).to(device)                 # [B, L, 3]
        rho_labels_t = torch.from_numpy(rho_labels_np).to(device)  # [B]

        # Forward pass
        predictions, traj = model(data_t)

        # 提取 symbol_rep 并计算质心
        symbol_reps = traj['symbol_reps']  # [B, L, dim]
        rep_per_traj = symbol_reps.mean(dim=1)  # [B, dim]

        # 按 ρ 分组计算质心
        centroids_list = []
        unique_rhos = torch.tensor(rhos, device=device)
        for rho in unique_rhos:
            mask = (rho_labels_t == rho)
            if mask.sum() > 0:
                centroid = rep_per_traj[mask].mean(dim=0)
            else:
                centroid = torch.zeros(args.dim, device=device)
            centroids_list.append(centroid)
        centroids = torch.stack(centroids_list, dim=0)  # [5, dim]

        # 锚点损失
        losses = compute_anchor_loss(
            centroids, unique_rhos,
            margin=args.margin,
            lambda_order=args.lambda_order)

        # 反向传播
        optimizer.zero_grad()
        losses['total'].backward()
        # 梯度裁剪（保护小参数量级）
        torch.nn.utils.clip_grad_norm_(compressor_params, 1.0)
        optimizer.step()

        # ----- 监控指标 -----
        # 符号基熵
        probs = traj['probs']  # [B, L, K, num_sym]
        sym_entropy = compute_symbol_entropy(probs)

        # Pred loss 稳定性
        pred_loss = compute_pred_loss(model, val_loader, device)
        pred_stable = pred_loss < initial_pred_loss * 2.0  # 允许翻倍

        epoch_time = time.time() - epoch_start

        # 记录
        history['epoch'].append(epoch)
        history['anchor_total'].append(losses['total'].item())
        history['anchor_sep'].append(losses['sep'].item())
        history['anchor_order'].append(losses['order'].item())
        history['min_dist'].append(losses['min_dist'])
        history['mean_dist'].append(losses['mean_dist'])
        history['symbol_entropy'].append(sym_entropy)
        history['pred_loss'].append(pred_loss)

        centroids_np = centroids.detach().cpu().numpy()
        all_centroids.append(centroids_np)

        # 日志
        status = "✓" if pred_stable else "⚠"
        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"L_anchor={losses['total'].item():.4f} "
              f"(sep={losses['sep'].item():.4f} ord={losses['order'].item():.4f}) | "
              f"min_dist={losses['min_dist']:.3f} mean_dist={losses['mean_dist']:.3f} | "
              f"熵={sym_entropy:.3f} | "
              f"Pred={pred_loss:.6f} {status} | "
              f"{epoch_time:.1f}s")

        if not pred_stable:
            print(f"  ⚠ Pred loss 飙升 ({pred_loss:.6f} vs 初始 {initial_pred_loss:.6f})！"
                  f"考虑降低 λ_anchor 或 margin")

        # ----- 定期测量 z_mean -----
        if epoch % args.z_measure_interval == 0 or epoch == args.epochs:
            print(f"\n  --- 测量 z_mean (epoch {epoch}) ---")
            z_mean, gate_mean, record = run_z_mean_measurement(
                model, device, mean_arr, std_arr, dt=DT, rho_final=12.0)
            if z_mean:
                print(f"  z_mean = {z_mean:.2f}, 自驱 Gate = {gate_mean:.4f}")
                history['z_mean'].append(z_mean)
                history['self_gate'].append(gate_mean)
            else:
                history['z_mean'].append(None)
                history['self_gate'].append(None)
                print(f"  z_mean = N/A (自驱轨迹无效)")

    # ================================================================
    # 最终结果
    # ================================================================
    print("\n" + "=" * 55)
    print("实验结果汇总")
    print("=" * 55)

    print(f"\n  z_mean 变化:")
    for i, (ep, zm) in enumerate(zip([0] + history['epoch'][::args.z_measure_interval],
                                      history['z_mean'])):
        print(f"    {'初始' if i == 0 else f'epoch {ep}'}: "
              f"{zm:.2f}" if zm else "N/A")

    z_mean_start = history['z_mean'][0]
    z_mean_end = history['z_mean'][-1]
    if z_mean_start and z_mean_end:
        z_delta = z_mean_start - z_mean_end
        print(f"\n  总变化: {z_delta:.2f} ({z_mean_start:.2f} → {z_mean_end:.2f})")
        if z_delta > 3:
            print(f"\n  ✅ H3 可达！瓶颈在训练策略（L_rho 梯度太弱）")
            print(f"    下一步：优化 L_rho 的梯度传递效率")
        else:
            print(f"\n  ⚠ H3 存疑：符号基机制可能无法承载连续流形变形")
            print(f"    下一步：回到 Option B（旁路符号基）或更根本的架构重构")

    print(f"\n  Pred loss 稳定性:")
    # 过滤掉第一个元素（初始 pred loss 在循环前被附加，但不在 history['pred_loss'] 中）
    pred_losses = history['pred_loss']
    print(f"    初始: {initial_pred_loss:.6f}")
    print(f"    最终: {pred_losses[-1]:.6f}" if pred_losses else "    N/A")
    if pred_losses:
        pred_ratio = pred_losses[-1] / (initial_pred_loss + 1e-10)
        if pred_ratio < 1.5:
            print(f"    ✓ Pred loss 稳定（比率 {pred_ratio:.2f}x）")
        else:
            print(f"    ⚠ Pred loss 退化（比率 {pred_ratio:.2f}x）— 可能破坏动力学")

    # 保存最终模型
    save_path = save_dir / f'supervised_anchor_ep{args.epochs}.pt'
    torch.save(model.state_dict(), save_path)
    print(f"\n  最终模型保存至 {save_path}")

    # 可视化
    try:
        plot_centroid_evolution(all_centroids, rhos, save_dir=save_dir)
    except Exception as e:
        print(f"  质心可视化失败: {e}")

    # 保存历史记录
    np.savez(save_dir / 'history.npz',
             epoch=np.array(history['epoch']),
             anchor_total=np.array(history['anchor_total']),
             anchor_sep=np.array(history['anchor_sep']),
             anchor_order=np.array(history['anchor_order']),
             min_dist=np.array(history['min_dist']),
             mean_dist=np.array(history['mean_dist']),
             symbol_entropy=np.array(history['symbol_entropy']),
             pred_loss=np.array(history['pred_loss']),
             z_mean=np.array(history['z_mean'], dtype=object),
             self_gate=np.array(history['self_gate'], dtype=object),
             initial_pred_loss=np.array([initial_pred_loss]))

    print(f"\n  实验数据保存至 {save_dir}/history.npz")
    print(f"\n完毕。")


if __name__ == '__main__':
    main()
