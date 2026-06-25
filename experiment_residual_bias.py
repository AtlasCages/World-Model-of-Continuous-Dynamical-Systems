"""
实验：残差流形条件化（Residual Manifold Conditioning）

核心方案（终极备案）：
  放弃符号基条件化，在 GoalOperator 中直接加入 state_param 依赖的偏置项。
  完全绕过 Attractor，直接干预状态更新方程。

  架构：
    GoalOperator.delta = Wg(Wp(identity) - s) + CondBias(state_param)
    CondBias: param_dim → 16 → dim → Tanh（初始化为 0，不破坏已有动力学）

  根因对应：
    之前所有方案（秩1门控、全秩偏移、符号基重排）都卡在同一个瓶颈：
    symbol_rep 在 K 步循环 + softmax 竞争中被反复归一化抹平。
    残差偏置完全不经过符号基，直接注入状态空间。

实验假设：
  - 成功（z_mean 显著下降 → <18）：H3 可达，瓶颈在于 Attractor 的
    归一化竞争机制不适合编码连续流形变形，应永久采用偏置方案
  - 失败（z_mean 不动）：需要更根本的架构重构

监控指标：
  1. z_mean（主目标）
  2. Pred loss 稳定性
  3. cond_bias 输出幅值（检查偏置是否被有效激活）
"""

import warnings
# 抑制 matplotlib CJK 字体警告（CPU 上渲染极慢）
warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import sys, time, argparse

sys.path.insert(0, str(Path(__file__).parent))
from MiniAtlasV10 import AtlasV10, TrajectoryLoss, build_optimizer
from experiment_drive import (
    generate_lorenz_trajectory, lorenz_dynamics, rk4_step,
    normalize_data, run_drive_experiment, create_dataset_multi_rho,
    LorenzDataset)


# =======================================================================
# 监控工具
# =======================================================================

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


def measure_cond_bias_output(model, device, n_samples=100):
    """测量 cond_bias 的输出幅值分布。"""
    model.eval()
    with torch.no_grad():
        # 生成随机 state_param 或使用真实采样
        sp = torch.randn(n_samples, model.param_dim, device=device) * 0.3
        bias = model.goal_op.cond_bias(sp)
        return {
            'mean': bias.abs().mean().item(),
            'std': bias.std().item(),
            'max': bias.abs().max().item(),
            'min': bias.abs().min().item(),
        }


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
# 训练迭代器（简化版，直接处理多 ρ 数据）
# =======================================================================

def train_epoch(model, train_loader, loss_fn, optimizer, device):
    """训练一个 epoch，返回平均 loss 和组件。"""
    model.train()
    total_loss = 0.0
    total_pred = 0.0
    total_rho = 0.0
    n = 0

    for batch in train_loader:
        x, rho_labels = batch
        x = x.to(device)
        rho_labels = rho_labels.to(device)

        predictions, traj = model(x)
        targets = x[:, 1:, :]
        preds = predictions[:, :-1, :]
        rho_t = rho_labels[:, :-1, :]

        losses = loss_fn(preds, targets, traj, rho_targets=rho_t)

        optimizer.zero_grad()
        losses['total'].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += losses['total'].item()
        total_pred += losses['pred']
        total_rho += losses['rho']
        n += 1

    return {
        'loss': total_loss / n,
        'pred': total_pred / n,
        'rho': total_rho / n,
    }


@torch.no_grad()
def eval_model(model, val_loader, loss_fn, device):
    """验证集评估。"""
    model.eval()
    total_loss = 0.0
    total_pred = 0.0
    total_rho = 0.0
    n = 0

    for batch in val_loader:
        x, rho_labels = batch
        x = x.to(device)
        rho_labels = rho_labels.to(device)

        predictions, traj = model(x)
        targets = x[:, 1:, :]
        preds = predictions[:, :-1, :]
        rho_t = rho_labels[:, :-1, :]

        losses = loss_fn(preds, targets, traj, rho_targets=rho_t)

        total_loss += losses['total'].item()
        total_pred += losses['pred']
        total_rho += losses['rho']
        n += 1

    return {
        'loss': total_loss / n,
        'pred': total_pred / n,
        'rho': total_rho / n,
    }


# =======================================================================
# 主流程
# =======================================================================

def main():
    parser = argparse.ArgumentParser(description='残差流形条件化实验')
    parser.add_argument('--load', type=str,
                        default='checkpoints/drive_dual_stream_param8_dual_rho_probs.pt',
                        help='加载基础 checkpoint')
    parser.add_argument('--save-dir', type=str, default='output_residual_bias',
                        help='输出目录')
    parser.add_argument('--epochs', type=int, default=30,
                        help='训练轮次')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='学习率')
    parser.add_argument('--lambda-rho', type=float, default=2.0,
                        help='L_rho 损失权重（默认 2.0 强化 ρ 信号）')
    parser.add_argument('--z-measure-interval', type=int, default=5,
                        help='每隔多少轮测量一次 z_mean')
    parser.add_argument('--dim', type=int, default=48)
    parser.add_argument('--num-symbols', type=int, default=8)
    parser.add_argument('--K', type=int, default=8)
    parser.add_argument('--param-dim', type=int, default=8)
    parser.add_argument('--cond-z-dim', type=int, default=3)
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"设备: {device}")
    print("=" * 60)
    print("残差流形条件化实验（Residual Manifold Conditioning）")
    print("=" * 60)
    print(f"\n配置:")
    print(f"  checkpoint: {args.load}")
    print(f"  LR: {args.lr}, λ_ρ: {args.lambda_rho}")
    print(f"  训练轮次: {args.epochs}")
    print(f"  z_mean 测量间隔: {args.z_measure_interval} 轮")

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # --- 标准化常量 ---
    print("\n计算数据标准化常量...")
    ref_raw, _ = create_dataset_multi_rho(n_trajs=50, n_steps=200, dt=0.02)
    _, mean_arr, std_arr = normalize_data(ref_raw)
    RHO_MEAN, RHO_STD = 27.5, 7.5
    print(f"  mean={mean_arr}, std={std_arr}, ρ norm=({RHO_MEAN}, {RHO_STD})")

    # --- 模型 ---
    print(f"\n加载模型: {args.load}")
    model = AtlasV10(dim=args.dim, sensor_dim=3, pred_dim=3,
                     num_symbols=args.num_symbols, K=args.K,
                     rho_dim=1, window_size=32,
                     param_dim=args.param_dim,
                     cond_z_dim=args.cond_z_dim)

    state_dict = torch.load(args.load, map_location=device)

    # ★ 严格加载：cond_bias 是新增参数，旧 checkpoint 不含其权重
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"  新增参数（已初始化为近零值）: {missing}")
    if unexpected:
        print(f"  未使用的参数: {unexpected}")

    # 验证 cond_bias 初始为 0
    with torch.no_grad():
        test_sp = torch.randn(1, args.param_dim)
        test_bias = model.goal_op.cond_bias(test_sp)
        print(f"  cond_bias 初始输出（应 ≈ 0）: mean={test_bias.abs().mean().item():.6f}")

    model.to(device)

    # --- 冻结策略：仅训练 cond_bias ---
    print("\n" + "=" * 55)
    print("冻结策略：仅 cond_bias 可训练")
    print("=" * 55)
    for param in model.parameters():
        param.requires_grad = False

    trainable_names = []
    for name, param in model.named_parameters():
        if 'goal_op.cond_bias' in name:
            param.requires_grad = True
            trainable_names.append(name)

    for n in trainable_names:
        print(f"  ✓ {n} — 可训练")

    frozen_count = sum(1 for p in model.parameters() if not p.requires_grad)
    print(f"\n  冻结 {frozen_count} 组参数，解冻 {len(trainable_names)} 组参数（仅 cond_bias）")

    n_bias_params = sum(p.numel() for p in model.goal_op.cond_bias.parameters())
    print(f"  cond_bias 参数量: {n_bias_params:,}")

    # --- 数据 ---
    print("\n生成训练/验证数据...")
    np.random.seed(42)
    torch.manual_seed(42)
    DT = 0.02

    MULTI_RHOS = [20, 22, 25, 28, 30, 35]
    train_raw, train_rho = create_dataset_multi_rho(
        n_trajs=120, n_steps=200, dt=DT, rhos=MULTI_RHOS)
    val_raw, val_rho = create_dataset_multi_rho(
        n_trajs=30, n_steps=200, dt=DT, rhos=MULTI_RHOS)

    train_norm = (train_raw - mean_arr) / (std_arr + 1e-8)
    val_norm = (val_raw - mean_arr) / (std_arr + 1e-8)

    train_rho_norm = (train_rho - RHO_MEAN) / RHO_STD
    val_rho_norm = (val_rho - RHO_MEAN) / RHO_STD

    SEQ_LEN = 40; BATCH_SIZE = 32
    train_dataset = LorenzDataset(train_norm, seq_len=SEQ_LEN, stride=5,
                                   rho_labels=train_rho_norm)
    val_dataset = LorenzDataset(val_norm, seq_len=SEQ_LEN, stride=10,
                                 rho_labels=val_rho_norm)
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # --- Loss ---
    loss_fn = TrajectoryLoss(rich_target=0.05)
    loss_fn.lambda_pred = 1.0
    loss_fn.lambda_rich = 0.1
    loss_fn.lambda_smooth = 0.001
    loss_fn.lambda_lyap = 0.05
    loss_fn.lambda_rho = args.lambda_rho

    # --- 优化器 ---
    optimizer = build_optimizer(model, lr=args.lr)

    # --- 初始评估 ---
    init_eval = eval_model(model, val_loader, loss_fn, device)
    initial_pred_loss = init_eval['pred']

    print(f"\n初始验证集:")
    print(f"  Pred loss: {init_eval['pred']:.6f}")
    print(f"  Rho loss: {init_eval['rho']:.6f}")

    print(f"\n初始 z_mean 测量（训练前）...")
    init_z_mean, init_gate, _ = run_z_mean_measurement(
        model, device, mean_arr, std_arr, dt=DT, rho_final=12.0)
    print(f"  z_mean = {init_z_mean:.2f}" if init_z_mean else "  z_mean = N/A")

    # ================================================================
    # 训练循环
    # ================================================================
    print("\n" + "=" * 55)
    print(f"开始 {args.epochs} 轮残差偏置训练")
    print("=" * 55)

    history = {
        'epoch': [],
        'train_loss': [], 'train_pred': [], 'train_rho': [],
        'val_loss': [], 'val_pred': [], 'val_rho': [],
        'z_mean': [init_z_mean],
        'bias_mean': [], 'bias_max': [],
    }

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()

        # 训练
        train_metrics = train_epoch(model, train_loader, loss_fn, optimizer, device)

        # 验证
        val_metrics = eval_model(model, val_loader, loss_fn, device)

        # cond_bias 输出统计
        bias_stats = measure_cond_bias_output(model, device)

        epoch_time = time.time() - epoch_start

        # 记录
        history['epoch'].append(epoch)
        history['train_loss'].append(train_metrics['loss'])
        history['train_pred'].append(train_metrics['pred'])
        history['train_rho'].append(train_metrics['rho'])
        history['val_loss'].append(val_metrics['loss'])
        history['val_pred'].append(val_metrics['pred'])
        history['val_rho'].append(val_metrics['rho'])
        history['bias_mean'].append(bias_stats['mean'])
        history['bias_max'].append(bias_stats['max'])

        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"train {train_metrics['loss']:.4f} "
              f"(pred={train_metrics['pred']:.4f} rho={train_metrics['rho']:.4f}) | "
              f"val pred={val_metrics['pred']:.4f} rho={val_metrics['rho']:.4f} | "
              f"bias μ={bias_stats['mean']:.4f} max={bias_stats['max']:.4f} | "
              f"{epoch_time:.1f}s")

        # 定期测量 z_mean
        if epoch % args.z_measure_interval == 0 or epoch == args.epochs:
            print(f"\n  --- 测量 z_mean (epoch {epoch}) ---")
            z_mean, gate_mean, _ = run_z_mean_measurement(
                model, device, mean_arr, std_arr, dt=DT, rho_final=12.0)
            if z_mean:
                print(f"  z_mean = {z_mean:.2f}, 自驱 Gate = {gate_mean:.4f}")
                history['z_mean'].append(z_mean)
            else:
                history['z_mean'].append(None)
                print(f"  z_mean = N/A")

    # ================================================================
    # 最终结果
    # ================================================================
    print("\n" + "=" * 55)
    print("实验结果汇总")
    print("=" * 55)

    print(f"\n  cond_bias 输出演化:")
    print(f"    初始: 均值≈0（初始化为 0）")
    print(f"    最终: 均值={bias_stats['mean']:.4f}, 最大={bias_stats['max']:.4f}")
    if bias_stats['mean'] > 0.01:
        print(f"    ✓ cond_bias 被有效激活")
    else:
        print(f"    ⚠ cond_bias 几乎未被激活——梯度可能未有效到达")

    print(f"\n  z_mean 演化:")
    z_means = history['z_mean']
    for i, zm in enumerate(z_means):
        ep = '初始' if i == 0 else f'epoch {history["epoch"][i * args.z_measure_interval - 1]}' if i * args.z_measure_interval <= args.epochs else '最终'
        print(f"    {ep}: {zm:.2f}" if zm else f"    {ep}: N/A")

    if len(z_means) >= 2:
        zm_first = z_means[0]
        zm_last = z_means[-1]
        if zm_first and zm_last:
            zm_delta = zm_first - zm_last
            print(f"\n  总变化: {zm_delta:.2f} ({zm_first:.2f} → {zm_last:.2f})")
            if zm_delta > 3:
                print(f"\n  ✅ H3 可达！瓶颈在 Attractor 的归一化竞争机制")
                print(f"    结论：采用残差偏置方案取代符号基条件化")
            elif zm_delta > 1:
                print(f"\n  △ 有改善但不充分——需要更长的训练或更大的 λ_rho")
            else:
                print(f"\n  ⚠ z_mean 基本不变——残差偏置方案也未能推动流形迁移")
                print(f"    结论：需要更根本的架构重构")

    print(f"\n  Pred loss 稳定性:")
    val_preds = history['val_pred']
    print(f"    初始: {initial_pred_loss:.6f}")
    print(f"    最终: {val_preds[-1]:.6f}" if val_preds else "    N/A")
    if val_preds:
        pred_ratio = val_preds[-1] / (initial_pred_loss + 1e-10)
        print(f"    变化: {pred_ratio:.2f}x ({'稳定' if pred_ratio < 1.5 else '退化'})")

    # --- 保存 ---
    save_path = save_dir / f'residual_bias_ep{args.epochs}.pt'
    torch.save(model.state_dict(), save_path)
    print(f"\n  最终模型保存至 {save_path}")

    # 历史记录
    np.savez(save_dir / 'history.npz',
             epoch=np.array(history['epoch']),
             train_loss=np.array(history['train_loss']),
             val_pred=np.array(history['val_pred']),
             val_rho=np.array(history['val_rho']),
             z_mean=np.array(history['z_mean'], dtype=object),
             bias_mean=np.array(history['bias_mean']),
             bias_max=np.array(history['bias_max']))

    print(f"\n  实验数据保存至 {save_dir}/history.npz")
    print(f"\n完毕。")


if __name__ == '__main__':
    main()
