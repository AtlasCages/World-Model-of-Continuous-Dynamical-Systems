"""
实验: 从 Cycle 2B 出发的端到端协同精调

策略（用户分析 + 实验数据驱动）：
  Cycle 2B 是几何信号峰值（z_mean 10.6 点, R-ρ 9.9% 近单调）
  Cycle 3B pred 0.304 但 z_mean 缩至 6.9 点, 自驱报警 99.7%
  没有检查点同时满足宽 z_mean 范围和高预测精度

  假设：极低 lr 全模型精调可以让算子协同曲率收敛，
  而非交替追赶。目标是 Pareto 前沿的"甜点"。

用法：
  python experiment_end2end_from_2B.py
"""

import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')
warnings.filterwarnings('ignore', category=FutureWarning)

import torch
from pathlib import Path
import sys, time, argparse

sys.path.insert(0, str(Path(__file__).parent))
from MiniAtlasV10 import TrajectoryLoss, build_optimizer
from experiment_drive import (
    create_dataset_multi_rho, normalize_data, run_drive_experiment,
    LorenzDataset, run_baseline_self_driven,
    plot_drive_results, plot_baseline_comparison)
from experiment_curvature_v1 import (
    train_one_epoch, eval_model,
    measure_z_mean_by_rho, build_model)
from experiment_curvature_v2 import (
    print_R_by_rho, print_z_by_rho)


def print_header(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def check_monotonicity(rho_R, z_rho):
    """检查 R-ρ 和 z_mean-ρ 单调性。"""
    keys_R = sorted(rho_R.keys())
    R_vals = [rho_R[r]['mean'] for r in keys_R]
    R_mono = all(R_vals[i] <= R_vals[i+1] for i in range(len(R_vals)-1))
    keys_z = sorted(z_rho.keys())
    z_vals = [z_rho[r]['z_mean'] for r in keys_z]
    z_mono = all(z_vals[i] <= z_vals[i+1] for i in range(len(z_vals)-1))
    z_range = z_vals[-1] - z_vals[0] if len(z_vals) > 1 else 0.0
    print(f"  R-ρ 单调: {'✅' if R_mono else '❌'}"
          f"  |  z_mean-ρ 单调: {'✅' if z_mono else '❌'}"
          f"  |  z_mean 动态范围: {z_range:.1f} 点")
    return R_mono, z_mono, z_range


def eval_self_drive_alarm(model, device, mean_arr, std_arr):
    """运行自驱实验，返回报警率。"""
    self_traj, self_gates = run_baseline_self_driven(
        model, device, mean_arr, std_arr, dt=0.02, total_steps=300)
    if self_gates is not None and len(self_gates) > 0:
        alarm_ratio = (self_gates > 0.15).mean()
    else:
        alarm_ratio = float('nan')
    return alarm_ratio, self_traj, self_gates


def full_evaluation(model, device, mean_arr, std_arr, val_loader, loss_fn, tag=""):
    """完整评估套件：预测精度 + z_mean 范围 + R-ρ + 自驱报警率。"""
    print_header(f"完整评估 {tag}")

    # 1) 预测精度
    vp, vr = eval_model(model, val_loader, loss_fn, device)
    print(f"  val Pred = {vp:.4f}  |  val Rho = {vr:.4f}")

    # 2) z_mean by ρ
    rhos = [12, 20, 25, 28, 35]
    print("\n  z_mean by ρ (外驱):")
    z_rho = print_z_by_rho(model, device, mean_arr, std_arr, rhos)
    z_vals = [z_rho[r]['z_mean'] for r in sorted(z_rho.keys())]
    z_range = z_vals[-1] - z_vals[0] if len(z_vals) > 1 else 0.0
    print(f"  -> z_mean 动态范围: {z_range:.1f} 点")

    # 3) R-ρ 映射
    print("\n  R by ρ:")
    rho_R = print_R_by_rho(model, device, mean_arr, std_arr, rhos)
    R_mono, z_mono, _ = check_monotonicity(rho_R, z_rho)

    # 4) 自驱实验
    print("\n  --- 自驱基线实验 ---")
    alarm_rate, self_traj, self_gates = eval_self_drive_alarm(
        model, device, mean_arr, std_arr)
    print(f"  自驱报警率: {alarm_rate*100:.1f}%")

    # 5) 闭环实验
    print("\n  --- 闭环实验 (rho=35->12) ---")
    record = run_drive_experiment(
        model, device, mean_arr, std_arr, dt=0.02,
        total_steps=400, drift_start=50, drift_end=50,
        rho_final=12.0, gate_threshold_ratio=2.0,
        freeze_identity=False, trigger_signal='recon')
    it = record['intervene_t']
    print(f"  干预检测时间: t={it}")

    return {
        'val_pred': vp,
        'val_rho': vr,
        'z_range': z_range,
        'z_by_rho': z_rho,
        'R_by_rho': rho_R,
        'R_mono': R_mono,
        'z_mono': z_mono,
        'alarm_rate': alarm_rate,
        'intervene_t': it,
        'record': record,
        'self_traj': self_traj,
        'self_gates': self_gates,
    }


def run_end2end_finetune(model, device, mean_arr, std_arr,
                         RHO_MEAN, RHO_STD, args):
    """端到端协同精调主循环。"""
    model.K = 8
    model.train()

    RHOS = [20, 22, 25, 28, 30, 35]

    # --- 数据 ---
    train_raw, train_rho = create_dataset_multi_rho(
        n_trajs=150, n_steps=200, dt=0.02, rhos=RHOS)
    val_raw, val_rho = create_dataset_multi_rho(
        n_trajs=40, n_steps=200, dt=0.02, rhos=RHOS)
    train_norm = (train_raw - mean_arr) / (std_arr + 1e-8)
    val_norm = (val_raw - mean_arr) / (std_arr + 1e-8)
    train_rho_norm = (train_rho - RHO_MEAN) / RHO_STD
    val_rho_norm = (val_rho - RHO_MEAN) / RHO_STD

    train_loader = torch.utils.data.DataLoader(
        LorenzDataset(train_norm, seq_len=40, stride=5,
                       rho_labels=train_rho_norm),
        batch_size=32, shuffle=True, drop_last=True)
    val_loader = torch.utils.data.DataLoader(
        LorenzDataset(val_norm, seq_len=40, stride=10,
                       rho_labels=val_rho_norm),
        batch_size=32, shuffle=False)

    # --- 全模型解冻 ---
    print_header("全模型解冻")
    for p in model.parameters():
        p.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  可训练: {trainable:,} / {total:,}  (100%)")

    # --- Loss 配置：平衡 ---
    loss_fn = TrajectoryLoss(rich_target=0.05)
    loss_fn.lambda_pred = 1.0
    loss_fn.lambda_rich = 0.05
    loss_fn.lambda_smooth = 0.001
    loss_fn.lambda_lyap = 0.05
    loss_fn.lambda_rho = 0.5
    loss_fn.lambda_param_smooth = 0.05
    loss_fn.lambda_R_anchor = 1.0
    loss_fn.R_anchor_slope = 0.15
    loss_fn.R_anchor_intercept = 1.0

    # --- 极低学习率 ---
    lr = args.lr
    optimizer = build_optimizer(model, lr=lr)

    print(f"\n  学习率: {lr}")
    print(f"  Loss: pred={loss_fn.lambda_pred}, "
          f"rho={loss_fn.lambda_rho}, "
          f"R_anchor={loss_fn.lambda_R_anchor}, "
          f"rich={loss_fn.lambda_rich}, "
          f"lyap={loss_fn.lambda_lyap}")

    # --- 基线评估 ---
    print_header("基线 (Cycle 2B 加载后，精调前)")
    baseline = full_evaluation(
        model, device, mean_arr, std_arr, val_loader, loss_fn, "(Baseline)")
    print(f"\n  -> Baseline: val Pred={baseline['val_pred']:.4f}, "
          f"z_range={baseline['z_range']:.1f}, "
          f"alarm={baseline['alarm_rate']*100:.1f}%")

    # 存储最佳检查点
    best_score = -float('inf')
    best_ckpt = None
    history = []

    # --- 训练循环 ---
    print_header("开始端到端精调")
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        # 训练一个 epoch
        tm = train_one_epoch(model, train_loader, loss_fn, optimizer, device)

        # 验证
        vp, vr = eval_model(model, val_loader, loss_fn, device)

        # 每 eval_every epoch 或最后 5 epoch 做完整评估
        do_full_eval = (epoch % args.eval_every == 0) \
                       or (epoch > args.epochs - 5)

        if do_full_eval:
            z_rho = measure_z_mean_by_rho(
                model, device, mean_arr, std_arr,
                [12, 20, 25, 28, 35])
            z_vals = [z_rho[r]['z_mean'] for r in sorted(z_rho.keys())]
            z_range = z_vals[-1] - z_vals[0] if len(z_vals) > 1 else 0.0

            alarm_rate, _, _ = eval_self_drive_alarm(
                model, device, mean_arr, std_arr)

            # 评分：平衡三个指标
            pred_score = max(0, 1 - (vp - 0.30) / 0.15)
            z_score = min(1, z_range / 10.0)
            alarm_score = max(0, 1 - alarm_rate / 0.5)
            composite = pred_score * 0.4 + z_score * 0.4 + alarm_score * 0.2

            history.append({
                'epoch': epoch,
                'val_pred': vp,
                'val_rho': vr,
                'z_range': z_range,
                'alarm_rate': alarm_rate,
                'composite': composite,
            })

            if composite > best_score:
                best_score = composite
                best_ckpt = "output_curvature/end2end_best.pt"
                torch.save(model.state_dict(), best_ckpt)
                best_tag = " * 最佳"
            else:
                best_tag = ""

            print(f"  Ep {epoch:3d}/{args.epochs} | "
                  f"loss={tm['loss']:.4f} pred={tm['pred']:.4f} | "
                  f"val pred={vp:.4f} rho={vr:.4f} | "
                  f"z_range={z_range:.1f} "
                  f"alarm={alarm_rate*100:.1f}% | "
                  f"score={composite:.3f}{best_tag} | "
                  f"{time.time()-t0:.0f}s", flush=True)
        else:
            print(f"  Ep {epoch:3d}/{args.epochs} | "
                  f"loss={tm['loss']:.4f} pred={tm['pred']:.4f} | "
                  f"val pred={vp:.4f} rho={vr:.4f} | "
                  f"{time.time()-t0:.0f}s", flush=True)

    # ================================================================
    # 训练结束
    # ================================================================
    print_header("端到端精调完成 (time={:.0f}s)".format(time.time()-t_start))

    # 加载最佳 checkpoint
    if best_ckpt and Path(best_ckpt).exists():
        print(f"加载最佳检查点 (score={best_score:.3f}): {best_ckpt}")
        model.load_state_dict(torch.load(best_ckpt, map_location=device))

    # 最终完整评估
    final = full_evaluation(
        model, device, mean_arr, std_arr, val_loader, loss_fn, "(Final)")

    # 保存最终检查点
    ckpt_final = "output_curvature/end2end_final.pt"
    torch.save(model.state_dict(), ckpt_final)
    print(f"\n最终 Checkpoint: {ckpt_final}")

    # 保存最佳检查点（如果最终不是最佳）
    if best_ckpt and Path(best_ckpt).exists() and best_ckpt != ckpt_final:
        print(f"最佳 Checkpoint: {best_ckpt} (score={best_score:.3f})")

    # ================================================================
    # 对照表：与 Cycle 2B / Cycle 3B 的比较
    # ================================================================
    print_header("最终结果 vs 历史对照")
    print(f"{'指标':<20} {'Cycle 2B':<12} {'Cycle 3B':<12} {'本实验':<12}")
    print(f"{'':-<20} {'':-<12} {'':-<12} {'':-<12}")
    print(f"{'val Pred':<20} {'0.357':<12} {'0.304':<12} "
          f"{final['val_pred']:<12.4f}")
    print(f"{'val Rho':<20} {'0.061':<12} {'0.056':<12} "
          f"{final['val_rho']:<12.4f}")
    print(f"{'z_mean 范围':<20} {'10.6':<12} {'6.9':<12} "
          f"{final['z_range']:<12.1f}")
    print(f"{'R-ρ 单调':<20} {'N':<12} {'Y':<12} "
          f"{'Y' if final['R_mono'] else 'N':<12}")
    print(f"{'自驱报警率':<20} {'--':<12} {'99.7%':<12} "
          f"{final['alarm_rate']*100:<12.1f}")
    print(f"{'干预检测':<20} {'--':<12} {'--':<12} "
          f"{final['intervene_t']:<12}")

    # 闭环实验图
    print_header("闭环实验可视化")
    plot_drive_results(final['record'], save_dir='output_curvature')

    # 自驱实验图
    plot_baseline_comparison(final['self_traj'], final['self_gates'],
                             save_dir='output_curvature')

    # 打印历史摘要
    if history:
        print_header("评分历史")
        best_h = max(history, key=lambda h: h['composite'])
        print(f"  最佳 epoch: {best_h['epoch']}, "
              f"score={best_h['composite']:.3f}, "
              f"val Pred={best_h['val_pred']:.4f}, "
              f"z_range={best_h['z_range']:.1f}, "
              f"alarm={best_h['alarm_rate']*100:.1f}%")

    return model, final, history


def main():
    parser = argparse.ArgumentParser(
        description='端到端协同精调 (从 Cycle 2B 出发)')
    parser.add_argument('--epochs', type=int, default=30,
                        help='精调轮次')
    parser.add_argument('--lr', type=float, default=1e-5,
                        help='学习率 (极低)')
    parser.add_argument('--eval-every', type=int, default=3,
                        help='完整评估间隔 (epoch)')
    parser.add_argument('--param-dim', type=int, default=8,
                        help='state_param 维度')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"设备: {device}")
    print(f"配置: epochs={args.epochs}, lr={args.lr}, "
          f"eval_every={args.eval_every}")
    print("=" * 60)

    # --- 标准化常量 ---
    ref_raw, _ = create_dataset_multi_rho(
        n_trajs=50, n_steps=200, dt=0.02)
    _, mean_arr, std_arr = normalize_data(ref_raw)
    RHO_MEAN, RHO_STD = 27.5, 7.5
    print(f"标准化: mean={mean_arr}, std={std_arr}")

    # --- 模型 ---
    model = build_model(device, param_dim=args.param_dim)

    # 从 Cycle 2B checkpoint 加载
    ckpt_2B = Path("output_curvature/curvature_v2_cycle2B.pt")
    if ckpt_2B.exists():
        print(f"\n从 Cycle 2B 加载: {ckpt_2B}")
        model.load_state_dict(torch.load(ckpt_2B, map_location=device))
    else:
        print(f"\n⚠ Cycle 2B checkpoint 不存在: {ckpt_2B}")
        return

    # --- 跑端到端精调 ---
    model, final, history = run_end2end_finetune(
        model, device, mean_arr, std_arr, RHO_MEAN, RHO_STD, args)

    print("\n" + "=" * 60)
    print("端到端协同精调完成！")
    print("输出目录: output_curvature/")
    print("  - end2end_final.pt   (最终检查点)")
    print("  - end2end_best.pt    (最佳评分检查点)")
    print("=" * 60)


if __name__ == '__main__':
    main()
