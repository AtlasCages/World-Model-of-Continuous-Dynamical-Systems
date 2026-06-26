"""
实验 v7: 交替训练 — 冻结算子训曲率 → 冻结曲率训算子 → 循环

从 P0.9 Phase 4 的发现出发：
  Phase 3（冻结算子）：R-ρ 严格单调 4%，z_mean 分化 7.2 点 ✅
  Phase 4（全训）：算子补偿曲率，R-ρ 仅 1.5% ⚠，但 z_mean 分化扩大至 9.8 点
  → 拓扑分岔已建立，operator 补偿效应需要交替训练来控制。

核心机制：
  Phase A: 冻结 operators，训练 curvature_net + param_encoder（强化 R-ρ）
  Phase B: 冻结 curvature_net + param_encoder，训练 operators（固定曲率下优化精度）
  Loop: A → B → A → B ...

用法：
  python experiment_curvature_v2.py --cycles 3 --epochs-a 15 --epochs-b 20
"""

import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')
warnings.filterwarnings('ignore', category=FutureWarning)

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import sys, time, argparse

sys.path.insert(0, str(Path(__file__).parent))
from MiniAtlasV10 import AtlasV10, TrajectoryLoss, build_optimizer
from experiment_drive import (
    create_dataset_multi_rho, normalize_data, run_drive_experiment,
    LorenzDataset, step_model, run_baseline_self_driven,
    plot_drive_results, plot_baseline_comparison)
from experiment_curvature_v1 import (
    train_one_epoch, eval_model, measure_z_mean,
    eval_R_by_rho, measure_z_mean_by_rho, build_model)


def print_header(title):
    """打印分隔标题。"""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def print_R_by_rho(model, device, mean_arr, std_arr, rhos=[12, 20, 25, 28, 35]):
    """打印 R-ρ 映射表。"""
    rho_R = eval_R_by_rho(model, device, mean_arr, std_arr, rhos)
    for r in sorted(rho_R.keys()):
        print(f"    ρ={r:2d}: R = {rho_R[r]['mean']:.4f} ± {rho_R[r]['std']:.4f}")
    return rho_R


def print_z_by_rho(model, device, mean_arr, std_arr, rhos=[12, 20, 25, 28, 35]):
    """打印 z_mean-ρ 映射表。"""
    z_rho = measure_z_mean_by_rho(model, device, mean_arr, std_arr, rhos)
    for r in sorted(z_rho.keys()):
        print(f"    ρ={r:2d}: z_mean = {z_rho[r]['z_mean']:.1f} ± {z_rho[r]['z_std']:.1f}")
    return z_rho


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


def run_phase_A_setup(model, loss_fn):
    """Phase A 配置：冻结算子，训练曲率。"""
    # 冻结所有层
    for p in model.parameters():
        p.requires_grad = False

    # 解冻曲率相关
    for p in model.curvature_net.parameters():
        p.requires_grad = True
    for p in model.param_encoder.parameters():
        p.requires_grad = True
    for p in model.rho_predictor.parameters():
        p.requires_grad = True
    model.log_tau.requires_grad = True  # 低影响但可训

    # Loss 配置：曲率优先
    loss_fn.lambda_pred = 1.0
    loss_fn.lambda_rich = 0.0
    loss_fn.lambda_smooth = 0.0
    loss_fn.lambda_lyap = 0.0
    loss_fn.lambda_rho = 1.0
    loss_fn.lambda_param_smooth = 0.05
    loss_fn.lambda_R_anchor = 8.0
    loss_fn.R_anchor_slope = 0.15
    loss_fn.R_anchor_intercept = 1.0

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  可训练: {trainable:,}")
    for n, p in model.named_parameters():
        if p.requires_grad:
            print(f"    ✓ {n}")
    return trainable


def run_phase_B_setup(model, loss_fn):
    """Phase B 配置：冻结曲率，训练算子。"""
    # 冻结所有层
    for p in model.parameters():
        p.requires_grad = False

    # 解冻算子相关
    for p in model.sensor_proj.parameters():
        p.requires_grad = True
    for p in model.neuromodulator.parameters():
        p.requires_grad = True
    for p in model.attractor.parameters():
        p.requires_grad = True
    for p in model.goal_op.parameters():
        p.requires_grad = True
    for p in model.residual_gate.parameters():
        p.requires_grad = True
    for p in model.predict.parameters():
        p.requires_grad = True
    for p in model.rho_predictor.parameters():
        p.requires_grad = True
    model.log_tau.requires_grad = True

    # 保持曲率冻结
    for p in model.curvature_net.parameters():
        p.requires_grad = False
    for p in model.param_encoder.parameters():
        p.requires_grad = False

    # Loss 配置：完整损失 + 温和 R_anchor
    loss_fn.lambda_pred = 1.0
    loss_fn.lambda_rich = 0.05
    loss_fn.lambda_smooth = 0.001
    loss_fn.lambda_lyap = 0.05
    loss_fn.lambda_rho = 0.5
    loss_fn.lambda_param_smooth = 0.05
    loss_fn.lambda_R_anchor = 2.0
    loss_fn.R_anchor_slope = 0.15
    loss_fn.R_anchor_intercept = 1.0

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  可训练: {trainable:,}")
    for n, p in model.named_parameters():
        if p.requires_grad:
            print(f"    ✓ {n}")
    return trainable


def run_alternating(model, device, mean_arr, std_arr, RHO_MEAN, RHO_STD, args):
    """交替训练主循环。

    Cycles: A (train curvature) → B (train operators) → loop
    """
    model.K = 8
    model.train()

    RHOS = [20, 22, 25, 28, 30, 35]

    for cycle in range(1, args.cycles + 1):
        print_header(f"=== Cycle {cycle}/{args.cycles} ===")

        # ================================================================
        # Phase A: 冻结算子 → 训练曲率
        # ================================================================
        print_header(f"Cycle {cycle} Phase A: 冻结算子，训练曲率")

        loss_fn_A = TrajectoryLoss(rich_target=0.05)
        trainable_A = run_phase_A_setup(model, loss_fn_A)

        # 数据
        train_raw, train_rho = create_dataset_multi_rho(
            n_trajs=120, n_steps=200, dt=0.02, rhos=RHOS)
        val_raw, val_rho = create_dataset_multi_rho(
            n_trajs=30, n_steps=200, dt=0.02, rhos=RHOS)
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

        optimizer_A = build_optimizer(model, lr=3e-4)

        # 初始评估
        vp0, vr0 = eval_model(model, val_loader, loss_fn_A, device)
        z0, _ = measure_z_mean(model, device, mean_arr, std_arr)
        print(f"\n  Phase A 初始: val Pred={vp0:.4f}, Rho={vr0:.4f}, z_mean={z0:.2f}")
        print_R_by_rho(model, device, mean_arr, std_arr)

        # 训练
        t_start = time.time()
        for epoch in range(1, args.epochs_a + 1):
            t0 = time.time()
            tm = train_one_epoch(model, train_loader, loss_fn_A, optimizer_A, device)
            vp, vr = eval_model(model, val_loader, loss_fn_A, device)
            R_str = f"R μ={tm['R_mean']:.4f}±{tm['R_std']:.4f}" if 'R_mean' in tm else ""
            print(f"  A Ep {epoch:2d}/{args.epochs_a} | "
                  f"loss={tm['loss']:.4f} pred={tm['pred']:.4f} rho={tm['rho']:.4f} {R_str} | "
                  f"val pred={vp:.4f} rho={vr:.4f} | {time.time()-t0:.0f}s", flush=True)

            if epoch % 5 == 0:
                print(f"  --- R-ρ mid-cycle (A ep {epoch}) ---")
                print_R_by_rho(model, device, mean_arr, std_arr)

        # Phase A 结束评估
        print(f"\n  Phase A 结束 (用时 {time.time()-t_start:.0f}s)")
        vpA, vrA = eval_model(model, val_loader, loss_fn_A, device)
        zA, _ = measure_z_mean(model, device, mean_arr, std_arr)
        print(f"  val Pred: {vp0:.4f} → {vpA:.4f} (Δ={vpA-vp0:+.4f})")
        print(f"  z_mean:   {z0:.2f} → {zA:.2f} (Δ={zA-z0:+.2f})")
        print("\n  R by ρ :")
        rho_R_A = print_R_by_rho(model, device, mean_arr, std_arr)
        print("\n  z_mean by ρ :")
        z_rho_A = print_z_by_rho(model, device, mean_arr, std_arr)
        check_monotonicity(rho_R_A, z_rho_A)

        # 保存 Phase A checkpoint
        Path("output_curvature").mkdir(exist_ok=True)
        ckpt_A = f"output_curvature/curvature_v2_cycle{cycle}A.pt"
        torch.save(model.state_dict(), ckpt_A)
        print(f"\nCheckpoint: {ckpt_A}")

        # ================================================================
        # Phase B: 冻结曲率 → 训练算子
        # ================================================================
        print_header(f"Cycle {cycle} Phase B: 冻结曲率，训练算子")

        loss_fn_B = TrajectoryLoss(rich_target=0.05)
        trainable_B = run_phase_B_setup(model, loss_fn_B)

        # 注意：Phase A 的数据可能已变化，重新生成（相同分布）
        # 使用不同的随机种子确保泛化
        train_raw2, train_rho2 = create_dataset_multi_rho(
            n_trajs=120, n_steps=200, dt=0.02, rhos=RHOS)
        val_raw2, val_rho2 = create_dataset_multi_rho(
            n_trajs=30, n_steps=200, dt=0.02, rhos=RHOS)
        train_norm2 = (train_raw2 - mean_arr) / (std_arr + 1e-8)
        val_norm2 = (val_raw2 - mean_arr) / (std_arr + 1e-8)
        train_rho_norm2 = (train_rho2 - RHO_MEAN) / RHO_STD
        val_rho_norm2 = (val_rho2 - RHO_MEAN) / RHO_STD
        train_loader_B = torch.utils.data.DataLoader(
            LorenzDataset(train_norm2, seq_len=40, stride=5, rho_labels=train_rho_norm2),
            batch_size=32, shuffle=True, drop_last=True)
        val_loader_B = torch.utils.data.DataLoader(
            LorenzDataset(val_norm2, seq_len=40, stride=10, rho_labels=val_rho_norm2),
            batch_size=32, shuffle=False)

        optimizer_B = build_optimizer(model, lr=1e-4)

        # 初始评估（Phase B 开始前）
        vpB0, vrB0 = eval_model(model, val_loader_B, loss_fn_B, device)
        zB0, _ = measure_z_mean(model, device, mean_arr, std_arr)
        print(f"\n  Phase B 初始: val Pred={vpB0:.4f}, Rho={vrB0:.4f}, z_mean={zB0:.2f}")

        # 训练
        t_start = time.time()
        for epoch in range(1, args.epochs_b + 1):
            t0 = time.time()
            tm = train_one_epoch(model, train_loader_B, loss_fn_B, optimizer_B, device)
            vp, vr = eval_model(model, val_loader_B, loss_fn_B, device)
            print(f"  B Ep {epoch:2d}/{args.epochs_b} | "
                  f"loss={tm['loss']:.4f} pred={tm['pred']:.4f} rho={tm['rho']:.4f} | "
                  f"val pred={vp:.4f} rho={vr:.4f} | {time.time()-t0:.0f}s", flush=True)

            if epoch % 5 == 0:
                print(f"  --- R-ρ check (B ep {epoch}) ---")
                print_R_by_rho(model, device, mean_arr, std_arr)

        # Phase B 结束评估
        print(f"\n  Phase B 结束 (用时 {time.time()-t_start:.0f}s)")
        vpB, vrB = eval_model(model, val_loader_B, loss_fn_B, device)
        zB, _ = measure_z_mean(model, device, mean_arr, std_arr)
        print(f"  val Pred: {vpB0:.4f} → {vpB:.4f} (Δ={vpB-vpB0:+.4f})")
        print(f"  z_mean:   {zB0:.2f} → {zB:.2f} (Δ={zB-zB0:+.2f})")
        print("\n  R by ρ :")
        rho_R_B = print_R_by_rho(model, device, mean_arr, std_arr)
        print("\n  z_mean by ρ :")
        z_rho_B = print_z_by_rho(model, device, mean_arr, std_arr)
        check_monotonicity(rho_R_B, z_rho_B)

        # 保存 Phase B checkpoint
        ckpt_B = f"output_curvature/curvature_v2_cycle{cycle}B.pt"
        torch.save(model.state_dict(), ckpt_B)
        print(f"\nCheckpoint: {ckpt_B}")

        # === Cycle 结束汇总 ===
        print_header(f"=== Cycle {cycle} 汇总 ===")
        print(f"  Phase A → B: val Pred {vpA:.4f} → {vpB:.4f}")
        print(f"  Phase A → B: z_mean {zA:.2f} → {zB:.2f}")
        R_mono, z_mono, z_range = check_monotonicity(rho_R_B, z_rho_B)
        print()

    # ================================================================
    # 全部 cycles 结束 → 最终评估
    # ================================================================
    print_header("=== 交替训练全部完成，最终评估 ===")

    # 最终完整评估
    loss_fn_final = TrajectoryLoss(rich_target=0.05)
    val_raw_final, val_rho_final = create_dataset_multi_rho(
        n_trajs=50, n_steps=200, dt=0.02, rhos=RHOS)
    val_norm_final = (val_raw_final - mean_arr) / (std_arr + 1e-8)
    val_rho_norm_final = (val_rho_final - RHO_MEAN) / RHO_STD
    val_loader_final = torch.utils.data.DataLoader(
        LorenzDataset(val_norm_final, seq_len=40, stride=10, rho_labels=val_rho_norm_final),
        batch_size=32, shuffle=False)
    vp_final, vr_final = eval_model(model, val_loader_final, loss_fn_final, device)

    print(f"\n  val Pred = {vp_final:.4f}")
    print(f"  val Rho  = {vr_final:.4f}")
    print("\n  R by ρ (最终):")
    rho_R_final = print_R_by_rho(model, device, mean_arr, std_arr)
    print("\n  z_mean by ρ (最终):")
    z_rho_final = print_z_by_rho(model, device, mean_arr, std_arr)
    check_monotonicity(rho_R_final, z_rho_final)

    # 闭环实验
    print_header("★ 闭环实验: 检测 → 干预 → 预测")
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

    # 保存最终 checkpoint
    ckpt_final = "output_curvature/curvature_v2_final.pt"
    torch.save(model.state_dict(), ckpt_final)
    print(f"\n最终 Checkpoint: {ckpt_final}")

    return model


def main():
    parser = argparse.ArgumentParser(description='实验 v7: 交替训练（曲率↔算子循环）')
    parser.add_argument('--cycles', type=int, default=3,
                        help='交替训练循环次数 (A→B 算 1 次)')
    parser.add_argument('--epochs-a', type=int, default=15,
                        help='Phase A 每 cycle 轮次（冻结算子训曲率）')
    parser.add_argument('--epochs-b', type=int, default=20,
                        help='Phase B 每 cycle 轮次（冻结曲率训算子）')
    parser.add_argument('--param-dim', type=int, default=8,
                        help='state_param 维度')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"设备: {device}")
    print(f"交替训练: cycles={args.cycles}, epochs_a={args.epochs_a}, epochs_b={args.epochs_b}")
    print("=" * 60)

    # --- 标准化常量 ---
    ref_raw, _ = create_dataset_multi_rho(n_trajs=50, n_steps=200, dt=0.02)
    _, mean_arr, std_arr = normalize_data(ref_raw)
    RHO_MEAN, RHO_STD = 27.5, 7.5
    print(f"  标准化: mean={mean_arr}, std={std_arr}")

    # --- 模型 ---
    model = build_model(device, param_dim=args.param_dim)

    # 从 Phase 4 checkpoint 加载
    ckpt_p4 = Path("output_curvature/curvature_phase4.pt")
    if ckpt_p4.exists():
        print(f"\n从 Phase 4 checkpoint 加载: {ckpt_p4}")
        model.load_state_dict(torch.load(ckpt_p4, map_location=device))
    else:
        print(f"\n⚠ Phase 4 checkpoint 不存在 ({ckpt_p4})，从 v3 手术加载...")
        ckpt_v3 = Path("output_param_proj/param_proj_v3_ep20.pt")
        if ckpt_v3.exists():
            from experiment_curvature_v1 import load_surgically
            model = load_surgically(model, str(ckpt_v3), device)
            print("需先运行 Phase 1～4 获得 Phase 4 checkpoint")
            return
        else:
            print("无有效 checkpoint 可加载，退出")
            return

    # 初始 R-ρ 映射
    print("\n初始 R-ρ 映射（Phase 4 基线）:")
    print_R_by_rho(model, device, mean_arr, std_arr)
    print("\n初始 z_mean by ρ:")
    print_z_by_rho(model, device, mean_arr, std_arr)

    # --- 跑交替训练 ---
    model = run_alternating(model, device, mean_arr, std_arr, RHO_MEAN, RHO_STD, args)

    print(f"\n交替训练完成！")
    print("输出目录: output_curvature/")
    print("  - curvature_v2_cycle{N}A.pt  (Phase A 后)")
    print("  - curvature_v2_cycle{N}B.pt  (Phase B 后)")
    print("  - curvature_v2_final.pt      (最终)")


if __name__ == '__main__':
    main()
