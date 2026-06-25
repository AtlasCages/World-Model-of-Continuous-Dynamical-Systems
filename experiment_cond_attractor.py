"""
★ 全秩偏移实验：删除秩1门控，ΔB = Linear(z) → [num_sym, dim]

核心假说：秩1分解（gate ⊙ (b_sym ⊗ b_dim)）迫使所有符号基沿同一个
方向收缩，无法实现"z 轴压缩、x/y 轴保持"的各向异性变形。
这就是为什么 z_mean 只移动了 1.3（5.2%），而不是直接跌穿 18。

本次实验：
  ✗ 删除 gate_net, bias_sym, bias_dim
  ✓ 替换为 cond_proj: Linear(z_dim, num_symbols * dim)  — 全秩偏移
  ✓ cond_proj 随机初始化（其余权重从 param8_ft.pt 加载）
  ✓ L_param_smooth = 0.05（防止 cond_proj 过拟合瞬时跳动）

梯度监控重点：
  · 前 5 轮：Val Loss 可能飙至 0.8（随机全秩偏移打乱符号基）
             如果 > 1.0 → 立即降 LR 至 3e-6
  · 5~15 轮：Pred Loss 应开始下降，超过之前 0.3838
  · 15~30 轮：Rho Loss 应继续下降（0.075 → ~0.06）

冻结策略（同前）：
  ❄ 冻结：sensor_proj, identity_op, goal_op, param_encoder,
          neuromodulator, residual_gate（保护已有能力）
  🔥 解冻：attractor.symbols, decoder, cond.* (full-rank),
          predict, rho_predictor, rho_bridge
"""

import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
import sys, time

sys.path.insert(0, str(Path(__file__).parent))
from MiniAtlasV10 import AtlasV10, TrajectoryLoss
from experiment_drive import (
    create_dataset_multi_rho, normalize_data, LorenzDataset,
    train_model, run_drive_experiment, run_baseline_self_driven,
    plot_drive_results, plot_baseline_comparison,
    generate_lorenz_trajectory, build_optimizer,
)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"设备: {device}")
print("=" * 60)
print("★ 全秩偏移实验：ΔB = Linear(z) → [num_sym, dim]")
print("=" * 60)

# ================================================================
# 1. 数据（与 experiment_drive 完全一致）
# ================================================================
DT = 0.02
TOTAL_STEPS = 400
MULTI_RHOS = [20, 22, 25, 28, 30, 35]
RHO_MEAN = 27.5
RHO_STD = 7.5

print("\n生成 Lorenz 训练数据（多 ρ）...")
np.random.seed(42)
torch.manual_seed(42)

train_raw, train_rho = create_dataset_multi_rho(n_trajs=120, n_steps=200, dt=DT, rhos=MULTI_RHOS)
val_raw, val_rho = create_dataset_multi_rho(n_trajs=30, n_steps=200, dt=DT, rhos=MULTI_RHOS)

train_norm, mean_arr, std_arr = normalize_data(train_raw)
val_norm = (val_raw - mean_arr) / (std_arr + 1e-8)

train_rho_norm = (train_rho - RHO_MEAN) / RHO_STD
val_rho_norm = (val_rho - RHO_MEAN) / RHO_STD

print(f"  训练: {train_raw.shape}, 验证: {val_raw.shape}")
print(f"  ρ 范围: {MULTI_RHOS}")
print(f"  标准化: mean={mean_arr}, std={std_arr}")

# ================================================================
# 2. 模型 + 加载 param8_ft 基座
# ================================================================
PARAM_DIM = 8
COND_Z_DIM = 3

model = AtlasV10(dim=48, sensor_dim=3, pred_dim=3,
                 num_symbols=8, K=8,
                 rho_dim=1, window_size=32,
                 param_dim=PARAM_DIM,
                 cond_z_dim=COND_Z_DIM)

loss_fn = TrajectoryLoss(rich_target=0.05)
loss_fn.lambda_pred = 1.0
loss_fn.lambda_rich = 0.1
loss_fn.lambda_smooth = 0.001
loss_fn.lambda_lyap = 0.05
loss_fn.lambda_rho = 2.0
loss_fn.lambda_param_smooth = 0.05

# ★ 加载 param8_ft.pt（最稳定的基座）
load_path = 'checkpoints/drive_dual_stream_param8_ft.pt'
print(f"\n加载基座 checkpoint: {load_path}")
state_dict = torch.load(load_path, map_location=device)

# 处理维度扩展 + 结构变更：
#   旧 checkpoint 有：cond.gate_net.*, cond.bias_sym.*, cond.bias_dim.*
#   新模型有：cond.cond_proj.*（替换了上述三个）
#   → 旧 cond.* 权重被自动跳过（shape 不匹配或 key 不存在）
#   → cond_proj 随机初始化
model_state = model.state_dict()
load_summary = {'loaded': 0, 'partial': 0, 'skipped': 0}
obsolete_params = ['gate_net', 'bias_sym', 'bias_dim']

for key, val in state_dict.items():
    if key not in model_state:
        load_summary['skipped'] += 1
        continue
    target = model_state[key]
    if target.shape == val.shape:
        target.copy_(val)
        load_summary['loaded'] += 1
    elif (key.endswith('.weight') and val.dim() == 2 and target.dim() == 2
          and val.shape[0] == target.shape[0]
          and val.shape[1] < target.shape[1]):
        n_cols_old = val.shape[1]
        target[:, :n_cols_old] = val
        load_summary['partial'] += 1
    else:
        load_summary['skipped'] += 1

model.load_state_dict(model_state)
print(f"  ✓ 完美匹配: {load_summary['loaded']} 组参数")
print(f"  ~ 列扩展: {load_summary['partial']} 组参数")
print(f"  ✗ 跳过: {load_summary['skipped']} 组参数")
print(f"  ★ 跳过的旧 cond.* 参数（已被 cond_proj 替换）:")
for k in state_dict:
    if any(ob in k for ob in obsolete_params):
        print(f"    ✗ {k} (obsolete, dropped)")
print(f"  ★ 新 cond_proj（随机初始化）:")
for k in model.state_dict():
    if 'cond_proj' in k:
        print(f"    ✓ {k}")

# ================================================================
# 3. ★ 冻结策略
# ================================================================
print(f"\n{'='*55}")
print("★ 冻结策略")
print(f"{'='*55}")

frozen_kws = ['sensor_proj', 'identity_op', 'goal_op', 'param_encoder',
              'neuromodulator', 'residual_gate', 'mobius', 'log_']

frozen_list, trainable_list = [], []
for name, param in model.named_parameters():
    if any(kw in name for kw in frozen_kws):
        param.requires_grad = False
        frozen_list.append(name)
    else:
        param.requires_grad = True
        trainable_list.append(name)

n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
print(f"  ❄ 冻结: sensor_proj, identity, goal, param_encoder, neuromod, resgate")
print(f"  🔥 解冻: attractor.symbols, decoder, cond.* (full-rank), rho_bridge, predict, rho_predictor")
print(f"  参数量: {n_frozen:,} 冻结 + {n_trainable:,} 可训练")
print(f"\n  解冻参数明细:")
for n in trainable_list:
    p = dict(model.named_parameters())[n]
    print(f"    ✓ {n} ({p.numel()} params)")

model.to(device)

# ================================================================
# 4. ★ 训练：30 轮、LR=1e-5、λ_ρ=2.0、L_param_smooth=0.05
# ================================================================
N_EPOCHS = 30
LR = 1e-5  # 全秩偏移，需适度保守防止符号基过度震荡

SEQ_LEN = 40
BATCH_SIZE = 32

train_dataset = LorenzDataset(train_norm, seq_len=SEQ_LEN, stride=5,
                               rho_labels=train_rho_norm)
val_dataset = LorenzDataset(val_norm, seq_len=SEQ_LEN, stride=10,
                             rho_labels=val_rho_norm)
train_loader = torch.utils.data.DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
val_loader = torch.utils.data.DataLoader(
    val_dataset, batch_size=BATCH_SIZE, shuffle=False)

optimizer = build_optimizer(model, lr=LR)

print(f"\n{'='*55}")
print(f"★ [全秩偏移] {N_EPOCHS} 轮 (LR={LR})")
print(f"{'='*55}")
print(f"  核心假说: 删除秩1门控 → cond_proj 完整自由度 → 各向异性偏移")
print(f"  如果假说成立 → z_mean 从 ~24 跌穿 18.0（向 ρ=12 迁移）")
print(f"  如果 >1.0 → 降 LR 至 3e-6；如果 Pred 不降 → 可能过拟合")
print(f"  监控: Pred↓ (目标 <0.38) | Rho↓ (目标 <0.065) | Val < 0.60")

history = {'train_loss': [], 'val_loss': [], 'val_pred': [], 'val_rho': []}
lr_reduced = False

for epoch in range(N_EPOCHS):
    model.train()
    tr_loss = 0.0
    for batch in train_loader:
        x, rho_labels = batch
        x, rho_labels = x.to(device), rho_labels.to(device)
        predictions, traj = model(x)
        targets = x[:, 1:, :]
        preds = predictions[:, :-1, :]
        rho_t = rho_labels[:, :-1, :]
        losses = loss_fn(preds, targets, traj, rho_targets=rho_t)
        optimizer.zero_grad()
        losses['total'].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        tr_loss += losses['total'].item()
    tr_loss /= len(train_loader)

    model.eval()
    val_loss = 0.0
    val_rho = 0.0
    val_pred = 0.0
    with torch.no_grad():
        for batch in val_loader:
            x, rho_labels = batch
            x, rho_labels = x.to(device), rho_labels.to(device)
            predictions, traj = model(x)
            targets = x[:, 1:, :]
            preds = predictions[:, :-1, :]
            rho_t = rho_labels[:, :-1, :]
            losses = loss_fn(preds, targets, traj, rho_targets=rho_t)
            val_loss += losses['total'].item()
            val_rho += losses['rho']
            val_pred += losses['pred']
    val_loss /= len(val_loader)
    val_rho /= len(val_loader)
    val_pred /= len(val_loader)

    history['train_loss'].append(tr_loss)
    history['val_loss'].append(val_loss)
    history['val_pred'].append(val_pred)
    history['val_rho'].append(val_rho)

    # 每轮打印（全秩偏移的早期行为值得密切跟踪）
    print(f"  Epoch {epoch+1:2d}/{N_EPOCHS} | "
          f"train {tr_loss:.4f} | val {val_loss:.4f} | "
          f"pred {val_pred:.4f} | rho {val_rho:.6f}", flush=True)

    # ★ 安全监测：前 5 轮 val loss > 1.0 → 降低 LR
    if epoch < 5 and val_loss > 1.0 and not lr_reduced:
        print(f"\n  ⚠ Val loss ({val_loss:.2f}) > 1.0，随机全秩偏移震荡超预期")
        print(f"  降低 LR 至 3e-6")
        for param_group in optimizer.param_groups:
            param_group['lr'] = 3e-6
        lr_reduced = True

    # ★ 阶段性监控报告
    if epoch + 1 == 5:
        print(f"\n  --- 阶段报告 [前 5 轮] ---")
        print(f"  Val={val_loss:.4f} | Pred={val_pred:.4f} | Rho={val_rho:.6f}")
        if lr_reduced:
            print(f"  ⚠ LR 已降至 3e-6（全秩偏移震荡过大）")
        else:
            print(f"  ✅ Val loss 安全 (<1.0)，全秩偏移震荡在预期范围内")
        print(f"  ---------------------------\n")

    if epoch + 1 == 15:
        pred_drop = history['val_pred'][0] - val_pred
        print(f"\n  --- 阶段报告 [15 轮] ---")
        print(f"  Pred loss: {history['val_pred'][0]:.4f} → {val_pred:.4f} (Δ={pred_drop:+.4f})")
        if val_pred < 0.3838:
            print(f"  ✅ Pred loss 已超越基线 0.3838！全秩自由度有效")
        else:
            print(f"  ⚡ Pred loss 尚未超越基线 (0.3838)，仍需训练")
        print(f"  Rho loss: {val_rho:.6f}（目标 <0.065）")
        print(f"  --------------------------\n")

# 保存 checkpoint
suffix = f'_param{PARAM_DIM}_cond_fullrank'
save_path = Path(f'checkpoints/drive_dual_stream{suffix}.pt')
save_path.parent.mkdir(parents=True, exist_ok=True)
torch.save(model.state_dict(), save_path)

print(f"\n  ✅ 训练完成! Checkpoint 保存至 {save_path}")
print(f"  最终: val_loss={val_loss:.4f}, val_pred={val_pred:.4f}, val_rho={val_rho:.6f}")

# ================================================================
# 5. 闭环实验
# ================================================================
model.to(device)
print(f"\n{'='*55}")
print("★ 实验 1: 检测 → 干预 → 预测 闭环")
print(f"{'='*55}")
print(f"  参数漂移: t=50, ρ: 28 → 12")

record = run_drive_experiment(
    model, device, mean_arr, std_arr, dt=DT,
    total_steps=TOTAL_STEPS, drift_start=50, drift_end=50,
    rho_final=12.0, gate_threshold_ratio=2.0,
    freeze_identity=False, trigger_signal='recon')

# ================================================================
# 6. 纯自驱基线
# ================================================================
print(f"\n{'='*55}")
print("★ 实验 2: 纯自驱基线（无漂移）")
print(f"{'='*55}")
self_traj, self_gates = run_baseline_self_driven(
    model, device, mean_arr, std_arr, dt=DT, total_steps=300)
print(f"  自驱轨迹形状: {self_traj.shape}")
print(f"  自驱段 Gate: {self_gates.mean():.4f} ± {self_gates.std():.4f}")

# ================================================================
# 7. 可视化 + 结果分析
# ================================================================
SAVE_DIR = 'output_drive'
print(f"\n生成可视化...")
plot_drive_results(record, save_dir=SAVE_DIR)
plot_baseline_comparison(self_traj, self_gates, save_dir=SAVE_DIR)

print(f"\n{'='*55}")
print("结果摘要")
print(f"{'='*55}")
it = record['intervene_t']
print(f"\n  ■ 干预时刻: t={it}")

# --- 门控统计 ---
self_gate_vals = record['gate'][it+1:]
baseline_gate = record['gate'][:50]
print(f"  ■ 自驱段 Gate: {self_gate_vals.mean():.4f} ± {self_gate_vals.std():.4f}")
print(f"     （基线: {baseline_gate.mean():.4f} ± {baseline_gate.std():.4f}）")

# --- ρ 预测 ---
rho_pred_valid = ~np.isnan(record['rho_pred'])
if rho_pred_valid.any():
    rho_preds_denorm = record['rho_pred'][rho_pred_valid] * RHO_STD + RHO_MEAN
    true_rho = record['rho'][rho_pred_valid]
    rho_mae = np.abs(rho_preds_denorm - true_rho).mean()
    rho_corr = np.corrcoef(rho_preds_denorm, true_rho)[0, 1] if len(rho_preds_denorm) > 2 else 0
    print(f"\n  ★ ρ 预测:")
    print(f"     MAE: {rho_mae:.2f}")
    print(f"     相关系数: {rho_corr:.3f}")

    self_rho_raw = record['rho_pred'][it:]
    self_rho_valid = ~np.isnan(self_rho_raw)
    if self_rho_valid.any():
        self_rho_denorm = self_rho_raw[self_rho_valid] * RHO_STD + RHO_MEAN
        self_true_rho = record['rho'][it:][self_rho_valid]
        self_mae = np.abs(self_rho_denorm - self_true_rho).mean()
        print(f"     自驱段 ρ MAE: {self_mae:.2f}")

# --- ★ 唯一 KPI：z_mean ---
self_valid = ~np.isnan(record['pred_self'][:, 0])
n_self = self_valid.sum()
print(f"\n  ■ 自驱轨迹有效长度: {n_self}/{TOTAL_STEPS - it} 步")

if n_self > 50:
    self_part = record['pred_self'][self_valid]

    ref_28 = generate_lorenz_trajectory(500, dt=DT, rho=28.0)
    ref_12 = generate_lorenz_trajectory(500, dt=DT, rho=12.0)
    ref_20 = generate_lorenz_trajectory(500, dt=DT, rho=20.0)

    z28_mean, z28_max = ref_28[:, 2].mean(), ref_28[:, 2].max()
    z12_mean, z12_max = ref_12[:, 2].mean(), ref_12[:, 2].max()
    z20_mean, z20_max = ref_20[:, 2].mean(), ref_20[:, 2].max()
    z_self_mean = self_part[:, 2].mean()
    z_self_max = self_part[:, 2].max()

    print(f"\n  ★ ★ ★ ★ ★ ★ ★ ★ ★ ★ ★ ★ ★ ★ ★ ★ ★ ★ ★ ★ ★ ★ ★ ★ ★ ★")
    print(f"  ★ 唯一 KPI：z_mean")
    print(f"  ★ ★ ★ ★ ★ ★ ★ ★ ★ ★ ★ ★ ★ ★ ★ ★ ★ ★ ★ ★ ★ ★ ★ ★ ★ ★")
    print(f"     历史基线: z_mean=25.1（ρ=28 训练流形）")
    print(f"     目标:     z_mean < 18.0（向 ρ=12 迁移）")
    print(f"     自驱:     z_mean={z_self_mean:.1f}, z_max={z_self_max:.1f}")
    print(f"")
    print(f"     参考 ρ=28: z_mean={z28_mean:.1f}, z_max={z28_max:.1f}")
    print(f"     参考 ρ=20: z_mean={z20_mean:.1f}, z_max={z20_max:.1f}")
    print(f"     参考 ρ=12: z_mean={z12_mean:.1f}, z_max={z12_max:.1f}")

    err_28 = abs(z_self_mean - z28_mean)
    err_20 = abs(z_self_mean - z20_mean)
    err_12 = abs(z_self_mean - z12_mean)

    if err_12 < err_28 and err_12 < err_20:
        print(f"\n  ✅ ★ ★ ★ 假说成立！自驱轨迹最接近 ρ=12！")
        print(f"      全秩偏移成功重塑吸引子几何")
        print(f"      z_mean {z_self_mean:.1f}（参考 ρ=12: {z12_mean:.1f}）")
    elif err_12 < err_28:
        print(f"\n  ⚡ 部分成功！自驱轨迹向 ρ=12 方向移动（z_mean={z_self_mean:.1f}）")
        print(f"      虽未完全迁移但全秩偏移产生了比秩1更强的效果")
    elif err_20 < err_28:
        print(f"\n  ⚡ 部分成功！自驱轨迹向 ρ=20 移动（z_mean={z_self_mean:.1f}）")
        print(f"      全秩偏移有一定效果但力度仍不足")
    else:
        print(f"\n  ⚠ 假说未验证：自驱轨迹仍接近 ρ=28（z_mean={z_self_mean:.1f}）")
        print(f"      梯度路径可能仍不足，或需更深层架构改革")

print(f"\n  全部图像已保存至 {SAVE_DIR}/")
print(f"\n  Checkpoint: {save_path}")
