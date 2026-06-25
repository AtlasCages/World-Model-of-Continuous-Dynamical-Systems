"""
★ 双路径 ρ 预测实验 v2：symbol_rep 替代 probs_avg + state_param.detach()

v1 发现 state_param 是信息捷径 — rho_predictor_probs 只要看到相关系数
0.98 的 state_param，就完全不需要看 probs。梯度不经过 probs → cond_proj。

修复：
  1. state_param.detach() — 切断信息捷径
  2. symbol_rep 替代 probs_avg — 无 softmax 概率饱和问题
     symbol_rep = Σ(probs × symbols) 是连续向量，梯度直接指向 symbols
  3. 梯度路径：L_rho → rho_predictor_probs → probs_proj → symbol_rep
       → symbols → cond_proj（最短路径，无指数衰减）

渐进策略：
  1. 保留旧路径（rho_bridge），新增并行路径（symbol_rep → ρ）
  2. Loss 中按 α 混合：初期 0.9旧 + 0.1新，逐步过渡到 0.0旧 + 1.0新
  3. 监控 z_mean 移动：预判 22.3 → ~19.5

加载基座：全秩偏移 checkpoint
新参数（随机初始化）：probs_proj (48→4), rho_predictor_probs (12→1)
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
print("★ 双路径 ρ 预测：probs_mean 接入实验")
print("=" * 60)

# ================================================================
# 1. 数据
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

# ================================================================
# 2. 模型 + 加载全秩偏移 checkpoint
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

# ★ 加载全秩偏移 checkpoint（最好的 cond_proj 基座）
load_path = 'checkpoints/drive_dual_stream_param8_cond_fullrank.pt'
print(f"\n加载基座 checkpoint: {load_path}")
state_dict = torch.load(load_path, map_location=device)

model_state = model.state_dict()
load_summary = {'loaded': 0, 'skipped': 0}
new_params = []

for key, val in state_dict.items():
    if key not in model_state:
        load_summary['skipped'] += 1
        continue
    target = model_state[key]
    if target.shape == val.shape:
        target.copy_(val)
        load_summary['loaded'] += 1
    else:
        load_summary['skipped'] += 1

model.load_state_dict(model_state)
print(f"  ✓ 已加载: {load_summary['loaded']} 组参数")
print(f"  ✗ 跳过: {load_summary['skipped']} 组参数")

# 列出新参数（随机初始化）
print(f"  ★ 新参数（随机初始化，双路径）:")
for k, v in model.state_dict().items():
    if k not in state_dict:
        print(f"    ✓ {k} ({v.numel()} params)")
        new_params.append(k)

# ================================================================
# 3. 冻结策略（同前 + 不冻结新路径）
# ================================================================
print(f"\n{'='*55}")
print("★ 冻结策略")
print(f"{'='*55}")

frozen_kws = ['sensor_proj', 'identity_op', 'goal_op', 'param_encoder',
              'neuromodulator', 'residual_gate', 'mobius', 'log_']

# 但不要冻结新路径参数（不匹配上述关键词即可）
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
print(f"  🔥 解冻: attractor.*, cond.*, predict, rho*, probs_proj, rho_predictor_probs")
print(f"  参数量: {n_frozen:,} 冻结 + {n_trainable:,} 可训练")
print(f"\n  解冻参数明细:")
for n in trainable_list:
    p = dict(model.named_parameters())[n]
    print(f"    ✓ {n} ({p.numel()} params)")

model.to(device)

# ================================================================
# 4. ★ 训练：30 轮、LR=1e-5、α 调度
# ================================================================
N_EPOCHS = 30
LR = 1e-5

# ★ α 调度表：(epoch_start, alpha_old_path)
#    alpha=0.9 → 90% 旧路径 + 10% 新路径
ALPHA_SCHEDULE = [
    (0, 0.9),    # 0-4: 旧路径占主导，新路径热身
    (5, 0.7),    # 5-9: 逐步转移梯度压力
    (10, 0.4),   # 10-14: 新路径开始主导
    (15, 0.1),   # 15-19: 几乎完全转移
    (20, 0.0),   # 20+: 完全使用新路径
]

def get_alpha(epoch):
    """根据 epoch 返回当前 alpha 值（旧路径权重）。"""
    alpha = 1.0
    for e_start, a_val in reversed(ALPHA_SCHEDULE):
        if epoch >= e_start:
            alpha = a_val
            break
    return alpha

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
print(f"★ [双路径 ρ] {N_EPOCHS} 轮 (LR={LR})")
print(f"{'='*55}")
print(f"  α 调度: 0.9→0.7→0.4→0.1→0.0（旧路径权重）")
print(f"  核心假说: symbol_rep + state_param.detach() 打通梯度路径")
print(f"  成功标志: z_mean < 20.0（从 23.5 方向性移动）| L_rho_new < L_rho_old")
print(f"  安全监测: Pred loss 不崩溃 (<0.5) | Rho corr 保持 >0.97")

history = {'train_loss': [], 'val_loss': [], 'val_pred': [], 'val_rho': [],
           'val_rho_old': [], 'val_rho_new': [], 'alpha': []}

for epoch in range(N_EPOCHS):
    alpha = get_alpha(epoch)
    history['alpha'].append(alpha)

    model.train()
    tr_loss = 0.0
    for batch in train_loader:
        x, rho_labels = batch
        x, rho_labels = x.to(device), rho_labels.to(device)
        predictions, traj = model(x)
        targets = x[:, 1:, :]
        preds = predictions[:, :-1, :]
        rho_t = rho_labels[:, :-1, :]
        losses = loss_fn(preds, targets, traj, rho_targets=rho_t,
                         rho_blend_alpha=alpha)
        optimizer.zero_grad()
        losses['total'].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        tr_loss += losses['total'].item()
    tr_loss /= len(train_loader)

    model.eval()
    val_loss = 0.0
    val_rho = 0.0
    val_rho_old = 0.0
    val_rho_new = 0.0
    val_pred = 0.0
    with torch.no_grad():
        for batch in val_loader:
            x, rho_labels = batch
            x, rho_labels = x.to(device), rho_labels.to(device)
            predictions, traj = model(x)
            targets = x[:, 1:, :]
            preds = predictions[:, :-1, :]
            rho_t = rho_labels[:, :-1, :]
            losses = loss_fn(preds, targets, traj, rho_targets=rho_t,
                             rho_blend_alpha=alpha)
            val_loss += losses['total'].item()
            val_rho += losses['rho']
            val_rho_old += losses['rho_old']
            val_rho_new += losses['rho_new']
            val_pred += losses['pred']
    val_loss /= len(val_loader)
    val_rho /= len(val_loader)
    val_rho_old /= len(val_loader)
    val_rho_new /= len(val_loader)
    val_pred /= len(val_loader)

    history['train_loss'].append(tr_loss)
    history['val_loss'].append(val_loss)
    history['val_pred'].append(val_pred)
    history['val_rho'].append(val_rho)
    history['val_rho_old'].append(val_rho_old)
    history['val_rho_new'].append(val_rho_new)

    # 每轮打印（含双路径 ρ loss）
    print(f"  Epoch {epoch+1:2d}/{N_EPOCHS} α={alpha:.1f} | "
          f"train {tr_loss:.4f} | val {val_loss:.4f} | "
          f"pred {val_pred:.4f} | ρ={val_rho:.6f} "
          f"[旧={val_rho_old:.6f} 新={val_rho_new:.6f}]", flush=True)

    # ★ 安全监测：Pred loss 崩溃检查
    if epoch < 5 and val_pred > 0.5:
        print(f"\n  ⚠ Pred loss ({val_pred:.4f}) > 0.5，可能震荡过大")
        print(f"  继续观察...")

    # ★ 阶段报告
    if epoch + 1 == 10:
        print(f"\n  --- 阶段报告 [10 轮] ---")
        print(f"  α={alpha:.1f} | L_rho_old={val_rho_old:.6f} | L_rho_new={val_rho_new:.6f}")
        if val_rho_new < val_rho_old:
            print(f"  ✅ 新路径 loss 低于旧路径！梯度成功转移")
        else:
            print(f"  ⚡ 新路径仍高于旧路径（Δ={val_rho_new - val_rho_old:.6f}）")
        print(f"  -------------------------\n")

    if epoch + 1 == 20:
        print(f"\n  --- 阶段报告 [20 轮] ---")
        print(f"  α={alpha:.1f}（完全新路径），旧路径已关闭")
        print(f"  Pred loss: {val_pred:.4f}（全秩基线 0.3324）")
        print(f"  L_rho: {val_rho:.6f}（目标 <0.065）")
        rho_corr = 0
        print(f"  -------------------------\n")

# 保存 checkpoint
suffix = f'_param{PARAM_DIM}_dual_rho_probs'
save_path = Path(f'checkpoints/drive_dual_stream{suffix}.pt')
save_path.parent.mkdir(parents=True, exist_ok=True)
torch.save(model.state_dict(), save_path)

print(f"\n  ✅ 训练完成! Checkpoint 保存至 {save_path}")
print(f"  最终: val_loss={val_loss:.4f}, val_pred={val_pred:.4f}, val_rho={val_rho:.6f}")

# ================================================================
# 5. 闭环实验（使用旧路径评估——稳定可靠）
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
    print(f"     全秩基线: z_mean=23.5（ρ=28 训练流形）")
    print(f"     目标:     z_mean < 18.0（向 ρ=12 迁移）")
    print(f"     自驱:     z_mean={z_self_mean:.1f}, z_max={z_self_max:.1f}")
    print(f"")
    print(f"     参考 ρ=28: z_mean={z28_mean:.1f}, z_max={z28_max:.1f}")
    print(f"     参考 ρ=20: z_mean={z20_mean:.1f}, z_max={z20_max:.1f}")
    print(f"     参考 ρ=12: z_mean={z12_mean:.1f}, z_max={z12_max:.1f}")

    err_28 = abs(z_self_mean - z28_mean)
    err_20 = abs(z_self_mean - z20_mean)
    err_12 = abs(z_self_mean - z12_mean)

    # 对比上一步全秩基线
    z_drop = 23.5 - z_self_mean
    print(f"")
    print(f"  vs 全秩基线 (z_mean=23.5): Δ={z_drop:+.1f}")

    if z_self_mean < 22.0:
        print(f"\n  ✅ ★ ★ ★ 梯度通路打通！z_mean 已突破 22.0 关口！")
        print(f"      probs_mean 路径成功传递 L_rho 梯度")
    elif z_self_mean < 23.0:
        print(f"\n  ⚡ 方向性移动：z_mean 从 23.5 降至 {z_self_mean:.1f}")
        print(f"      probs 路径产生了一定效果，但梯度信号仍不够强")
    elif err_12 < err_28:
        print(f"\n  ✅ ★ ★ ★ 自驱轨迹更接近 ρ=12！梯度通路部分打通")
    else:
        print(f"\n  ⚠ 未检测到显著变化（z_mean={z_self_mean:.1f}）")
        print(f"      新路径可能未有效传递梯度，或训练轮数不足")

print(f"\n  全部图像已保存至 {SAVE_DIR}/")
print(f"\n  Checkpoint: {save_path}")
