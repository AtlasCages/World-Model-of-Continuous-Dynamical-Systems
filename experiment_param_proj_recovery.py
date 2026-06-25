"""
恢复实验：重新训练 15 轮 + 先保存 checkpoint，再做最终评估。
"""
import warnings
warnings.filterwarnings('ignore')
import torch, numpy as np, time, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from MiniAtlasV10 import AtlasV10, TrajectoryLoss, build_optimizer
from experiment_drive import (
    create_dataset_multi_rho, normalize_data, run_drive_experiment, LorenzDataset)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Device: {device}')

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

# 冻结策略
for p in model.parameters():
    p.requires_grad = False
for n, p in model.named_parameters():
    if 'radius_net' in n or 'param_encoder' in n:
        p.requires_grad = True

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
loss_fn.lambda_rich = 0.0
loss_fn.lambda_smooth = 0.001
loss_fn.lambda_lyap = 0.0
loss_fn.lambda_rho = 2.0
loss_fn.lambda_param_smooth = 0.5

optimizer = build_optimizer(model, lr=1e-4)

# --- 训练 ---
N_EPOCHS = 15
print(f'Training {N_EPOCHS} epochs...')
for epoch in range(1, N_EPOCHS + 1):
    model.train()
    for x, rho_lbl in train_loader:
        x, rho_lbl = x.to(device), rho_lbl.to(device)
        preds, traj = model(x)
        targs = x[:, 1:, :]
        losses = loss_fn(preds[:, :-1, :], targs, traj, rho_targets=rho_lbl[:, :-1, :])
        optimizer.zero_grad()
        losses['total'].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    # Validation
    model.eval()
    vp = vr = 0
    nv = 0
    for x, rho_lbl in val_loader:
        x, rho_lbl = x.to(device), rho_lbl.to(device)
        preds, traj = model(x)
        targs = x[:, 1:, :]
        losses = loss_fn(preds[:, :-1, :], targs, traj, rho_targets=rho_lbl[:, :-1, :])
        vp += losses['pred']
        vr += losses['rho']
        nv += 1
    vp /= nv
    vr /= nv
    print(f'  Epoch {epoch:2d}/{N_EPOCHS} | val pred={vp:.4f} rho={vr:.4f}')

# ★ 先保存 checkpoint！★
Path('output_param_proj').mkdir(exist_ok=True)
CKPT = 'output_param_proj/param_proj_ep15.pt'
torch.save(model.state_dict(), CKPT)
print(f'\nCheckpoint saved: {CKPT}')

# --- z_mean ---
print('\nMeasuring z_mean...')
record = run_drive_experiment(
    model, device, mean_arr, std_arr, dt=0.02,
    total_steps=400, drift_start=50, drift_end=50,
    rho_final=12.0, gate_threshold_ratio=2.0,
    freeze_identity=False, trigger_signal='recon', force_intervene_t=None)
it = record['intervene_t']
self_valid = ~np.isnan(record['pred_self'][:, 0])
if self_valid.any():
    z_mean = record['pred_self'][self_valid][:, 2].mean()
    print(f'  z_mean = {z_mean:.2f}, intervene_t = {it}')
    print(f'  Baseline was 22.14, delta = {z_mean - 22.14:+.2f}')

# --- R by ρ ---
print('\nR by ρ:')
for rho in [12, 20, 25, 28, 35]:
    data, labels = create_dataset_multi_rho(n_trajs=10, n_steps=100, dt=0.02, rhos=[rho])
    data_norm = (data - mean_arr) / (std_arr + 1e-8)
    rho_norm = (labels - RHO_MEAN) / RHO_STD
    loader = torch.utils.data.DataLoader(
        LorenzDataset(data_norm, seq_len=40, stride=20, rho_labels=rho_norm),
        batch_size=16, shuffle=False)
    all_R = []
    for x, rl in loader:
        x, rl = x.to(device), rl.to(device)
        _, traj = model(x)
        if 'radius' in traj:
            all_R.append(traj['radius'].cpu())
    if all_R:
        R_all = torch.cat(all_R, dim=0)
        print(f'  ρ={rho:2d}: R = {R_all.mean():.4f} ± {R_all.std():.4f}')

print('\nDone.')
