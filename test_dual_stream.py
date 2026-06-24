"""
双流架构快速验证：Angle + Amplitude → ρ 预测

测试流程：
  1. 创建带 rho_predictor 的 AtlasV10（双流）
  2. 在多个 ρ 值 (20, 22, 25, 28, 30, 35) 上训练 20 轮
  3. 测试 ρ 预测精度（在已知 ρ 和未知 ρ 上）
  4. 自驱模式下验证 ρ 预测是否稳定
"""
import torch
import torch.nn.functional as F
import numpy as np
import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from MiniAtlasV10 import AtlasV10, TrajectoryLoss, build_optimizer

# ===== Lorenz 数据生成 =====
def lorenz_dynamics(state, sigma=10.0, rho=28.0, beta=8.0/3.0):
    x, y, z = state
    return np.array([sigma*(y-x), x*(rho-z)-y, x*y-beta*z])

def rk4_step(state, dt, sigma=10.0, rho=28.0, beta=8.0/3.0):
    k1 = lorenz_dynamics(state, sigma, rho, beta)
    k2 = lorenz_dynamics(state + 0.5*dt*k1, sigma, rho, beta)
    k3 = lorenz_dynamics(state + 0.5*dt*k2, sigma, rho, beta)
    k4 = lorenz_dynamics(state + dt*k3, sigma, rho, beta)
    return state + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)

def gen_traj(n_steps=200, dt=0.02, rho=28.0, burn_in=200):
    state = np.array([1.0, 1.0, 1.0]) + np.random.uniform(-2, 2, 3)
    for _ in range(burn_in):
        state = rk4_step(state, dt, rho=rho)
    traj = [state.copy()]
    for _ in range(n_steps-1):
        state = rk4_step(state, dt, rho=rho)
        traj.append(state.copy())
    return np.stack(traj, axis=0)

def create_multi_rho_dataset(n_trajs=120, n_steps=200, dt=0.02):
    rhos = [20, 22, 25, 28, 30, 35]
    data, labels = [], []
    for i in range(n_trajs):
        rho = rhos[i % len(rhos)]
        traj = gen_traj(n_steps, dt, rho=rho)
        data.append(traj)
        labels.append(np.full((n_steps, 1), rho, dtype=np.float32))
    return np.stack(data).astype(np.float32), np.stack(labels)


# ===== 主测试 =====
def main():
    print("=" * 55)
    print("双流架构 (Angle + Amplitude) → ρ 预测验证")
    print("=" * 55)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"设备: {device}")

    DT = 0.02
    SEQ_LEN = 40
    BATCH_SIZE = 32
    EPOCHS = 50

    # --- 多 ρ 数据 ---
    np.random.seed(42)
    torch.manual_seed(42)

    print("\n生成多 ρ 训练数据...")
    train_raw, train_rho = create_multi_rho_dataset(120, 200, DT)
    val_raw, val_rho_raw = create_multi_rho_dataset(30, 200, DT)

    # 标准化
    mean_arr = train_raw.mean(axis=(0, 1), keepdims=True)
    std_arr = train_raw.std(axis=(0, 1), keepdims=True) + 1e-8
    train_norm = (train_raw - mean_arr) / std_arr
    val_norm = (val_raw - mean_arr) / std_arr

    # ρ 值标准化：映射到 ~[-1, 1] 范围（避免 MSE 数值过大主导梯度）
    rho_mean = 27.5  # 20-35 的中值
    rho_std = 7.5    # 范围的一半
    train_rho_norm = (train_rho - rho_mean) / rho_std
    val_rho_norm = (val_rho_raw - rho_mean) / rho_std

    print(f"  训练: {train_raw.shape}, ρ ∈ [{train_rho.min():.0f}, {train_rho.max():.0f}]")
    print(f"  验证: {val_raw.shape}")
    print(f"  ρ 归一化: mean={rho_mean}, std={rho_std}")

    mean_arr_s = mean_arr.squeeze()
    std_arr_s = std_arr.squeeze()

    # --- 数据集 ---
    class DS(torch.utils.data.Dataset):
        def __init__(self, data, rho_labels, seq_len=40, stride=5):
            self.samples, self.rhos = [], []
            for i in range(len(data)):
                T = data.shape[1]
                for t in range(0, T - seq_len, stride):
                    self.samples.append(data[i, t:t+seq_len])
                    self.rhos.append(rho_labels[i, t:t+seq_len])
            self.samples = np.stack(self.samples)
            self.rhos = np.stack(self.rhos)

        def __len__(self): return len(self.samples)
        def __getitem__(self, idx):
            return (torch.from_numpy(self.samples[idx]),
                    torch.from_numpy(self.rhos[idx]))

    train_ds = DS(train_norm, train_rho_norm, SEQ_LEN, 5)
    val_ds = DS(val_norm, val_rho_norm, SEQ_LEN, 10)

    train_loader = torch.utils.data.DataLoader(train_ds, BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = torch.utils.data.DataLoader(val_ds, BATCH_SIZE, shuffle=False)

    # --- 双流模型 ---
    model = AtlasV10(dim=48, sensor_dim=3, pred_dim=3, K=8, num_symbols=8, rho_dim=1, window_size=32)
    loss_fn = TrajectoryLoss(rich_target=0.05)
    loss_fn.lambda_pred = 1.0
    loss_fn.lambda_rich = 0.1
    loss_fn.lambda_smooth = 0.001
    loss_fn.lambda_lyap = 0.05
    loss_fn.lambda_rho = 2.0  # ρ 已归一化，加大权重让 ρ 预测获得更多梯度

    optimizer = build_optimizer(model, lr=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    model.to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n参数量: {n_params:,}")

    # --- 训练 ---
    print(f"\n训练 {EPOCHS} 轮...")
    t0 = time.time()
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        for x, rho_lab in train_loader:
            x, rho_lab = x.to(device), rho_lab.to(device)
            pred, traj = model(x)
            targets = x[:, 1:, :]
            preds = pred[:, :-1, :]
            rho_t = rho_lab[:, :-1, :]
            losses = loss_fn(preds, targets, traj, rho_targets=rho_t)
            optimizer.zero_grad()
            losses['total'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += losses['total'].item()

        if scheduler is not None:
            scheduler.step()

        model.eval()
        val_loss = 0.0
        val_rho_loss = 0.0
        with torch.no_grad():
            for x, rho_lab in val_loader:
                x, rho_lab = x.to(device), rho_lab.to(device)
                pred, traj = model(x)
                targets = x[:, 1:, :]
                preds = pred[:, :-1, :]
                rho_t = rho_lab[:, :-1, :]
                losses = loss_fn(preds, targets, traj, rho_targets=rho_t)
                val_loss += losses['total'].item()
                val_rho_loss += losses['rho']

        val_loss /= len(val_loader)
        val_rho_loss /= len(val_loader)
        train_loss /= len(train_loader)

        if (epoch + 1) % 5 == 0:
            elapsed = time.time() - t0
            print(f"  Epoch {epoch+1:3d}/{EPOCHS} | train {train_loss:.4f} | val {val_loss:.4f} | rho {val_rho_loss:.4f} | {elapsed:.0f}s")

    print(f"\n训练完成! 总耗时: {time.time()-t0:.0f}s")

    # --- 保存 ---
    save_path = Path('checkpoints/dual_stream_w32.pt')
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"Checkpoint: {save_path}")

    # ================================================================
    # ρ 预测精度测试（外驱 + 自驱）
    # ================================================================
    print("\n" + "=" * 55)
    print("ρ 预测精度测试")
    print("=" * 55)

    model.eval()

    # --- 测试 1: 外驱模式下 ρ 预测 ---
    print("\n--- 测试 1: 外驱 ρ 预测 ---")
    test_rhos = [20, 22, 25, 28, 30, 35, 12, 40]  # 含 OOD (12, 40)
    all_preds = []
    all_true = []

    for test_rho in test_rhos:
        traj = gen_traj(200, DT, rho=test_rho)
        traj_norm = (traj - mean_arr_s) / (std_arr_s + 1e-8)
        x = torch.from_numpy(traj_norm).unsqueeze(0).to(device).float()

        with torch.no_grad():
            pred, traj_dict = model(x)

        # denormalize ρ prediction
        rho_preds_norm = traj_dict['rho_preds'].cpu().numpy()[0, :, 0]
        rho_preds = rho_preds_norm * rho_std + rho_mean
        pred_rho = rho_preds.mean()
        all_preds.append(pred_rho)
        all_true.append(test_rho)

        print(f"  rho={test_rho:3d}: prediction={pred_rho:.1f} (err={abs(pred_rho-test_rho):.1f})")

    # 统计
    all_preds = np.array(all_preds)
    all_true = np.array(all_true)
    mae = np.abs(all_preds - all_true).mean()
    corr = np.corrcoef(all_preds, all_true)[0, 1]
    print(f"\n  MAE: {mae:.2f}, 相关系数: {corr:.3f}")
    in_dist = np.array([i for i in range(len(test_rhos)) if test_rhos[i] in [20, 22, 25, 28, 30, 35]])
    if len(in_dist) > 2:
        mae_id = np.abs(all_preds[in_dist] - all_true[in_dist]).mean()
        print(f"  分布内 MAE: {mae_id:.2f}")

    # --- 测试 2: 自驱模式下 ρ 预测 ---
    print("\n--- 测试 2: 自驱 ρ 预测 ---")
    state = torch.zeros(1, 48, device=device)
    identity = torch.zeros(1, 48, device=device)
    # ★ 初始化窗口缓冲区
    energy_buffer = torch.zeros(1, model.window_size, device=device)
    buffer_idx = 0

    def _step_window(s, iden, inp, e_buf, b_idx):
        """单步 + 窗口统计量更新（避免重复代码）。"""
        p = model.sensor_proj(inp)
        s = s + p
        e_scalar = s.norm(dim=-1, keepdim=True)  # [1, 1]
        e_buf[:, b_idx % model.window_size] = e_scalar.squeeze(-1)
        b_idx += 1
        nv = min(b_idx, model.window_size)
        wd = e_buf[:, :nv]
        wm = wd.mean(dim=-1, keepdim=True)       # [1, 1] 窗口均值
        ws = wd.std(dim=-1, keepdim=True, unbiased=False)         # [1, 1] 总体标准差
        s = model.mobius.project(s)
        for _ in range(model.K):
            nm = model.neuromodulator(s)
            w = F.softmax(nm / model.tau, dim=-1)
            da, recon, probs = model.attractor(s)
            di = model.identity_op(s, iden)
            dg = model.goal_op(iden, s)
            gate = model.residual_gate(s)
            ns = s + w[:,0:1]*da + w[:,1:2]*di + w[:,2:3]*dg
            ns = ns + gate.unsqueeze(-1)*(recon - s)
            s = model.mobius.project(ns)
            iden = 0.995*iden + 0.005*s.detach()
        pred = model.predict(s)
        rho_pred = model.rho_predictor(torch.cat([s, wm, ws], dim=-1))
        return s, iden, pred, rho_pred.item(), e_buf, b_idx

    # 引导
    guide = gen_traj(20, DT, rho=28.0)
    guide_norm = (guide - mean_arr_s) / (std_arr_s + 1e-8)
    for t in range(20):
        inp = torch.from_numpy(guide_norm[t:t+1]).float().to(device)
        state, identity, pred, _, energy_buffer, buffer_idx = _step_window(
            state, identity, inp, energy_buffer, buffer_idx)

    # 自驱 100 步
    rhos_pred_auton = []
    prev_pred = pred
    for t in range(100):
        pred_norm = (prev_pred - torch.from_numpy(mean_arr_s).float().unsqueeze(0).to(device)) \
                    / (torch.from_numpy(std_arr_s).float().unsqueeze(0).to(device) + 1e-8)
        state, identity, pred, rp_val, energy_buffer, buffer_idx = _step_window(
            state, identity, pred_norm, energy_buffer, buffer_idx)
        rhos_pred_auton.append(rp_val)
        prev_pred = pred

    rhos_pred_auton = np.array(rhos_pred_auton)
    # denormalize
    rhos_pred_auton_denorm = rhos_pred_auton * rho_std + rho_mean
    print(f"  自驱 rho 预测: {rhos_pred_auton_denorm.mean():.1f} +/- {rhos_pred_auton_denorm.std():.1f}")
    print(f"  期望: ~28 (引导时用的 rho=28)")

    # Check range (if values are outside 20-35, rho_predictor is not working)
    if rhos_pred_auton_denorm.mean() < 15 or rhos_pred_auton_denorm.mean() > 40:
        print("  [WARNING] rho prediction out of reasonable range - predictor may not be learning")

    # --- 测试 3: 参数漂移时 ρ 预测的响应 ---
    print("\n--- 测试 3: 参数漂移 → ρ 预测追踪 ---")
    T = 300
    drift_traj = []
    state_v = np.array([1.0, 1.0, 1.0])
    for _ in range(200):
        state_v = rk4_step(state_v, DT, rho=28.0)
    for t in range(T):
        rho = 28.0 if t < 50 else 12.0 if t >= 150 else 28.0 - 16.0*(t-50)/100.0
        state_v = rk4_step(state_v, DT, rho=rho)
        drift_traj.append(state_v.copy())

    drift_traj = np.stack(drift_traj)
    drift_norm = (drift_traj - mean_arr_s) / (std_arr_s + 1e-8)

    # 逐步处理
    state2 = torch.zeros(1, 48, device=device)
    identity2 = torch.zeros(1, 48, device=device)
    rho_predictions = []

    # ★ 初始化窗口缓冲区
    eb = torch.zeros(1, model.window_size, device=device)
    bi = 0

    @torch.no_grad()
    def step(s, iden, inp, e_buf, b_idx):
        p = model.sensor_proj(inp.to(s.device))
        s = s + p
        e_scalar = s.norm(dim=-1, keepdim=True)            # [1, 1]
        e_buf[:, b_idx % model.window_size] = e_scalar.squeeze(-1)
        b_idx += 1
        nv = min(b_idx, model.window_size)
        wd = e_buf[:, :nv]
        wm = wd.mean(dim=-1, keepdim=True)                 # [1, 1] 窗口均值
        ws = wd.std(dim=-1, keepdim=True, unbiased=False)                  # [1, 1] 窗口标准差
        s = model.mobius.project(s)
        for _ in range(model.K):
            nm = model.neuromodulator(s)
            w = F.softmax(nm / model.tau, dim=-1)
            da, recon, probs = model.attractor(s)
            di = model.identity_op(s, iden)
            dg = model.goal_op(iden, s)
            g = model.residual_gate(s)
            ns = s + w[:,0:1]*da + w[:,1:2]*di + w[:,2:3]*dg
            ns = ns + g.unsqueeze(-1)*(recon - s)
            s = model.mobius.project(ns)
            iden = 0.995*iden + 0.005*s.detach()
        pred = model.predict(s)
        rho_p = model.rho_predictor(torch.cat([s, wm, ws], dim=-1))
        return s, iden, pred, rho_p.item(), e_buf, b_idx

    for t in range(T):
        inp = torch.from_numpy(drift_norm[t:t+1]).float().to(device)
        state2, identity2, pred, rp, eb, bi = step(state2, identity2, inp, eb, bi)
        rho_predictions.append(rp)

    rho_predictions_norm = np.array(rho_predictions)
    rho_predictions = rho_predictions_norm * rho_std + rho_mean
    true_rhos = np.array([28.0 if t < 50 else 12.0 if t >= 150 else 28.0 - 16.0*(t-50)/100.0 for t in range(T)])

    drift_mae = np.abs(rho_predictions - true_rhos).mean()
    drift_corr = np.corrcoef(rho_predictions, true_rhos)[0, 1]
    print(f"  漂移段 rho MAE: {drift_mae:.2f}")
    print(f"  漂移段 rho 相关系数: {drift_corr:.3f}")
    print(f"  rho=12 段均值预测: {rho_predictions[200:].mean():.1f} (真实: 12)")
    print(f"  rho=28 段均值预测: {rho_predictions[:50].mean():.1f} (真实: 28)")

    print("\n" + "=" * 55)
    print("结论:")
    print(f"  ρ 预测 MAE: {mae:.2f} → ", end="")
    if mae < 3:
        print("✅ 优秀! 双流架构成功捕获能量信息")
    elif mae < 5:
        print("👍 良好, 但可进一步优化")
    else:
        print("⚠ 需改进, 可能需更多训练或更大模型")
    print(f"  漂移追踪相关系数: {drift_corr:.3f} → ", end="")
    if drift_corr > 0.8:
        print("✅ ρ 预测在漂移时跟随真实值!")
    elif drift_corr > 0.5:
        print("👍 有一定追踪能力")
    else:
        print("⚠ 漂移时 ρ 预测响应不足")
    print("=" * 55)


if __name__ == '__main__':
    main()
