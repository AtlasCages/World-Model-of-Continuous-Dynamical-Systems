"""
Lorenz 混沌系统异常检测实验 — 内部异常三件套版

不再依赖预测误差 (MSE)，而是监控状态机内部的三个几何信号：
  1. Reconstruction Error — 状态偏离符号流形的距离 (AttractorOperator)
  2. Residual Gate       — 模型"解释不了"的残差修正量 (ResidualGate)
  3. Probs Entropy       — 软分配平坦度，高熵=符号空间"真空" (AttractorOperator)

核心观点：AtlasV10 本身就是流形偏离探测器，无需额外设计异常检测器。
对于混沌系统，"异常"不是数值突变，而是动力学模式改变（周期化、参数漂移）。

测试场景：
  - 脉冲注入：验证 trio 对已知扰动的响应
  - 模式切换：混沌→稳定不动点 (ρ: 28→10)，检验对动力学改变的感知
  - 参数漂移：ρ 缓慢漂移 (28→20)，检验对渐变异常的反应
"""

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 无 GUI 后端
import matplotlib.pyplot as plt
from pathlib import Path
import sys, time

sys.path.insert(0, str(Path(__file__).parent))
from MiniAtlasV10 import AtlasV10, TrajectoryLoss, build_optimizer

# =======================================================================
# 1. Lorenz 系统数据生成
# =======================================================================

def lorenz_dynamics(state, sigma=10.0, rho=28.0, beta=8.0/3.0):
    """Lorenz 系统右端项。state = [x, y, z]"""
    x, y, z = state
    dx = sigma * (y - x)
    dy = x * (rho - z) - y
    dz = x * y - beta * z
    return np.array([dx, dy, dz])

def rk4_step(state, dt, sigma=10.0, rho=28.0, beta=8.0/3.0):
    """RK4 积分一步。"""
    k1 = lorenz_dynamics(state, sigma, rho, beta)
    k2 = lorenz_dynamics(state + 0.5 * dt * k1, sigma, rho, beta)
    k3 = lorenz_dynamics(state + 0.5 * dt * k2, sigma, rho, beta)
    k4 = lorenz_dynamics(state + dt * k3, sigma, rho, beta)
    return state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

def generate_lorenz_trajectory(n_steps=1000, dt=0.02, state0=None,
                                sigma=10.0, rho=28.0, beta=8.0/3.0,
                                burn_in=200):
    """生成 Lorenz 系统的单条轨迹。返回: [n_steps, 3]"""
    if state0 is None:
        state0 = np.array([1.0, 1.0, 1.0])
        state0 = state0 + np.random.uniform(-2, 2, size=3)

    state = state0.copy()
    for _ in range(burn_in):
        state = rk4_step(state, dt, sigma, rho, beta)

    traj = [state.copy()]
    for _ in range(n_steps - 1):
        state = rk4_step(state, dt, sigma, rho, beta)
        traj.append(state.copy())

    return np.stack(traj, axis=0)  # [n_steps, 3]

def create_dataset(n_trajs=200, n_steps=200, dt=0.02,
                   sigma=10.0, rho=28.0, beta=8.0/3.0):
    """生成 Lorenz 数据集。返回: [n_trajs, n_steps, 3]"""
    data = []
    for _ in range(n_trajs):
        state0 = np.array([1.0, 1.0, 1.0]) + np.random.uniform(-5, 5, size=3)
        traj = generate_lorenz_trajectory(n_steps, dt, state0, sigma, rho, beta)
        data.append(traj)
    return np.stack(data, axis=0).astype(np.float32)

def normalize_data(data):
    """Z-score 标准化。"""
    mean = data.mean(axis=(0, 1), keepdims=True)
    std = data.std(axis=(0, 1), keepdims=True) + 1e-8
    return (data - mean) / std, mean.squeeze(), std.squeeze()

# =======================================================================
# 2. 数据加载
# =======================================================================

class LorenzDataset(torch.utils.data.Dataset):
    def __init__(self, data, seq_len=100, stride=1):
        self.seq_len = seq_len
        self.samples = []
        for traj in data:
            T = traj.shape[0]
            for t in range(0, T - seq_len, stride):
                self.samples.append(traj[t:t + seq_len])
        self.samples = np.stack(self.samples, axis=0)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x = self.samples[idx]  # [seq_len, 3]
        return torch.from_numpy(x)

# =======================================================================
# 3. 训练
# =======================================================================

def train_model(model, train_loader, val_loader, loss_fn, optimizer,
                epochs=50, device='cpu', log_interval=10, scheduler=None):
    model.to(device)
    history = {'train_loss': [], 'val_loss': [], 'val_pred': [], 'val_rich': [], 'val_smooth': []}

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        t0 = time.time()
        for batch in train_loader:
            x = batch.to(device)
            predictions, traj = model(x)
            targets = x[:, 1:, :]
            preds = predictions[:, :-1, :]
            losses = loss_fn(preds, targets, traj)
            optimizer.zero_grad()
            losses['total'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += losses['total'].item()

        if scheduler is not None:
            scheduler.step()

        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0.0
        val_pred = 0.0
        val_rich = 0.0
        val_smooth = 0.0
        with torch.no_grad():
            for batch in val_loader:
                x = batch.to(device)
                predictions, traj = model(x)
                targets = x[:, 1:, :]
                preds = predictions[:, :-1, :]
                losses = loss_fn(preds, targets, traj)
                val_loss += losses['total'].item()
                val_pred += losses['pred']
                val_rich += losses['rich']
                val_smooth += losses['smooth']

        n_val = len(val_loader)
        val_loss /= n_val
        val_pred /= n_val
        val_rich /= n_val
        val_smooth /= n_val

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_pred'].append(val_pred)
        history['val_rich'].append(val_rich)
        history['val_smooth'].append(val_smooth)

        if (epoch + 1) % log_interval == 0:
            t1 = time.time()
            lr_now = optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch+1:3d}/{epochs} | "
                  f"train {train_loss:.4f} | val {val_loss:.4f} "
                  f"(pred {val_pred:.4f}, rich {val_rich:.4f}, smooth {val_smooth:.4f}) "
                  f"| lr {lr_now:.0e} | {t1-t0:.1f}s")

    return history

# =======================================================================
# 4. 异常三件套提取
# =======================================================================

def extract_anomaly_trio(traj):
    """从模型轨迹字典中提取异常三件套信号。

    提取策略：取 K 步中的最大值（而非均值）。
    因为脉冲在第 0 步冲击最大，后续步骤被吸引子平滑，
    取均值会稀释异常信号，取 max 保留峰值。

    返回 dict:
      recon_error: [B, L] — 重建残差范数（K 步取 max）
      gate:        [B, L] — 残差门值（K 步取 max）
      entropy:     [B, L] — 符号软分配熵（K 步取 max）
    """
    # 1) 重建残差：状态偏离符号流形的程度
    recon_error = traj['recon_residuals'].max(dim=-1).values  # [B, L]

    # 2) 残差门：模型"解释不了的部分"
    gate = traj['gates'].max(dim=-1).values  # [B, L]

    # 3) 熵：软分配平坦度（高熵=符号空间真空）
    probs = traj['probs']  # [B, L, K, num_sym]
    entropy = -(probs * (probs + 1e-8).log()).sum(dim=-1)  # [B, L, K]
    entropy = entropy.max(dim=-1).values  # [B, L]

    return {'recon_error': recon_error, 'gate': gate, 'entropy': entropy}

# =======================================================================
# 5. 基准预测评估（保留用于参考，核心指标改为 trio）
# =======================================================================

def evaluate_prediction(model, test_traj, device='cuda'):
    """在长轨迹上评估预测精度。"""
    model.eval()
    x = torch.from_numpy(test_traj).unsqueeze(0).to(device)  # [1, T, 3]

    with torch.no_grad():
        predictions, traj = model(x, store_full_traj=False)

    predictions = predictions.cpu().numpy()[0]  # [T, 3]
    mse_per_step = ((predictions[:-1] - test_traj[1:]) ** 2).mean(axis=1)
    mse_mean = mse_per_step.mean()

    return predictions, mse_per_step, mse_mean

# =======================================================================
# 6. 场景测试：脉冲注入 + 模式切换 + 参数漂移
# =======================================================================

def run_pulse_test(model, x_clean, device, anomaly_frac=0.03, anomaly_magnitude=4.0):
    """脉冲注入测试：注入异常脉冲，观察 trio 信号响应。"""
    model.eval()
    B, T, D = x_clean.shape

    x_anom = x_clean.clone()
    n_anom = int(T * anomaly_frac)
    anom_indices = np.random.choice(T, n_anom, replace=False)
    for idx in anom_indices:
        dim = np.random.randint(0, D)
        x_anom[0, idx, dim] += anomaly_magnitude

    with torch.no_grad():
        _, traj_clean = model(x_clean)
        _, traj_anom = model(x_anom)

    trio_clean = extract_anomaly_trio(traj_clean)
    trio_anom = extract_anomaly_trio(traj_anom)

    # 信号增强比（anom / clean）
    ratios = {}
    for key in trio_clean:
        r = (trio_anom[key].squeeze(0).cpu().numpy()
             / (trio_clean[key].squeeze(0).cpu().numpy() + 1e-8))
        ratios[key] = r

    # 检测率：每个 trio 信号在异常位置的 95 分位超越率
    anom_sigs = {}
    for key in trio_clean:
        clean_np = trio_clean[key].squeeze(0).cpu().numpy()
        anom_np = trio_anom[key].squeeze(0).cpu().numpy()
        threshold = np.percentile(clean_np, 95)
        detect_rate = np.mean(anom_np[anom_indices] > threshold)
        anom_sigs[key] = detect_rate

    # 转为 numpy
    trio_np = {}
    for key in trio_clean:
        trio_np[f'{key}_clean'] = trio_clean[key].squeeze(0).cpu().numpy()
        trio_np[f'{key}_anom'] = trio_anom[key].squeeze(0).cpu().numpy()

    return trio_np, anom_indices, ratios, anom_sigs


def run_mode_change_test(model, device, mean_arr, std_arr, dt=0.02):
    """动力学模式切换测试：ρ: 28→10（混沌→稳定不动点）。"""
    # 确保 numpy（兼容 tensor 输入）
    if isinstance(mean_arr, torch.Tensor):
        mean_arr = mean_arr.cpu().numpy()
        std_arr = std_arr.cpu().numpy()
    # 前半段：标准混沌 Lorenz
    traj_chaos = generate_lorenz_trajectory(200, dt=dt, rho=28.0,
                                             state0=np.array([1.0, 1.0, 1.0]))

    # 后半段：切换到 ρ=10（稳定不动点区域）
    traj_stable = generate_lorenz_trajectory(200, dt=dt, rho=10.0,
                                              state0=traj_chaos[-1])

    full_traj = np.concatenate([traj_chaos, traj_stable], axis=0)
    full_traj_norm = (full_traj - mean_arr) / (std_arr + 1e-8)

    x = torch.from_numpy(full_traj_norm).unsqueeze(0).to(device).float()
    model.eval()
    with torch.no_grad():
        _, traj_dict = model(x)

    trio = extract_anomaly_trio(traj_dict)
    trio_single = {k: v.squeeze(0).cpu().numpy() for k, v in trio.items()}

    return full_traj, trio_single


def run_param_drift_test(model, device, mean_arr, std_arr, dt=0.02):
    """参数漂移测试：ρ 从 28 线性漂移到 20（不同混沌吸引子）。"""
    if isinstance(mean_arr, torch.Tensor):
        mean_arr = mean_arr.cpu().numpy()
        std_arr = std_arr.cpu().numpy()
    n_steps = 400
    traj = []
    state = np.array([1.0, 1.0, 1.0]) + np.random.uniform(-2, 2, 3)

    for t in range(n_steps):
        rho = 28.0 - 8.0 * (t / n_steps)  # 28 → 20
        state = rk4_step(state, dt, rho=rho)
        traj.append(state.copy())

    traj = np.stack(traj, axis=0)
    traj_norm = (traj - mean_arr) / (std_arr + 1e-8)

    x = torch.from_numpy(traj_norm).unsqueeze(0).to(device).float()
    model.eval()
    with torch.no_grad():
        _, traj_dict = model(x)

    trio = extract_anomaly_trio(traj_dict)
    trio_single = {k: v.squeeze(0).cpu().numpy() for k, v in trio.items()}

    return traj, trio_single

# =======================================================================
# 7. 可视化 — 聚焦异常三件套
# =======================================================================

def plot_results(history, test_traj_orig, predictions,
                 trio_np, anom_indices, ratios, anom_sigs,
                 mode_traj, mode_trio,
                 drift_traj, drift_trio,
                 save_dir='output'):
    """可视化：训练曲线 + 异常三件套响应（脉冲/模式切换/参数漂移）。"""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    T = test_traj_orig.shape[0]
    t_axis = np.arange(T)

    # =================================================================
    # 图 1: Loss 曲线（与原版相同）
    # =================================================================
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    axes[0].plot(history['train_loss'], label='train')
    axes[0].plot(history['val_loss'], label='val')
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Total Loss')
    axes[0].set_title('Loss 曲线'); axes[0].legend(); axes[0].grid(True)

    axes[1].plot(history['val_pred'], label='pred (MSE)', color='C0')
    axes[1].plot(history['val_rich'], label='rich', color='C1')
    axes[1].plot(history['val_smooth'], label='smooth', color='C2')
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Loss Component')
    axes[1].set_title('验证集 Loss 分解')
    axes[1].legend(); axes[1].grid(True)
    fig.tight_layout()
    fig.savefig(save_dir / 'loss_curves.png', dpi=150)
    plt.close(fig)

    # =================================================================
    # 图 2: 异常三件套全景 — 3×3 布局
    # =================================================================
    trio_signals = ['recon_error', 'gate', 'entropy']
    trio_labels = [
        '① 重建残差 ∥recon−state∥',
        '② 残差门 ResidualGate',
        '③ 符号熵 Probs Entropy'
    ]
    # 颜色映射：每个信号固定颜色
    signal_colors = {'recon_error': 'C0', 'gate': 'C1', 'entropy': 'C2'}
    mid = mode_traj.shape[0] // 2

    fig, axes = plt.subplots(3, 3, figsize=(18, 11))

    for row, (key, label) in enumerate(zip(trio_signals, trio_labels)):
        # 列 1: 脉冲注入 — 正常 vs 异常
        ax = axes[row, 0]
        ax.plot(t_axis, trio_np[f'{key}_anom'], 'r-', alpha=0.7, label='异常注入')
        ax.plot(t_axis, trio_np[f'{key}_clean'], 'b-', alpha=0.4, label='正常')
        for idx in anom_indices:
            ax.axvline(x=idx, color='gray', alpha=0.15, linewidth=0.5)
        ax.set_ylabel(key)
        ax.set_title(f'{label} — 脉冲注入')
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

        # 列 2: 模式切换 (ρ: 28→10)
        ax = axes[row, 1]
        ax.plot(range(len(mode_trio[key])), mode_trio[key],
                color=signal_colors[key], alpha=0.7)
        ax.axvline(x=mid, color='k', linestyle='--', alpha=0.5, linewidth=1.5,
                   label='ρ: 28 → 10')
        ax.set_xlabel('Time step')
        ax.set_ylabel(key)
        ax.set_title(f'{label} — 模式切换')
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

        # 列 3: 参数漂移 (ρ: 28→20)
        ax = axes[row, 2]
        ax.plot(range(len(drift_trio[key])), drift_trio[key],
                color=signal_colors[key], alpha=0.7)
        n_drift = len(drift_trio[key])
        ax_twin = ax.twiny()
        ax_twin.plot(np.linspace(28, 20, n_drift),
                     np.linspace(drift_trio[key].min() if len(drift_trio[key]) > 0 else 0,
                                 drift_trio[key].max() if len(drift_trio[key]) > 0 else 1,
                                 n_drift),
                     alpha=0)  # invisible, just for axis labels
        ax_twin.set_xlabel('ρ (28 → 20)')
        ax.set_xlabel('Time step')
        ax.set_ylabel(key)
        ax.set_title(f'{label} — 参数漂移')
        ax.grid(True, alpha=0.3)

    fig.suptitle('异常三件套响应全景', fontsize=14, y=1.01)
    fig.tight_layout()
    fig.savefig(save_dir / 'anomaly_trio.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

    # =================================================================
    # 图 3: 模式切换 3D 吸引子（按 trio 着色）
    # =================================================================
    fig = plt.figure(figsize=(16, 4.5))

    for i, key in enumerate(trio_signals):
        ax = fig.add_subplot(1, 3, i + 1, projection='3d')
        sc = ax.scatter(mode_traj[:, 0], mode_traj[:, 1], mode_traj[:, 2],
                        c=mode_trio[key], cmap='hot' if key == 'recon_error' else 'viridis',
                        s=1.5, alpha=0.7)
        ax.set_title(f'模式切换 — {trio_labels[i].split(" ")[-1]}')
        plt.colorbar(sc, ax=ax, shrink=0.5)

    fig.tight_layout()
    fig.savefig(save_dir / 'mode_change_3d.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

    # =================================================================
    # 图 4: 信号增强比 + 检测率仪表盘
    # =================================================================
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

    # 左：增强比时间序列
    ax = axes[0]
    for key in trio_signals:
        ax.plot(t_axis, ratios[key], color=signal_colors[key],
                alpha=0.6, label=f'{key}')
    ax.axhline(y=1.0, color='k', linestyle='--', alpha=0.3)
    for idx in anom_indices:
        ax.axvline(x=idx, color='gray', alpha=0.1, linewidth=0.5)
    ax.set_xlabel('Time step')
    ax.set_ylabel('异常/正常 信号比')
    ax.set_title('异常信号增强比')
    ax.legend(); ax.grid(True, alpha=0.3)

    # 右：检测率柱状图
    ax = axes[1]
    labels = ['Recon\nError', 'Gate', 'Entropy']
    rates = [anom_sigs['recon_error'], anom_sigs['gate'], anom_sigs['entropy']]
    bars = ax.bar(labels, rates, color=[signal_colors[k] for k in trio_signals], alpha=0.8)
    for bar, rate in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{rate:.1%}', ha='center', va='bottom', fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel('检测率 (>95% 分位)')
    ax.set_title('脉冲异常检测率')
    ax.grid(True, alpha=0.3, axis='y')

    fig.tight_layout()
    fig.savefig(save_dir / 'detection_rate.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f"\n图像已保存至 {save_dir}/")


# =======================================================================
# 8. 主流程
# =======================================================================

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"设备: {device}")

    # 超参数（CPU 友好版）
    DT = 0.02
    SEQ_LEN = 40
    BATCH_SIZE = 32
    EPOCHS = 50
    LOG_INTERVAL = 10
    MODEL_DIM = 48
    NUM_SYMBOLS = 8
    K = 8

    # --- 数据 ---
    print("生成 Lorenz 数据...")
    np.random.seed(42)
    torch.manual_seed(42)

    train_raw = create_dataset(n_trajs=100, n_steps=200, dt=DT)
    val_raw = create_dataset(n_trajs=30, n_steps=200, dt=DT)
    test_raw = create_dataset(n_trajs=10, n_steps=500, dt=DT)

    train_norm, mean_arr, std_arr = normalize_data(train_raw)
    mean_arr_t = torch.from_numpy(mean_arr).float()
    std_arr_t = torch.from_numpy(std_arr).float()
    val_norm = (val_raw - mean_arr) / (std_arr + 1e-8)
    test_norm = (test_raw - mean_arr) / (std_arr + 1e-8)

    print(f"  训练: {train_raw.shape}, 验证: {val_raw.shape}, 测试: {test_raw.shape}")
    print(f"  标准化: mean={mean_arr}, std={std_arr}")

    train_dataset = LorenzDataset(train_norm, seq_len=SEQ_LEN, stride=5)
    val_dataset = LorenzDataset(val_norm, seq_len=SEQ_LEN, stride=10)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    print(f"  训练样本数: {len(train_dataset)}, 验证样本数: {len(val_dataset)}")

    # --- 模型 ---
    model = AtlasV10(dim=MODEL_DIM, sensor_dim=3, pred_dim=3,
                     num_symbols=NUM_SYMBOLS, K=K)
    loss_fn = TrajectoryLoss(rich_target=0.05)
    loss_fn.lambda_pred = 1.0
    loss_fn.lambda_rich = 0.1
    loss_fn.lambda_smooth = 0.001  # K=8 步数多，加速度项累积大
    loss_fn.lambda_lyap = 0.05
    optimizer = build_optimizer(model, lr=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n模型参数量: {n_params:,}")

    # --- 训练 ---
    print(f"\n开始训练 ({len(train_loader)} 批/轮)...")
    history = train_model(model, train_loader, val_loader, loss_fn, optimizer,
                          epochs=EPOCHS, device=device, log_interval=LOG_INTERVAL,
                          scheduler=scheduler)

    # --- 基准预测评估 ---
    print("\n基准预测评估...")
    model.eval()
    test_traj = test_norm[0, :200]
    predictions, mse_per_step, mse_mean = evaluate_prediction(model, test_traj, device)
    print(f"  单步预测 MSE: {mse_mean:.6f}")

    x_torch = torch.from_numpy(test_traj).unsqueeze(0).to(device)
    with torch.no_grad():
        pred_full, _ = model(x_torch, store_full_traj=False)
    pred_np = pred_full.cpu().numpy()[0]

    test_traj_orig = test_traj * (std_arr + 1e-8) + mean_arr
    pred_orig = pred_np * (std_arr + 1e-8) + mean_arr

    # ================================================================
    # 核心实验：异常三件套测试
    # ================================================================

    # --- 测试 1: 脉冲注入 ---
    print("\n脉冲注入测试（三件套）...")
    trio_np, anom_indices, ratios, anom_sigs = run_pulse_test(
        model, x_torch, device, anomaly_frac=0.03, anomaly_magnitude=4.0)
    for key, rate in anom_sigs.items():
        print(f"  {key:15s} 检测率: {rate:.1%}")

    # --- 测试 2: 模式切换 (ρ: 28→10) ---
    print("\n模式切换测试（ρ: 28→10, 混沌→稳定不动点）...")
    mode_traj, mode_trio = run_mode_change_test(
        model, device, mean_arr_t.to(device), std_arr_t.to(device), dt=DT)
    # 计算模式切换前后的信号变化
    mid = mode_traj.shape[0] // 2
    for key in mode_trio:
        before = mode_trio[key][:mid]
        after = mode_trio[key][mid:]
        change = (after.mean() - before.mean()) / (before.std() + 1e-8)
        print(f"  {key:15s} 切换前后均值变化: {change:.2f}σ "
              f"(前 {before.mean():.4f} → 后 {after.mean():.4f})")

    # --- 测试 3: 参数漂移 (ρ: 28→20) ---
    print("\n参数漂移测试（ρ: 28 线性漂移到 20）...")
    drift_traj, drift_trio = run_param_drift_test(
        model, device, mean_arr_t.to(device), std_arr_t.to(device), dt=DT)
    for key in drift_trio:
        early = drift_trio[key][:50]
        late = drift_trio[key][-50:]
        drift_ratio = late.mean() / (early.mean() + 1e-8)
        print(f"  {key:15s} 漂移前后比值: {drift_ratio:.2f}x "
              f"(前 {early.mean():.4f} → 后 {late.mean():.4f})")

    # --- 可视化 ---
    plot_results(history, test_traj_orig, pred_orig,
                 trio_np, anom_indices, ratios, anom_sigs,
                 mode_traj, mode_trio,
                 drift_traj, drift_trio)

    # --- 保存模型 ---
    save_path = Path('checkpoints/lorenz_atlas.pt')
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"\n模型已保存至 {save_path}")

    # --- 最终总结 ---
    print("\n" + "="*55)
    print("实验结果摘要 — 异常三件套版")
    print("="*55)
    print(f"  训练轮次: {EPOCHS}")
    print(f"  模型参数: {n_params:,}")
    print(f"  最终验证 loss: {history['val_loss'][-1]:.4f}")
    print(f"  单步预测 MSE: {mse_mean:.6f} (参考)")
    print()
    print(f"  【脉冲检测率】")
    for key, rate in anom_sigs.items():
        print(f"    {key:15s}: {rate:.1%}")
    print()
    print(f"  【模式切换响应】")
    for key in mode_trio:
        print(f"    {key:15s}: 切换前后均值和标准差变化")
    print(f"  【参数漂移响应】")
    for key in drift_trio:
        early = drift_trio[key][:50].mean()
        late = drift_trio[key][-50:].mean()
        print(f"    {key:15s}: {early:.4f} → {late:.4f}")
    print(f"\n  输出目录: output/")
    print(f"  关键图像: anomaly_trio.png, mode_change_3d.png, detection_rate.png")


if __name__ == '__main__':
    main()
