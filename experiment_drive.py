"""
检测 → 干预 → 预测 闭环实验

核心理念：
  异常检测不是预测失败的结果，而是预测成功后的副作用。
  它意味着模型"懂"了这个动力系统，而不仅仅是"背"下了数值。

实验流程：
  1. 模型在 Lorenz (ρ=28) 上实时跑轨迹预测
  2. t=50 时 ρ 开始漂移 (28→20)
  3. Gate 剧烈报警 → 因为状态偏离了原有流形
  4. ★ 关键干预：切断外部输入，模型进入纯"自驱"模式
     （像脑机接口，停止接收外部传感器，只用内部状态 state 演化）
  5. 如果模型真的学到了流形结构 → 自驱轨迹会反映漂移后的新轨迹
     如果模型只是记住了数值 → 自驱轨迹会崩掉或回归 ρ=28

验证三个假设层次：
  H1 (弱): 参数漂移后 Gate 正常报警
  H2 (强): 自驱轨迹保持 Lorenz 吸引子结构，不崩溃
  H3 (最强): 自驱轨迹的吸引子形状反映新 ρ（漂移后），而非训练 ρ（28）
"""

import torch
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

# =======================================================================
# 1. Lorenz 系统（复用）
# =======================================================================

def lorenz_dynamics(state, sigma=10.0, rho=28.0, beta=8.0/3.0):
    x, y, z = state
    dx = sigma * (y - x)
    dy = x * (rho - z) - y
    dz = x * y - beta * z
    return np.array([dx, dy, dz])

def rk4_step(state, dt, sigma=10.0, rho=28.0, beta=8.0/3.0):
    k1 = lorenz_dynamics(state, sigma, rho, beta)
    k2 = lorenz_dynamics(state + 0.5 * dt * k1, sigma, rho, beta)
    k3 = lorenz_dynamics(state + 0.5 * dt * k2, sigma, rho, beta)
    k4 = lorenz_dynamics(state + dt * k3, sigma, rho, beta)
    return state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

def generate_lorenz_trajectory(n_steps, dt=0.02, state0=None,
                                sigma=10.0, rho=28.0, beta=8.0/3.0,
                                burn_in=200):
    if state0 is None:
        state0 = np.array([1.0, 1.0, 1.0]) + np.random.uniform(-2, 2, size=3)
    state = state0.copy()
    for _ in range(burn_in):
        state = rk4_step(state, dt, sigma, rho, beta)
    traj = [state.copy()]
    for _ in range(n_steps - 1):
        state = rk4_step(state, dt, sigma, rho, beta)
        traj.append(state.copy())
    return np.stack(traj, axis=0)

def create_dataset(n_trajs=200, n_steps=200, dt=0.02,
                   sigma=10.0, rho=28.0, beta=8.0/3.0):
    data = []
    for _ in range(n_trajs):
        state0 = np.array([1.0, 1.0, 1.0]) + np.random.uniform(-5, 5, size=3)
        traj = generate_lorenz_trajectory(n_steps, dt, state0, sigma, rho, beta)
        data.append(traj)
    return np.stack(data, axis=0).astype(np.float32)


def create_dataset_multi_rho(n_trajs=200, n_steps=200, dt=0.02,
                              rhos=None):
    """生成多个 ρ 值下的 Lorenz 训练数据（双流架构用）。

    返回:
        data: [n_trajs, n_steps, 3]
        rho_labels: [n_trajs, n_steps, 1]
    """
    if rhos is None:
        rhos = [20, 22, 25, 28, 30, 35]
    data = []
    rho_labels = []
    for i in range(n_trajs):
        rho = rhos[i % len(rhos)]
        state0 = np.array([1.0, 1.0, 1.0]) + np.random.uniform(-5, 5, size=3)
        traj = generate_lorenz_trajectory(n_steps, dt, state0, sigma=10.0, rho=rho)
        data.append(traj)
        rho_labels.append(np.full((n_steps, 1), rho, dtype=np.float32))
    return np.stack(data, axis=0).astype(np.float32), np.stack(rho_labels, axis=0).astype(np.float32)

def normalize_data(data):
    mean = data.mean(axis=(0, 1), keepdims=True)
    std = data.std(axis=(0, 1), keepdims=True) + 1e-8
    return (data - mean) / std, mean.squeeze(), std.squeeze()


# =======================================================================
# 2. 训练（与 experiment_lorenz 相同，可复用 checkpoint）
# =======================================================================

class LorenzDataset(torch.utils.data.Dataset):
    def __init__(self, data, seq_len=100, stride=1, rho_labels=None):
        self.seq_len = seq_len
        self.samples = []
        self.rho_samples = [] if rho_labels is not None else None
        for i, traj in enumerate(data):
            T = traj.shape[0]
            for t in range(0, T - seq_len, stride):
                self.samples.append(traj[t:t + seq_len])
                if rho_labels is not None and self.rho_samples is not None:
                    self.rho_samples.append(rho_labels[i, t:t + seq_len])
        self.samples = np.stack(self.samples, axis=0)
        if self.rho_samples is not None and len(self.rho_samples) > 0:
            self.rho_samples = np.stack(self.rho_samples, axis=0)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.samples[idx])
        if self.rho_samples is not None:
            return x, torch.from_numpy(self.rho_samples[idx])
        return x


def train_model(model, train_loader, val_loader, loss_fn, optimizer,
                epochs=50, device='cpu', log_interval=10, scheduler=None,
                has_rho=False):
    model.to(device)
    history = {'train_loss': [], 'val_loss': [], 'val_pred': [], 'val_rho': []}

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            if has_rho:
                x, rho_labels = batch
                rho_labels = rho_labels.to(device)
            else:
                x = batch
                rho_labels = None
            x = x.to(device)
            predictions, traj = model(x)
            targets = x[:, 1:, :]
            preds = predictions[:, :-1, :]
            # ρ 标签也要对齐时间步（targets 去掉了第 0 步）
            rho_t = rho_labels[:, :-1, :] if rho_labels is not None else None
            losses = loss_fn(preds, targets, traj, rho_targets=rho_t)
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
        val_rho = 0.0
        with torch.no_grad():
            for batch in val_loader:
                if has_rho:
                    x, rho_labels = batch
                    rho_labels = rho_labels.to(device)
                else:
                    x = batch
                    rho_labels = None
                x = x.to(device)
                predictions, traj = model(x)
                targets = x[:, 1:, :]
                preds = predictions[:, :-1, :]
                rho_t = rho_labels[:, :-1, :] if rho_labels is not None else None
                losses = loss_fn(preds, targets, traj, rho_targets=rho_t)
                val_loss += losses['total'].item()
                val_rho += losses['rho']

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss / len(val_loader))
        history['val_pred'].append(losses['pred'])
        history['val_rho'].append(val_rho / len(val_loader))

        if (epoch + 1) % log_interval == 0:
            print(f"Epoch {epoch+1:3d}/{epochs} | "
                  f"train {train_loss:.4f} | val {val_loss:.4f}")

    return history


# =======================================================================
# 3. ★ 核心实验：检测 → 干预 → 预测 闭环
# =======================================================================

@torch.no_grad()
def step_model(model, state, identity, sensor_input=None,
               energy_buffer=None, buffer_idx=0, freeze_rho_input=False,
               state_param=None, R=None):
    """模型单步前向传播（可切换外驱/自驱模式）— Poincaré 版。

    参数
    ----------
    sensor_input : [1, sensor_dim] 或 None
        None = 自驱模式（不注入外部传感器）。
    energy_buffer : [1, window_size] 或 None
        能量滑动窗口缓冲区（跨步维护）。
    buffer_idx : int
        缓冲区写入索引。
    freeze_rho_input : bool
        True = 冻结窗口统计量和 state_param（自驱时保持干预时刻的值）。
    state_param : [1, param_dim] 或 None
        系统参数状态（庞加莱球半径由其驱动）。
    R : [1, 1] 或 None
        庞加莱球半径（由 curvature_net 产生，冻结时不更新）。

    返回
    -------
    state : [1, dim]          新状态
    identity : [1, dim]       更新后的自我锚点
    prediction : [1, pred_dim] 预测读出
    gate_max : float           本步 K 步思考中最大 Gate 值
    recon_max : float          本步最大重建残差
    energy_scalar : float      状态能量（调试用）
    rho_pred : float | None    ρ 预测值
    energy_buffer : [1, window_size]  更新后的缓冲区
    buffer_idx : int           更新后的写入索引
    state_param : [1, param_dim] 或 None  更新后的系统参数状态
    R : [1, 1] 或 None         当前的庞加莱球半径
    """
    k = model.K
    has_curvature = hasattr(model, 'curvature_net') and model.param_dim > 0

    # --- 外驱注入（自驱模式下跳过）---
    if sensor_input is not None:
        perturb = model.sensor_proj(sensor_input.to(state.device))

        # ★ 更新 state_param（仅非冻结的外驱模式）
        if not freeze_rho_input and hasattr(model, 'param_encoder') and model.param_dim > 0:
            if state_param is None:
                state_param = torch.zeros(1, model.param_dim, device=state.device)
            state_param = model.param_encoder(
                torch.cat([state_param, sensor_input.to(state.device)], dim=-1))
            state_param = torch.tanh(state_param)

            # ★ ★ 曲率更新
            R = 1.0 + 0.5 * model.curvature_net(state_param)
            R = R.clamp(min=0.3)

        # ★ 用 exp_map 注入传感器扰动
        if has_curvature and R is not None:
            state = model.mobius.exp_map(state, perturb, R)
        else:
            state = state + perturb
            state = model.mobius.project(state)

    # ★ 窗口统计量（仅用于旧版 rho_predictor 回退）
    energy_scalar = state.norm(dim=-1, keepdim=True)  # [1, 1]
    if energy_buffer is None:
        energy_buffer = torch.zeros(1, model.window_size, device=state.device)
    if not freeze_rho_input:
        energy_buffer[:, buffer_idx % model.window_size] = energy_scalar.squeeze(-1)
        new_buffer_idx = buffer_idx + 1
    else:
        new_buffer_idx = buffer_idx
    n_valid = min(new_buffer_idx, model.window_size)
    window_data = energy_buffer[:, :n_valid]
    window_mean = window_data.mean(dim=-1, keepdim=True)
    window_std = window_data.std(dim=-1, keepdim=True, unbiased=False)

    if has_curvature and R is not None:
        state = model.mobius.project_poincare(state, R)

    # --- K 步思考循环（Poincaré 动力学）---
    gate_vals = []
    recon_vals = []

    for step in range(k):
        cond = state_param if model.param_dim > 0 else None

        nm = model.neuromodulator(state, cond)
        weights = F.softmax(nm / model.tau, dim=-1)
        w_a, w_i, w_g = weights.unbind(-1)

        delta_attr, recon, probs = model.attractor(state)
        recon_norm = (recon - state).norm(dim=-1)
        recon_vals.append(recon_norm)

        delta_ident = model.identity_op(state, identity)
        delta_goal = model.goal_op(identity, state)
        gate = model.residual_gate(state, cond)
        gate_vals.append(gate)

        # ★ ★ 统一 Poincaré exp_map 更新
        delta_total = (
            w_a.unsqueeze(-1) * delta_attr
            + w_i.unsqueeze(-1) * delta_ident
            + w_g.unsqueeze(-1) * delta_goal
            + gate.unsqueeze(-1) * (recon - state)
        )
        if has_curvature and R is not None:
            state = model.mobius.exp_map(state, delta_total, R)
            state = model.mobius.project_poincare(state, R)
        else:
            state = state + delta_total
            state = model.mobius.project(state)

        # 自我锚点慢更新
        identity = 0.995 * identity + 0.005 * state.detach()

    # ★ 预测
    prediction = model.predict(state)

    # ★ ρ 预测
    rho_pred = None
    if model.rho_predictor is not None:
        if hasattr(model, 'param_encoder') and model.param_dim > 0 and state_param is not None:
            rho_pred = model.rho_predictor(state_param)
        else:
            rho_pred = model.rho_predictor(
                torch.cat([state, window_mean, window_std], dim=-1))

    gate_max = torch.stack(gate_vals).max(dim=0).values
    recon_max = torch.stack(recon_vals).max(dim=0).values

    return (state, identity, prediction, gate_max.item(), recon_max.item(),
            energy_scalar.item(), rho_pred, energy_buffer, new_buffer_idx,
            state_param, R)


def run_drive_experiment(model, device, mean_arr, std_arr, dt=0.02,
                         total_steps=400, drift_start=50, drift_end=50,
                         rho_final=12.0, gate_threshold_ratio=2.0,
                         freeze_identity=False,
                         trigger_signal='recon',    # 'gate' or 'recon'
                         force_intervene_t=None):   # 强制干预时刻 (None=自动)
    """★ 检测 → 干预 → 预测 闭环实验。

    流程：
      Phase 1 (t=0..drift_start) : 正常 Lorenz (ρ=28)，外驱模式
      Phase 2 (t=drift_start..)   : ρ 开始漂移，外驱模式
      Phase 3 (Gate 触发)         : 切断输入 → 自驱模式

    参数
    ----------
    gate_threshold_ratio : float
        Gate 触发阈值 = baseline_mean + threshold_ratio * baseline_std
    freeze_identity : bool
        干预后是否冻结 identity（更严格的测试）

    返回
    -------
    result : dict
        包含完整实验数据
    """
    # 标准化常量
    if isinstance(mean_arr, torch.Tensor):
        mean_arr = mean_arr.cpu().numpy()
        std_arr = std_arr.cpu().numpy()
    mean_t = torch.from_numpy(mean_arr).float().unsqueeze(0).to(device)   # [1, 3]
    std_t = torch.from_numpy(std_arr).float().unsqueeze(0).to(device)     # [1, 3]

    # ----- 生成带参数漂移的 Lorenz 轨迹 -----
    drift_traj = []
    state_vec = np.array([1.0, 1.0, 1.0]) + np.random.uniform(-2, 2, 3)
    # burn-in on ρ=28
    for _ in range(200):
        state_vec = rk4_step(state_vec, dt, rho=28.0)

    rho_values = []
    for t in range(total_steps):
        rho = 28.0
        if t >= drift_start:
            if drift_end > drift_start:
                # 渐进漂移
                drift_progress = min((t - drift_start) / max(drift_end - drift_start, 1), 1.0)
                rho = 28.0 - (28.0 - rho_final) * drift_progress
            else:
                # 阶跃变化 (drift_end == drift_start)
                rho = rho_final
        state_vec = rk4_step(state_vec, dt, rho=rho)
        drift_traj.append(state_vec.copy())
        rho_values.append(rho)

    gt_traj = np.stack(drift_traj, axis=0)               # [T, 3]
    norm_traj = (gt_traj - mean_arr) / (std_arr + 1e-8)  # [T, 3]
    T = total_steps

    # ----- 初始化模型状态 -----
    model.eval()
    state = torch.zeros(1, model.dim, device=device)
    identity = torch.zeros(1, model.dim, device=device)

    # ----- 记录缓冲区 -----
    has_rho_predictor = model.rho_predictor is not None
    record = {
        't': np.arange(T),
        'gt': gt_traj,                          # 真实轨迹
        'pred_external': np.zeros((T, 3)),      # 外驱预测
        'pred_self': np.full((T, 3), np.nan),   # 自驱预测（NaN 表示未进入自驱）
        'gate': np.zeros(T),
        'recon': np.zeros(T),
        'energy': np.zeros(T),                  # ★ 双流：归一化前能量
        'rho_pred': np.full(T, np.nan),          # ★ 双流：ρ 预测
        'mode': ['external'] * T,               # external / self-driven
        'input_used': np.zeros((T, 3)),         # 实际输入给模型的值
        'rho': np.array(rho_values),
        'intervene_t': None,                     # 干预时刻
    }

    # ----- Phase 1 & 2: 外驱模式（建立 baseline + 等待触发）-----
    print("\n[Phase 1-2] 外驱模式追踪中...")
    baseline_vals = []  # 用于触发信号

    sig_field = 'recon' if trigger_signal == 'recon' else 'gate'
    sig_label = {'gate': 'Gate', 'recon': 'Recon Error'}[sig_field]

    # ★ 初始化能量滑动窗口缓冲区 + state_param / R
    energy_buffer = None
    buffer_idx = 0
    state_param = None
    R = None

    for t in range(T):
        sensor_input = torch.from_numpy(norm_traj[t:t+1]).float().to(device)  # [1, 3]
        state, identity, pred, gate_val, recon_val, energy_val, rho_pred, energy_buffer, buffer_idx, state_param, R = step_model(
            model, state, identity, sensor_input=sensor_input,
            energy_buffer=energy_buffer, buffer_idx=buffer_idx,
            state_param=state_param, R=R)

        pred_np = pred.cpu().numpy()[0]
        pred_orig = pred_np * std_arr + mean_arr

        record['pred_external'][t] = pred_orig
        record['gate'][t] = gate_val
        record['recon'][t] = recon_val
        record['input_used'][t] = norm_traj[t]

        # 记录 ρ 预测（如果有）
        if rho_pred is not None:
            record['rho_pred'][t] = rho_pred.item()

        # 收集前 drift_start 步的 baseline
        if t < drift_start:
            baseline_vals.append(gate_val if sig_field == 'gate' else recon_val)

    # 计算触发阈值
    baseline_arr = np.array(baseline_vals)
    trigger_threshold = baseline_arr.mean() + gate_threshold_ratio * baseline_arr.std()
    signal_history = record[sig_field]
    print(f"  {sig_label} baseline: {baseline_arr.mean():.4f} ± {baseline_arr.std():.4f}")
    print(f"  触发阈值: {trigger_threshold:.4f} (={gate_threshold_ratio}σ)")
    print(f"  最大 {sig_label}: {signal_history.max():.4f}")

    # ---- 确定干预时刻 ----
    if force_intervene_t is not None:
        intervene_t = force_intervene_t
        print(f"  干预时刻 (强制): t={intervene_t}")
    else:
        # 找 drift_start 后第一个超过阈值的时刻
        after_drift = np.where((np.arange(T) >= drift_start) & (signal_history > trigger_threshold))[0]
        if len(after_drift) == 0:
            print(f"  ⚠ {sig_label} 在漂移后未触发！使用漂移段最大值位置")
            drift_region = signal_history[drift_start:]
            if drift_region.max() > baseline_arr.mean() + 2 * baseline_arr.std():
                intervene_t = drift_start + drift_region.argmax()
                print(f"     (最大 {sig_label} 在 drift 段: t={intervene_t}, val={signal_history[intervene_t]:.4f})")
            else:
                # 信号太弱，回退到全局最大
                intervene_t = signal_history.argmax()
                print(f"     (回退到全局最大: t={intervene_t}, val={signal_history[intervene_t]:.4f})")
        else:
            intervene_t = after_drift[0]

    print(f"  干预时刻: t={intervene_t} ({sig_label}={signal_history[intervene_t]:.4f})")

    # ----- Phase 3: 自驱模式 -----
    print(f"\n[Phase 3] ★ 自驱模式启动 (t={intervene_t})...")

    # 重置到干预时刻的模型状态、预测，以及能量缓冲区
    state = torch.zeros(1, model.dim, device=device)
    identity = torch.zeros(1, model.dim, device=device)
    energy_buffer = None
    buffer_idx = 0
    state_param = None
    R = None

    # 先跑外驱到干预点前的最后一个预测
    for t in range(intervene_t):
        sensor_input = torch.from_numpy(norm_traj[t:t+1]).float().to(device)
        state, identity, pred, gate_val, recon_val, energy_val, rho_pred, energy_buffer, buffer_idx, state_param, R = step_model(
            model, state, identity, sensor_input=sensor_input,
            energy_buffer=energy_buffer, buffer_idx=buffer_idx,
            state_param=state_param, R=R)

    # 干预点
    state, identity, pred, gate_val, recon_val, energy_val, rho_pred, energy_buffer, buffer_idx, state_param, R = step_model(
        model, state, identity,
        sensor_input=torch.from_numpy(norm_traj[intervene_t:intervene_t+1]).float().to(device),
        energy_buffer=energy_buffer, buffer_idx=buffer_idx,
        state_param=state_param, R=R)

    record['mode'][intervene_t] = 'external'
    record['gate'][intervene_t] = gate_val
    record['energy'][intervene_t] = energy_val
    if rho_pred is not None:
        record['rho_pred'][intervene_t] = rho_pred.item()

    # 冻结 identity（如需严格测试）
    if freeze_identity:
        identity_frozen = identity.clone()

    # 自驱循环
    record['pred_self'][intervene_t] = pred.cpu().numpy()[0] * std_arr + mean_arr
    prev_pred = pred

    self_driven_mask = []

    for t in range(intervene_t + 1, T):
        if freeze_identity:
            identity = identity_frozen.clone()

        pred_norm = (prev_pred - mean_t) / std_t

        state, identity, pred, gate_val, recon_val, energy_val, rho_pred, energy_buffer, buffer_idx, state_param, R = step_model(
            model, state, identity, sensor_input=pred_norm,
            energy_buffer=energy_buffer, buffer_idx=buffer_idx,
            freeze_rho_input=True,
            state_param=state_param, R=R)

        pred_orig = pred.cpu().numpy()[0] * std_arr + mean_arr
        record['pred_self'][t] = pred_orig
        record['gate'][t] = gate_val
        record['recon'][t] = recon_val
        record['energy'][t] = energy_val
        record['mode'][t] = 'self'
        record['input_used'][t] = pred_norm.cpu().numpy()[0]

        if rho_pred is not None:
            record['rho_pred'][t] = rho_pred.item()

        prev_pred = pred

        current_signal = recon_val if trigger_signal == 'recon' else gate_val
        if current_signal > trigger_threshold:
            self_driven_mask.append('⚠')
        else:
            self_driven_mask.append('·')

    alarm_rate = self_driven_mask.count('⚠') / len(self_driven_mask) if self_driven_mask else 0
    sig_label = {'gate': 'Gate', 'recon': 'Recon'}[trigger_signal]
    print(f"  自驱段 {sig_label} 报警率: {alarm_rate:.1%} ({self_driven_mask.count('⚠')}/{len(self_driven_mask)})")

    record['intervene_t'] = intervene_t
    record['trigger_threshold'] = trigger_threshold
    record['freeze_identity'] = freeze_identity

    return record


# =======================================================================
# 4. 对比实验：自驱模式到底是在跑 ρ=28 还是 ρ=漂移？
# =======================================================================

def run_baseline_self_driven(model, device, mean_arr, std_arr, dt=0.02, total_steps=200):
    """参照实验：不做漂移、直接自驱（检验模型能否自主产生 Lorenz 吸引子）。

    如果模型真的学到了 Lorenz 流形，即使在完全没有外部输入的情况下，
    自驱轨迹也应该呈现 Lorenz 吸引子结构。
    """
    if isinstance(mean_arr, torch.Tensor):
        mean_arr = mean_arr.cpu().numpy()
        std_arr = std_arr.cpu().numpy()

    model.eval()
    state = torch.zeros(1, model.dim, device=device)
    identity = torch.zeros(1, model.dim, device=device)
    energy_buffer = None
    buffer_idx = 0
    state_param = None
    R = None

    # 用一小段真实数据引导模型进入吸引子
    guide = generate_lorenz_trajectory(20, dt=dt, rho=28.0)
    guide_norm = (guide - mean_arr) / (std_arr + 1e-8)

    for t in range(20):
        sensor_input = torch.from_numpy(guide_norm[t:t+1]).float().to(device)
        state, identity, pred, _, _, _, _, energy_buffer, buffer_idx, state_param, R = step_model(
            model, state, identity, sensor_input=sensor_input,
            energy_buffer=energy_buffer, buffer_idx=buffer_idx,
            state_param=state_param, R=R)

    # 进入自驱
    trajectory = []
    gates_auton = []
    prev_pred = pred

    for t in range(total_steps):
        pred_norm = (prev_pred - torch.from_numpy(mean_arr).float().unsqueeze(0).to(device)) \
                    / (torch.from_numpy(std_arr).float().unsqueeze(0).to(device) + 1e-8)

        state, identity, pred, gate_val, _, _, _, energy_buffer, buffer_idx, state_param, R = step_model(
            model, state, identity, sensor_input=pred_norm,
            energy_buffer=energy_buffer, buffer_idx=buffer_idx,
            freeze_rho_input=True, state_param=state_param,
            R=R)

        pred_orig = pred.cpu().numpy()[0] * std_arr + mean_arr
        trajectory.append(pred_orig)
        gates_auton.append(gate_val)
        prev_pred = pred

    return np.stack(trajectory, axis=0), np.array(gates_auton)


# =======================================================================
# 5. 可视化
# =======================================================================

def plot_drive_results(record, save_dir='output_drive'):
    """闭环实验全景可视化。"""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    T = record['t'].shape[0]
    it = record['intervene_t'] if record['intervene_t'] is not None else T // 2
    threshold = record.get('trigger_threshold', 0)

    fig, axes = plt.subplots(4, 2, figsize=(18, 16))
    fig.suptitle('检测 → 干预 → 预测 闭环实验', fontsize=15, y=0.99)

    # ================================================================
    # (0,0) — x 分量时序：真实值 vs 外驱预测 vs 自驱预测
    # ================================================================
    ax = axes[0, 0]
    ax.plot(record['t'], record['gt'][:, 0], 'k-', alpha=0.5, label='真实值 (GT)', linewidth=0.8)
    ax.plot(record['t'], record['pred_external'][:, 0], 'b-', alpha=0.6, label='外驱预测', linewidth=0.8)
    self_valid = ~np.isnan(record['pred_self'][:, 0])
    if self_valid.any():
        ax.plot(record['t'][self_valid], record['pred_self'][self_valid, 0],
                'r-', alpha=0.8, label='★ 自驱预测', linewidth=1.2)
    ax.axvline(x=it, color='green', linestyle='--', linewidth=2, alpha=0.7, label=f'干预 t={it}')
    ax.axvline(x=50, color='orange', linestyle=':', alpha=0.5, label='ρ 开始漂移')
    ax.set_ylabel('x')
    ax.set_title('x 分量 — 真实 vs 预测 vs 自驱')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.2)

    # ================================================================
    # (1,0) — y 分量
    # ================================================================
    ax = axes[1, 0]
    ax.plot(record['t'], record['gt'][:, 1], 'k-', alpha=0.5, label='GT', linewidth=0.8)
    ax.plot(record['t'], record['pred_external'][:, 1], 'b-', alpha=0.6, linewidth=0.8)
    if self_valid.any():
        ax.plot(record['t'][self_valid], record['pred_self'][self_valid, 1],
                'r-', alpha=0.8, linewidth=1.2)
    ax.axvline(x=it, color='green', linestyle='--', linewidth=2, alpha=0.7)
    ax.axvline(x=50, color='orange', linestyle=':', alpha=0.5)
    ax.set_ylabel('y')
    ax.set_title('y 分量')
    ax.grid(True, alpha=0.2)

    # ================================================================
    # (2,0) — z 分量
    # ================================================================
    ax = axes[2, 0]
    ax.plot(record['t'], record['gt'][:, 2], 'k-', alpha=0.5, label='GT', linewidth=0.8)
    ax.plot(record['t'], record['pred_external'][:, 2], 'b-', alpha=0.6, linewidth=0.8)
    if self_valid.any():
        ax.plot(record['t'][self_valid], record['pred_self'][self_valid, 2],
                'r-', alpha=0.8, linewidth=1.2)
    ax.axvline(x=it, color='green', linestyle='--', linewidth=2, alpha=0.7)
    ax.axvline(x=50, color='orange', linestyle=':', alpha=0.5)
    ax.set_ylabel('z')
    ax.set_xlabel('时间步')
    ax.set_title('z 分量')
    ax.grid(True, alpha=0.2)

    # ================================================================
    # (0,1) — Gate 信号 + ρ 漂移曲线
    # ================================================================
    ax1 = axes[0, 1]
    ax1.plot(record['t'], record['gate'], 'C1-', linewidth=1.0, label='Gate')
    ax1.axhline(y=threshold, color='C1', linestyle='--', alpha=0.5, label=f'触发阈值 ({threshold:.3f})')
    ax1.axvline(x=it, color='green', linestyle='--', linewidth=2, alpha=0.7)
    ax1.axvline(x=50, color='orange', linestyle=':', alpha=0.5)
    ax1.set_ylabel('Gate', color='C1')
    ax1.set_title('Gate 信号 + ρ 漂移')
    ax1.legend(fontsize=8, loc='upper left')
    ax1.grid(True, alpha=0.2)

    ax2 = ax1.twinx()
    ax2.plot(record['t'], record['rho'], 'C2-', alpha=0.5, linewidth=1.0, label='ρ')
    ax2.set_ylabel('ρ', color='C2')
    ax2.legend(fontsize=8, loc='upper right')

    # ================================================================
    # (1,1) — 模式标记（外驱 vs 自驱）
    # ================================================================
    ax = axes[1, 1]
    mode_colors = {'external': 0, 'self': 1}
    mode_vals = [mode_colors[m] for m in record['mode']]
    ax.scatter(record['t'], mode_vals, c=mode_vals, cmap='RdYlBu', s=3, alpha=0.6)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['外驱', '自驱'])
    ax.axvline(x=it, color='green', linestyle='--', linewidth=2, alpha=0.7)
    ax.set_xlabel('时间步')
    ax.set_title('模式切换：外驱 → 自驱')
    ax.grid(True, alpha=0.2)

    # ================================================================
    # (2,1) — 3D 吸引子：真实轨迹
    # ================================================================
    ax = fig.add_subplot(4, 2, 4, projection='3d')  # (2,1) is position 4 in 0-based
    # Wait, let me recalculate: 4 rows, 2 cols = 8 subplots
    # (0,0)=1, (0,1)=2, (1,0)=3, (1,1)=4, (2,0)=5, (2,1)=6, (3,0)=7, (3,1)=8

    # Actually let me do 3 rows to avoid too much whitespace:
    fig.clf()
    fig, axes = plt.subplots(3, 3, figsize=(18, 15))
    fig.suptitle('检测 → 干预 → 预测 闭环实验', fontsize=15, y=0.99)

    # (0,0) x 时序
    ax = axes[0, 0]
    ax.plot(record['t'], record['gt'][:, 0], 'k-', alpha=0.4, label='GT', linewidth=0.7)
    ax.plot(record['t'], record['pred_external'][:, 0], 'b-', alpha=0.5, label='外驱', linewidth=0.7)
    if self_valid.any():
        ax.plot(record['t'][self_valid], record['pred_self'][self_valid, 0],
                'r-', alpha=0.9, label='★ 自驱', linewidth=1.2)
    ax.axvline(x=it, color='green', linestyle='--', linewidth=2, alpha=0.7, label=f'干预 t={it}')
    ax.axvline(x=50, color='orange', linestyle=':', alpha=0.5, label='ρ 漂移开始')
    ax.set_ylabel('x'); ax.set_title('x 分量'); ax.legend(fontsize=7); ax.grid(True, alpha=0.2)

    # (1,0) y 时序
    ax = axes[1, 0]
    ax.plot(record['t'], record['gt'][:, 1], 'k-', alpha=0.4, linewidth=0.7)
    ax.plot(record['t'], record['pred_external'][:, 1], 'b-', alpha=0.5, linewidth=0.7)
    if self_valid.any():
        ax.plot(record['t'][self_valid], record['pred_self'][self_valid, 1],
                'r-', alpha=0.9, linewidth=1.2)
    ax.axvline(x=it, color='green', linestyle='--', linewidth=2, alpha=0.7)
    ax.axvline(x=50, color='orange', linestyle=':', alpha=0.5)
    ax.set_ylabel('y'); ax.set_title('y 分量'); ax.grid(True, alpha=0.2)

    # (2,0) z 时序
    ax = axes[2, 0]
    ax.plot(record['t'], record['gt'][:, 2], 'k-', alpha=0.4, linewidth=0.7)
    ax.plot(record['t'], record['pred_external'][:, 2], 'b-', alpha=0.5, linewidth=0.7)
    if self_valid.any():
        ax.plot(record['t'][self_valid], record['pred_self'][self_valid, 2],
                'r-', alpha=0.9, linewidth=1.2)
    ax.axvline(x=it, color='green', linestyle='--', linewidth=2, alpha=0.7)
    ax.axvline(x=50, color='orange', linestyle=':', alpha=0.5)
    ax.set_ylabel('z'); ax.set_xlabel('时间步'); ax.set_title('z 分量'); ax.grid(True, alpha=0.2)

    # (0,1) Gate + ρ
    ax1 = axes[0, 1]
    ax1.plot(record['t'], record['gate'], 'C1-', linewidth=1.0, label='Gate')
    ax1.axhline(y=threshold, color='C1', linestyle='--', alpha=0.5, label=f'阈值({threshold:.3f})')
    ax1.axvline(x=it, color='green', linestyle='--', linewidth=2, alpha=0.7)
    ax1.axvline(x=50, color='orange', linestyle=':', alpha=0.5)
    ax1.set_ylabel('Gate', color='C1'); ax1.set_title('Gate + ρ'); ax1.legend(fontsize=7, loc='upper left')
    ax1.grid(True, alpha=0.2)
    ax2 = ax1.twinx()
    ax2.plot(record['t'], record['rho'], 'C2-', alpha=0.4, linewidth=1.0, label='ρ')
    ax2.set_ylabel('ρ', color='C2'); ax2.legend(fontsize=7, loc='upper right')

    # (1,1) 模式标记
    ax = axes[1, 1]
    mode_vals = [0 if m == 'external' else 1 for m in record['mode']]
    ax.scatter(record['t'], mode_vals, c=mode_vals, cmap='RdYlBu', s=3, alpha=0.6)
    ax.set_yticks([0, 1]); ax.set_yticklabels(['外驱', '自驱'])
    ax.axvline(x=it, color='green', linestyle='--', linewidth=2, alpha=0.7)
    ax.set_xlabel('时间步'); ax.set_title('模式切换'); ax.grid(True, alpha=0.2)

    # (2,1) 重建残差
    ax = axes[2, 1]
    ax.plot(record['t'], record['recon'], 'C0-', alpha=0.7, linewidth=0.8)
    ax.axvline(x=it, color='green', linestyle='--', linewidth=2, alpha=0.7)
    ax.axvline(x=50, color='orange', linestyle=':', alpha=0.5)
    ax.set_xlabel('时间步'); ax.set_title('重建残差 (Recon Error)'); ax.grid(True, alpha=0.2)

    # ================================================================
    # 3D 吸引子对比
    # ================================================================
    # (0,2) 自驱轨迹的 3D 吸引子
    ax = fig.add_subplot(3, 3, 3, projection='3d')
    if self_valid.any():
        self_traj = record['pred_self'][self_valid]
        ax.scatter(self_traj[:, 0], self_traj[:, 1], self_traj[:, 2],
                   c=record['gate'][self_valid], cmap='hot', s=2, alpha=0.8)
    ax.set_title(f'★ 自驱轨迹 (t≥{it}) — Gate 着色')
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')

    # (1,2) 外驱预测的 3D 吸引子
    ax = fig.add_subplot(3, 3, 6, projection='3d')
    ax.scatter(record['pred_external'][:, 0], record['pred_external'][:, 1],
               record['pred_external'][:, 2],
               c=record['gate'], cmap='viridis', s=2, alpha=0.8)
    ax.set_title(f'外驱预测 — Gate 着色')
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')

    # (2,2) 真实 Lorenz 吸引子 (ρ=28) 参考
    ax = fig.add_subplot(3, 3, 9, projection='3d')
    ref_traj = generate_lorenz_trajectory(500, dt=0.02, rho=28.0)
    ax.scatter(ref_traj[:, 0], ref_traj[:, 1], ref_traj[:, 2],
               c='gray', s=0.5, alpha=0.3, label='ρ=28 参考')
    if self_valid.any():
        self_traj = record['pred_self'][self_valid]
        ax.scatter(self_traj[:, 0], self_traj[:, 1], self_traj[:, 2],
                   c='red', s=2, alpha=0.6, label='自驱')
    ax.set_title('参考: ρ=28 真实 Lorenz vs 自驱')
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
    ax.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(save_dir / 'closed_loop.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f"\n闭环实验图像已保存至 {save_dir}/closed_loop.png")


def plot_baseline_comparison(self_driven_traj, self_driven_gates,
                             save_dir='output_drive'):
    """对比图：纯自驱轨迹 vs ρ=28 参考吸引子。"""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    ref_traj = generate_lorenz_trajectory(500, dt=0.02, rho=28.0)

    fig = plt.figure(figsize=(18, 5))

    # 3D 对比
    ax = fig.add_subplot(1, 3, 1, projection='3d')
    ax.scatter(ref_traj[:, 0], ref_traj[:, 1], ref_traj[:, 2],
               c='gray', s=0.5, alpha=0.3, label='ρ=28 参考')
    ax.scatter(self_driven_traj[:, 0], self_driven_traj[:, 1], self_driven_traj[:, 2],
               c='red', s=1.5, alpha=0.6, label='模型自驱')
    ax.set_title('纯自驱 vs ρ=28 参考')
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
    ax.legend(fontsize=8)

    # x 时序
    ax = fig.add_subplot(1, 3, 2)
    ax.plot(self_driven_traj[:300, 0], 'r-', alpha=0.7, label='自驱', linewidth=0.8)
    ax.plot(ref_traj[:300, 0], 'k-', alpha=0.3, label='ρ=28', linewidth=0.8)
    ax.set_title('x 分量时序对比'); ax.set_xlabel('时间步')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.2)

    # Gate
    ax = fig.add_subplot(1, 3, 3)
    ax.plot(self_driven_gates, 'C1-', alpha=0.7, linewidth=0.8)
    ax.set_title('自驱模式下 Gate 信号'); ax.set_xlabel('时间步')
    ax.grid(True, alpha=0.2)

    fig.tight_layout()
    fig.savefig(save_dir / 'baseline_self_driven.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"自驱对比图已保存至 {save_dir}/baseline_self_driven.png")


# =======================================================================
# 6. 主流程
# =======================================================================

def main():
    parser = argparse.ArgumentParser(description='检测-干预-预测 闭环实验')
    parser.add_argument('--load', type=str, default=None,
                        help='加载预训练 checkpoint')
    parser.add_argument('--save-dir', type=str, default='output_drive',
                        help='输出目录')
    parser.add_argument('--epochs', type=int, default=50,
                        help='训练轮次')
    parser.add_argument('--dim', type=int, default=48,
                        help='模型状态维度')
    parser.add_argument('--num-symbols', type=int, default=8)
    parser.add_argument('--K', type=int, default=8)
    parser.add_argument('--drift-start', type=int, default=50,
                        help='参数漂移起始步')
    parser.add_argument('--trigger-signal', type=str, default='recon',
                        choices=['gate', 'recon'],
                        help='触发信号: gate 或 recon (重建残差)')
    parser.add_argument('--rho-final', type=float, default=12.0,
                        help='漂移目标 ρ 值 (推荐 12=稳定不动点, 20=弱混沌)')
    parser.add_argument('--gate-sigma', type=float, default=2.0,
                        help='Gate 触发阈值倍数 (默认2σ，降低以便触发)')
    parser.add_argument('--intervene-t', type=int, default=None,
                        help='强制干预时刻 (None=自动基于触发信号)')
    parser.add_argument('--freeze-identity', action='store_true',
                        help='干预后冻结 identity（更严格）')
    parser.add_argument('--no-train', action='store_true',
                        help='跳过训练（仅 load 已有模型）')
    parser.add_argument('--param-dim', type=int, default=0,
                        help='state_param 维度 (0=禁用双状态架构; >0 启用)')
    parser.add_argument('--lambda-rho', type=float, default=None,
                        help='L_rho 权重 (覆盖默认 0.1; 微调建议 2.0)')
    parser.add_argument('--freeze-core', action='store_true',
                        help='冻结除 param_encoder 和 rho_predictor 外的所有层')
    parser.add_argument('--condition', action='store_true',
                        help='动力学条件化微调：state_param 接入 neuromodulator + residual_gate，'
                             '冻结全部旧层仅训练新增输入层')
    parser.add_argument('--condition-deep', action='store_true',
                        help='深度条件化：两阶段强迫流形迁移（Phase1 λ_rho=5.0 + Phase2 λ_rho=1.0）')
    args = parser.parse_args()
    if args.condition_deep:
        args.condition = True
        args.freeze_core = True  # condition-deep 需要 freeze-core 的加载+冻结+训练流程

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"设备: {device}")
    print("=" * 60)
    print("检测 → 干预 → 预测 闭环实验")
    print("=" * 60)

    DT = 0.02
    TOTAL_STEPS = 400

    # --- 数据 ---
    print("\n生成 Lorenz 训练数据（多 ρ 双流训练）...")
    np.random.seed(42)
    torch.manual_seed(42)

    # 双流架构：在多个 ρ 值上训练，让 rho_predictor 学会参数映射
    MULTI_RHOS = [20, 22, 25, 28, 30, 35]
    train_raw, train_rho = create_dataset_multi_rho(
        n_trajs=120, n_steps=200, dt=DT, rhos=MULTI_RHOS)
    val_raw, val_rho = create_dataset_multi_rho(
        n_trajs=30, n_steps=200, dt=DT, rhos=MULTI_RHOS)

    # 用所有数据算标准化（保持与单 ρ 训练一致）
    train_norm, mean_arr, std_arr = normalize_data(train_raw)
    val_norm = (val_raw - mean_arr) / (std_arr + 1e-8)

    # ρ 值标准化：映射到 ~[-1, 1] 范围（避免 MSE 数值过大主导梯度）
    RHO_MEAN = 27.5   # 20-35 中值
    RHO_STD = 7.5     # 范围半宽
    train_rho_norm = (train_rho - RHO_MEAN) / RHO_STD
    val_rho_norm = (val_rho - RHO_MEAN) / RHO_STD

    print(f"  训练: {train_raw.shape}, 验证: {val_raw.shape}")
    print(f"  ρ 值范围: {MULTI_RHOS}")
    print(f"  ρ 归一化: mean={RHO_MEAN}, std={RHO_STD}")
    print(f"  标准化: mean={mean_arr}, std={std_arr}")

    # --- 模型（双状态架构：state_angle + state_param） ---
    param_dim = args.param_dim
    model = AtlasV10(dim=args.dim, sensor_dim=3, pred_dim=3,
                     num_symbols=args.num_symbols, K=args.K,
                     rho_dim=1, window_size=32,
                     param_dim=param_dim)  # ★ param_dim>0: state_param 双状态架构
    loss_fn = TrajectoryLoss(rich_target=0.05)
    loss_fn.lambda_pred = 1.0
    loss_fn.lambda_rich = 0.1
    loss_fn.lambda_smooth = 0.001
    loss_fn.lambda_lyap = 0.05
    loss_fn.lambda_rho = args.lambda_rho if args.lambda_rho is not None else 0.1

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n模型参数量: {n_params:,}{'（含 param_encoder + 解码器）' if param_dim > 0 else '（含 rho_predictor）'}")

    # --- 训练 / 加载 / 微调 ---
    if args.load and args.freeze_core:
        # ★ 微调模式：加载 checkpoint，冻结核心层
        print(f"\n加载 checkpoint: {args.load}")
        state_dict = torch.load(args.load, map_location=device)

        if param_dim > 1:
            # ★ 维度扩展微调：partial weight loading，处理 param_encoder.0 输入维度变化
            model_state = model.state_dict()
            load_summary = []

            for key, val in state_dict.items():
                if key not in model_state:
                    continue
                target = model_state[key]
                if target.shape == val.shape:
                    # 完美匹配：直接加载
                    target.copy_(val)
                    load_summary.append(f"  ✓ {key}: {list(val.shape)}")
                elif (key.endswith('.weight') and val.dim() == 2 and target.dim() == 2
                      and val.shape[0] == target.shape[0]
                      and val.shape[1] < target.shape[1]):
                    # ★ 通用列扩展：输入维度增加
                    #   - param_encoder.0: sensor_dim + old_param_dim → + new_param_dim
                    #   - neuromodulator.net.0: dim → dim + param_dim（条件化）
                    #   - residual_gate.gate.0: dim → dim + param_dim（条件化）
                    # 加载旧权重到前 n_cols_old 列，新增列保持随机
                    n_cols_old = val.shape[1]
                    target[:, :n_cols_old] = val
                    load_summary.append(f"  ~ {key}: {list(val.shape)}→{list(target.shape)}（前{n_cols_old}列加载）")
                else:
                    load_summary.append(f"  ✗ {key}: {list(val.shape)}→{list(target.shape)}（跳过，随机初始化）")

            model.load_state_dict(model_state)
            for line in load_summary:
                print(line)
            print(f"  ⚠ 未加载的参数（形状不匹配，随机初始化中已包含）")
        else:
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            if missing:
                print(f"  新增参数（随机初始化）: {missing}")
            if unexpected:
                print(f"  未使用的参数: {unexpected}")

        # 冻结策略（取决于是否条件化训练）
        if args.condition:
            if args.condition_deep:
                # ★ ★ 深度条件化重塑：解冻 attractor + goal_op + neuromodulator + residual_gate
                #    + predict + rho_predictor，同步适应新流形
                #    仅冻结 sensor_proj + param_encoder（防噪声污染编码空间）
                frozen_count = 0
                trainable_count = 0
                frozen_keywords = ['param_encoder', 'sensor_proj',
                                   'log_tau', 'log_temp', 'identity_op', 'mobius']
                for name, param in model.named_parameters():
                    if not any(kw in name for kw in frozen_keywords):
                        param.requires_grad = True
                        trainable_count += 1
                    else:
                        param.requires_grad = False
                        frozen_count += 1
                print(f"  ★ ★ 深度条件化重塑：冻结 {frozen_count} 组参数，保留 {trainable_count} 组可训练")
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        print(f"    ✓ {name}")
            else:
                # ★ 条件化微调：只训练 neuromodulator 和 residual_gate 的新输入层
                frozen_count = 0
                trainable_count = 0
                condition_trainable = [
                    'neuromodulator.net.0.weight', 'neuromodulator.net.0.bias',
                    'residual_gate.gate.0.weight', 'residual_gate.gate.0.bias']
                for name, param in model.named_parameters():
                    if name in condition_trainable:
                        param.requires_grad = True
                        trainable_count += 1
                    else:
                        param.requires_grad = False
                        frozen_count += 1
                print(f"  ★ 条件化微调模式：冻结 {frozen_count} 组参数，保留 {trainable_count} 组可训练")
                for n in condition_trainable:
                    print(f"    ✓ {n}")

            # 条件化超参（deep 模式用更保守的设置保护流形）
            loss_fn.lambda_rho = 1.0 if args.condition_deep else 2.0
            loss_fn.lambda_param_smooth = 0.05
            print(f"  ★ 条件化 loss 权重: λ_ρ={loss_fn.lambda_rho}, λ_param_smooth={loss_fn.lambda_param_smooth}")
        else:
            # 原始 freeze-core 策略：冻结除 param_encoder 和 rho_predictor 外的所有层
            frozen_count = 0
            trainable_count = 0
            for name, param in model.named_parameters():
                if 'param_encoder' in name or 'rho_predictor' in name:
                    param.requires_grad = True
                    trainable_count += 1
                else:
                    param.requires_grad = False
                    frozen_count += 1
            print(f"  冻结 {frozen_count} 组参数，保留 {trainable_count} 组可训练（param_encoder + rho_predictor）")

        # ★ 条件化微调
        if args.condition_deep:
            # ============================================================
            # 两阶段强迫流形迁移（Phase 1 粗调 + Phase 2 精调）
            # ============================================================
            SEQ_LEN = 40; BATCH_SIZE = 32
            train_dataset = LorenzDataset(train_norm, seq_len=SEQ_LEN, stride=5,
                                           rho_labels=train_rho_norm)
            val_dataset = LorenzDataset(val_norm, seq_len=SEQ_LEN, stride=10,
                                         rho_labels=val_rho_norm)
            train_loader = torch.utils.data.DataLoader(
                train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
            val_loader = torch.utils.data.DataLoader(
                val_dataset, batch_size=BATCH_SIZE, shuffle=False)

            # --- Phase 1：粗调流形（LR=3e-5, lambda_rho=5.0 压倒 L_pred）---
            phase1_epochs = 30
            loss_fn.lambda_rho = 5.0
            print(f"\n[Phase 1 粗调] {phase1_epochs} 轮（LR=3e-5, lambda_rho=5.0）")
            print(f"  -> 预期：Recon Error 短暂飙升（1.69->~2.5），L_pred 恶化")
            print(f"  -> 这是必要代价：不牺牲短期精度，流形无法迁移")
            optimizer = build_optimizer(model, lr=3e-5)
            train_model(model, train_loader, val_loader, loss_fn, optimizer,
                        epochs=phase1_epochs, device=device, log_interval=5,
                        scheduler=None, has_rho=True)

            suffix_p1 = f'_param{param_dim}_cond_deep_phase1'
            save_path_p1 = Path(f'checkpoints/drive_dual_stream{suffix_p1}.pt')
            save_path_p1.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), save_path_p1)
            print(f"  Phase 1 checkpoint 保存至 {save_path_p1}")

            # --- Phase 2：精调恢复预测精度（LR=1e-5, lambda_rho=1.0）---
            phase2_epochs = 20
            loss_fn.lambda_rho = 1.0
            print(f"\n[Phase 2 精调] {phase2_epochs} 轮（LR=1e-5, lambda_rho=1.0）")
            print(f"  -> 预期：Recon Error 回到 ~1.7，z_mean 从 24->~16")
            optimizer = build_optimizer(model, lr=1e-5)
            train_model(model, train_loader, val_loader, loss_fn, optimizer,
                        epochs=phase2_epochs, device=device, log_interval=5,
                        scheduler=None, has_rho=True)

            suffix = f'_param{param_dim}_cond_deep'
            save_path = Path(f'checkpoints/drive_dual_stream{suffix}.pt')
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), save_path)
            print(f"  Deep conditioning checkpoint 保存至 {save_path}")

        elif args.condition:
            # 浅层条件化微调（仅训练 neuromodulator + residual_gate 输入层）
            epochs = args.epochs or 20
            print(f"\n[Conditioning] 训练条件化投影层 {epochs} 轮（LR=1e-4）...")
            SEQ_LEN = 40; BATCH_SIZE = 32
            train_dataset = LorenzDataset(train_norm, seq_len=SEQ_LEN, stride=5,
                                           rho_labels=train_rho_norm)
            val_dataset = LorenzDataset(val_norm, seq_len=SEQ_LEN, stride=10,
                                         rho_labels=val_rho_norm)
            train_loader = torch.utils.data.DataLoader(
                train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
            val_loader = torch.utils.data.DataLoader(
                val_dataset, batch_size=BATCH_SIZE, shuffle=False)
            optimizer = build_optimizer(model, lr=1e-4)
            train_model(model, train_loader, val_loader, loss_fn, optimizer,
                        epochs=epochs, device=device, log_interval=5,
                        scheduler=None, has_rho=True)

            suffix = f'_param{param_dim}_cond' if param_dim > 0 else '_cond'
            save_path = Path(f'checkpoints/drive_dual_stream{suffix}.pt')
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), save_path)
            print(f"  Checkpoint 保存至 {save_path}")

        # ★ 多阶段微调（仅 param_dim > 1 且非条件化模式时启用两阶段）
        if param_dim > 1 and not args.condition:
            # --- Phase 1: 仅训练新投影层（让 8 维投影先学会展开 1 维信号）---
            for name, param in model.named_parameters():
                param.requires_grad = False  # 全部冻结
            # 仅解冻 param_encoder.2（16→8）和 rho_predictor（8→1）
            phase1_trainable_names = [
                'param_encoder.2.weight', 'param_encoder.2.bias',
                'rho_predictor.weight', 'rho_predictor.bias']
            for name, param in model.named_parameters():
                if name in phase1_trainable_names:
                    param.requires_grad = True

            phase1_epochs = min(10, args.epochs)
            print(f"\n[Phase 1] 训练新投影层 {phase1_epochs} 轮（仅 param_encoder.2 + rho_predictor）...")
            SEQ_LEN = 40; BATCH_SIZE = 32
            train_dataset = LorenzDataset(train_norm, seq_len=SEQ_LEN, stride=5,
                                           rho_labels=train_rho_norm)
            val_dataset = LorenzDataset(val_norm, seq_len=SEQ_LEN, stride=10,
                                         rho_labels=val_rho_norm)
            train_loader = torch.utils.data.DataLoader(
                train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
            val_loader = torch.utils.data.DataLoader(
                val_dataset, batch_size=BATCH_SIZE, shuffle=False)
            optimizer = build_optimizer(model, lr=1e-4)
            train_model(model, train_loader, val_loader, loss_fn, optimizer,
                        epochs=phase1_epochs, device=device, log_interval=5,
                        scheduler=None, has_rho=True)

            # --- Phase 2: 完整微调 param_encoder + rho_predictor ---
            for name, param in model.named_parameters():
                if 'param_encoder' in name or 'rho_predictor' in name:
                    param.requires_grad = True
            loss_fn.lambda_param_smooth = 0.1  # ★ 加入时间平滑约束

            phase2_epochs = args.epochs - phase1_epochs
            print(f"\n[Phase 2] 完整微调 param_encoder + rho_predictor {phase2_epochs} 轮（λ_ρ={loss_fn.lambda_rho}, λ_param_smooth=0.1）...")
            optimizer = build_optimizer(model, lr=1e-4)
            train_model(model, train_loader, val_loader, loss_fn, optimizer,
                        epochs=phase2_epochs, device=device, log_interval=5,
                        scheduler=None, has_rho=True)

            print(f"  两阶段微调完成。")

        else:
            print(f"\n微调 {args.epochs} 轮（λ_ρ={loss_fn.lambda_rho}，仅 param_encoder + rho_predictor）...")
            SEQ_LEN = 40; BATCH_SIZE = 32
            train_dataset = LorenzDataset(train_norm, seq_len=SEQ_LEN, stride=5,
                                           rho_labels=train_rho_norm)
            val_dataset = LorenzDataset(val_norm, seq_len=SEQ_LEN, stride=10,
                                         rho_labels=val_rho_norm)
            train_loader = torch.utils.data.DataLoader(
                train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
            val_loader = torch.utils.data.DataLoader(
                val_dataset, batch_size=BATCH_SIZE, shuffle=False)
            optimizer = build_optimizer(model, lr=1e-4)
            train_model(model, train_loader, val_loader, loss_fn, optimizer,
                        epochs=args.epochs, device=device, log_interval=5,
                        scheduler=None, has_rho=True)

        # 保存微调版 checkpoint
        suffix = f'_param{param_dim}_ft' if param_dim > 0 else '_ft'
        save_path = Path(f'checkpoints/drive_dual_stream{suffix}.pt')
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_path)
        print(f"  Checkpoint 保存至 {save_path}")

    elif args.load:
        print(f"\n加载 checkpoint: {args.load}")
        state_dict = torch.load(args.load, map_location=device)
        missing, _ = model.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"  新增参数（随机初始化）: {missing}")
    elif not args.no_train:
        print(f"\n训练 {args.epochs} 轮{'（双状态架构: state_angle + state_param）' if param_dim > 0 else '（含 L_rho）'}...")
        SEQ_LEN = 40; BATCH_SIZE = 32
        train_dataset = LorenzDataset(train_norm, seq_len=SEQ_LEN, stride=5,
                                       rho_labels=train_rho_norm)
        val_dataset = LorenzDataset(val_norm, seq_len=SEQ_LEN, stride=10,
                                     rho_labels=val_rho_norm)
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=BATCH_SIZE, shuffle=False)

        optimizer = build_optimizer(model, lr=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

        history = train_model(model, train_loader, val_loader, loss_fn, optimizer,
                              epochs=args.epochs, device=device, log_interval=10,
                              scheduler=scheduler, has_rho=True)
        print(f"  训练完成。最终 val loss: {history['val_loss'][-1]:.4f}, "
              f"val rho loss: {history['val_rho'][-1]:.4f}")

        # 保存
        suffix = f'_param{param_dim}' if param_dim > 0 else ''
        save_path = Path(f'checkpoints/drive_dual_stream{suffix}.pt')
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_path)
        print(f"  Checkpoint 保存至 {save_path}")
    else:
        print("  使用未训练的模型（权重随机）")

    model.to(device)

    # ================================================================
    # ★ 核心实验
    # ================================================================
    print("\n" + "=" * 55)
    print("★ 实验 1: 检测 → 干预 → 预测 闭环")
    print("=" * 55)
    print(f"  参数漂移: t={args.drift_start}, ρ: 28 → {args.rho_final}")
    print(f"  Gate 触发阈值: {args.gate_sigma}σ")
    print(f"  Identity 冻结: {args.freeze_identity}")

    record = run_drive_experiment(
        model, device, mean_arr, std_arr, dt=DT,
        total_steps=TOTAL_STEPS, drift_start=args.drift_start,
        drift_end=50 if args.intervene_t else args.drift_start,  # 阶跃变化
        rho_final=args.rho_final,
        gate_threshold_ratio=args.gate_sigma,
        freeze_identity=args.freeze_identity,
        trigger_signal=args.trigger_signal,
        force_intervene_t=args.intervene_t)

    # ================================================================
    # 实验 2：基线 — 无漂移、纯自驱
    # ================================================================
    print("\n" + "=" * 55)
    print("★ 实验 2: 纯自驱基线（无漂移）")
    print("=" * 55)
    self_traj, self_gates = run_baseline_self_driven(
        model, device, mean_arr, std_arr, dt=DT, total_steps=300)
    print(f"  自驱轨迹形状: {self_traj.shape}")
    print(f"  自驱段 Gate 均值: {self_gates.mean():.4f} ± {self_gates.std():.4f}")

    # ================================================================
    # 可视化
    # ================================================================
    print("\n生成可视化...")
    plot_drive_results(record, save_dir=args.save_dir)
    plot_baseline_comparison(self_traj, self_gates, save_dir=args.save_dir)

    # ================================================================
    # 结果分析
    # ================================================================
    print("\n" + "=" * 55)
    print("结果摘要")
    print("=" * 55)
    it = record['intervene_t']
    print(f"\n  ■ 干预时刻: t={it}")

    # 自驱段 Gate 统计
    self_gate_vals = record['gate'][it+1:]
    print(f"  ■ 自驱段 Gate: {self_gate_vals.mean():.4f} ± {self_gate_vals.std():.4f}")
    print(f"     （干预前 baseline: {record['gate'][:50].mean():.4f} ± {record['gate'][:50].std():.4f}）")

    # ★ 双流：ρ 预测分析（denormalize: 预测值 * RHO_STD + RHO_MEAN）
    RHO_MEAN, RHO_STD = 27.5, 7.5
    rho_pred_valid = ~np.isnan(record['rho_pred'])
    if rho_pred_valid.any():
        rho_preds_denorm = record['rho_pred'][rho_pred_valid] * RHO_STD + RHO_MEAN
        true_rho = record['rho'][rho_pred_valid]
        rho_mae = np.abs(rho_preds_denorm - true_rho).mean()
        rho_corr = np.corrcoef(rho_preds_denorm, true_rho)[0, 1] if len(rho_preds_denorm) > 2 else 0
        print(f"\n  ★ 双流 ρ 预测:")
        print(f"     MAE: {rho_mae:.2f}")
        print(f"     相关系数: {rho_corr:.3f}")
        # 自驱段的 ρ 预测（也要 denormalize）
        self_rho_raw = record['rho_pred'][it:]
        self_true_rho = record['rho'][it:]
        self_rho_valid = ~np.isnan(self_rho_raw)
        if self_rho_valid.any():
            self_rho_denorm = self_rho_raw[self_rho_valid] * RHO_STD + RHO_MEAN
            self_mae = np.abs(self_rho_denorm - self_true_rho[self_rho_valid]).mean()
            print(f"     自驱段 ρ MAE: {self_mae:.2f}")

    # 自驱轨迹有效性
    self_valid = ~np.isnan(record['pred_self'][:, 0])
    n_self = self_valid.sum()
    print(f"  ■ 自驱轨迹有效长度: {n_self}/{TOTAL_STEPS - it} 步")

    # 如果自驱轨迹够长，分析吸引子统计量
    if n_self > 50:
        self_part = record['pred_self'][self_valid]
        # 和 ρ=28 参考比较 z 分量（z 的均值和 ρ 相关）
        ref_traj = generate_lorenz_trajectory(500, dt=DT, rho=28.0)
        print(f"\n  ■ 吸引子统计比较:")
        print(f"     参考 ρ=28: z_mean={ref_traj[:, 2].mean():.1f}, z_max={ref_traj[:, 2].max():.1f}")
        print(f"     自驱轨迹:  z_mean={self_part[:, 2].mean():.1f}, z_max={self_part[:, 2].max():.1f}")

        # 比较最终 ρ 对应的参考
        ref_drift = generate_lorenz_trajectory(500, dt=DT, rho=args.rho_final)
        print(f"     参考 ρ={args.rho_final:.0f}: z_mean={ref_drift[:, 2].mean():.1f}, z_max={ref_drift[:, 2].max():.1f}")

        # 简单分类：自驱更像 ρ=28 还是 ρ=漂移？
        err_28 = abs(self_part[:, 2].mean() - ref_traj[:, 2].mean())
        err_drift = abs(self_part[:, 2].mean() - ref_drift[:, 2].mean())
        if err_drift < err_28:
            print(f"\n  ✅ 结论: 自驱轨迹更接近 ρ={args.rho_final:.0f}（漂移后）")
            print(f"     → 模型内部状态确实编码了漂移后的动力学参数!")
        else:
            print(f"\n  ⚠ 结论: 自驱轨迹更接近 ρ=28（训练时）")
            print(f"     → 模型对原流形的记忆占主导，未成功编码漂移")

    print(f"\n  全部图像已保存至 {args.save_dir}/")


if __name__ == '__main__':
    main()
