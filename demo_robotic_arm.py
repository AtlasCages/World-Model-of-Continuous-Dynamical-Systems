"""
机械臂震动异常检测演示 — 基于 ResidualGate 的零成本预警系统

端到端流程：
  1. 生成仿真机械臂震动数据（正常 + 碰撞/轴承磨损/频率漂移/卡滞）
  2. 训练 MiniAtlasV10 模型（只学"正常"模式）
  3. 滑动窗口在线推理，提取 ResidualGate 信号
  4. Gate 超阈值 → 告警
  5. 可视化 + 指标评估

核心观点：ResidualGate 就是异常检测器，无需额外设计。
"""

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import sys, time

sys.path.insert(0, str(Path(__file__).parent))
from MiniAtlasV10 import AtlasV10, TrajectoryLoss, build_optimizer
from atlas.data import SensorNormalizer, SensorDataset, RoboticArmSimulator

# =======================================================================
# 配置
# =======================================================================
FS = 1000          # 采样率 Hz
SEQ_LEN = 40       # 模型输入窗口长度
TRAIN_SEC = 15.0   # 训练数据时长（纯正常）
TEST_SEC = 15.0    # 测试数据时长（含异常）
TOTAL_SEC = TRAIN_SEC + TEST_SEC

# 模型超参数（从 Lorenz 最优配置继承）
MODEL_DIM = 48
NUM_SYMBOLS = 8
K = 8
BATCH_SIZE = 64
EPOCHS = 40
LR = 1e-4

# Gate 告警阈值（相对于训练集统计量）
ALARM_THRESHOLD_MULT = 4.0  # mean + 4*std

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# =======================================================================
# 1. 生成仿真数据
# =======================================================================

def generate_data():
    print("=" * 50)
    print("生成仿真机械臂震动数据")
    print("=" * 50)

    sim = RoboticArmSimulator(n_channels=6, fs=FS, base_freq=5.0)
    full_data, events = sim.generate_anomaly_scenario(duration_sec=TOTAL_SEC, seed=42)

    # 前 TRAIN_SEC 秒（纯正常）→ 训练
    train_end = int(TRAIN_SEC * FS)
    train_raw = full_data[:train_end]
    test_raw = full_data[train_end:]

    # 修正事件时间戳（相对于 test 起点）
    test_events = []
    for ev in events:
        if ev['start'] >= train_end:
            test_events.append({
                'type': ev['type'],
                'start': ev['start'] - train_end,
                'end': ev['end'] - train_end,
                'label': ev['label'],
            })
        else:
            print(f"    忽略训练段内事件: {ev['label']} @ {ev['start']/FS:.1f}s (在训练窗口内)")

    print(f"  训练数据: {train_raw.shape} ({TRAIN_SEC:.0f}s, 纯正常)")
    print(f"  测试数据: {test_raw.shape} ({TEST_SEC:.0f}s, 含 {len(test_events)} 种异常)")
    for ev in test_events:
        s, e = ev['start'] / FS, ev['end'] / FS
        print(f"    - {ev['label']}: {s:.1f}s - {e:.1f}s")

    return train_raw, test_raw, test_events, full_data, events


# =======================================================================
# 2. 训练模型
# =======================================================================

def train_model(train_norm):
    print("\n" + "=" * 50)
    print("训练模型")
    print("=" * 50)

    dataset = SensorDataset(train_norm, window_len=SEQ_LEN, stride=10)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

    model = AtlasV10(dim=MODEL_DIM, sensor_dim=6, pred_dim=6,
                     num_symbols=NUM_SYMBOLS, K=K).to(DEVICE)
    loss_fn = TrajectoryLoss(rich_target=0.02)
    loss_fn.lambda_pred = 1.0
    loss_fn.lambda_rich = 0.1
    loss_fn.lambda_smooth = 0.001  # K=8, 压低 smooth
    loss_fn.lambda_lyap = 0.05
    optimizer = build_optimizer(model, lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  模型参数量: {n_params:,}")
    print(f"  训练样本数: {len(dataset)}, 批次: {len(loader)}/epoch")

    history = {'loss': []}
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        t0 = time.time()
        for batch in loader:
            x = batch.to(DEVICE)
            predictions, traj = model(x)
            targets = x[:, 1:, :]
            preds = predictions[:, :-1, :]
            losses = loss_fn(preds, targets, traj)
            optimizer.zero_grad()
            losses['total'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += losses['total'].item()

        scheduler.step()
        avg_loss = total_loss / len(loader)
        history['loss'].append(avg_loss)

        if (epoch + 1) % 10 == 0:
            lr = optimizer.param_groups[0]['lr']
            print(f"  Epoch {epoch+1:3d}/{EPOCHS} | loss {avg_loss:.4f} | lr {lr:.0e} | {time.time()-t0:.0f}s")

    return model, history


# =======================================================================
# 3. 在线推理 + Gate 提取
# =======================================================================

def run_inference(model, data_norm):
    """滑动窗口在线推理，提取每时间步的 Gate 值。

    参数
    ----------
    model : AtlasV10
    data_norm : np.ndarray [T, C]

    返回
    -------
    gate_per_step : np.ndarray [T]
        每时间步的 Gate 值（使用滑动窗口最后一步的 max-Gate）。
    """
    model.eval()
    T = data_norm.shape[0]

    if T < SEQ_LEN:
        print(f"  ⚠ 数据太短 ({T} < {SEQ_LEN})，跳过推理")
        return np.zeros(T)

    # 构建滑动窗口 dataset（stride=1 全覆盖）
    dataset = SensorDataset(data_norm, window_len=SEQ_LEN, stride=1)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 每个窗口产出 1 个 Gate 值（窗口内 K 步取 max）
    all_gates = []

    with torch.no_grad():
        for batch in loader:
            x = batch.to(DEVICE)  # [B, SEQ_LEN, 6]
            _, traj = model(x)
            gate_max = traj['gates'][:, -1, :].max(dim=-1).values  # [B]
            all_gates.append(gate_max.cpu().numpy())

    gates = np.concatenate(all_gates)  # [T - SEQ_LEN + 1]

    # 扩展回 [T]（前 SEQ_LEN-1 步用第一个 gate 填充）
    gate_per_step = np.full(T, gates[0] if len(gates) > 0 else 0.0)
    if len(gates) > 0:
        gate_per_step[SEQ_LEN - 1:] = gates

    return gate_per_step


# =======================================================================
# 4. 评估 + 可视化
# =======================================================================

def evaluate_and_plot(test_raw, test_norm, gate_values, events, history,
                      train_gate_stats, save_dir='output'):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    T = test_raw.shape[0]
    t_sec = np.arange(T) / FS
    channel_labels = ['accel_x', 'accel_y', 'accel_z', 'gyro_x', 'gyro_y', 'gyro_z']

    # 计算告警阈值
    threshold = train_gate_stats['mean'] + ALARM_THRESHOLD_MULT * train_gate_stats['std']
    # 也试试百分位法
    threshold_p95 = train_gate_stats['p95']

    # 标记异常区间
    anomaly_mask = np.zeros(T, dtype=bool)
    for ev in events:
        anomaly_mask[ev['start']:ev['end']] = True

    # Gate > threshold 的告警帧
    alarms = gate_values > threshold
    alarm_frames = np.where(alarms)[0]

    # 每帧级指标
    tp = np.sum(alarms & anomaly_mask)
    fp = np.sum(alarms & ~anomaly_mask)
    fn = np.sum(~alarms & anomaly_mask)
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    print("\n" + "=" * 50)
    print("异常检测评估")
    print("=" * 50)
    print(f"  阈值: mean + {ALARM_THRESHOLD_MULT}σ = {threshold:.4f}")
    print(f"  训练集 Gate: mean={train_gate_stats['mean']:.4f}, "
          f"std={train_gate_stats['std']:.4f}, p95={train_gate_stats['p95']:.4f}")
    print(f"  测试集 Gate: mean={gate_values.mean():.4f}, "
          f"max={gate_values.max():.4f}")
    print(f"  TP={tp}, FP={fp}, FN={fn}")
    print(f"  Precision={precision:.1%}, Recall={recall:.1%}, F1={f1:.1%}")

    # ================================================================
    # 可视化
    # ================================================================
    # 选一个有代表性的通道（accel_x）显示
    demo_ch = 0

    fig, axes = plt.subplots(4, 1, figsize=(16, 12), sharex=True)

    # 面板 1: 原始信号（accel_x）
    ax = axes[0]
    ax.plot(t_sec, test_raw[:, demo_ch], 'b-', alpha=0.5, linewidth=0.5)
    for ev in events:
        s, e = ev['start'] / FS, ev['end'] / FS
        ax.axvspan(s, e, alpha=0.12, color='red' if ev['type'] == 'collision' else
                   'orange' if ev['type'] == 'bearing_wear' else
                   'yellow' if ev['type'] == 'freq_drift' else 'purple')
        ax.text((s + e) / 2, ax.get_ylim()[1] * 0.9, ev['label'],
                ha='center', fontsize=8, bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))
    ax.set_ylabel(channel_labels[demo_ch])
    ax.set_title('机械臂震动 — accel_x 通道（含异常标注）')
    ax.grid(True, alpha=0.3)

    # 面板 2: 所有 6 通道（堆叠显示）
    ax = axes[1]
    offset = 0
    for c in range(min(6, test_raw.shape[1])):
        sig = test_raw[:, c]
        ax.plot(t_sec, sig + offset, linewidth=0.4, alpha=0.7,
                label=channel_labels[c])
        offset -= sig.std() * 4  # 错开显示
    ax.set_ylabel('通道 (错开)')
    ax.set_title('6 通道传感器数据')
    ax.grid(True, alpha=0.3)

    # 面板 3: Gate 信号 + 阈值
    ax = axes[2]
    ax.plot(t_sec, gate_values, 'C1-', linewidth=0.8, label='ResidualGate')
    ax.axhline(y=threshold, color='r', linestyle='--', linewidth=1,
               label=f'阈值 (μ+{ALARM_THRESHOLD_MULT}σ = {threshold:.3f})')
    ax.axhline(y=threshold_p95, color='orange', linestyle=':', linewidth=1,
               label=f'p95 阈值 = {threshold_p95:.3f}')
    # 标注实际告警帧
    if len(alarm_frames) > 0:
        ax.scatter(t_sec[alarm_frames], gate_values[alarm_frames],
                   color='red', s=8, alpha=0.5, label=f'告警 ({len(alarm_frames)} 帧)')
    for ev in events:
        s, e = ev['start'] / FS, ev['end'] / FS
        ax.axvspan(s, e, alpha=0.08, color='red')
    ax.set_ylabel('Gate Value')
    ax.set_title(f'ResidualGate 异常检测 (阈值: μ+{ALARM_THRESHOLD_MULT}σ)')
    ax.legend(fontsize=8, loc='upper right')
    ax.grid(True, alpha=0.3)

    # 面板 4: Loss 曲线 + 告警状态
    ax = axes[3]
    ax.plot(range(1, EPOCHS + 1), history['loss'], 'C0-', alpha=0.7)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('训练 Loss')
    ax.grid(True, alpha=0.3)

    # 在底部叠加告警状态条
    ax2 = ax.twinx()
    ax2.fill_between(t_sec, 0, alarms.astype(float) * 0.3,
                     color='red', alpha=0.3, step='mid', label='告警')
    ax2.set_ylim(0, 1)
    ax2.set_ylabel('告警状态')
    ax2.legend(loc='upper right', fontsize=8)

    fig.tight_layout()
    fig.savefig(save_dir / 'robotic_arm_demo.png', dpi=150, bbox_inches='tight')
    print(f"\n图像已保存至 {save_dir}/robotic_arm_demo.png")

    # ================================================================
    # 额外图：Gate 在训练集 vs 测试集的分布对比
    # ================================================================
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].hist(train_gate_stats['all_values'], bins=50, alpha=0.7,
                 color='C0', label='训练集 (正常)')
    axes[0].axvline(threshold, color='r', linestyle='--', label=f'阈值 {threshold:.3f}')
    axes[0].set_xlabel('Gate Value')
    axes[0].set_ylabel('频次')
    axes[0].set_title('训练集 Gate 分布')
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    # 测试集按是否异常区分
    normal_gate = gate_values[~anomaly_mask]
    anom_gate = gate_values[anomaly_mask]
    axes[1].hist(normal_gate, bins=50, alpha=0.5, color='C0', label='测试集 (正常帧)')
    if len(anom_gate) > 0:
        axes[1].hist(anom_gate, bins=30, alpha=0.5, color='red', label=f'测试集 (异常帧, n={len(anom_gate)})')
    axes[1].axvline(threshold, color='r', linestyle='--', label=f'阈值 {threshold:.3f}')
    axes[1].set_xlabel('Gate Value')
    axes[1].set_ylabel('频次')
    axes[1].set_title('测试集 Gate 分布 (正常 vs 异常)')
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_dir / 'gate_distribution.png', dpi=150, bbox_inches='tight')
    plt.close('all')
    print(f"图像已保存至 {save_dir}/gate_distribution.png")

    return {'precision': precision, 'recall': recall, 'f1': f1,
            'threshold': threshold, 'alarm_frames': len(alarm_frames)}


# =======================================================================
# 5. 主流程
# =======================================================================

def main():
    print(f"设备: {DEVICE}")

    # 1. 生成数据
    train_raw, test_raw, test_events, _, _ = generate_data()

    # 2. 标准化（基于训练数据）
    normalizer = SensorNormalizer(method='zscore')
    normalizer.fit(train_raw)
    train_norm = normalizer.transform(train_raw)
    test_norm = normalizer.transform(test_raw)

    # 3. 训练
    model, history = train_model(train_norm)

    # 4. 在训练集上跑推理（建立 Gate 基线）
    print("\n训练集 Gate 基线统计...")
    train_gates = run_inference(model, train_norm)
    train_gate_stats = {
        'mean': float(train_gates.mean()),
        'std': float(train_gates.std()),
        'p95': float(np.percentile(train_gates, 95)),
        'all_values': train_gates,
    }
    print(f"  训练集 Gate: mean={train_gate_stats['mean']:.4f}, "
          f"std={train_gate_stats['std']:.4f}, p95={train_gate_stats['p95']:.4f}, "
          f"max={train_gates.max():.4f}")

    # 5. 在测试集上推理
    print("\n测试集在线推理...")
    test_gates = run_inference(model, test_norm)
    print(f"  测试集 Gate: mean={test_gates.mean():.4f}, "
          f"max={test_gates.max():.4f}")

    # 6. 评估 + 可视化
    metrics = evaluate_and_plot(
        test_raw, test_norm, test_gates, test_events, history,
        train_gate_stats)

    # 7. 摘要
    print("\n" + "=" * 50)
    print("演示摘要")
    print("=" * 50)
    print(f"  模型参数: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"  训练窗口: {TRAIN_SEC:.0f}s 纯正常数据")
    print(f"  测试窗口: {TEST_SEC:.0f}s (含 4 种异常)")
    print(f"  Gate 阈值: mean + {ALARM_THRESHOLD_MULT}σ = {metrics['threshold']:.4f}")
    print(f"  Precision: {metrics['precision']:.1%}")
    print(f"  Recall:    {metrics['recall']:.1%}")
    print(f"  F1:        {metrics['f1']:.1%}")
    print(f"  告警帧数:  {metrics['alarm_frames']} / {len(test_gates)}")

    # 判断标准：只要 F1 > 50% 就算验证成功
    if metrics['f1'] > 0.5:
        print("\n✅ 验证通过：ResidualGate 在仿真机械臂数据上有效检测异常")
    else:
        print("\n⚠️ F1 低于 50%，可能需要调阈值")


if __name__ == '__main__':
    main()
