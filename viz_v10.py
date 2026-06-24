"""
MiniAtlas V10 — 可视化模块
===========================
让认知动力系统可见。纯终端，零外部依赖。

功能:
  - show_trajectory(traj, tokens) — 单个序列的轨迹可视化
  - compare_inputs(model, sequences) — 多输入对比（轨迹分岔）
  - interactive(model) — 交互模式：你打字，它画轨迹
  - live_dashboard(model) — 实时仪表盘（训练时用）

设计哲学:
  数字没有情感。形状有。把 42 个指标变成一幅你能「看」到的图。
"""

import torch
import torch.nn.functional as F
import numpy as np
import math
import time
import sys
from evaluate_v10 import DynamicalHealthMetrics


# ======================================================================
# 终端绘图基元
# ======================================================================

# Unicode 半方块
_BLOCK = "█"
_HALF_BLOCK = "▓"
_DARK_SHADE = "▒"
_LIGHT_SHADE = "░"
_FULL_BLOCK = "█"

# 线条
_H_LINE = "─"
_V_LINE = "│"
_CORNER_TL = "╭"
_CORNER_TR = "╮"
_CORNER_BL = "╰"
_CORNER_BR = "╯"
_CROSS = "┼"

_ARROWS = ["→", "↗", "↑", "↖", "←", "↙", "↓", "↘"]


def _horizontal_bar(value, width=20, min_val=0, max_val=1, filled="█", empty="░"):
    """绘制水平条。value ∈ [0, 1] 归一化。"""
    clamped = max(0, min(1, (value - min_val) / (max_val - min_val + 1e-8)))
    filled_count = int(clamped * width)
    return filled * filled_count + empty * (width - filled_count)


def _colored(text, r, g, b):
    """ANSI 24-bit 前景色。"""
    return f"\033[38;2;{r};{g};{b}m{text}\033[0m"


def _bold(text):
    return f"\033[1m{text}\033[0m"


def _dim(text):
    return f"\033[2m{text}\033[0m"


def _box(title, lines, width=50):
    """在终端画一个带标题的框。"""
    out = []
    out.append(f"  {_CORNER_TL}{_H_LINE * (width - 2)}{_CORNER_TR}")
    if title:
        # 标题居中
        pad = width - 2 - len(title) - 2
        left = pad // 2
        right = pad - left
        out.append(f"  {_V_LINE}{' ' * left} {_bold(title)} {' ' * right}{_V_LINE}")
        out.append(f"  {_V_LINE}{_H_LINE * (width - 2)}{_V_LINE}")
    for line in lines:
        content = str(line)
        if len(content) > width - 4:
            content = content[:width - 7] + "..."
        out.append(f"  {_V_LINE} {content}{' ' * (width - 4 - len(content))}{_V_LINE}")
    out.append(f"  {_CORNER_BL}{_H_LINE * (width - 2)}{_CORNER_BR}")
    return "\n".join(out)


# ======================================================================
# 轨迹可视化
# ======================================================================

def show_trajectory(traj, tokens=None, title="Trajectory"):
    """可视化单个序列的轨迹。

    三块：
      1. 算子权重演化（K 步横向条图）
      2. PCA 轨迹投影（2D ASCII 散点图）
      3. 关键健康指标

    参数
    ----------
    traj : dict
        模型输出的轨迹字典。
    tokens : list[int] 或 Tensor, 可选
        对应的 token 序列。
    title : str
    """
    states = traj['states']         # [B, L, K+1, dim]
    weights = traj['weights']       # [B, L, K, 3]
    probs = traj['probs']           # [B, L, K, num_sym]
    gates = traj['gates']           # [B, L, K]

    # 取第一个序列
    if states.dim() == 4:
        states = states[0]           # [L, K+1, dim]
        weights = weights[0]
        probs = probs[0]
        gates = gates[0]

    L, Kp1, dim = states.shape
    K = Kp1 - 1

    lines = []
    lines.append(f"  Sequences: {states.shape[0]}, K={K} thinking steps, dim={dim}")
    if tokens is not None:
        if isinstance(tokens, torch.Tensor):
            tokens_str = " ".join(str(t.item()) for t in tokens.flatten())
        else:
            tokens_str = " ".join(str(t) for t in tokens)
        lines.append(f"  Input: {_bold(tokens_str)}")
    lines.append("")

    # ================================================================
    # 1) 算子权重演化 - 每步的水平条
    # ================================================================
    lines.append(_bold("  ═══════════ Operator Competition (per thinking step) ═══════════"))
    lines.append("")

    # 每 token 的平均
    w_avg = weights.mean(dim=0)     # [K, 3]
    lines.append(f"  {'Step':>5s} {'Attractor':>20s} {'Identity':>20s} {'Goal':>20s}")
    lines.append(f"  {'─────':>5s} {'──────────────────':>20s} {'──────────────────':>20s} {'──────────────────':>20s}")

    for k in range(K):
        wa, wi, wg = w_avg[k]
        bar_a = _horizontal_bar(wa, 15, 0, 1, "█", "░")
        bar_i = _horizontal_bar(wi, 15, 0, 1, "█", "░")
        bar_g = _horizontal_bar(wg, 15, 0, 1, "█", "░")
        # 用颜色：吸引子红色调，恒等绿色调，目标蓝色调
        bar_a_c = _colored(bar_a, 220, 80, 80)
        bar_i_c = _colored(bar_i, 80, 200, 80)
        bar_g_c = _colored(bar_g, 80, 140, 220)
        lines.append(f"  {k:5d}  {bar_a_c} {wa:.3f}  {bar_i_c} {wi:.3f}  {bar_g_c} {wg:.3f}")

    # 门的演化
    gate_avg = gates.mean(dim=0)    # [K]
    lines.append("")
    lines.append(f"  {'Step':>5s} {'Residual Gate':>30s}")
    lines.append(f"  {'─────':>5s} {'──────────────────────────────':>30s}")
    for k in range(K):
        g = gate_avg[k].item()
        bar_gate = _horizontal_bar(g, 25, 0, 0.1, "▓", "░")
        lines.append(f"  {k:5d}  {bar_gate} {g:.4f}")

    # ================================================================
    # 2) PCA 轨迹投影 (ASCII 散点图)
    # ================================================================
    lines.append("")
    lines.append(_bold("  ═══════════════════ State Trajectory (PCA) ═══════════════════"))
    lines.append("")

    # 展平所有 [L, K+1] 个状态点
    points = states.reshape(-1, dim).cpu().numpy()   # [L*(K+1), dim]

    # PCA 2D
    center = points.mean(axis=0, keepdims=True)
    centered = points - center
    U, S, Vt = np.linalg.svd(centered, full_matrices=False)
    pcs = centered @ Vt[:2].T     # [N, 2]

    # 映射到字符网格
    grid_width = 45
    grid_height = 16
    x = pcs[:, 0]
    y = pcs[:, 1]

    # 标准化到 [0, 1]
    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()
    x_range = max(x_max - x_min, 1e-8)
    y_range = max(y_max - y_min, 1e-8)

    xi = ((x - x_min) / x_range * (grid_width - 1)).astype(int)
    yi = ((y - y_min) / y_range * (grid_height - 1)).astype(int)

    # 创建网格
    grid = [[' ' for _ in range(grid_width)] for _ in range(grid_height)]

    # 每类 token 不同符号
    token_idx = np.arange(L * (K + 1)) // (K + 1)  # 每个点属于哪个 token
    markers = "①②③④⑤⑥⑦⑧⑨⑩"

    step_idx = np.tile(np.arange(K + 1), L)  # 每个点属于第几步

    for i in range(len(xi)):
        cy = max(0, min(grid_height - 1, grid_height - 1 - yi[i]))
        cx = max(0, min(grid_width - 1, xi[i]))
        t_idx = token_idx[i]
        s_idx = step_idx[i]

        if s_idx == 0:
            # 初始状态
            marker = _colored("●", 255, 200, 50)
        elif s_idx == K:
            # 最终状态
            marker = _colored("◆", 255, 255, 100)
        elif t_idx < len(markers):
            marker = _colored(markers[t_idx], 100 + t_idx * 30, 200 - t_idx * 15, 150)
        else:
            marker = _colored("·", 150, 150, 150)

        if isinstance(grid[cy][cx], str) or grid[cy][cx] in (' ', '·'):
            grid[cy][cx] = marker

    # 画连线（轨迹路径）
    for t in range(L):
        for k in range(K):
            i0 = t * (K + 1) + k
            i1 = t * (K + 1) + k + 1
            # 插值连线
            cx0, cy0 = xi[i0], grid_height - 1 - yi[i0]
            cx1, cy1 = xi[i1], grid_height - 1 - yi[i1]
            cx0 = max(0, min(grid_width - 1, cx0))
            cy0 = max(0, min(grid_height - 1, cy0))
            cx1 = max(0, min(grid_width - 1, cx1))
            cy1 = max(0, min(grid_height - 1, cy1))
            # 简单 Bresenham
            steps = max(abs(cx1 - cx0), abs(cy1 - cy0), 1)
            for s in range(1, steps):
                sx = int(cx0 + (cx1 - cx0) * s / steps)
                sy = int(cy0 + (cy1 - cy0) * s / steps)
                if 0 <= sy < grid_height and 0 <= sx < grid_width:
                    if isinstance(grid[sy][sx], str) and grid[sy][sx] == ' ':
                        grid[sy][sx] = _colored("·", 100, 100, 100)

    # 打印网格
    for row in grid:
        lines.append("  " + "".join(row))

    # 图例
    lines.append("")
    legend_parts = []
    for t in range(min(L, len(markers))):
        legend_parts.append(f"{markers[t]} token-{t}")
    lines.append(f"  {'   '.join(legend_parts)}")
    lines.append(f"  {_colored('●', 255, 200, 50)} init  {_colored('◆', 255, 255, 100)} final")
    lines.append(f"  {_dim('explained var:')} PC1={S[0]/S.sum():.1%}  PC2={S[1]/S.sum():.1%}  total={(S[0]+S[1])/S.sum():.1%}")

    # ================================================================
    # 3) 关键指标
    # ================================================================
    lines.append("")
    lines.append(_bold("  ═══════════════════ Dynamical Health ═══════════════════"))
    lines.append("")

    # 重新计算健康指标（单序列版）
    single_traj = {
        'states': states.unsqueeze(0),    # [1, L, K+1, dim]
        'probs': traj['probs'][0:1] if traj['probs'].dim() == 4 else probs.unsqueeze(0),
        'weights': traj['weights'][0:1] if traj['weights'].dim() == 4 else weights.unsqueeze(0),
        'gates': traj['gates'][0:1] if traj['gates'].dim() == 4 else gates.unsqueeze(0),
        'identity_0': traj['identity_0'][0:1],
    }
    try:
        health = DynamicalHealthMetrics.compute(single_traj)
        div_val = health['traj_diversity']
        metric_lines = [
            f"  轨迹多样性: {_bold(f'{div_val:.3f}')}  "
            f"(1 = 全部分化)",
            f"  弧长: {health['arc_length']:.2f}  "
            f"加速度: {health['acceleration']:.3f}",
            f"  思考深度: {health['thinking_depth']:.3f}  "
            f"有效维度: {health['effective_dim_90pct']:.0f}/{dim}",
            f"  活跃符号: {health['sym_active']:.0f}/{probs.shape[-1]}  "
            f"符号熵: {health['sym_entropy']:.3f}",
            f"  Lyapunov违反: {health['lyapunov_violation']:.1f}%  "
            f"门控均值: {health['gate_mean']:.4f}",
        ]
        lines.extend(metric_lines)
    except Exception:
        pass

    # 输出
    print("\n" + "=" * 60)
    print(f"  {_bold(title)}")
    print("=" * 60)
    print("\n".join(lines))
    print("=" * 60)
    print()


def _get_pca_2d(states, n=300):
    """PCA 降维到 2D。"""
    points = states.reshape(-1, states.shape[-1]).cpu().numpy()
    if len(points) > n:
        idx = np.random.choice(len(points), n, replace=False)
        points = points[idx]
    center = points.mean(axis=0, keepdims=True)
    centered = points - center
    U, S, Vt = np.linalg.svd(centered, full_matrices=False)
    return centered @ Vt[:2].T, S


# ======================================================================
# 多输入对比
# ======================================================================

def compare_inputs(model, sequences, title="Input Comparison"):
    """并排显示不同输入序列的轨迹 PCA。

    参数
    ----------
    model : AtlasV10
    sequences : list[list[int]]
        多个输入序列，每个是一个整数列表。
    title : str
    """
    device = next(model.parameters()).device
    V = model.vocab_size

    print("\n" + "=" * 60)
    print(f"  {_bold(title)}")
    print("=" * 60)

    # 轨迹对比：所有序列的 PCA 叠在一张图上
    all_states = []
    all_labels = []
    all_colors = []

    palette = [
        (255, 80, 80),    # 红
        (80, 200, 80),    # 绿
        (80, 140, 255),   # 蓝
        (255, 200, 50),   # 黄
        (200, 100, 200),  # 紫
        (255, 140, 50),   # 橙
        (80, 220, 220),   # 青
        (200, 120, 80),   # 棕
    ]

    for idx, seq in enumerate(sequences):
        tokens = torch.tensor([seq], device=device)
        with torch.no_grad():
            logits, traj = model(tokens, store_full_traj=True)

        states = traj['states'][0]  # [L, K+1, dim]
        all_states.append(states)
        label = " ".join(str(s) for s in seq)
        all_labels.append(f"seq{idx+1}=({label})")
        all_colors.append(palette[idx % len(palette)])

        # 单条轨迹指标
        try:
            single_traj = {
                k: v[0:1] if isinstance(v, torch.Tensor) and v.dim() >= 2 else v
                for k, v in traj.items() if isinstance(v, torch.Tensor)
            }
            health = DynamicalHealthMetrics.compute(single_traj)
            print(f"\n  {_colored('▌', *all_colors[idx])} {_bold(all_labels[idx])}")
            print(f"      diversity={health['traj_diversity']:.3f}  "
                  f"arc={health['arc_length']:.2f}  "
                  f"depth={health['thinking_depth']:.3f}  "
                  f"w_a={health['w_a']:.2f} w_i={health['w_i']:.2f} w_g={health['w_g']:.2f}")
        except Exception:
            pass

    # 联合 PCA → 2D 叠加
    print(f"\n  {_bold('Trajectory PCA Overlay')}")
    print(f"  {'─' * 50}")

    all_stacked = torch.cat([s.reshape(-1, s.shape[-1]) for s in all_states], dim=0)
    points_np = all_stacked.cpu().numpy()
    center = points_np.mean(axis=0, keepdims=True)
    centered = points_np - center
    U, S, Vt = np.linalg.svd(centered, full_matrices=False)

    grid_w, grid_h = 50, 18
    # 用分层绘制：背景层（轨迹点）→ 前景层（标注）
    grid = [[' ' for _ in range(grid_w)] for _ in range(grid_h)]

    offset = 0
    for idx, states in enumerate(all_states):
        pts = states.reshape(-1, states.shape[-1]).cpu().numpy()
        pcs = (pts - center) @ Vt[:2].T
        x, y = pcs[:, 0], pcs[:, 1]
        xr = max(x.max() - x.min(), 1e-8)
        yr = max(y.max() - y.min(), 1e-8)
        xi = ((x - x.min()) / xr * (grid_w - 1)).astype(int)
        yi = ((y - y.min()) / yr * (grid_h - 1)).astype(int)

        L = states.shape[0]
        Kp1 = states.shape[1]
        for i in range(len(xi)):
            cy = max(0, min(grid_h - 1, grid_h - 1 - yi[i]))
            cx = max(0, min(grid_w - 1, xi[i]))
            s_idx = i % Kp1
            if s_idx == 0:
                mark = _colored("●", *all_colors[idx])
            elif s_idx == Kp1 - 1:
                mark = _colored("◆", *all_colors[idx])
            else:
                mark = _colored("·", *all_colors[idx])
            if isinstance(grid[cy][cx], str) and grid[cy][cx] == ' ':
                grid[cy][cx] = mark

        offset += len(pts)

    for row in grid:
        print("  " + "".join(row))

    print(f"  {_dim('explained var:')} PC1={S[0]/S.sum():.1%}  PC2={S[1]/S.sum():.1%}")
    print()


# ======================================================================
# 交互模式
# ======================================================================

def interactive(model):
    """交互模式：你输入序列，它显示轨迹。

    输入格式: "3 1 7 4" 或 "3,1,7,4"
    特殊命令:
      /health — 显示全局健康指标
      /compare 3 1 7 4; 1 2 3 4 — 比较多个序列
      /help — 帮助
      /quit — 退出
    """
    import sys
    import select

    device = next(model.parameters()).device
    V = model.vocab_size

    print()
    print("╔" + "═" * 58 + "╗")
    print(f"║  {_bold('MiniAtlas V10 — Interactive Explorer')}           ║")
    print(f"║  {'Type a sequence like: 3 1 7 4':>55s}  ║")
    print(f"║  {'Commands: /health /compare /help /quit':>55s}  ║")
    print("╚" + "═" * 58 + "╝")
    print()

    while True:
        try:
            raw = input(f"  {_colored('▸', 100, 200, 100)} ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  bye")
            break

        if not raw:
            continue

        if raw == "/quit":
            print("  bye")
            break

        if raw == "/help":
            print(_box("Help", [
                "输入一个序列，如: 3 1 7 4",
                "  /health       - 全局健康指标",
                "  /compare a; b - 比较多个序列",
                "  /quit         - 退出",
            ]))
            continue

        if raw == "/health":
            print(_bold("  Global Dynamical Health"))
            print("  " + "─" * 50)
            from evaluate_v10 import EvaluationSuite
            suite = EvaluationSuite(model, device)
            health, _ = suite.evaluate_dynamical_health(num_batches=2)
            grouped = DynamicalHealthMetrics.summary(health)
            for group, metrics in grouped.items():
                line = f"  [{group}] "
                items = []
                for k, v in metrics.items():
                    if isinstance(v, float):
                        items.append(f"{k}={v:.4f}")
                    else:
                        items.append(f"{k}={v}")
                print(line + ", ".join(items))
            continue

        if raw.startswith("/compare"):
            # /compare 3 1 7 4; 1 2 3 4; 7 5 3 1
            parts = raw[len("/compare"):].strip()
            seq_strs = [s.strip() for s in parts.split(";")]
            sequences = []
            for s in seq_strs:
                try:
                    seq = [int(x) for x in s.replace(",", " ").split()]
                    if all(0 <= x < V for x in seq):
                        sequences.append(seq)
                except ValueError:
                    pass

            if len(sequences) >= 2:
                compare_inputs(model, sequences)
            else:
                print(f"  {_colored('✗', 255, 80, 80)} 需要至少 2 个有效序列，用 ; 分隔")
            continue

        # 默认：解析序列
        try:
            seq = [int(x) for x in raw.replace(",", " ").split()]
        except ValueError:
            print(f"  {_colored('✗', 255, 80, 80)} 无法解析，用空格分隔数字")
            continue

        if not seq:
            continue

        # 检查范围
        if any(x < 0 or x >= V for x in seq):
            print(f"  {_colored('✗', 255, 80, 80)} token 范围 0-{V-1}")
            continue

        # 前向
        tokens = torch.tensor([seq], device=device)
        with torch.no_grad():
            logits, traj = model(tokens, store_full_traj=True)

        # 目标：预测自身（copy）
        pred = logits.argmax(dim=-1)[0]
        correct = (pred == tokens[0]).float().mean().item()

        # 可视化
        show_trajectory(traj, tokens=seq, title=f"Input: {seq}  (acc={correct:.0%})")
        print()


# ======================================================================
# 实时仪表盘（训练时用）
# ======================================================================

def live_dashboard(model, step, metrics):
    """训练过程中打印精简仪表盘。

    用法: 在每个训练步调用。
    """
    # 只在特定步打印的完整仪表盘
    parts = [
        f"[{step:5d}]",
        f"acc={metrics.get('accuracy',0):.3f}",
        f"div={metrics.get('diverse',0):.3f}",
        f"rich={metrics.get('rich',0):.3f}",
        f"smt={metrics.get('smooth',0):.3f}",
        f"task={metrics.get('task',0):.3f}",
    ]

    # 关键健康指标（如果有）
    for k in ['traj_diversity', 'arc_length', 'thinking_depth', 'lyapunov_violation']:
        if k in metrics:
            v = metrics[k]
            if k == 'lyapunov_violation':
                parts.append(f"lyap={v:.0f}%")
            else:
                parts.append(f"{k[:3]}={v:.3f}")

    # 算子权重
    if 'w_a' in metrics:
        parts.append(f"w={metrics['w_a']:.2f}/{metrics['w_i']:.2f}/{metrics['w_g']:.2f}")

    # 符号活跃数
    if 'sym_active' in metrics:
        parts.append(f"sym={metrics['sym_active']:.0f}")

    print("  ".join(parts))


# ======================================================================
# 快速演示
# ======================================================================

def demo(model):
    """不需要输入的自动演示。"""
    device = next(model.parameters()).device
    V = model.vocab_size

    print()
    print(_bold("MiniAtlas V10 — 自动演示"))
    print("=" * 60)

    # 生成几个随机序列
    for demo_idx in range(3):
        L = np.random.randint(4, 7)
        seq = torch.randint(0, V, (1, L), device=device)
        with torch.no_grad():
            logits, traj = model(seq, store_full_traj=True)

        pred = logits.argmax(dim=-1)[0]
        correct = (pred == seq[0]).float().mean().item()
        seq_str = " ".join(str(s.item()) for s in seq[0])

        show_trajectory(traj, tokens=seq_str,
                        title=f"Demo {demo_idx+1}: [{seq_str}]  (acc={correct:.0%})")

    # 多输入对比
    print("=" * 60)
    print(_bold("  Trajectory Comparison: different inputs → different trajectories?"))
    print("=" * 60)
    seqs = [[3, 1, 7, 4], [1, 3, 4, 7], [7, 4, 1, 3], [0, 0, 0, 0]]
    compare_inputs(model, seqs, title="Comparing 4 Inputs")


# ======================================================================
# 入口
# ======================================================================

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='MiniAtlas V10 — 可视化')
    parser.add_argument('--dim', type=int, default=128, help='状态维度')
    parser.add_argument('--vocab-size', type=int, default=8)
    parser.add_argument('--num-symbols', type=int, default=16)
    parser.add_argument('--K', type=int, default=8)
    parser.add_argument('--load', type=str, default=None, help='checkpoint 路径')
    parser.add_argument('--demo', action='store_true', help='自动演示模式')
    parser.add_argument('--seq', type=str, default=None,
                        help='单次可视化序列，如 "3 1 7 4"')
    parser.add_argument('--compare', type=str, default=None,
                        help='比较多个序列，如 "3 1 7 4; 1 2 3 4"')

    args = parser.parse_args()

    from MiniAtlasV10 import AtlasV10

    model = AtlasV10(
        dim=args.dim,
        vocab_size=args.vocab_size,
        num_symbols=args.num_symbols,
        K=args.K,
    )

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    model.eval()

    if args.load:
        # TODO: checkpoint 加载
        print("Checkpoint 加载尚未实现，使用随机初始化")

    if args.demo:
        demo(model)

    elif args.seq:
        seq = [int(x) for x in args.seq.replace(",", " ").split()]
        tokens = torch.tensor([seq], device=device)
        with torch.no_grad():
            logits, traj = model(tokens, store_full_traj=True)
        pred = logits.argmax(dim=-1)[0]
        correct = (pred == tokens[0]).float().mean().item()
        show_trajectory(traj, tokens=seq, title=f"Input: {seq}  (acc={correct:.0%})")

    elif args.compare:
        parts = [s.strip() for s in args.compare.split(";")]
        sequences = [[int(x) for x in p.replace(",", " ").split()] for p in parts]
        compare_inputs(model, sequences)

    else:
        # 默认：交互模式
        interactive(model)
