"""
MiniAtlas V10 — 纯状态机认知动力系统（连续信号版）

基于原始 AtlasV10 的连续传感器适配（2026-06-23）：
  - Embedding → Linear：传感器连续值投影到状态空间
  - Readout → Predict：连续读出 + MSE 预测误差
  - Loss 重组：去掉 L_diverse（MSE 梯度提供隐式多样性）和 L_task
  - SelfState 去跨 Batch：identity 仅由单序列 EMA 更新

核心原则：
  1. Atlas 是状态机，不是层堆叠
  2. 输出不是终点，只是对持续演化 state 的采样
  3. 所有"模块"都是 state update operator
  4. State 是多个动力算子共同作用的连续演化对象
  5. 轨迹的几何形状 = intelligence

V9 → V10 关键变化（原始）：
  - 移除 WorldModel + 自洽性 loss
  - 移除 ELBO（重建 + 稀疏化）
  - 新增 L_diverse（对比轨迹多样性，主要学习信号）
  - 新增 L_rich（轨迹弧长，禁止静止）
  - 新增 L_smooth（加速度正则化，禁止混乱）
  - 算子简化为 4 个：Attractor / Identity / Goal / ResidualGate
  - 状态在序列内跨 token 持续演化
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# =======================================================================
# 几何基元
# =======================================================================

class MobiusHilbertSpace(nn.Module):
    """可变曲率 Poincaré 球（替代 RPⁿ 投影）。

    核心运算：
      - exp_map(s, delta, R)：从 s 沿 delta 方向走一步（指数映射）
      - mobius_add(x, y, R)：莫比乌斯加法
      - project_poincare(x, R)：软钳制到半径为 R 的球内
      - curvature(Rp)：从参数 Rₚ 计算曲率 c
    所有运算都支持 per-sample 曲率（R 为 [B, 1] 或标量）。

    当 R=1 时退化为标准单位庞加莱球，运算公式与文献一致。
    """

    # ---- 单位球（R=1）核心运算 ----

    def _mobius_add_1(self, x, y):
        """Möbius addition on unit Poincaré ball (R=1)."""
        x2 = (x * x).sum(dim=-1, keepdim=True)
        y2 = (y * y).sum(dim=-1, keepdim=True)
        xy = (x * y).sum(dim=-1, keepdim=True)
        num = (1 + 2*xy + y2) * x + (1 - x2) * y
        den = 1 + 2*xy + x2*y2
        return num / den.clamp(min=1e-8)

    def _exp_map_1(self, x, v):
        """Exponential map on unit Poincaré ball (R=1).

        exp_x(v) = x ⊕ (tanh(||v||/(1-||x||²)) · v/||v||)
        对 ||v||≈0 用一阶泰勒近似避免除零。
        """
        x2 = (x * x).sum(dim=-1, keepdim=True)
        norm_v = v.norm(dim=-1, keepdim=True)
        # 安全处理：||v||→0 时取极限
        mask = norm_v < 1e-8
        safe_norm = torch.where(mask, torch.ones_like(norm_v), norm_v)
        step_scale = torch.where(mask, torch.ones_like(safe_norm),
                                 torch.tanh(norm_v / (1 - x2 + 1e-8)) / safe_norm)
        step = v * step_scale
        return self._mobius_add_1(x, step)

    # ---- 可变半径通用运算（通过缩放到单位球实现）----

    def mobius_add(self, x, y, R):
        """Möbius addition on Poincaré ball of radius R.

        通过缩放实现：x ⊕_R y = R·((x/R) ⊕₁ (y/R))
        R: [B, 1] (2D, 已含 batch dim) 或标量 (0D)
        """
        if isinstance(R, torch.Tensor) and R.dim() == 1:
            R = R.unsqueeze(-1)  # [B] → [B, 1]
        return R * self._mobius_add_1(x / R, y / R)

    def exp_map(self, x, v, R):
        """Exponential map on Poincaré ball of radius R.

        exp_x^R(v) = R · exp_{x/R}¹(v/R)
        R: [B, 1] (2D) 或标量 (0D)
        """
        if isinstance(R, torch.Tensor) and R.dim() == 1:
            R = R.unsqueeze(-1)
        return R * self._exp_map_1(x / R, v / R)

    def project_poincare(self, x, R, eps=1e-6):
        """Soft clamping to ball of radius R. 梯度处处连续。"""
        if isinstance(R, torch.Tensor) and R.dim() == 1:
            R = R.unsqueeze(-1)
        norm = x.norm(dim=-1, keepdim=True)
        scale = torch.where(norm >= R - eps, (R - eps) / norm, torch.ones_like(norm))
        return x * scale

    def conformal_factor(self, x, R):
        """λ_x^R = 2R²/(R² - ||x||²). 度量缩放因子。"""
        if isinstance(R, torch.Tensor) and R.dim() == 1:
            R = R.unsqueeze(-1)
        x2 = (x * x).sum(dim=-1, keepdim=True)
        return 2 * R**2 / (R**2 - x2 + 1e-8)

    def distance(self, x, y, R=1.0):
        """测地距离：d(x,y) = R · artanh(||-x ⊕_R y||/R)."""
        if isinstance(R, torch.Tensor) and R.dim() == 1:
            R = R.unsqueeze(-1)
        neg_x = -x
        mob = self.mobius_add(neg_x, y, R)
        d = mob.norm(dim=-1)
        return R * torch.artanh((d / R).clamp(max=1 - 1e-7))

    # ---- 旧接口（RPⁿ 兼容，仅用于过渡加载 checkpoint）----

    def project(self, x, radius=None):
        """原 RPⁿ 归一化 + 对径点等价。仅用于 checkpoint 兼容，新代码勿用。"""
        x = F.normalize(x, dim=-1, eps=1e-8)
        sign = torch.sign(x[..., 0:1])
        sign = sign.masked_fill(sign == 0, 1.0)
        x = x * sign
        if radius is not None:
            x = x * radius.unsqueeze(-1)
        return x

    def cos_sim(self, x, y):
        """对径等价的余弦相似度（绝对值）。"""
        return (F.normalize(x, dim=-1) * F.normalize(y, dim=-1)).sum(dim=-1).abs()


# =======================================================================
# Neuromodulator — 算子竞争控制器
# =======================================================================

class Neuromodulator(nn.Module):
    """状态依赖的竞争控制信号：产生 3 路 logits，softmax → 算子权重。

    当 param_dim > 0 时，接收 state_param 作为条件输入，使算子竞争受 ρ 调制。
    """
    def __init__(self, dim, hidden=16, param_dim=0):
        super().__init__()
        input_dim = dim + param_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 3),
        )

    def forward(self, s, state_param=None):
        if state_param is not None:
            s = torch.cat([s, state_param], dim=-1)
        return self.net(s)   # [B, 3]


# =======================================================================
# 状态演化算子
# =======================================================================

class AttractorOperator(nn.Module):
    """吸引子算子：符号基向量 + 软分配拉力 + 重建。

    支持 state_radius 条件化（v5+）：
      - sym_offset: 可学习的符号偏移基，state_radius 控制偏移幅度
      - 温度调制：state_radius 控制软分配熵
      两者结合使吸引子固定点随 ρ 移动，重塑内部流形。
    """
    def __init__(self, dim, num_symbols=32, temp_init=1.0, has_radius_cond=False):
        super().__init__()
        self.num_symbols = num_symbols
        self.has_radius_cond = has_radius_cond
        self.symbols = nn.Parameter(torch.randn(num_symbols, dim) * 0.1)
        self.log_temp = nn.Parameter(torch.tensor(temp_init).log())
        self.decoder = nn.Linear(dim, dim)

        if has_radius_cond:
            # ★ 符号偏移基：state_radius 沿此方向搬动每个符号
            #    ρ 变化 → state_radius 变化 → 符号基被线性平移 → 吸引子固定点移动
            #    不受 RPⁿ 归一化影响（符号在 softmax 之前被修改，不是状态向量本身）
            self.sym_offset = nn.Parameter(torch.randn(num_symbols, dim) * 0.001)

    def forward(self, s, state_radius=None):
        temp = self.log_temp.exp().clamp(min=0.1, max=10.0)

        # ★ 温度调制：state_radius 控制软分配熵
        if state_radius is not None and self.has_radius_cond:
            temp = temp * (1.0 + 0.5 * state_radius)
            temp = temp.clamp(min=0.1, max=10.0)

        # ★ 符号偏移：state_radius 搬动符号基位置
        symbols = self.symbols.unsqueeze(0)  # [1, num_sym, dim]
        if state_radius is not None and self.has_radius_cond:
            # state_radius: [B, 1] → [B, 1, 1] for broadcasting
            shift = state_radius.unsqueeze(-1) * self.sym_offset.unsqueeze(0)
            symbols = symbols + shift  # [B, num_sym, dim]

        logits = s.unsqueeze(1) * symbols
        logits = logits.sum(dim=-1)                          # [B, num_sym]
        probs = F.softmax(logits / temp, dim=-1)             # [B, num_sym]

        # 拉力：每个符号按分配比例拉动，除 num_symbols 保持幅值可比
        delta = probs.unsqueeze(-1) * torch.tanh(
            symbols - s.unsqueeze(1)                         # [B, num_sym, dim]
        )
        delta = delta.sum(dim=1) / self.num_symbols           # [B, dim]

        # 重建（用于残差门）
        symbol_rep = (probs.unsqueeze(-1) * symbols).sum(dim=1)  # [B, dim]
        s_recon = self.decoder(symbol_rep)                       # [B, dim]

        return delta, s_recon, probs


class IdentityOperator(nn.Module):
    """朝向持久自我的引力。无参数，恒为 identity - s。"""
    def forward(self, s, identity):
        return identity - s


class GoalOperator(nn.Module):
    """偏好驱动的方向拉力。"""
    def __init__(self, dim):
        super().__init__()
        self.Wp = nn.Linear(dim, dim, bias=False)
        self.Wg = nn.Linear(dim, dim)

    def forward(self, identity, s):
        preference = self.Wp(identity)
        return self.Wg(preference - s)


class ResidualGate(nn.Module):
    """残差门：w = w0 + range × tanh(MLP(s, [state_param]))。

    单门控替代 V9 的 sym_gate + wm_gate。
    w0 是固定 float（不可学习），永不归零。
    当 param_dim > 0 时，接收 state_param 使残差修正受 ρ 调制。
    """
    def __init__(self, dim, w0=0.05, w_range=0.04, hidden=16, param_dim=0):
        super().__init__()
        self.w0 = w0
        self.w_range = w_range
        input_dim = dim + param_dim
        self.gate = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, s, state_param=None):
        if state_param is not None:
            s = torch.cat([s, state_param], dim=-1)
        delta = self.w_range * torch.tanh(self.gate(s))   # [B, 1], ∈ [-range, +range]
        w = self.w0 + delta.squeeze(-1)                     # [B], ∈ [w0-range, w0+range]
        return w


# =======================================================================
# 主模块：AtlasV10 — 纯状态机（连续信号版）
# =======================================================================

class AtlasV10(nn.Module):
    """MiniAtlas V10 — 纯状态机认知动力系统（连续信号版）。

    输入为连续传感器值（如 6 维力/力矩），输出为预测值。
    State 在前向中跨时间步持续演化，所有算子共同作用其上。

    参数
    ----------
    dim : int
        认知状态维度。
    sensor_dim : int
        传感器输入维度。
    pred_dim : int
        预测输出维度（通常 = sensor_dim 或部分维度的预测）。
    num_symbols : int
        吸引子/符号基向量数量。
    K : int
        每个时间步的思考步数。
    temp_init : float
        符号软分配的初始温度。
    """
    def __init__(self, dim=128, sensor_dim=6, pred_dim=6, num_symbols=16, K=8, temp_init=1.0,
                 rho_dim=0, window_size=16, param_dim=0):
        """参数
        ----------
        rho_dim : int
            >0 时添加 rho_predictor（ρ 预测头）。
            rho_dim 是待预测的动力学参数维度（通常=1，即 ρ）。
            设为 0 禁用（兼容旧有 checkpoint）。
        param_dim : int
            >0 时启用双状态架构（state_angle + state_param）。
            state_param 脱离 RP^n 归一化，直接编码系统拓扑参数（如 ρ）。
            >0 时 rho_predictor 改为从 state_param 解码（Linear 单层）。
            =0 且 rho_dim>0 时回退到旧版窗口统计量预测。
        """
        super().__init__()
        self.dim = dim
        self.sensor_dim = sensor_dim
        self.pred_dim = pred_dim
        self.K = K
        self.rho_dim = rho_dim
        self.window_size = window_size
        self.param_dim = param_dim

        # 连续传感器输入投影（替代 Embedding lookup）
        self.sensor_proj = nn.Linear(sensor_dim, dim)

        # RP^n 几何
        self.mobius = MobiusHilbertSpace()

        # 算子
        # ★ param_dim > 0 时，neuromodulator 和 residual_gate 接收 state_param 条件化
        self.neuromodulator = Neuromodulator(dim, param_dim=param_dim)
        self.attractor = AttractorOperator(dim, num_symbols, temp_init,
                                            has_radius_cond=(param_dim > 0))
        self.identity_op = IdentityOperator()
        self.goal_op = GoalOperator(dim)
        self.residual_gate = ResidualGate(dim, param_dim=param_dim)

        # 预测读出器（纯 state 读入，无额外的非归一化幅值通道）
        self.predict = nn.Linear(dim, pred_dim)

        # ★ state_param 编码器（从传感器输入更新系统参数维度）
        if param_dim > 0:
            self.param_encoder = nn.Sequential(
                nn.Linear(sensor_dim + param_dim, 16),
                nn.ReLU(),
                nn.Linear(16, param_dim),
            )

            # ★ ★ 曲率网络：state_param → 庞加莱球半径 R
            #     R = 1 + 0.5 × Tanh(MLP(state_param)) ∈ (0.5, 1.5)
            #     当 R=1 时退化为标准单位庞加莱球（c=-1）
            self.curvature_net = nn.Sequential(
                nn.Linear(param_dim, 8),
                nn.ReLU(),
                nn.Linear(8, 1),
                nn.Tanh(),
            )
            nn.init.zeros_(self.curvature_net[2].weight)
            nn.init.zeros_(self.curvature_net[2].bias)

        # ★ 双流：ρ 预测器（解码器）
        if rho_dim > 0:
            if param_dim > 0:
                # 新架构：直接从 state_param 解码（曲率信息已编码在 state 自身）
                self.rho_predictor = nn.Linear(param_dim, rho_dim)
            else:
                # 旧架构：窗口统计量 [state, window_mean, window_std] → ρ
                self.rho_predictor = nn.Sequential(
                    nn.Linear(dim + 2, 16),
                    nn.ReLU(),
                    nn.Linear(16, rho_dim),
                )
        else:
            self.rho_predictor = None

        # softmax 竞争温度（学习参数）
        self.log_tau = nn.Parameter(torch.tensor(0.0))

    @property
    def tau(self):
        return self.log_tau.exp().clamp(min=0.1, max=10.0)

    def forward(self, x, K=None, store_full_traj=True):
        """处理连续传感器序列。

        参数
        ----------
        x : [B, L, sensor_dim]
            连续传感器输入序列。
        K : int, 可选
            每个时间步的思考步数（默认 self.K）。
        store_full_traj : bool
            是否存储完整轨迹（训练必需 True）。

        返回
        -------
        predictions : [B, L, pred_dim]
            每步的预测值（通常预测下一时间步）。
        traj : dict 或 None
            轨迹字典。包含：
              - states:  [B, L, K+1, dim]  完整状态演化
              - probs:   [B, L, K, num_sym] 符号分配概率
              - gates:   [B, L, K]          残差门值
              - weights: [B, L, K, 3]       softmax 竞争权重
              - nm_logits: [B, L, K, 3]     原始神经调制 logits
              - identity_0: [B, dim]        初始自我锚点（用于 Lyapunov）
        """
        B, L = x.shape[0], x.shape[1]
        device = x.device
        k = K or self.K

        # 1) 初始化状态（每序列归零，跨时间步持续演化）
        state = torch.zeros(B, self.dim, device=device)

        # ★ 滑动窗口缓冲：状态能量的局部统计量（均值 + 标准差）
        energy_buffer = torch.zeros(B, self.window_size, device=device)
        buffer_idx = 0

        # ★ 系统参数状态 + 曲率半径
        if self.param_dim > 0:
            state_param = torch.zeros(B, self.param_dim, device=device)
            param_list = []
            # 庞加莱球半径 R，初始化为 1.0（标准双曲）
            R = torch.ones(B, 1, device=device)
            R_list = []

        # 2) 持久自我（单序列内 EMA，从零开始 —— 无跨 Batch 污染）
        identity = torch.zeros(B, self.dim, device=device)
        identity_0 = identity.clone()                           # 锚点

        # 3) 轨迹收集
        predictions_list = []
        states_list = []
        probs_list = []
        gates_list = []
        weights_list = []
        nm_logits_list = []
        recon_residuals_list = []
        energy_list = []           # ★ 归一化前能量
        rho_list = []              # ★ ρ 预测

        for t in range(L):
            # --- 连续传感器输入投影（替代 Embedding lookup）---
            perturb = self.sensor_proj(x[:, t, :])  # [B, dim]

            # ★ state_param 更新：从传感器输入融合系统参数
            if self.param_dim > 0:
                state_param = self.param_encoder(
                    torch.cat([state_param, x[:, t, :]], dim=-1))
                state_param = torch.tanh(state_param)  # bounded in (-1, 1)
                param_list.append(state_param)

                # ★ ★ 曲率更新：state_param → 庞加莱球半径 R ∈ (0.5, 1.5)
                R = 1.0 + 0.5 * self.curvature_net(state_param)
                R = R.clamp(min=0.3)  # 数值安全下限
                R_list.append(R.squeeze(-1))  # [B]

            # ★ 用 exp_map 注入传感器扰动（替代欧氏加法 + 归一化）
            #    将 perturb 视为 state 处切向量，沿测地线移动
            if self.param_dim > 0:
                state = self.mobius.exp_map(state, perturb, R)
            else:
                # 无 param_dim 时回退到欧氏加法 + 球面归一化（兼容旧 checkpoint）
                state = state + perturb
                state = self.mobius.project(state)

            # ★ 窗口统计量（仅用于无 rho_predictor 回退，特征提取不参与梯度）
            energy_scalar = state.norm(dim=-1, keepdim=True)  # [B, 1]
            with torch.no_grad():
                energy_buffer[:, buffer_idx % self.window_size] = energy_scalar.squeeze(-1)
                buffer_idx += 1
                n_valid = min(buffer_idx, self.window_size)
                window_data = energy_buffer[:, :n_valid]
                window_mean = window_data.mean(dim=-1, keepdim=True)
                window_std = window_data.std(dim=-1, keepdim=True, unbiased=False)

            # 安全钳制到球内
            if self.param_dim > 0:
                state = self.mobius.project_poincare(state, R)

            # --- K 步思考循环（Poincaré 动力学）---
            token_states = [state.clone()]
            token_probs = []
            token_gates = []
            token_weights = []
            token_nm = []
            token_recon_norms = []

            for step in range(k):
                # state_param 条件
                cond = state_param if self.param_dim > 0 else None

                # 神经调制（算子竞争）
                nm = self.neuromodulator(state, cond)          # [B, 3]
                weights = F.softmax(nm / self.tau, dim=-1)    # [B, 3]
                w_a, w_i, w_g = weights.unbind(-1)

                # 算子输出（Attractor 不再接收 state_radius）
                delta_attr, recon, probs = self.attractor(state)
                recon_norm = (recon - state).norm(dim=-1)
                token_recon_norms.append(recon_norm)
                delta_ident = self.identity_op(state, identity)
                delta_goal = self.goal_op(identity, state)

                # 残差门
                gate = self.residual_gate(state, cond)

                # ★ ★ 统一状态更新（Poincaré 指数映射替代欧氏加法）
                #    将各算子的 delta 视为 state 处切向量
                delta_total = (
                    w_a.unsqueeze(-1) * delta_attr
                    + w_i.unsqueeze(-1) * delta_ident
                    + w_g.unsqueeze(-1) * delta_goal
                    + gate.unsqueeze(-1) * (recon - state)
                )
                # exp_map：切向量 → 流形上一点（自然保持 Poincaré 球约束）
                if self.param_dim > 0:
                    state = self.mobius.exp_map(state, delta_total, R)
                    state = self.mobius.project_poincare(state, R)
                else:
                    state = state + delta_total
                    state = self.mobius.project(state)

                # 局部自我更新（慢 EMA）
                identity = 0.995 * identity + 0.005 * state.detach()

                # 收集
                token_states.append(state.clone())
                token_probs.append(probs)
                token_gates.append(gate)
                token_weights.append(weights)
                token_nm.append(nm)

            # --- 预测读出 ---
            pred_t = self.predict(state)
            predictions_list.append(pred_t)

            # ★ 双流：ρ 预测
            energy_list.append(energy_scalar)
            if self.rho_predictor is not None:
                if self.param_dim > 0:
                    rho_pred = self.rho_predictor(state_param)
                else:
                    rho_pred = self.rho_predictor(
                        torch.cat([state, window_mean, window_std], dim=-1))
                rho_list.append(rho_pred)

            # 打包
            states_list.append(torch.stack(token_states, dim=1))
            probs_list.append(torch.stack(token_probs, dim=1))
            gates_list.append(torch.stack(token_gates, dim=1))
            weights_list.append(torch.stack(token_weights, dim=1))
            nm_logits_list.append(torch.stack(token_nm, dim=1))
            recon_residuals_list.append(torch.stack(token_recon_norms, dim=1))

        predictions = torch.stack(predictions_list, dim=1)

        if not store_full_traj:
            return predictions, None

        traj = {
            'states': torch.stack(states_list, dim=1),
            'probs': torch.stack(probs_list, dim=1),
            'gates': torch.stack(gates_list, dim=1),
            'weights': torch.stack(weights_list, dim=1),
            'nm_logits': torch.stack(nm_logits_list, dim=1),
            'recon_residuals': torch.stack(recon_residuals_list, dim=1),
            'identity_0': identity_0,
            'energy': torch.stack(energy_list, dim=1),
        }
        if self.rho_predictor is not None:
            traj['rho_preds'] = torch.stack(rho_list, dim=1)
        if self.param_dim > 0:
            traj['state_param'] = torch.stack(param_list, dim=1)
            traj['R'] = torch.stack(R_list, dim=1)  # [B, L] 曲率半径 ★
            traj['radius'] = traj['R']  # 兼容 R_anchor loss 接口

        return predictions, traj


# =======================================================================
# Loss 函数：轨迹几何损失（连续信号版）
# =======================================================================

class TrajectoryLoss(nn.Module):
    """V10 轨迹几何损失（连续信号版）。

    三个支柱：
      1. L_pred  — MSE 预测误差（替代 CrossEntropy，主要监督信号）
      2. L_rich  — 弧长（禁止静止）
      3. L_smooth — 加速度正则化（禁止混乱）
    保留：Lyapunov 稳定性。

    L_diverse 已被移除 —— MSE 梯度隐式迫使不同输入→不同轨迹，
    无需显式 InfoNCE 对比。

    参数
    ----------
    rich_target : float
        K 步弧长的目标最小值。
    """
    def __init__(self, rich_target=0.5):
        super().__init__()
        self.rich_target = rich_target

        # λ 权重（通过 set_phase 调度）
        self.lambda_pred = 1.0
        self.lambda_rich = 1.0
        self.lambda_smooth = 0.1
        self.lambda_lyap = 3.0
        self.lambda_rho = 0.1      # ★ 双流：ρ 预测损失权重
        self.lambda_param_smooth = 0.0  # ★ state_param 时间平滑约束
        self.lambda_R_anchor = 0.0  # ★ R 锚点损失（监督 state_radius 与 ρ 的映射）
        self.R_anchor_slope = 0.25       # 正 ρ → 正半径，负 ρ → 负半径
        self.R_anchor_intercept = 0.0    # ρ=28 (norm≈0) → state_radius≈0

    def set_phase(self, phase):
        """设置训练阶段。

        参数
        ----------
        phase : str — 'warmup', 'main', 'refine'
        """
        schedule = {
            'warmup': dict(
                lambda_pred=1.0, lambda_rich=1.0,
                lambda_smooth=0.1, lambda_lyap=3.0,
            ),
            'main': dict(
                lambda_pred=1.0, lambda_rich=0.5,
                lambda_smooth=0.5, lambda_lyap=1.0,
            ),
            'refine': dict(
                lambda_pred=1.0, lambda_rich=0.2,
                lambda_smooth=0.3, lambda_lyap=0.1,
            ),
        }
        params = schedule.get(phase, schedule['main'])
        for k, v in params.items():
            setattr(self, k, v)
        return self

    def forward(self, predictions, targets, traj, rho_targets=None):
        """计算完整 loss。

        参数
        ----------
        predictions : [B, L, pred_dim]   模型预测值
        targets : [B, L, pred_dim]       目标值（下一时间步传感器值）
        traj : dict                       轨迹字典（AtlasV10 输出）
        rho_targets : [B, L, 1] 或 None  动力学参数真值（双流架构用）

        返回
        -------
        losses : dict[str, Tensor]
            total, pred, rich, smooth, lyapunov, rho
        """
        states = traj['states']        # [B, L, K+1, dim]
        _, _, Kp1, _ = states.shape
        K = Kp1 - 1
        device = states.device

        # =============================================================
        # 1) L_pred — MSE 预测误差（替代 CrossEntropy + L_diverse）
        # =============================================================
        L_pred = F.mse_loss(predictions, targets)

        # =============================================================
        # 2) L_rich — 轨迹弧长（禁止静止）
        # =============================================================
        deltas = states[:, :, 1:] - states[:, :, :-1]        # [B, L, K, dim]
        step_dists = torch.norm(deltas, dim=-1)               # [B, L, K]
        arc_lengths = step_dists.sum(dim=-1)                   # [B, L]
        L_rich = F.relu(self.rich_target - arc_lengths).mean()

        # =============================================================
        # 3) L_smooth — 加速度正则化（禁止混乱）
        # =============================================================
        if K >= 2:
            accel = deltas[:, :, 1:] - deltas[:, :, :-1]      # [B, L, K-1, dim]
            L_smooth = accel.pow(2).sum(dim=-1).mean()
        else:
            L_smooth = torch.tensor(0.0, device=device)

        # =============================================================
        # 4) Lyapunov 稳定性
        # =============================================================
        id0 = traj['identity_0']                               # [B, dim]
        s0 = states[:, :, :-1]                                 # [B, L, K, dim]
        s1 = states[:, :, 1:]                                  # [B, L, K, dim]

        dot0 = (s0 * id0.unsqueeze(1).unsqueeze(2)).sum(-1).abs()  # [B, L, K]
        dot1 = (s1 * id0.unsqueeze(1).unsqueeze(2)).sum(-1).abs()  # [B, L, K]
        V0 = 1.0 - dot0
        V1 = 1.0 - dot1

        margins = torch.linspace(0.1, 0.01, K, device=device)     # [K]
        dV = V1 - V0 + margins.unsqueeze(0).unsqueeze(0)
        L_lyapunov = F.relu(dV).mean()

        # =============================================================
        # 5) L_rho — 动力学参数预测（双流架构）
        # =============================================================
        if rho_targets is not None and 'rho_preds' in traj:
            rho_preds = traj['rho_preds']                        # [B, L, rho_dim]
            # 对齐时间步：rho_preds 与 predictions 都是 [B, L-1, *]
            rho_preds = rho_preds[:, :-1, :]                     # [B, L-1, rho_dim]
            L_rho = F.mse_loss(rho_preds, rho_targets)
        else:
            L_rho = torch.tensor(0.0, device=device)

        # =============================================================
        # 5b) L_R_anchor — R 锚点损失（监督投影半径与 ρ 的单调映射）
        # =============================================================
        L_R_anchor = torch.tensor(0.0, device=device)
        if 'radius' in traj and rho_targets is not None and self.lambda_R_anchor > 0:
            R_pred = traj['radius'][:, :-1]       # [B, L-1]，对齐 ρ 时间步
            rho_norm = rho_targets.squeeze(-1)    # [B, L-1]
            R_target = self.R_anchor_intercept + self.R_anchor_slope * rho_norm
            L_R_anchor = F.mse_loss(R_pred, R_target)

        # =============================================================
        # 6) L_param_smooth — state_param 时间平滑约束（慢变量正则化）
        # =============================================================
        if 'state_param' in traj:
            sp = traj['state_param']  # [B, L, param_dim]
            if sp.shape[1] > 1:
                sp_deltas = sp[:, 1:] - sp[:, :-1]      # [B, L-1, param_dim]
                L_param_smooth = sp_deltas.pow(2).mean()
            else:
                L_param_smooth = torch.tensor(0.0, device=device)
        else:
            L_param_smooth = torch.tensor(0.0, device=device)

        # =============================================================
        # Total
        # =============================================================
        L_total = (
            self.lambda_pred * L_pred
            + self.lambda_rich * L_rich
            + self.lambda_smooth * L_smooth
            + self.lambda_lyap * L_lyapunov
            + self.lambda_rho * L_rho
            + self.lambda_param_smooth * L_param_smooth
            + self.lambda_R_anchor * L_R_anchor
        )

        return {
            'total': L_total,
            'pred': L_pred.detach().item(),
            'rich': L_rich.detach().item(),
            'smooth': L_smooth.detach().item(),
            'lyapunov': L_lyapunov.detach().item(),
            'rho': L_rho.detach().item(),
            'R_anchor': L_R_anchor.detach().item(),
            'param_smooth': L_param_smooth.detach().item(),
        }


# =======================================================================
# 优化器
# =======================================================================

def build_optimizer(model, lr=1e-4, weight_decay=1e-5):
    """AdamW with parameter groups: decay/no_decay."""
    decay_params = []
    no_decay_params = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(skip in name for skip in ('bias', 'norm', 'log_')):
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    return torch.optim.AdamW([
        {'params': decay_params, 'weight_decay': weight_decay},
        {'params': no_decay_params, 'weight_decay': 0.0},
    ], lr=lr)


# =======================================================================
# 快速验证
# =======================================================================

if __name__ == '__main__':
    B, L, D, K = 4, 10, 6, 6
    model = AtlasV10(dim=64, sensor_dim=D, pred_dim=D, num_symbols=8, K=K)
    loss_fn = TrajectoryLoss()

    # 生成连续传感器数据（例如 6 维力/力矩）
    x = torch.randn(B, L, D)
    predictions, traj = model(x)

    # 预测目标：下一时间步（shift by 1）
    # predictions[:, t] 预测 x[:, t+1]
    targets = x[:, 1:, :]                  # [B, L-1, D]
    preds_for_loss = predictions[:, :-1, :]  # [B, L-1, D]

    losses = loss_fn(preds_for_loss, targets, traj)

    print("=== AtlasV10 连续信号烟雾测试 ===")
    print(f"输入 x: {x.shape}")
    print(f"预测 predictions: {predictions.shape}")
    print(f"（用于 loss: preds {preds_for_loss.shape} → targets {targets.shape}）")
    for k in traj:
        v = traj[k]
        if isinstance(v, torch.Tensor):
            print(f"  traj['{k}']: {v.shape}")
        else:
            print(f"  traj['{k}']: {type(v)}")
    values = {}
    for k, v in losses.items():
        val = v.item() if isinstance(v, torch.Tensor) else v
        values[k] = val
    print(f"losses: { {k: f'{v:.4f}' for k, v in values.items()} }")
    print("反向传播测试...")
    losses['total'].backward()
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"参数梯度正常, 总参数量: {total_params:,}")
    print("✓ 通过")
