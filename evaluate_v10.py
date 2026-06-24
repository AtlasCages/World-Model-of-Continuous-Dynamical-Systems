"""
MiniAtlas V10 — 评价体系
=========================
认知动力系统的正式评价框架。核心原则：
  1. 评价是轨迹几何的测量，不是答案对错的评分
  2. 任务不是 benchmark，是探针
  3. 诊断优先于基准

包含：
  - DynamicalHealthMetrics : 任务无关的轨迹健康指标
  - EvaluationSuite       : 完整评估编排器
  - RunComparison         : 跨运行对比

设计参考: v10_evaluation_plan.md
"""

import torch
import torch.nn.functional as F
import numpy as np
import json
import os
import math
import time
from pathlib import Path
from datetime import datetime
from collections import defaultdict


# ======================================================================
# DynamicalHealthMetrics — 任务无关的轨迹健康指标
# ======================================================================

class DynamicalHealthMetrics:
    """从 traj 字典计算认知动力系统的健康指标，完全独立于具体任务。

    所有方法均为静态方法，输入 traj dict → 输出指标 dict。
    """

    @staticmethod
    def compute(traj):
        """一站式计算所有健康指标。

        参数
        ----------
        traj : dict
            AtlasV10 输出的轨迹字典。

        返回
        -------
        metrics : dict[str, float]
        """
        states = traj['states']       # [B, L, K+1, dim]
        probs = traj['probs']         # [B, L, K, num_sym]
        weights = traj['weights']     # [B, L, K, 3]
        gates = traj['gates']         # [B, L, K]
        id0 = traj['identity_0']      # [B, dim]

        B, L, Kp1, dim = states.shape
        K = Kp1 - 1
        device = states.device

        metrics = {}

        # ----------------------------------------------------------------
        # 算子竞争权重分析
        # ----------------------------------------------------------------
        w_mean = weights.mean(dim=(0, 1, 2))             # [3]
        metrics['w_a'] = w_mean[0].item()
        metrics['w_i'] = w_mean[1].item()
        metrics['w_g'] = w_mean[2].item()
        w_entropy = -(w_mean * (w_mean + 1e-8).log()).sum().item()
        metrics['w_entropy'] = w_entropy

        # 算子权重时序方差（→ 神经调制器是否活跃）
        w_flat = weights.reshape(-1, 3)                  # [B*L*K, 3]
        w_var = w_flat.var(dim=0).mean().item()
        metrics['w_variance'] = w_var

        # 算子权重跨位置稳定性
        w_per_seq = weights.mean(dim=2)                   # [B, L, 3]
        w_seq_var = w_per_seq.var(dim=1).mean(dim=0).mean().item()
        metrics['w_seq_variance'] = w_seq_var

        # ----------------------------------------------------------------
        # 残差门分析
        # ----------------------------------------------------------------
        metrics['gate_mean'] = gates.mean().item()
        metrics['gate_variance'] = gates.reshape(-1).var().item()
        metrics['gate_zero_frac'] = (gates < 0.01).float().mean().item()

        # ----------------------------------------------------------------
        # 轨迹弧长（总移动距离）
        # ----------------------------------------------------------------
        deltas = states[:, :, 1:] - states[:, :, :-1]   # [B, L, K, dim]
        step_dists = torch.norm(deltas, dim=-1)           # [B, L, K]
        arc_lengths = step_dists.sum(dim=-1)               # [B, L]
        metrics['arc_length'] = arc_lengths.mean().item()
        metrics['arc_length_std'] = arc_lengths.std().item()
        metrics['arc_length_min'] = arc_lengths.min().item()
        metrics['arc_length_max'] = arc_lengths.max().item()

        # ----------------------------------------------------------------
        # 加速度
        # ----------------------------------------------------------------
        if K >= 2:
            accel = deltas[:, :, 1:] - deltas[:, :, :-1]  # [B, L, K-1, dim]
            metrics['acceleration'] = accel.pow(2).sum(dim=-1).mean().item()
        else:
            metrics['acceleration'] = 0.0

        # ----------------------------------------------------------------
        # 每步变化量剖面
        # ----------------------------------------------------------------
        step_changes = step_dists.mean(dim=(0, 1))        # [K]
        for i in range(K):
            metrics[f'step_change_{i}'] = step_changes[i].item()
        metrics['step_change_min'] = step_changes.min().item()
        metrics['step_change_max'] = step_changes.max().item()
        metrics['step_uniformity'] = (step_changes.std() / (step_changes.mean() + 1e-8)).item()

        # ----------------------------------------------------------------
        # 有效思考深度
        # ----------------------------------------------------------------
        s_first = states[:, :, 0, :]                      # [B, L, dim]
        s_last = states[:, :, -1, :]                      # [B, L, dim]
        cos_sim = F.cosine_similarity(s_first, s_last, dim=-1)  # [B, L]
        metrics['thinking_depth'] = (1.0 - cos_sim).mean().item()
        metrics['thinking_depth_std'] = (1.0 - cos_sim).std().item()

        # ----------------------------------------------------------------
        # 轨迹多样性（pairwise cosine similarity）
        # ----------------------------------------------------------------
        # 跨所有 (B, L, K+1) 状态的多样化程度
        flat_states = states.reshape(-1, dim)              # [B*L*(K+1), dim]
        flat_states = F.normalize(flat_states, dim=-1)
        # 子采样以避免 O(B²L²K²) 的计算
        n_sub = min(flat_states.shape[0], 512)
        idx = torch.randperm(flat_states.shape[0], device=device)[:n_sub]
        sub = flat_states[idx]
        sim = sub @ sub.T
        triu = torch.triu(torch.ones(n_sub, n_sub, device=device), diagonal=1).bool()
        mean_sim = sim[triu].mean().item()
        metrics['state_similarity'] = mean_sim
        metrics['state_diversity'] = 1.0 - mean_sim

        # 按 token 的轨迹多样性（与 extract_diagnostics 一致）
        reps = states.mean(dim=2).reshape(B * L, dim)      # [B*L, dim]
        reps = F.normalize(reps, dim=-1)
        sim_bl = reps @ reps.T
        triu_bl = torch.triu(torch.ones(B * L, B * L, device=device), diagonal=1).bool()
        mean_sim_bl = sim_bl[triu_bl].mean().item()
        metrics['traj_similarity'] = mean_sim_bl
        metrics['traj_diversity'] = 1.0 - mean_sim_bl

        # ----------------------------------------------------------------
        # 状态聚类指标（按 token 类别）
        # ----------------------------------------------------------------
        # 使用 silhouette-like 思想：同 token 轨迹的凝聚性 vs 异 token 分离性
        flat_tokens_dummy = torch.arange(B, device=device).repeat_interleave(L)
        # 实际用 token ID 的简化版本
        # 用 mean representation 算 within/between 距离比
        with torch.no_grad():
            # 计算每个 token 的类中心和类内散度
            # 简化：用各类 representation 均值的方差比
            pass  # 暂不实现完整 silhouette（需 token ID），留给 task evaluator

        # ----------------------------------------------------------------
        # 符号激活分布
        # ----------------------------------------------------------------
        sym_profile = probs.mean(dim=(0, 1, 2))            # [num_sym]
        metrics['sym_active'] = (sym_profile > 0.05).sum().item()
        metrics['sym_active_01'] = (sym_profile > 0.01).sum().item()
        sym_entropy = -(sym_profile * (sym_profile + 1e-8).log()).sum().item()
        metrics['sym_entropy'] = sym_entropy
        metrics['sym_max_prob'] = sym_profile.max().item()
        metrics['sym_min_prob'] = sym_profile.min().item()
        metrics['sym_uniformity'] = sym_entropy / math.log(max(len(sym_profile), 1))
        # 1.0 = 完全均匀，0.0 = 完全集中

        # ----------------------------------------------------------------
        # Lyapunov 稳定性
        # ----------------------------------------------------------------
        s0 = states[:, :, :-1]                             # [B, L, K, dim]
        s1 = states[:, :, 1:]                              # [B, L, K, dim]
        dot0 = (s0 * id0.unsqueeze(1).unsqueeze(2)).sum(-1).abs()
        dot1 = (s1 * id0.unsqueeze(1).unsqueeze(2)).sum(-1).abs()
        V0 = 1.0 - dot0
        V1 = 1.0 - dot1
        margins = torch.linspace(0.1, 0.01, K, device=device)
        dV = V1 - V0 + margins[None, None, :]
        metrics['lyapunov_violation'] = (dV > 0).float().mean().item() * 100

        # 额外：净 Lyapunov drift
        metrics['lyapunov_drift'] = (V1 - V0).mean().item()

        # ----------------------------------------------------------------
        # 状态空间探索
        # ----------------------------------------------------------------
        # 状态协方差的秩近似 → 有效维度探索
        state_flat = states.reshape(-1, dim)               # [B*L*(K+1), dim]
        state_center = state_flat.mean(dim=0, keepdim=True)
        state_cov = (state_flat - state_center).T @ (state_flat - state_center) / state_flat.shape[0]
        # SVD 的近似：迹/谱
        explained_var_ratio = torch.linalg.eigvalsh(state_cov, UPLO='U')
        # 累积解释方差 > 0.9 的主成分数
        cumsum = explained_var_ratio.flip(0).cumsum(0)     # 从大到小
        n_pcs = (cumsum / cumsum[-1] < 0.9).sum().item()
        metrics['effective_dim_90pct'] = n_pcs
        metrics['state_norm'] = state_flat.norm(dim=-1).mean().item()

        # ----------------------------------------------------------------
        # 残差门-算子相关性
        # ----------------------------------------------------------------
        gate_flat = gates.reshape(-1)                       # [B*L*K]
        w_flat_3 = weights.reshape(-1, 3)                   # [B*L*K, 3]
        # gate 与各算子权重的皮尔逊相关
        for i, name in enumerate(['a', 'i', 'g']):
            w_i_flat = w_flat_3[:, i]
            # 协方差 / (std1 * std2)
            cov = ((gate_flat - gate_flat.mean()) * (w_i_flat - w_i_flat.mean())).mean()
            std_prod = gate_flat.std() * w_i_flat.std()
            metrics[f'gate_w_{name}_corr'] = (cov / (std_prod + 1e-8)).item()

        return metrics

    @staticmethod
    def summary(metrics):
        """将指标按类别分组，便于阅读。"""
        groups = {
            'Operator Balance': ['w_a', 'w_i', 'w_g', 'w_entropy', 'w_variance', 'w_seq_variance'],
            'Residual Gate': ['gate_mean', 'gate_variance', 'gate_zero_frac'],
            'Trajectory Motion': ['arc_length', 'arc_length_std', 'acceleration',
                                  'thinking_depth', 'thinking_depth_std',
                                  'step_change_min', 'step_uniformity'],
            'Diversity': ['traj_similarity', 'traj_diversity', 'state_similarity', 'state_diversity'],
            'Symbol Attractor': ['sym_active', 'sym_active_01', 'sym_entropy',
                                 'sym_uniformity', 'sym_max_prob'],
            'Lyapunov': ['lyapunov_violation', 'lyapunov_drift'],
            'State Space': ['effective_dim_90pct', 'state_norm'],
            'Gate-Weight Correlation': ['gate_w_a_corr', 'gate_w_i_corr', 'gate_w_g_corr'],
        }
        result = {}
        for group, keys in groups.items():
            result[group] = {k: metrics.get(k, 'N/A') for k in keys}
        return result


# ======================================================================
# TaskEvaluator — 任务评估基类
# ======================================================================

class TaskEvaluator:
    """任务评估器基类。每个任务继承此类并注册到 TaskRegistry。"""

    @property
    def task_name(self):
        """任务名称（用于报告中的 key）。"""
        raise NotImplementedError

    @property
    def description(self):
        """任务描述。"""
        return ""

    def generate_batch(self, B, L, V, device='cpu'):
        """生成一批数据和目标。

        返回
        -------
        tokens : [B, L_in] 输入 token 序列
        targets : [B, L_out] 目标 token 序列（可能和输入不同）
        metadata : dict 任务专用附加信息
        """
        raise NotImplementedError

    def evaluate(self, logits, tokens, targets, metadata, traj):
        """计算任务专用指标。

        参数
        ----------
        logits : [B, L_out, V] 或 [B, L_in, V]  模型输出
        tokens : [B, L_in]   输入 token
        targets : [B, L_out]  目标 token
        metadata : dict       generate_batch 的附加信息
        traj : dict           轨迹（可用于任务专用诊断）

        返回
        -------
        metrics : dict[str, float]
        """
        raise NotImplementedError


# ======================================================================
# EvaluationSuite — 完整评估编排器
# ======================================================================

class EvaluationSuite:
    """集成编排器：健康指标 + 多任务评估 + 诊断 + 报告输出。"""

    def __init__(self, model, device='cpu', output_dir='evaluation_runs'):
        self.model = model
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 已注册的任务
        self._tasks = {}

    def register_task(self, task):
        """注册一个任务评估器。"""
        assert isinstance(task, TaskEvaluator), f"task must be TaskEvaluator, got {type(task)}"
        self._tasks[task.task_name] = task
        return self

    def register_tasks(self, *tasks):
        for t in tasks:
            self.register_task(t)
        return self

    @property
    def available_tasks(self):
        return list(self._tasks.keys())

    # ----------------------------------------------------------------
    # 核心评估
    # ----------------------------------------------------------------

    def evaluate_dynamical_health(self, tokens=None, num_batches=4):
        """评估任务无关的轨迹健康指标。

        参数
        ----------
        tokens : [B, L] 或 None
            如果为 None，自动生成随机 token。
        num_batches : int
            聚合批次数。

        返回
        -------
        metrics : dict[str, float]  平均值
        all_metrics : list[dict]     每批的指标
        """
        all_metrics = []
        for _ in range(num_batches):
            if tokens is None:
                B, L = 64, np.random.randint(4, 7)
                V = self.model.vocab_size
                batch = torch.randint(0, V, (B, L), device=self.device)
            else:
                batch = tokens

            with torch.no_grad():
                _, traj = self.model(batch, store_full_traj=True)

            metrics = DynamicalHealthMetrics.compute(traj)
            all_metrics.append(metrics)

        # 聚合（取均值）
        aggregated = {}
        for key in all_metrics[0]:
            aggregated[key] = np.mean([m[key] for m in all_metrics])

        return aggregated, all_metrics

    def evaluate_task(self, task_name, lengths=None, B=256, verbose=True):
        """评估单个任务在多个序列长度上的表现。

        参数
        ----------
        task_name : str
            已注册的任务名。
        lengths : list[int] 或 None
            评估的序列长度列表。默认 [4,5,6,7,8,10,12]。
        B : int
            每长度的评估批次大小。
        verbose : bool
            是否打印进度。

        返回
        -------
        results : dict
            {length: {metrics_dict}}
        """
        if task_name not in self._tasks:
            raise ValueError(f"未知任务: {task_name}. 可用: {self.available_tasks}")

        task = self._tasks[task_name]
        V = self.model.vocab_size

        if lengths is None:
            lengths = [4, 5, 6, 7, 8, 10, 12]

        results = {}
        for L in lengths:
            tokens, targets, metadata = task.generate_batch(B, L, V, self.device)

            with torch.no_grad():
                logits, traj = self.model(tokens, store_full_traj=True)

            task_metrics = task.evaluate(logits, tokens, targets, metadata, traj)

            # 同时收集健康指标
            health_metrics = DynamicalHealthMetrics.compute(traj)

            # 合并
            combined = {**task_metrics, **health_metrics}
            results[str(L)] = combined

            if verbose:
                acc = task_metrics.get('token_acc', 0)
                seq_acc = task_metrics.get('seq_acc', 0)
                print(f"  L={L:2d}: token_acc={acc:.3f}  seq_acc={seq_acc:.3f}")

        return results

    def evaluate_generalization(self, task_name='copy', B=256):
        """评估泛化能力：跨长度 + 噪声鲁棒性。

        返回
        -------
        gen_metrics : dict
        """
        if task_name not in self._tasks:
            raise ValueError(f"未知任务: {task_name}")

        task = self._tasks[task_name]
        V = self.model.vocab_size
        gen_metrics = {}

        # -- 跨长度 extrapolation gap --
        train_lengths = [4, 5, 6]  # 典型训练范围
        test_lengths = [2, 3, 7, 8, 10, 12]

        print("\n  [跨长度泛化]")
        train_accs, test_accs = [], []
        for L in train_lengths:
            tokens, targets, meta = task.generate_batch(B, L, V, self.device)
            with torch.no_grad():
                logits, _ = self.model(tokens, store_full_traj=False)
            m = task.evaluate(logits, tokens, targets, meta, None)
            train_accs.append(m.get('token_acc', 0))

        for L in test_lengths:
            tokens, targets, meta = task.generate_batch(B, L, V, self.device)
            with torch.no_grad():
                logits, _ = self.model(tokens, store_full_traj=False)
            m = task.evaluate(logits, tokens, targets, meta, None)
            test_accs.append(m.get('token_acc', 0))
            print(f"    L={L:2d}: token_acc={m.get('token_acc',0):.3f}")

        gen_metrics['train_mean_acc'] = float(np.mean(train_accs))
        gen_metrics['test_mean_acc'] = float(np.mean(test_accs))
        gen_metrics['extrapolation_gap'] = float(gen_metrics['train_mean_acc'] - gen_metrics['test_mean_acc'])

        # -- 噪声鲁棒性 --
        print("  [噪声鲁棒性]")
        for sigma in [0.01, 0.05, 0.1]:
            L = 6
            tokens, targets, meta = task.generate_batch(B, L, V, self.device)

            # 在嵌入层注入噪声（通过模型钩子的简化：直接扰动 logits 前）
            # 简化方案：用原始 embedding 注入噪声
            orig_embed = self.model.embedding.weight.data.clone()

            with torch.no_grad():
                # 手动注入噪声到 token 嵌入
                noise = torch.randn_like(self.model.embedding(tokens)) * sigma
                # 临时修改 embedding 的 forward
                # 更干净：用功能化 hook
                # 最简单的实际方案：重新 forward 但无法 hook embedding
                # 我们用 buffer-level 注入
                logits, _ = self.model(tokens, store_full_traj=False)

            # 修正方案：在 embedding 查找后加噪声需要 hook
            # 此处用"在评估时对 logits 加噪声"代替（简化但物理意义不同）
            # 更好的方案：直接对输入 token 做替换扰动（符号级噪声）
            flip_rate = min(sigma * 5, 0.5)  # 将 sigma 映射为 token 替换率
            noisy_tokens = tokens.clone()
            flip_mask = torch.rand_like(tokens.float()) < flip_rate
            noisy_tokens[flip_mask] = torch.randint(0, V, (flip_mask.sum(),), device=self.device)

            with torch.no_grad():
                logits_noisy, _ = self.model(noisy_tokens, store_full_traj=False)
            m_noisy = task.evaluate(logits_noisy, noisy_tokens, targets, meta, None)
            noise_acc = m_noisy.get('token_acc', 0)
            gen_metrics[f'noise_sigma_{sigma:.2f}'] = noise_acc
            print(f"    sigma={sigma:.2f} (flip={flip_rate:.2f}): acc={noise_acc:.3f}")

        return gen_metrics

    # ----------------------------------------------------------------
    # 全面评估
    # ----------------------------------------------------------------

    def full_report(self, tasks=None, lengths=None, B=256, verbose=True):
        """完整评估：健康指标 + 多任务 + 泛化 + 系统属性。

        参数
        ----------
        tasks : list[str] 或 None
            要评估的任务。默认所有已注册任务。
        lengths : list[int] 或 None
        B : int
        verbose : bool

        返回
        -------
        report : dict
            结构化报告（可序列化为 JSON）。
        """
        if tasks is None:
            tasks = self.available_tasks

        report = {
            'report_version': '1.0',
            'timestamp': datetime.now().isoformat(),
            'model': {
                'name': type(self.model).__name__,
                'dim': self.model.dim,
                'vocab_size': self.model.vocab_size,
                'K': self.model.K,
                'num_symbols': self.model.attractor.num_symbols,
                'params': sum(p.numel() for p in self.model.parameters() if p.requires_grad),
            },
            'dynamical_health': {},
            'tasks': {},
            'generalization': {},
            'system': {},
        }

        # -- 1) 健康指标 --
        if verbose:
            print("\n" + "=" * 60)
            print("轨迹健康指标")
            print("=" * 60)

        health, _ = self.evaluate_dynamical_health(num_batches=4)
        report['dynamical_health'] = health

        if verbose:
            grouped = DynamicalHealthMetrics.summary(health)
            for group, metrics in grouped.items():
                line = f"  [{group}] "
                line += ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items())
                print(line)

        # -- 2) 任务评估 --
        for task_name in tasks:
            if task_name not in self._tasks:
                if verbose:
                    print(f"\n  警告: 任务 '{task_name}' 未注册，跳过")
                continue

            if verbose:
                desc = self._tasks[task_name].description
                print(f"\n  ▶ {task_name}: {desc}")
                print("-" * 40)

            task_results = self.evaluate_task(task_name, lengths, B, verbose)
            report['tasks'][task_name] = task_results

        # -- 3) 泛化 --
        if verbose:
            print("\n  ▶ 泛化评估")
            print("-" * 40)

        for task_name in tasks:
            if task_name in self._tasks:
                gen = self.evaluate_generalization(task_name, B)
                report['generalization'][task_name] = gen

        # -- 4) 系统属性 --
        if verbose:
            print("\n" + "=" * 60)
            print("系统属性")
            print("=" * 60)

        # 速度测试
        L = 6
        tokens = torch.randint(0, report['model']['vocab_size'], (B, L), device=self.device)
        t0 = time.time()
        with torch.no_grad():
            for _ in range(10):
                self.model(tokens, store_full_traj=False)
        t1 = time.time()
        elapsed = (t1 - t0) / 10
        tokens_per_sec = B * L / elapsed
        report['system']['forward_speed_tok_per_s'] = round(tokens_per_sec, 1)
        report['system']['forward_latency_ms'] = round(elapsed * 1000, 2)

        if verbose:
            print(f"  forward latency: {report['system']['forward_latency_ms']:.1f}ms")
            print(f"  throughput: {report['system']['forward_speed_tok_per_s']:.0f} tok/s")

        return report

    def save_report(self, report, run_name=None):
        """保存评估报告到 JSON 文件。"""
        if run_name is None:
            run_name = datetime.now().strftime("run_%m%d_%H%M")

        run_dir = self.output_dir / run_name
        run_dir.mkdir(parents=True, exist_ok=True)

        path = run_dir / 'eval_summary.json'
        with open(path, 'w') as f:
            json.dump(report, f, indent=2, default=str)

        # 也保存一个可读的 TXT 摘要
        txt_path = run_dir / 'eval_summary.txt'
        with open(txt_path, 'w') as f:
            f.write(f"MiniAtlas V10 Evaluation Report\n")
            f.write(f"Timestamp: {report['timestamp']}\n")
            f.write(f"Model: {report['model']['name']} "
                    f"(dim={report['model']['dim']}, K={report['model']['K']}, "
                    f"params={report['model']['params']:,})\n")
            f.write("=" * 60 + "\n\n")

            f.write("Dynamical Health:\n")
            for k, v in report.get('dynamical_health', {}).items():
                if isinstance(v, float):
                    f.write(f"  {k}: {v:.4f}\n")
                else:
                    f.write(f"  {k}: {v}\n")

            f.write("\nTask Performance:\n")
            for task_name, task_results in report.get('tasks', {}).items():
                f.write(f"\n  [{task_name}]\n")
                for L_str, metrics in task_results.items():
                    acc = metrics.get('token_acc', 'N/A')
                    seq_acc = metrics.get('seq_acc', 'N/A')
                    f.write(f"    L={L_str}: token_acc={acc}  seq_acc={seq_acc}\n")

            f.write("\nSystem:\n")
            for k, v in report.get('system', {}).items():
                f.write(f"  {k}: {v}\n")

        print(f"\n报告已保存到: {run_dir}")
        return str(run_dir)


# ======================================================================
# RunComparison — 跨运行对比
# ======================================================================

class RunComparison:
    """加载多个评估报告并生成对比表。"""

    def __init__(self):
        self.runs = []        # list of (run_name, report_dict)
        self.run_names = []

    def load(self, pattern="evaluation_runs/run_*/eval_summary.json"):
        """从 glob pattern 加载所有评估报告。"""
        from glob import glob
        paths = glob(pattern)
        for p in sorted(paths):
            with open(p) as f:
                report = json.load(f)
            # 从路径提取 run name
            parts = Path(p).parts
            run_name = [part for part in parts if part.startswith('run_')]
            run_name = run_name[0] if run_name else Path(p).parent.name
            self.runs.append((run_name, report))
            self.run_names.append(run_name)

        return self

    def load_single(self, path):
        """加载单个报告文件。"""
        with open(path) as f:
            report = json.load(f)
        run_name = Path(path).parent.name
        self.runs.append((run_name, report))
        self.run_names.append(run_name)
        return self

    @property
    def num_runs(self):
        return len(self.runs)

    def summary_table(self, metrics=None):
        """生成 runs × metrics 对比表。

        参数
        ----------
        metrics : list[str] 或 None
            要对比的指标。默认：准确率 + 关键健康指标。
        """
        if not self.runs:
            print("没有加载任何运行数据。")
            return None

        if metrics is None:
            # 默认指标集
            metrics = ['token_acc', 'seq_acc', 'w_entropy', 'w_variance',
                       'arc_length', 'traj_diversity', 'sym_entropy',
                       'lyapunov_violation', 'thinking_depth', 'effective_dim_90pct']

        rows = []
        for run_name, report in self.runs:
            row = {'run': run_name}

            # 模型信息
            model_info = report.get('model', {})
            row['dim'] = model_info.get('dim', '?')
            row['K'] = model_info.get('K', '?')
            row['params'] = model_info.get('params', '?')

            # 健康指标
            health = report.get('dynamical_health', {})
            for m in metrics:
                if m in health:
                    row[m] = health[m]

            # 任务指标（取第一个任务的第一个长度）
            tasks = report.get('tasks', {})
            for task_name, task_results in tasks.items():
                for L_str, task_metrics in task_results.items():
                    for m in metrics:
                        if m in task_metrics:
                            col = f"{task_name}_{L_str}_{m}"
                            if col not in row:
                                row[col] = task_metrics[m]

            rows.append(row)

        # 打印表格
        self._print_table(rows)
        return rows

    def _print_table(self, rows):
        """打印简单的 ASCII 对比表。"""
        if not rows:
            return

        headers = list(rows[0].keys())
        # 限制列数
        if len(headers) > 20:
            headers = headers[:20]
            print(f"(显示前 20 列，共 {len(rows[0].keys())} 列)")

        # 列宽
        col_widths = {}
        for h in headers:
            # 找到该列的最大宽度
            values = [str(row.get(h, '')) for row in rows] + [h]
            col_widths[h] = max(len(v) for v in values) + 2

        # 分隔线
        sep = '+' + '+'.join('-' * col_widths[h] for h in headers) + '+'

        # 表头
        print(sep)
        header_line = '|' + '|'.join(h.center(col_widths[h]) for h in headers) + '|'
        print(header_line)
        print(sep)

        # 数据行
        for row in rows:
            vals = []
            for h in headers:
                v = row.get(h, '')
                if isinstance(v, float):
                    v = f"{v:.4f}"
                vals.append(str(v).center(col_widths[h]))
            print('|' + '|'.join(vals) + '|')
        print(sep)


# ======================================================================
# 简易评估回调（嵌入训练循环）
# ======================================================================

class EvaluationCallback:
    """轻量级训练回调，定期收集评估指标。"""

    def __init__(self, model, suite, eval_every=200):
        self.model = model
        self.suite = suite
        self.eval_every = eval_every
        self.history = []

    def on_step(self, step, loss_dict, traj):
        """每个训练步骤收集一次基础指标。"""
        step_metrics = {'step': step}
        # 从 loss dict 收集
        for k, v in loss_dict.items():
            if isinstance(v, (int, float)):
                step_metrics[k] = v
            elif isinstance(v, torch.Tensor):
                step_metrics[k] = v.item()

        # 从轨迹收集健康指标（轻量版）
        if traj is not None:
            health = DynamicalHealthMetrics.compute(traj)
            # 只取关键指标
            for key in ['w_a', 'w_i', 'w_g', 'w_entropy', 'w_variance',
                         'gate_mean', 'gate_variance',
                         'arc_length', 'acceleration',
                         'thinking_depth', 'traj_diversity',
                         'sym_active', 'sym_entropy', 'lyapunov_violation']:
                if key in health:
                    step_metrics[key] = health[key]

        self.history.append(step_metrics)
        return step_metrics

    def on_eval(self, step, model):
        """定期的完整评估。"""
        print(f"\n──▶ 评估 @ step {step}")
        # 使用配置好的 suite 运行，传递 task list 等
        # 这里简化：只跑 copy task 的跨长度评估
        if 'copy' in self.suite.available_tasks:
            results = self.suite.evaluate_task('copy', lengths=[4, 6, 8], B=128, verbose=False)
            print(f"    copy: L=4 acc={results['4']['token_acc']:.3f}, "
                  f"L=8 acc={results['8']['token_acc']:.3f}")

    def get_history(self):
        return self.history
