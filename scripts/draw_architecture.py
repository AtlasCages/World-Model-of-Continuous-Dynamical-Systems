"""Generate architecture diagram for MiniAtlasV10."""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

fig, ax = plt.subplots(1, 1, figsize=(16, 10))
ax.set_xlim(0, 16)
ax.set_ylim(0, 10)
ax.axis('off')

# Colors
C_INPUT = '#4A90D9'
C_STATE = '#F5A623'
C_OPERATOR = '#7ED321'
C_MOB = '#BD10E0'
C_PARAM = '#D0021B'
C_OUTPUT = '#4A90D9'
C_LOSS = '#9B9B9B'
C_BG = '#F0F4F8'
C_WHITE = '#FFFFFF'
C_ARROW = '#555555'

# --- Background panel for Poincaré ball ---
ball = mpatches.FancyBboxPatch((2.5, 1.5), 11, 6.5,
                                boxstyle="round,pad=0.15",
                                facecolor=C_BG, edgecolor=C_MOB, linewidth=2, alpha=0.4)
ax.add_patch(ball)
ax.text(8, 7.7, "Poincaré Ball  (variable curvature  c = -1/R²)",
        ha='center', va='center', fontsize=12, color=C_MOB, fontweight='bold',
        style='italic')


def draw_box(ax, x, y, w, h, text, color, subtext=None, text_color='white', fontsize=11):
    box = mpatches.FancyBboxPatch((x-w/2, y-h/2), w, h,
                                   boxstyle="round,pad=0.08",
                                   facecolor=color, edgecolor='none', alpha=0.85)
    ax.add_patch(box)
    ax.text(x, y+0.05, text, ha='center', va='center',
            fontsize=fontsize, fontweight='bold', color=text_color)
    if subtext:
        ax.text(x, y-0.35, subtext, ha='center', va='center',
                fontsize=8, color=text_color, alpha=0.85)
    return box


def arrow(ax, x1, y1, x2, y2, color=C_ARROW, lw=1.5, style='arc3,rad=0'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color,
                                lw=lw, connectionstyle=style))

# -- Row 1: Input --
draw_box(ax, 3.5, 9.2, 2.5, 0.7, 'Sensor Input', C_INPUT, 'sensor_dim=6', 'white', 10)
draw_box(ax, 7.0, 9.2, 2.5, 0.7, 'sensor_proj', C_INPUT, 'Linear(sensor, dim)', 'white', 9)

# -- Row 2: State --
draw_box(ax, 8, 7.3, 3.2, 0.9, 'State (z)', C_STATE, 'dim=128, Poincaré', 'white', 12)

# -- Operator row --
ops = [
    (2.5, 5.5, 'Attractor\nOperator', 'sym basis + soft assign\n+ recon (256 sym)'),
    (5.5, 5.5, 'Identity\nOperator', 'persistent self\n(EMA)'),
    (8.5, 5.5, 'Goal\nOperator', 'preference\ndirection'),
    (11.3, 5.5, 'Residual\nGate', 'w = w₀ + Δ·tanh(MLP)'),
]
for x, y, name, desc in ops:
    draw_box(ax, x, y, 2.4, 0.9, name, C_OPERATOR, desc, 'white', 10)

# Condition arrows from State to operators
for x, _, _, _ in ops:
    arrow(ax, 9.6, 6.85, x, 6.0, '#888888', 1.0, 'arc3,rad=-0.3')

# Operator contributions back to State
arrow(ax, 2.5, 5.0, 7.5, 6.6, '#888888', 1.0, 'arc3,rad=0.4')
arrow(ax, 5.5, 5.0, 8.0, 6.6, '#888888', 1.0, 'arc3,rad=0.2')
arrow(ax, 8.5, 5.0, 8.5, 6.6, '#888888', 1.0)
arrow(ax, 11.3, 5.0, 9.5, 6.6, '#888888', 1.0, 'arc3,rad=-0.2')

# K-step loop indication
loop_arrow = mpatches.FancyArrowPatch((10.8, 7.3), (12, 7.3),
                                       arrowstyle='<->', color=C_ARROW,
                                       lw=1.5, linestyle='dashed')
ax.add_patch(loop_arrow)
ax.text(11.4, 7.6, 'K steps', ha='center', va='center', fontsize=8, color=C_ARROW)

# -- Row: Neuromodulator --
draw_box(ax, 13.5, 7.3, 2.0, 0.7, 'Neuro-\nmodulator', '#D4A5E8', 'softmax → wₐ,wᵢ,w₉', '#333', 9)
arrow(ax, 8, 6.85, 13.5, 6.85, '#888888', 0.8, 'arc3,rad=0')
arrow(ax, 13.5, 6.85, 2.5, 6.0, '#888888', 0.8, 'arc3,rad=-0.5')

# -- Row: param_encoder & curvature_net --
draw_box(ax, 3.5, 4.2, 2.2, 0.7, 'param_encoder', C_PARAM, 'MLP: [sensor+param]→param', 'white', 9)
draw_box(ax, 6.0, 4.2, 2.0, 0.7, 'state_param', C_PARAM, 'tanh bounded', 'white', 10)
draw_box(ax, 8.3, 4.2, 2.0, 0.7, 'curvature_net', C_PARAM, 'MLP → Tanh → R', 'white', 9)

arrow(ax, 3.5, 4.55, 6.0, 4.55, '#888888', 1.0)
arrow(ax, 6.0, 4.55, 8.3, 4.55, '#888888', 1.0)
arrow(ax, 8.3, 4.55, 9.5, 5.1, C_PARAM, 1.2, 'arc3,rad=-0.3')
# R goes to state
ax.annotate('R', xy=(9.5, 6.6), xytext=(9.3, 4.9),
            arrowprops=dict(arrowstyle='->', color=C_PARAM, lw=1.5),
            fontsize=10, fontweight='bold', color=C_PARAM, ha='center')

# -- Row: rho_predictor --
draw_box(ax, 4.8, 3.0, 2.2, 0.7, 'rho_predictor', '#9012FE', 'Linear(param)→ρ', 'white', 10)
arrow(ax, 6.0, 3.35, 6.0, 3.7, '#888888', 1.0)

# -- Output row --
draw_box(ax, 8, 1.8, 2.5, 0.7, 'Predictor', C_OUTPUT, 'Linear(state)→pred', 'white', 10)
arrow(ax, 8, 2.5, 8, 3.15, '#888888', 1.0)

# -- Loss row --
losses = ['L_pred (MSE)', 'L_rich (arc)', 'L_smooth (accel)', 'L_lyapunov', 'L_rho']
for i, name in enumerate(losses):
    draw_box(ax, 11+i*0.9, 1.8, 0.8, 0.5, name, C_LOSS, '', 'white', 7)
    arrow(ax, 10.5, 1.8, 11+i*0.9, 1.8, '#AAAAAA', 0.5, 'arc3,rad=-0.2')

# -- Titles --
ax.text(8, 9.7, 'MiniAtlasV10 — Continuous State Machine Cognitive Dynamics',
        ha='center', va='center', fontsize=14, fontweight='bold', color='#333')

# Subtitle
ax.text(8, 0.3, 'Detection → Intervention → Prediction  closed-loop  |  Lorenz system ρ-drift anomaly detection',
        ha='center', va='center', fontsize=10, color='#777', style='italic')

# Input → sensor_proj → State
arrow(ax, 4.75, 9.2, 7.0, 9.2, C_INPUT, 1.5)
arrow(ax, 8.25, 9.2, 9.6, 7.75, C_INPUT, 1.5, 'arc3,rad=-0.4')

# State → param_encoder
arrow(ax, 8, 6.85, 3.5, 4.55, '#888888', 0.8, 'arc3,rad=0.5')

# State → Predictor
arrow(ax, 9.6, 6.85, 8, 2.5, '#888888', 1.0, 'arc3,rad=0.35')

plt.tight_layout()
plt.savefig('architecture.png', dpi=200, bbox_inches='tight',
            facecolor='white', edgecolor='none')
print("✓ architecture.png saved")

# Also save a smaller version for README
plt.savefig('architecture_thumb.png', dpi=100, bbox_inches='tight',
            facecolor='white', edgecolor='none')
print("✓ architecture_thumb.png saved")
plt.close()
