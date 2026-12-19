import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import zarr
from matplotlib.patches import FancyArrowPatch, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'diffusion_policy'))
os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'results', 'figures')
ZARR = os.path.join(ROOT, 'diffusion_policy', 'data', 'pusht', 'pusht_cchi_v7_replay.zarr')
BLUE, ORANGE, GRAY = '#257de0', '#f47230', '#8c8c8c'
INK, INK2, LIGHT = '#191919', '#666666', '#e9e9e9'
EP, T0, TO, TA, TP = 40, 48, 8, 8, 24
OCCLUDED = {2, 3, 4}
TAU = 0.3
RS = 192

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 9.1, 'text.color': INK,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})


def render(env, state, hide_block=False):
    state = np.array(state, dtype=float)
    if hide_block:
        state[2:4] = -1000
    env._set_state(state)
    return env.render(mode='rgb_array')


def frame(ax, img):
    ax.imshow(img)
    ax.set_xlim(-0.5, img.shape[1] - 0.5); ax.set_ylim(img.shape[0] - 0.5, -0.5)
    ax.set_xticks([]); ax.set_yticks([])


def square_box(pts, pad):
    pts = np.asarray(pts, dtype=float)
    lo, hi = pts.min(0) - pad, pts.max(0) + pad
    c, half = (lo + hi) / 2, (hi - lo).max() / 2
    x0, y0 = np.clip(((c - half) * RS / 512).astype(int), 0, None)
    size = int(2 * half * RS / 512)
    return x0, min(x0 + size, RS), y0, min(y0 + size, RS)


def crop(img, box):
    x0, x1, y0, y1 = box
    return img[y0:y1, x0:x1]


def to_px(xy, box):
    p = np.asarray(xy) * RS / 512
    return p[..., 0] - box[0], p[..., 1] - box[2]


def main():
    z = zarr.open(ZARR, 'r')
    ends = z['meta/episode_ends'][:]
    s0 = ends[EP - 1] + T0
    states, kps, acts = z['data/state'], z['data/keypoint'], z['data/action']
    kp_all = kps[:].reshape(len(kps), -1)
    half_range = (kp_all.max(0) - kp_all.min(0)) / 2
    target = [[256 - 60, 256 - 60], [256 + 60, 256 + 60]]
    box_hist = square_box(np.concatenate([states[s0:s0 + TO, 0:2], states[s0:s0 + TO, 2:4], target]), 75)
    box_plan = square_box(np.concatenate([states[s0 + TO - 1:s0 + TO, 0:4].reshape(2, 2),
                                          acts[s0 + TO - 1:s0 + TP], target]), 75)
    rng = np.random.default_rng(0)
    env = PushTKeypointsEnv(render_size=RS)
    env.reset()

    fig = plt.figure(figsize=(7.0, 2.75))
    w, gap, left, top, h = 0.112, 0.008, 0.02, 0.58, 0.32
    for j in range(TO):
        ax = fig.add_axes([left + j * (w + gap), top, w, h * 7 / 7])
        occ, latest = j in OCCLUDED, j == TO - 1
        frame(ax, crop(render(env, states[s0 + j], hide_block=occ), box_hist))
        if not occ:
            kp = kps[s0 + j].reshape(-1)
            if not latest:
                kp = kp + TAU * rng.standard_normal(kp.shape) * half_range
            x, y = to_px(kp.reshape(9, 2), box_hist)
            ax.scatter(x, y, s=5, color=INK if latest else ORANGE, edgecolor='white', linewidth=0.3, zorder=3,
                       clip_on=True)
        else:
            ax.text(0.5, 0.9, 'occluded\nflag −1', transform=ax.transAxes, ha='center', va='top',
                    fontsize=7.8, color=INK2)
        for sp in ax.spines.values():
            sp.set_color(BLUE if latest else '#cccccc'); sp.set_linewidth(1.6 if latest else 0.6)
        ax.set_title('t' if latest else f't−{TO - 1 - j}', fontsize=8.5, pad=2, color=INK2)
    x_end_past = left + (TO - 1) * (w + gap) - gap
    fig.text(left, 1.0, '(a) Observation history $O_t$, $T_o$ = 8', fontsize=9.8, weight='bold')
    fig.lines.append(plt.Line2D([left, x_end_past], [0.935, 0.935], transform=fig.transFigure, color=ORANGE, lw=1))
    fig.text((left + x_end_past) / 2, 0.945, 'past 7 frames: + τε, τ ~ U[0, 0.3] (models B, C)   ·   '
             'occluded: block keypoints = 0', ha='center', fontsize=8.1, color=ORANGE)
    fig.text(left + (TO - 1) * (w + gap) + w / 2, 0.945, 'clean', ha='center', fontsize=8.1, color=BLUE)
    fig.text(left, 0.545, 'orange dots: block keypoints the policy sees (noise at τ = 0.3); black: clean.',
             fontsize=7.8, color=INK2)

    axb = fig.add_axes([0.02, 0.03, 0.70, 0.46])
    axb.set_xlim(-12.5, TP + 0.5); axb.set_ylim(-3.0, 4.6); axb.axis('off')
    rows = [('action (2)', 2.0, 0.8), ('obs (20)', 0.6, 1.2), ('flag (1)', 0.0, 0.5)]
    for name, y, hgt in rows:
        axb.text(-0.4, y + hgt / 2, name, ha='right', va='center', fontsize=8.1, color=INK2)
        for c in range(TP):
            if name == 'action (2)':
                fc = BLUE if TO - 1 <= c < TO - 1 + TA else '#cfe2f8'
            else:
                fc = INK2 if c < TO else '#f3f3f3'
            axb.add_patch(Rectangle((c + 0.05, y), 0.9, hgt, fc=fc, ec='white', lw=0.4))
    axb.text(-12.4, 4.25, '(b) Inpainting denoiser over the horizon $T_p$ = 24', fontsize=9.8, weight='bold')
    for x0, x1, yb, lab in [(0, TO, -0.35, 'given: $O_t$ ($T_o$ = 8) + flag'),
                            (TO - 1, TO - 1 + TA, 3.05, 'executed $T_a$ = 8'),
                            (0, TP, -1.75, 'rest denoised from Gaussian noise (K = 100 DDPM steps)')]:
        up = yb > 2
        axb.plot([x0 + 0.05, x0 + 0.05, x1 - 0.05, x1 - 0.05],
                 [yb + (-0.12 if up else 0.12), yb, yb, yb + (-0.12 if up else 0.12)], color=INK2, lw=0.7)
        axb.text((x0 + x1) / 2, yb + (0.12 if up else -0.15), lab, ha='center', va='bottom' if up else 'top',
                 fontsize=8.1, color=BLUE if up else INK2)
    axb.add_patch(Rectangle((-12.4, 0.0), 7.2, 3.2, fc='white', ec=INK, lw=0.8))
    axb.text(-8.8, 2.45, 'CNN U-Net', ha='center', fontsize=8.5, weight='bold')
    axb.text(-8.8, 1.45, r'$\varepsilon_\theta(\mathbf{x}^k, k, g)$', ha='center', fontsize=10.4)
    axb.text(-8.8, 0.35, 'g = τ (C) or 0 (A, B)', ha='center', fontsize=7.2, color=INK2)
    axb.add_patch(FancyArrowPatch((-5.05, 1.6), (-4.3, 1.6), arrowstyle='->', mutation_scale=7, color=INK, lw=0.8))
    axb.text(-8.8, -0.7, '× K = 100', ha='center', fontsize=8.5, color=INK2)

    axc = fig.add_axes([0.765, 0.03, 0.215, 0.40])
    frame(axc, crop(render(env, states[s0 + TO - 1]), box_plan))
    px, py = to_px(acts[s0 + TO - 1: s0 + TP], box_plan)
    axc.plot(px, py, '-', color='#9dc8f7', lw=1.2, zorder=2)
    axc.plot(px[:TA], py[:TA], '-o', color=BLUE, lw=1.4, ms=2.2, zorder=3)
    for sp in axc.spines.values():
        sp.set_color('#cccccc'); sp.set_linewidth(0.6)
    fig.text(0.765, 0.52, '(c) Executed actions $A_t$', fontsize=9.8, weight='bold')
    fig.text(0.765, 0.475, 'bold: executed 8; light: rest of the plan', fontsize=7.8, color=INK2)

    os.makedirs(OUT, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(OUT, f'fig_method.{ext}'), dpi=300, bbox_inches='tight', facecolor='white')
    print('wrote', os.path.join(OUT, 'fig_method.pdf'), 'and fig_method.png')


if __name__ == '__main__':
    main()
