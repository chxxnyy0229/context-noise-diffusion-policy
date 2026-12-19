import json
import os
import statistics as st
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tables import EVAL, EXP, ROOT, SEEDS, score

OUT = os.path.join(ROOT, 'results', 'figures')
BLUE, ORANGE, GRAY = '#257de0', '#f47230', '#8c8c8c'
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
CKPT = {0: ('epoch=0550', 0.969), 1: ('epoch=1400', 0.948), 2: ('epoch=3000', 0.903)}

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 9.8, 'axes.titlesize': 10.4, 'axes.labelsize': 9.8,
    'axes.edgecolor': INK2, 'axes.linewidth': 0.6, 'xtick.color': INK2, 'ytick.color': INK2,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'text.color': INK, 'axes.labelcolor': INK,
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
})


def panel_a(ax):
    xs = range(3)
    for i in xs:
        rows = [json.loads(l) for l in open(os.path.join(EXP, f'train_{i}', 'logs.json.txt')) if l.strip()]
        stable = [r['test/mean_score'] for r in rows if 'test/mean_score' in r and r['epoch'] >= 1000]
        log = json.load(open(os.path.join(EVAL, 'repro', f'train_{i}', 'eval_log.json')))
        per = [v for k, v in log.items() if k.startswith('test/sim_max_reward_')]
        se = st.stdev(per) / len(per) ** 0.5
        ax.plot(i - 0.18, CKPT[i][1], 'o', mfc='white', mec=GRAY, mew=1.2, ms=5,
                label='logged score at save time' if i == 0 else None)
        ax.errorbar(i, st.mean(stable), yerr=st.stdev(stable), fmt='s', color=ORANGE, ms=4.5, capsize=2,
                    elinewidth=1, label='log, stable-phase mean ± SD' if i == 0 else None)
        ax.errorbar(i + 0.18, log['test/mean_score'], yerr=se, fmt='o', color=BLUE, ms=5, capsize=2,
                    elinewidth=1, label='re-evaluation ± SE' if i == 0 else None)
    for y, lab in [(0.95, 'paper\nmax'), (0.91, 'paper\nlast 10')]:
        ax.axhline(y, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=0)
        ax.text(2.42, y + 0.002, lab, va='bottom', ha='left', fontsize=7.8, color=INK2)
    ax.set_xticks(list(xs), [f'run {i}' for i in xs])
    ax.set_xlim(-0.45, 2.95)
    ax.set_ylim(0.78, 1.0)
    ax.set_ylabel('Push-T score')
    ax.set_title('(a) Reproduction', loc='center')
    ax.legend(loc='lower left', fontsize=7.8, handletextpad=0.3, borderaxespad=0.1, labelspacing=0.3)


def bars(ax, labels, diffs, color):
    for j, d in enumerate(diffs):
        m, se = st.mean(d), st.stdev(d) / len(d) ** 0.5
        ax.bar(j, m, width=0.62, color=color, alpha=0.85, zorder=2)
        ax.errorbar(j, m, yerr=se, color=INK, capsize=2.5, elinewidth=1, zorder=3)
        ax.scatter([j - 0.12, j, j + 0.12], d, s=9, color='white', edgecolor=INK, linewidth=0.7, zorder=4)
        pad = 0.04 * (ax.get_ylim()[1] - ax.get_ylim()[0])
        y = max(m + se, max(d)) + pad / 2 if m >= 0 else min(m - se, min(d)) - pad / 2
        ax.text(j, y, f'{m:+.3f}'.replace('-', '\u2212'), ha='center', va='bottom' if m >= 0 else 'top',
                fontsize=7.5, color=INK)
    ax.axhline(0, color=INK2, lw=0.6, zorder=1)
    ax.set_xticks(range(len(labels)), labels, fontsize=8.5)
    ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)


def panel_b(ax):
    conds = [('clean', 'clean'), ('occ', 'occluded'), ('noise', 'noise\nonly'),
             ('occ+noise', 'occl.\n+ noise')]
    diffs = [[score('B', s, c) - score('A', s, c) for s in SEEDS] for c, _ in conds]
    ax.set_ylim(-0.07, 0.27)
    bars(ax, [l for _, l in conds], diffs, BLUE)
    ax.set_ylabel('B − A (score)')
    ax.set_title('(b) Context noise aug. − control', loc='center')


def panel_c(ax):
    d0 = [score('C', s, 'occ+noise') - score('B', s, 'occ+noise') for s in SEEDS]
    dt = [score('C', s, 'occ+noise, true tau') - score('B', s, 'occ+noise') for s in SEEDS]
    ax.set_ylim(-0.06, 0.06)
    bars(ax, ['τ = 0', 'true\nτ = 0.3'], [d0, dt], BLUE)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel('C − B (score)')
    ax.set_title('(c) τ-conditioned C − B', loc='center')


def main():
    if not os.path.exists(os.path.join(EXP, 'train_0', 'logs.json.txt')):
        sys.exit('public training logs missing: run ./p18_download.sh first')
    os.makedirs(OUT, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), gridspec_kw=dict(width_ratios=[1.3, 1.35, 0.75]))
    panel_a(axes[0]); panel_b(axes[1]); panel_c(axes[2])
    fig.tight_layout(w_pad=1.2)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(OUT, f'fig1.{ext}'), dpi=300, bbox_inches='tight', facecolor='white')
    print('wrote', os.path.join(OUT, 'fig1.pdf'), 'and fig1.png')


if __name__ == '__main__':
    main()
