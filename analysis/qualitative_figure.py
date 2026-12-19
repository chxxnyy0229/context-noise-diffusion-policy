import argparse
import json
import os

import av
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUAL = os.path.join(ROOT, 'diffusion_policy', 'data', 'eval', 'qual')
OUT = os.path.join(ROOT, 'results', 'figures')
KEY = 'obs0_act0_occ0.085_pn0.3'
ROWS = [('control', 'A: control'), ('blind', 'B: context\nnoise aug.')]
BLUE, GRAY, INK, INK2 = '#257de0', '#8c8c8c', '#191919', '#666666'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 9.1, 'text.color': INK,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})


def occlusion_timeline(env_seed, n_steps, rate=0.085, lmin=3, lmax=7, seed_offset=7_000_000):
    rng = np.random.default_rng(seed_offset + 50_000_000 + env_seed)
    remaining, cooldown, occ = 0, False, []
    for _ in range(n_steps):
        if remaining == 0 and not cooldown and rng.random() < rate:
            remaining = int(rng.integers(lmin, lmax + 1))
        cooldown = False
        if remaining > 0:
            occ.append(True)
            remaining -= 1
            cooldown = remaining == 0
        else:
            occ.append(False)
    return np.array(occ)


def frames(path):
    with av.open(path) as c:
        return [f.to_ndarray(format='rgb24') for f in c.decode(video=0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--env_seed', default='100122')
    ap.add_argument('--seed', default='43')
    ap.add_argument('--n_cols', type=int, default=6)
    args = ap.parse_args()

    data = {}
    for arm, _ in ROWS:
        d = os.path.join(QUAL, f'{arm}_seed{args.seed}_e0200')
        vids = json.load(open(os.path.join(d, f'videos{KEY}.json')))
        score = json.load(open(os.path.join(d, 'results.json')))[KEY]['per_seed'][args.env_seed]
        data[arm] = (frames(os.path.join(d, vids[args.env_seed])), score)
    n = max(len(f) for f, _ in data.values())
    occ = occlusion_timeline(int(args.env_seed), n)
    cols = np.linspace(0, n - 1, args.n_cols).round().astype(int)

    fig = plt.figure(figsize=(7.0, 2.75))
    W, gap, left = 0.135, 0.008, 0.115
    for r, (arm, label) in enumerate(ROWS):
        fr, score = data[arm]
        y = 0.55 - r * 0.43
        fig.text(left - 0.01, y + 0.19, f'{label}\nscore {score:.2f}', ha='right', va='center', fontsize=9.1)
        for c, t in enumerate(cols):
            ax = fig.add_axes([left + c * (W + gap), y, W, 0.38])
            ax.imshow(fr[min(t, len(fr) - 1)])
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(GRAY if occ[t] else '#cccccc'); sp.set_linewidth(0.6)
            if occ[t]:
                ax.text(0.03, 0.97, 'occluded', transform=ax.transAxes, ha='left', va='top', fontsize=7.2,
                        color='white', bbox=dict(fc=GRAY, ec='none', pad=1.2))
            if r == 0:
                ax.set_title(f'step {t}', fontsize=8.5, color=INK2, pad=2)
    ax = fig.add_axes([left, 0.03, args.n_cols * (W + gap) - gap, 0.05])
    ax.set_xlim(0, n); ax.set_ylim(0, 1)
    ax.axhspan(0, 1, color='#f0f0f0', lw=0)
    starts = np.flatnonzero(np.diff(np.r_[0, occ.astype(int)]) == 1)
    ends = np.flatnonzero(np.diff(np.r_[occ.astype(int), 0]) == -1) + 1
    ax.broken_barh(list(zip(starts, ends - starts)), (0, 1), color=GRAY, lw=0)
    for t in cols:
        ax.axvline(t + 0.5, color=BLUE, lw=0.8)
    ax.set_yticks([]); ax.set_xticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.text(left - 0.01, 0.055, 'block occluded', ha='right', va='center', fontsize=7.8, color=INK2)
    os.makedirs(OUT, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(OUT, f'fig_qual.{ext}'), dpi=300, bbox_inches='tight', facecolor='white')
    print('wrote', os.path.join(OUT, 'fig_qual.pdf'), f'(occluded {occ.mean():.0%} of {n} steps; frames {cols.tolist()})')


if __name__ == '__main__':
    main()
