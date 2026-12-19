import json
import os
import statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL = os.path.join(ROOT, 'results', 'eval')
EXP = os.path.join(ROOT, 'diffusion_policy', 'data', 'exp')
OUT = os.path.join(ROOT, 'results', 'tables')
SEEDS = (42, 43, 44)
T95 = {2: 4.303}
EPOCH = '0200'

MODELS = {
    'A': {42: 'p12/control_to8_h24_ep200_e{E}', 43: 'p15/control_seed43_e{E}', 44: 'p15/control_seed44_e{E}'},
    'B': {s: f'p15/blind0.3_seed{s}_e{{E}}' for s in SEEDS},
    'C': {42: 'p14/pastonly_tau0.3_to8_h24_e{E}', 43: 'p15/pastonly0.3_seed43_e{E}',
          44: 'p15/pastonly0.3_seed44_e{E}'},
}
NAMES = {'A': 'A baseline', 'B': 'B context noise aug.', 'C': 'C tau-conditioned'}
COND = {
    'clean': 'obs0_act0',
    'occ': 'obs0_act0_occ0.085',
    'noise': 'obs0_act0_pn0.3',
    'occ+noise': 'obs0_act0_occ0.085_pn0.3',
    'occ (fresh)': 'obs0_act0_occ0.085_s200k',
    'occ+noise (fresh)': 'obs0_act0_occ0.085_pn0.3_s200k',
    'occ+noise, true tau': 'obs0_act0_occ0.085_pn0.3_tau0.3',
}


def load(model, seed, epoch=EPOCH):
    path = os.path.join(EVAL, MODELS[model][seed].format(E=epoch), 'results.json')
    return json.load(open(path))


POOLED = {'occ (pooled)': ('occ', 'occ (fresh)'), 'occ+noise (pooled)': ('occ+noise', 'occ+noise (fresh)')}


def score(model, seed, cond, epoch=EPOCH):
    if cond in POOLED:
        xs = [score(model, seed, c, epoch) for c in POOLED[cond]]
        return None if None in xs else sum(xs) / len(xs)
    r = load(model, seed, epoch)
    key = COND[cond]
    return r[key]['mean_score'] if key in r else None


def summary(xs):
    m = st.mean(xs)
    se = st.stdev(xs) / len(xs) ** 0.5
    t = T95[len(xs) - 1]
    return m, se, (m - t * se, m + t * se)


def fmt(m, se):
    return f'{m:+.3f} ± {se:.3f}'


def table(header, rows):
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    lines += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(lines)


def reproduction():
    out = []
    evals = []
    for i in range(3):
        log = json.load(open(os.path.join(EVAL, 'repro', f'train_{i}', 'eval_log.json')))
        evals.append(log['test/mean_score'])
    m, se, _ = summary(evals)
    out.append('Re-evaluation of the released checkpoints (authors\' eval.py, 50 test seeds from 4300000):')
    out.append(table(['run', 'train_0', 'train_1', 'train_2', 'mean ± SE'],
                     [['score'] + [f'{x:.3f}' for x in evals] + [f'{m:.3f} ± {se:.3f}']]))

    logs = [os.path.join(EXP, f'train_{i}', 'logs.json.txt') for i in range(3)]
    if not all(os.path.exists(p) for p in logs):
        out.append('\n(public training logs not found; run ./p18_download.sh to recompute the paper numbers)')
        return '\n'.join(out)
    rows, agg = [], {'max': [], 'last10': [], 'kmin10': []}
    for i, p in enumerate(logs):
        rows_i = [json.loads(l) for l in open(p) if l.strip()]
        ev = [(r['epoch'], r['test/mean_score'], r['train_loss']) for r in rows_i if 'test/mean_score' in r]
        s = [e[1] for e in ev]
        kmin = sorted(ev, key=lambda e: e[2])[:10]
        vals = dict(max=max(s), last10=st.mean(s[-10:]), kmin10=st.mean(e[1] for e in kmin))
        for k in agg:
            agg[k].append(vals[k])
        rows.append([f'train_{i}', len(ev), f'{vals["max"]:.3f}', f'{vals["last10"]:.3f}', f'{vals["kmin10"]:.3f}'])
    rows.append(['mean', '', f'{st.mean(agg["max"]):.3f}', f'{st.mean(agg["last10"]):.3f}',
                 f'{st.mean(agg["kmin10"]):.3f}'])
    rows.append(['paper (Table 1)', '', '0.95', '0.91', ''])
    out.append('\nRecomputed from the public training logs (evaluated every 50 epochs):')
    out.append(table(['run', '#evals', 'max', 'mean of last 10', 'mean of 10 lowest train loss'], rows))
    return '\n'.join(out)


def scores_table(epoch=EPOCH):
    conds = ['clean', 'occ', 'noise', 'occ+noise', 'occ+noise (fresh)', 'occ+noise (pooled)', 'occ+noise, true tau']
    rows = []
    for mdl in MODELS:
        row = [NAMES[mdl]]
        for c in conds:
            xs = [score(mdl, s, c, epoch) for s in SEEDS]
            row.append('–' if None in xs else f'{st.mean(xs):.3f}')
        rows.append(row)
    return table(['model'] + conds, rows)


def paired_table(a, b, conds, epoch=EPOCH):
    rows = []
    for c in conds:
        d = [score(b, s, c, epoch) - score(a, s, c, epoch) for s in SEEDS]
        m, se, (lo, hi) = summary(d)
        rows.append([c] + [f'{x:+.3f}' for x in d] + [fmt(m, se), f'[{lo:+.3f}, {hi:+.3f}]'])
    return table(['condition'] + [f'seed {s}' for s in SEEDS] + ['mean ± SE', '95% CI'], rows)


def recovery_table(epoch=EPOCH):
    rows = []
    for label, occ, on in [('pooled, 600 episodes', 'occ (pooled)', 'occ+noise (pooled)'),
                           ('seeds 100000-100299 (Table 2)', 'occ', 'occ+noise'),
                           ('fresh seeds 200000-200299 only', 'occ (fresh)', 'occ+noise (fresh)')]:
        loss, gain, R = [], [], []
        for s in SEEDS:
            l = score('A', s, occ, epoch) - score('A', s, on, epoch)
            g = score('B', s, on, epoch) - score('A', s, on, epoch)
            loss.append(l); gain.append(g)
            R.append(g / l if l >= 0.05 else float('nan'))
        m, se, _ = summary(R)
        rows.append([label, ' / '.join(f'{x:.3f}' for x in loss), ' / '.join(f'{x:.3f}' for x in gain),
                     ' / '.join(f'{x:.2f}' for x in R), f'{m:.2f} ± {se:.2f}',
                     f'{st.mean(gain) / st.mean(loss):.2f}'])
    return table(['env seeds', 'baseline loss (per seed)', 'B − A gain (per seed)', 'R (per seed)',
                  'R mean ± SE', 'R of means'], rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    sections = {
        'reproduction': reproduction(),
        'scores': f'Mean score over 3 seeds, epoch {int(EPOCH)}, 300 episodes per condition:\n' + scores_table(),
        'primary_endpoint': 'Recovery ratio R (proposal primary endpoint):\n' + recovery_table(),
        'b_minus_a': 'Paired difference B − A (context noise augmentation − baseline):\n' + paired_table(
            'A', 'B', ['clean', 'occ', 'noise', 'occ+noise (pooled)', 'occ+noise', 'occ+noise (fresh)']),
        'c_minus_b': 'Ablation, paired difference C − B (tau-conditioned evaluated with tau = 0 − context noise aug.):\n'
                     + paired_table('B', 'C', ['clean', 'occ', 'occ+noise']),
        'c_true_tau': 'Ablation, C with the true tau (0.3) − C with tau = 0, under occlusion + noise:\n'
                      + true_tau_table(),
        'epoch150': 'Checkpoint sensitivity (epoch 150, not the pre-specified checkpoint), C − B:\n'
                    + paired_table('B', 'C', ['occ+noise'], epoch='0150'),
    }
    for name, text in sections.items():
        open(os.path.join(OUT, f'{name}.md'), 'w').write(text + '\n')
        print(f'## {name}\n{text}\n')


def true_tau_table(epoch=EPOCH):
    d = [score('C', s, 'occ+noise, true tau', epoch) - score('C', s, 'occ+noise', epoch) for s in SEEDS]
    m, se, (lo, hi) = summary(d)
    return table([f'seed {s}' for s in SEEDS] + ['mean ± SE', '95% CI'],
                 [[f'{x:+.3f}' for x in d] + [fmt(m, se), f'[{lo:+.3f}, {hi:+.3f}]']])


if __name__ == '__main__':
    main()
