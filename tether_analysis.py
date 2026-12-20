"""Reads the per-episode result files and builds every table and statistic quoted in the manuscript."""
import os, pickle, glob
import numpy as np
import pandas as pd
import tether_stats as st

WORK = os.environ.get('TETHER_WORK', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'work'))
REGIMES = ['nominal', 'burst', 'drift', 'gpu_degradation', 'link_failure', 'workload_swap', 'tier_outage', 'stale', 'carbon_shock']
CTRL = ['LLR', 'CGT', 'PFC', 'EPC', 'FSC', 'WSC', 'TETHER']
SCALARS = ['ret', 'viol', 'miss', 'qloss', 'shed', 'co2', 'kwh', 'ttft', 'ttft_p95']


def load(exp):
    rows, raw = [], {}
    for f in sorted(glob.glob(f'{WORK}/results/{exp}/*.pkl')):
        if os.path.basename(f).startswith(('streams__', 'detect_')):
            continue
        r = pickle.load(open(f, 'rb'))
        key = (r['name'], r['regime'], r['seed']); raw[key] = r
        rows.append({'name': r['name'], 'regime': r['regime'], 'seed': r['seed'],
                     **{k: float(r[k]) for k in SCALARS},
                     'ctrl_ms': float(r.get('ctrl_ms', np.nan)), 'n_screen': r.get('n_screen', np.nan),
                     'n_alarms': len(r.get('alarms', [])), 'n_refits': len(r.get('refits', [])),
                     'wall_s': r.get('wall_s', np.nan)})
    return pd.DataFrame(rows), raw


def main_table(df):
    g = df.groupby(['name', 'regime'])[SCALARS].agg(['mean', 'std'])
    return g


def overall(df, names=CTRL):
    d = df[df.name.isin(names)]
    return d.groupby('name')[SCALARS + ['ctrl_ms']].mean().reindex(names)


def paired_tests(df, ref='TETHER', others=('LLR', 'CGT', 'PFC', 'EPC', 'FSC', 'WSC'), metric='ret', regimes=REGIMES):
    piv = df[df.regime.isin(regimes)].pivot_table(index=['regime', 'seed'], columns='name', values=metric).dropna()
    out = []
    for o in others:
        a, b = piv[ref].values, piv[o].values
        W, p = st.wilcoxon(a, b)
        lo, hi = st.bca_ci(a - b)
        out.append(dict(comparator=o, n=len(a), mean_diff=float((a - b).mean()), ci_lo=float(lo), ci_hi=float(hi),
                        W=W, p=p, delta=float(st.cliffs_delta(a, b)), wins=int((a > b).sum())))
    t = pd.DataFrame(out); t['p_holm'] = st.holm(t.p.values)
    fr = st.friedman(*[piv[c].values for c in [ref, *others]])
    ranks = piv[[ref, *others]].rank(axis=1, ascending=False).mean()
    return t, fr, ranks


def coverage(raw, names=('FSC', 'WSC', 'TETHER'), alpha=0.10):
    """Miscoverage of the TTFT-violation bound per horizon index, per controller and regime."""
    rows = []
    for (n, reg, s), r in raw.items():
        if n not in names or 'cov' not in r or len(r['cov']) == 0:
            continue
        c = np.asarray(r['cov'], float)          # t_issue, h, cov_v, width_v, cov_m, cov_m_frozen
        for h in range(int(c[:, 1].max()) + 1):
            k = c[:, 1] == h
            rows.append(dict(name=n, regime=reg, seed=s, h=h + 1, mc=1 - c[k, 2].mean(), width=c[k, 3].mean(),
                             mc_m=1 - c[k, 4].mean(), n=int(k.sum())))
    return pd.DataFrame(rows)


def running_miscoverage(r, h=None, win=36):
    c = np.asarray(r['cov'], float)
    if h is not None:
        c = c[c[:, 1] == h - 1]
    order = np.argsort(c[:, 0], kind='stable'); c = c[order]
    t = c[:, 0]; miss = 1 - c[:, 2]
    T = int(t.max()) + 1; per = np.full(T, np.nan)
    for k in range(T):
        sel = (t > k - win) & (t <= k)
        if sel.any():
            per[k] = miss[sel].mean()
    return per


def detection_summary():
    rows = pickle.load(open(f'{WORK}/results/detect/detect_table.pkl', 'rb'))
    d = pd.DataFrame(rows)
    fa = d.groupby(['kind', 'thr']).apply(lambda g: 1e4 * g.fa.sum() / g.site_steps.sum()).rename('fa_per_1e4')
    m = d[d.mech]
    det = m.groupby(['kind', 'thr']).agg(detected=('detected', 'mean'), delay_med=('delay', 'median'))
    loc = m[m.regime.isin(['gpu_degradation', 'link_failure', 'tier_outage'])].groupby(['kind', 'thr']).agg(
        prec=('prec', 'mean'), rec=('rec', 'mean'))
    return pd.concat([fa, det, loc], axis=1).reset_index(), d
