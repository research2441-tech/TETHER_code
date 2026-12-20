"""Result figures of the manuscript (grayscale), drawn from work/results.
Run as a script to write every figure to ./figs with the plain style below; the functions do not
change matplotlib settings, so a caller can apply its own style first."""
import os, sys, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter
import tether_analysis as ta

CTRL8 = ['LLR', 'CGT', 'PFC', 'EPC', 'FSC', 'FSCp', 'WSC', 'TETHER']
LAB = {'LLR': 'LLR', 'CGT': 'CGT', 'PFC': 'PFC', 'EPC': 'EPC', 'FSC': 'FSC', 'FSCp': 'FSC-π', 'WSC': 'WSC', 'TETHER': 'TETHER'}
REG_LAB = {'nominal': 'Nominal', 'burst': 'Burst', 'drift': 'Drift', 'gpu_degradation': 'GPU degradation', 'link_failure': 'Link failure',
           'workload_swap': 'Workload swap', 'tier_outage': 'Tier outage', 'stale': 'Stale telemetry', 'carbon_shock': 'Carbon shock'}
MARK = {'LLR': 's', 'CGT': 'D', 'PFC': 'v', 'EPC': '^', 'FSC': '<', 'FSCp': '>', 'WSC': 'P', 'TETHER': 'o'}
LS = {'FSC': ':', 'FSCp': '-.', 'WSC': '--', 'TETHER': '-', 'PFC': (0, (1, 1)), 'LLR': (0, (5, 2))}
FOCAL, OTHER = 'black', '#5A5A5A'


def plain_style():
    matplotlib.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                                'legend.fontsize': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                                'axes.titlelocation': 'left', 'savefig.dpi': 400, 'pdf.fonttype': 42, 'savefig.bbox': 'tight'})


def letter(ax, s, dx=-0.16, dy=1.03):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='left')


def _sym(ax):
    ax.set_yscale('symlog', linthresh=0.1, linscale=1.2); ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_locator(FixedLocator([0, 0.05, 0.1, 0.5, 1.0]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))


def benchmark(df):
    """(a) return relative to LLR per regime (shade = rank in row); (b) carbon and (c) violation per controller."""
    d = df[df.name.isin(CTRL8)]
    m = d.groupby(['regime', 'name']).ret.mean().unstack().reindex(index=ta.REGIMES, columns=CTRL8)
    rel = (m.sub(m['LLR'], axis=0)).div(m['LLR'].abs(), axis=0) * 100
    show = rel.drop(columns='LLR'); cols = list(show.columns); nC = len(cols)
    rank = m.drop(columns='LLR').rank(axis=1, ascending=False)
    fig = plt.figure(figsize=(7.2, 3.15))
    ax = fig.add_axes([0.125, 0.17, 0.47, 0.69]); axb = fig.add_axes([0.705, 0.17, 0.13, 0.69]); axc = fig.add_axes([0.855, 0.17, 0.13, 0.69], sharey=axb)
    for i in range(show.shape[0]):
        for j in range(nC):
            v = show.values[i, j]; rk = rank.values[i, j]; shade = 0.93 - 0.55 * (nC - rk) / (nC - 1)
            ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fc=str(shade), ec='white', lw=1.0))
            ax.text(j, i, f'{v:+.0f}'.replace('-', '−'), ha='center', va='center', fontsize=7,
                    color='white' if shade < 0.55 else 'black', fontweight='bold' if rk == 1 else 'normal')
    ax.set_xlim(-.5, nC - .5); ax.set_ylim(show.shape[0] - .5, -.5)
    ax.set_xticks(range(nC)); ax.set_xticklabels([LAB[c] for c in cols]); ax.set_yticks(range(show.shape[0])); ax.set_yticklabels([REG_LAB[r] for r in show.index])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title('Return change against LLR (%); shade = rank in row', loc='left')
    o = d.groupby('name')[['viol', 'co2']].mean().reindex(CTRL8)
    for k, c in enumerate(CTRL8):
        foc = c == 'TETHER'; kw = dict(marker=MARK[c], s=30 if foc else 22, facecolor=FOCAL if foc else 'white', edgecolor=FOCAL if foc else OTHER, lw=0.9, zorder=3)
        axb.hlines(k, 0, o.loc[c, 'co2'] / 1000, color='#BBBBBB', lw=0.8, zorder=1); axb.scatter(o.loc[c, 'co2'] / 1000, k, **kw)
        axc.hlines(k, 0.04, o.loc[c, 'viol'], color='#BBBBBB', lw=0.8, zorder=1); axc.scatter(o.loc[c, 'viol'], k, **kw)
    axb.set_ylim(len(CTRL8) - 0.5, -0.5); axb.set_yticks(range(len(CTRL8))); axb.set_yticklabels([LAB[c] for c in CTRL8]); axb.tick_params(axis='y', length=0)
    plt.setp(axc.get_yticklabels(), visible=False); axc.tick_params(axis='y', length=0)
    axb.set_xlim(0, 3.6); axb.set_xticks([0, 1, 2, 3]); axb.set_title('t CO$_2$/day', loc='left')
    axc.set_xscale('log'); axc.set_xlim(0.04, 0.45); axc.axvline(0.05, color='#6B6B6B', lw=0.8, ls=(0, (2, 2)))
    axc.xaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.3])); axc.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    axc.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); axc.set_title('TTFT violation', loc='left')
    letter(ax, 'a', -0.2); letter(axb, 'b', -0.62); letter(axc, 'c', -0.12)
    return fig, o


def coverage(raw, names=('FSC', 'FSCp', 'WSC', 'TETHER'), alpha=0.10):
    cv = ta.coverage(raw, names=names)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.75), gridspec_kw=dict(width_ratios=[1, 1.45], wspace=0.30))
    ax = axs[0]
    for n in names:
        g = cv[cv.name == n].groupby('h').mc.mean(); foc = n == 'TETHER'
        ax.plot(g.index, g.values, color=FOCAL if foc else OTHER, ls=LS[n], marker=MARK[n], ms=3.8, lw=1.4 if foc else 0.9,
                mfc=FOCAL if foc else 'white', clip_on=False)
    ax.axhline(alpha, color='#6B6B6B', lw=0.8, ls=(0, (2, 2))); _sym(ax)
    ax.set_xlabel('Forecast horizon (5-min steps)'); ax.set_ylabel('Realised miscoverage')
    ax.set_xticks([1, 3, 6, 9, 12]); ax.set_xlim(0.5, 12.5); ax.set_title('By horizon, all regimes', loc='left')
    ax = axs[1]
    regs = [r for r in ta.REGIMES if r in set(cv.regime)]; x = np.arange(len(regs)); off = np.linspace(-0.27, 0.27, len(names))
    for k, n in enumerate(names):
        g = cv[cv.name == n].groupby(['regime', 'seed']).mc.mean().reset_index(); foc = n == 'TETHER'
        for i, r in enumerate(regs):
            v = g[g.regime == r].mc.values
            ax.scatter(np.full(len(v), i + off[k]), v, marker=MARK[n], s=12 if foc else 10, facecolor=FOCAL if foc else 'white',
                       edgecolor=FOCAL if foc else OTHER, lw=0.7, zorder=3, clip_on=False)
    ax.axhline(alpha, color='#6B6B6B', lw=0.8, ls=(0, (2, 2)), zorder=1); _sym(ax)
    ax.set_xticks(x); ax.set_xticklabels([REG_LAB[r] for r in regs], rotation=30, ha='right')
    ax.set_title('Per regime and seed (horizons pooled)', loc='left'); ax.set_xlim(-0.6, len(regs) - 0.4)
    hs = [Line2D([], [], color=FOCAL if n == 'TETHER' else OTHER, ls=LS[n], marker=MARK[n], ms=4, mfc=FOCAL if n == 'TETHER' else 'white',
                 lw=1.2 if n == 'TETHER' else 0.9) for n in names]
    fig.legend(hs, [LAB[n] for n in names], loc='upper center', ncol=len(names), bbox_to_anchor=(0.5, 1.04), handlelength=2.4, columnspacing=1.6)
    return fig, axs, cv


def shift(raw, names=('FSC', 'FSCp', 'WSC', 'TETHER'), regs=('drift', 'gpu_degradation', 'link_failure', 'workload_swap', 'tier_outage'), lo=-6, hi=16):
    """Miscoverage per hour of forecast issue, aligned at the change point (mechanism-change regimes)."""
    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    for n in names:
        M = []
        for (nm, reg, s), r in raw.items():
            if nm != n or reg not in regs or not len(r.get('cov', [])):
                continue
            c = np.asarray(r['cov'], float); b = np.floor((c[:, 0] - r['t0']) * 5 / 60).astype(int)
            mm = np.full(hi - lo, np.nan)
            for k in range(lo, hi):
                sel = b == k
                if sel.sum() >= 6:
                    mm[k - lo] = 1 - c[sel, 2].mean()
            M.append(mm)
        foc = n == 'TETHER'
        ax.plot(np.arange(lo, hi) + 0.5, np.nanmean(M, 0), color=FOCAL if foc else OTHER, ls=LS[n], lw=1.4 if foc else 0.9, marker=MARK[n], ms=3.2,
                markevery=2, mfc=FOCAL if foc else 'white')
    ax.axvline(0, color='#6B6B6B', lw=0.8, ls=(0, (2, 2))); ax.axhline(0.10, color='#9A9A9A', lw=0.7)
    _sym(ax); ax.set_xlim(lo, hi); ax.set_xticks([-6, 0, 6, 12]); ax.set_xlabel('Hours from mechanism change'); ax.set_ylabel('Realised miscoverage')
    hs = [Line2D([], [], color=FOCAL if n == 'TETHER' else OTHER, ls=LS[n], marker=MARK[n], ms=4, mfc=FOCAL if n == 'TETHER' else 'white', lw=1.2 if n == 'TETHER' else 0.9) for n in names]
    fig.legend(hs, [LAB[n] for n in names], loc='upper center', ncol=4, bbox_to_anchor=(0.55, 0.995), handlelength=2.0, columnspacing=0.9)
    fig.subplots_adjust(top=0.86)
    return fig


def detection(work):
    """(a) median delay against false alarms over a threshold sweep; (b) localisation at default thresholds."""
    d = pd.DataFrame(pickle.load(open(f'{work}/results/detect/detect_table.pkl', 'rb')))
    fa = d.groupby(['kind', 'thr']).apply(lambda g: 1e4 * g.fa.sum() / g.site_steps.sum()).rename('fa')
    m = d[d.mech]; det = m.groupby(['kind', 'thr']).agg(delay=('delay', 'median'))
    loc = m[m.regime.isin(['gpu_degradation', 'link_failure', 'tier_outage'])].groupby(['kind', 'thr']).agg(prec=('prec', 'mean'), rec=('rec', 'mean'))
    ds = pd.concat([fa, det, loc], axis=1).reset_index()
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.38))
    lab = {'ctm': 'Conformal SR', 'cusum': 'CUSUM', 'threshold': 'Threshold', 'spread': 'Ensemble spread'}; mk = {'ctm': 'o', 'cusum': 's', 'threshold': '^', 'spread': 'D'}
    for k in ['spread', 'threshold', 'cusum', 'ctm']:
        g = ds[(ds.kind == k) & ds.delay.notna()].sort_values('fa'); foc = k == 'ctm'
        axs[0].plot(g.fa, g.delay * 5, marker=mk[k], ms=4.5, lw=1.4 if foc else 0.9, color=FOCAL if foc else OTHER, mfc=FOCAL if foc else 'white', label=lab[k])
    axs[0].set_xscale('log'); axs[0].set_xlim(1.5, 500); axs[0].set_ylim(0, 330)
    axs[0].set_xlabel('False alarms per 10$^4$ site-steps'); axs[0].set_ylabel('Median detection delay (min)')
    axs[0].set_title('Delay against false alarms (threshold sweep)', loc='left'); axs[0].legend(loc='upper right')
    axs[0].text(0.02, 0.97, '↓ lower and left = better', transform=axs[0].transAxes, va='top', fontsize=7, color='#6B6B6B')
    dflt = {'ctm': 2000.0, 'cusum': 60.0, 'threshold': 4.0, 'spread': 0.99}; order = ['ctm', 'cusum', 'threshold', 'spread']; x = np.arange(4); w = 0.36
    P = [float(ds[(ds.kind == k) & (ds.thr == dflt[k])].prec.iloc[0]) for k in order]; R = [float(ds[(ds.kind == k) & (ds.thr == dflt[k])].rec.iloc[0]) for k in order]
    axs[1].bar(x - w / 2, P, w, color='white', edgecolor='black', lw=0.8, hatch='////', label='Precision'); axs[1].bar(x + w / 2, R, w, color='black', label='Recall')
    for i, (p, r) in enumerate(zip(P, R)):
        axs[1].text(i - w / 2, p + 0.02, f'{p:.2f}', ha='center', va='bottom', fontsize=7); axs[1].text(i + w / 2, r + 0.02, f'{r:.2f}', ha='center', va='bottom', fontsize=7)
    axs[1].set_xticks(x); axs[1].set_xticklabels(['Conformal\nSR', 'CUSUM', 'Threshold', 'Spread']); axs[1].set_ylim(0, 1.38); axs[1].set_yticks([0, .2, .4, .6, .8, 1])
    axs[1].set_ylabel('Localisation score'); axs[1].set_title('Localisation at default thresholds', loc='left'); axs[1].legend(loc='upper center', ncol=2)
    letter(axs[0], 'a'); letter(axs[1], 'b', -0.2)
    return fig


if __name__ == '__main__':
    import tether_fig_arch
    plain_style(); os.makedirs('figs', exist_ok=True)
    tether_fig_arch.draw('figs/fig_architecture.png')
    df, raw = ta.load('main')
    benchmark(df)[0].savefig('figs/fig_benchmark.png')
    coverage(raw)[0].savefig('figs/fig_coverage.png')
    shift(raw).savefig('figs/fig_shift.png')
    detection(ta.WORK).savefig('figs/fig_detection.png')
    print('figures written to ./figs')
