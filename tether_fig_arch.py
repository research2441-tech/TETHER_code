"""Fig. 1: closed-loop organisation of TETHER (grayscale schematic with orthogonal connectors)."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

C1, C2, C3 = (0.03, 0.31), (0.37, 0.63), (0.69, 0.97)
TOP, MID, BOT = (0.70, 0.93), (0.40, 0.63), (0.09, 0.32)


def box(ax, col, row, title, lines, fill='#FFFFFF', lw=1.0):
    x0, x1 = col; y0, y1 = row
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle='round,pad=0.006,rounding_size=0.012', fc=fill, ec='#222222', lw=lw))
    ax.text((x0 + x1) / 2, y1 - 0.03, title, ha='center', va='top', fontsize=8, fontweight='bold')
    for k, l in enumerate(lines):
        ax.text((x0 + x1) / 2, y1 - 0.078 - 0.041 * k, l, ha='center', va='top', fontsize=7)


def path(ax, pts, label=None, lpos=None, dashed=False, ha='center', va='bottom', head=True):
    ls = (0, (4, 2.5)) if dashed else '-'
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color='#111111', lw=1.0, ls=ls, solid_capstyle='butt')
    a = FancyArrowPatch(pts[-2], pts[-1], arrowstyle='-|>' if head else '-', mutation_scale=9, lw=1.0, color='#111111', ls=ls, shrinkA=0, shrinkB=1)
    ax.add_patch(a)
    if label:
        ax.text(lpos[0], lpos[1], label, ha=ha, va=va, fontsize=7, color='#222222', bbox=dict(fc='white', ec='none', pad=0.8))


def draw(path_out, width=7.2, height=4.3):
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    box(ax, C1, TOP, 'Serving estate (plant)', ['50 edge GPU pools, 4 cloud regions', 'classes S and B, two model tiers', 'queues, TTFT, energy, carbon'], fill='#EDEDED')
    box(ax, C2, TOP, 'Exogenous drivers', ['LLM request arrivals', 'grid carbon intensity', 'time of day'], fill='#F7F7F7')
    box(ax, C3, TOP, 'Analytic accounting', ['routing of offered work', 'energy and carbon, Eq. (7)', 'constraint values, Eq. (8)'], fill='#F7F7F7')
    box(ax, C1, MID, 'Action-conditioned twin', ['gated couplings, site codes', 'five heads, one-step model', 'multi-step rollouts'], lw=1.3)
    box(ax, C2, MID, 'Hierarchical planner', ['global and cluster offsets', 'search on debiased forecast', 'admission and degradation'], lw=1.3)
    box(ax, C3, MID, 'Admissibility screen', ['upper bound with current Q_h', 'conservative plan only if it', 'lowers the bound by more than ϰ'], lw=1.3)
    box(ax, C1, BOT, 'Localised refit', ['codes of the sites in L,', 'gate scorer, output heads', 'conservative mode until done'], fill='#DADADA', lw=1.6)
    box(ax, C2, BOT, 'Conformal e-detector', ['block residuals, Mondrian p', 'Shiryaev-Roberts per site', 'alarm and localised set L'], fill='#DADADA', lw=1.6)
    box(ax, C3, BOT, 'Online calibrator', ['one quantile per horizon', 'update when forecasts mature', 'kept across every refit'], fill='#DADADA', lw=1.6)
    # drivers feed the plant and the accounting
    path(ax, [(C2[0], 0.815), (C1[1], 0.815)])
    path(ax, [(C2[1], 0.815), (C3[0], 0.815)])
    # plant telemetry to twin
    path(ax, [(0.17, TOP[0]), (0.17, MID[1])], 'telemetry x(t)', (0.185, 0.665), ha='left', va='center')
    # twin and planner exchange forecasts and candidate plans
    path(ax, [(C1[1], 0.555), (C2[0], 0.555)], 'forecasts', (0.34, 0.565), va='bottom')
    path(ax, [(C2[0], 0.465), (C1[1], 0.465)], 'candidates', (0.34, 0.455), va='top')
    # accounting supplies the planner's objective terms
    path(ax, [(0.76, TOP[0]), (0.76, 0.665), (0.55, 0.665), (0.55, MID[1])], 'carbon, constraints', (0.655, 0.672), va='bottom')
    # plan to the screen
    path(ax, [(C2[1], 0.515), (C3[0], 0.515)], 'plan', (0.66, 0.525), va='bottom')
    # screened action closes the loop on the plant (routed around the right and top edges)
    path(ax, [(C3[1], 0.515), (0.99, 0.515), (0.99, 0.975), (0.10, 0.975), (0.10, TOP[1])], 'action a(t)', (0.55, 0.977), va='center')
    # calibrator quantiles to the screen
    path(ax, [(0.83, BOT[1]), (0.83, MID[0])], 'Q_h, β_h', (0.845, 0.36), ha='left', va='center')
    # planner forecasts mature against realised constraint values in the calibrator
    path(ax, [(0.55, MID[0]), (0.55, 0.36), (0.75, 0.36), (0.75, BOT[1])], 'matured forecasts', (0.65, 0.368), va='bottom')
    # twin residuals to the detector
    path(ax, [(0.24, MID[0]), (0.24, 0.36), (0.45, 0.36), (0.45, BOT[1])], 'residuals r_i(t)', (0.345, 0.368), va='bottom')
    # detector alarm to refit
    path(ax, [(C2[0], 0.205), (C1[1], 0.205)], 'alarm, L', (0.34, 0.213), va='bottom')
    # refit returns parameters to the twin
    path(ax, [(0.10, BOT[1]), (0.10, MID[0])], 'parameters', (0.115, 0.36), ha='left', va='center')
    # dashed: the refit does not reach the calibrator
    path(ax, [(0.17, BOT[0]), (0.17, 0.035), (0.83, 0.035), (0.83, BOT[0])], 'calibrator state carried across the refit (Proposition 1)', (0.50, 0.035), dashed=True, va='center')
    fig.savefig(path_out, dpi=400)
    return fig
