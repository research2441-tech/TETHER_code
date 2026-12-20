"""Detection study: log one-step residuals, ensemble spread and utilisation of every site while the
predict-then-optimise twin (no refit, so the stream continues past the shift) controls the estate,
then replay the logged streams through each monitor at several alarm thresholds.
Usage:  python tether_detect.py log      (writes work/results/detect/streams__<regime>__<seed>.pkl)
        python tether_detect.py score    (writes work/results/detect/detect_table.pkl)
"""
import os, sys, pickle, time
os.environ.setdefault('XLA_FLAGS', '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

WORK = os.environ.get('TETHER_WORK', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'work'))
OUT = f'{WORK}/results/detect'
SEEDS = [0, 1, 2]
MECH = ['gpu_degradation', 'link_failure', 'tier_outage', 'workload_swap', 'drift']     # twin mechanism changes
EXO = ['nominal', 'burst', 'carbon_shock', 'stale']                                     # no mechanism change


def log_streams():
    import tether_experiments as tx, tether_run as tr, tether_control as ct
    os.makedirs(OUT, exist_ok=True)
    ctx = tx.load_context()

    class Logged(ct.TwinMPC):
        def observe(self, t, x, info, u):
            self.util_log.append(np.asarray(x)[:, 2].astype(np.float32).copy())
            return super().observe(t, x, info, u)

    for reg in MECH + EXO:
        for s in SEEDS:
            fn = f'{OUT}/streams__{reg}__{s}.pkl'
            if os.path.exists(fn):
                continue
            c = tr.make_controller(ctx, 'PFC', seed=s)
            c.__class__ = Logged; c.util_log = []
            t0 = time.time()
            res = tr.run_episode(ctx, c, reg, s, 'eval')
            pickle.dump(dict(regime=reg, seed=s, t0=res['t0'], affected=res['affected'],
                             r=np.array(c.stream_r, np.float32), s=np.array(c.stream_s, np.float32),
                             u=np.array(c.util_log[:len(c.stream_r)], np.float32)), open(fn, 'wb'))
            print(reg, s, f'{time.time() - t0:.0f}s', flush=True)


def log_cal_streams():
    """Closed-loop residual streams of the deployed planner on the calibration partition (nominal),
    used as the on-policy monitor reference."""
    import tether_experiments as tx, tether_run as tr, tether_control as ct
    ctx = tx.load_context()

    class Logged(ct.TwinMPC):
        def observe(self, t, x, info, u):
            self.util_log.append(np.asarray(x)[:, 2].astype(np.float32).copy())
            return super().observe(t, x, info, u)

    R, U, S = [], [], []
    for s in [100, 101, 102, 103]:
        c = tr.make_controller(ctx, 'PFC', seed=s); c.__class__ = Logged; c.util_log = []
        tr.run_episode(ctx, c, 'nominal', s, 'cal')
        R.append(np.array(c.stream_r, np.float32)); S.append(np.array(c.stream_s, np.float32))
        U.append(np.array(c.util_log[:len(c.stream_r)], np.float32))
        print('cal stream', s, flush=True)
    pickle.dump(dict(ref_resid=np.stack(R), ref_util=np.stack(U), ref_spread=np.concatenate(S).mean(1)),
                open(f'{WORK}/reference_onpolicy.pkl', 'wb'))


def first_alarm(alarm_seq, t_start=0):
    """alarm_seq: list over steps of bool arrays. Returns (step, sites) of the first alarm at or after t_start."""
    for t in range(t_start, len(alarm_seq)):
        if alarm_seq[t].any():
            return t, np.where(alarm_seq[t])[0]
    return None, np.array([], int)


def replay(kind, thr, ep, ctx):
    import tether_calib as tc
    r, sp, u = ep['r'], ep['s'], ep['u']
    ref = ctx['ref_resid']
    if kind == 'ctm':
        m = tc.ConformalSR(ref, ctx['ref_util'], c=thr, seed=ep['seed'])
    elif kind == 'cusum':
        m = tc.CusumMonitor(ref.reshape(-1, ref.shape[-1]), h=thr)
    elif kind == 'threshold':
        m = tc.ThresholdMonitor(ref.reshape(-1, ref.shape[-1]), nsd=thr)
    elif kind == 'spread':
        m = tc.SpreadMonitor(ctx['ref_spread'], q=thr)
    al, loc = [], []
    for t in range(len(r)):
        if kind == 'ctm':
            a, R = m.update(r[t], u[t]); l = (R >= thr / 10.0) | a
            m.R[a] = 0.0                      # restart the statistic of an alarmed site
        elif kind == 'spread':
            a, _ = m.update(sp[t]); l = a
        elif kind == 'cusum':
            a, _ = m.update(r[t]); l = a; m.S[a] = 0.0
        else:
            a, _ = m.update(r[t]); l = a; m.cnt[a] = 0
        al.append(a.copy()); loc.append(l.copy())
    return al, loc


def score(onpolicy=False):
    import tether_experiments as tx
    ctx = tx.load_context()
    if onpolicy:
        ctx.update(pickle.load(open(f'{WORK}/reference_onpolicy.pkl', 'rb')))
    N = ctx['N']
    grids = {'ctm': [20.0, 200.0, 2000.0, 20000.0], 'cusum': [6.0, 12.0, 30.0, 60.0, 120.0],
             'threshold': [3.0, 4.0, 6.0, 8.0], 'spread': [0.95, 0.99, 0.999]}
    eps = [pickle.load(open(f'{OUT}/{f}', 'rb')) for f in sorted(os.listdir(OUT)) if f.startswith('streams__')]
    rows = []
    for kind, ths in grids.items():
        for thr in ths:
            for ep in eps:
                al, loc = replay(kind, thr, ep, ctx)
                T = len(al); t0 = ep['t0']; aff = np.where(np.asarray(ep['affected'], bool))[0]
                mech = ep['regime'] in MECH
                # false alarms: site-steps raising an alarm (rising edge) on sites/steps with no mechanism change
                fa = 0; site_steps = 0
                prev = np.zeros(N, bool)
                for t in range(T):
                    rise = al[t] & ~prev; prev = al[t]
                    if mech and t >= t0:
                        ok = np.ones(N, bool); ok[aff] = False
                        fa += int((rise & ok).sum()); site_steps += int(ok.sum())
                    else:
                        fa += int(rise.sum()); site_steps += N
                row = dict(kind=kind, thr=thr, regime=ep['regime'], seed=ep['seed'], mech=mech,
                           fa=fa, site_steps=site_steps)
                if mech:
                    ta, _ = first_alarm(al, t0)
                    hit = None
                    for t in range(t0, T):
                        if al[t][aff].any():
                            hit = t; break
                    row['delay'] = (hit - t0) if hit is not None else np.nan
                    row['detected'] = hit is not None
                    if hit is not None:
                        L = np.where(loc[hit])[0]
                        tp = len(np.intersect1d(L, aff))
                        row['prec'] = tp / max(len(L), 1); row['rec'] = tp / max(len(aff), 1)
                    else:
                        row['prec'] = np.nan; row['rec'] = 0.0
                rows.append(row)
        print(kind, 'done', flush=True)
    pickle.dump(rows, open(f'{OUT}/detect_table{"_onpolicy" if onpolicy else ""}.pkl', 'wb'))


if __name__ == '__main__':
    {'log': log_streams, 'score': score, 'logcal': log_cal_streams,
     'score_onpolicy': lambda: score(True)}[sys.argv[1]]()
