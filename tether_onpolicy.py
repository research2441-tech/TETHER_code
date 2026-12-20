"""On-policy split-conformal comparator (FSC-pi). Calibration scores are taken from the planner's own
closed-loop forecasts on the calibration partition (nominal regime), not from behaviour-policy rollouts;
the quantiles are then frozen for deployment. Results are written next to the main benchmark as 'FSCp'."""
import os, sys, pickle, time
os.environ.setdefault('XLA_FLAGS', '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import tether_experiments as tx, tether_run as tr, tether_calib as tc

WORK = tx.WORK
CAL_SEEDS = [0, 1, 2, 3]


def onpolicy_scores(ctx):
    fn = f'{WORK}/calibration_onpolicy.pkl'
    if os.path.exists(fn):
        return pickle.load(open(fn, 'rb'))
    raw = []
    for s in CAL_SEEDS:
        c = tr.make_controller(ctx, 'PFC', seed=100 + s)
        tr.run_episode(ctx, c, 'nominal', 100 + s, 'cal')
        raw += c.raw_log
        print('calibration episode', s, len(c.raw_log), flush=True)
    raw = np.array(raw)
    H = int(raw[:, 0].max()) + 1
    n = min(int((raw[:, 0] == h).sum()) for h in range(H))
    Sv, Sm, bv, bm = [], [], [], []
    for h in range(H):
        r = raw[raw[:, 0] == h][:n]
        b1 = (r[:, 2] - r[:, 1]).mean(); b2 = (r[:, 5] - r[:, 4]).mean()
        Sv.append(np.abs(r[:, 1] - (r[:, 2] - b1)) / np.maximum(r[:, 3], tc.SIG0))
        Sm.append(np.abs(r[:, 4] - (r[:, 5] - b2)) / np.maximum(r[:, 6], tc.SIG0))
        bv.append(b1); bm.append(b2)
    out = dict(cal_scores_v=np.array(Sv).T, cal_scores_m=np.array(Sm).T, cal_bias_v=np.array(bv), cal_bias_m=np.array(bm), n=n)
    pickle.dump(out, open(fn, 'wb'))
    return out


if __name__ == '__main__':
    ctx = tx.load_context()
    sc = onpolicy_scores(ctx)
    ctx2 = dict(ctx); ctx2.update({k: v for k, v in sc.items() if k != 'n'})
    outdir = f'{WORK}/results/main'
    for reg in tr.REGIMES:
        for s in tx.SEEDS:
            fn = f'{outdir}/FSCp__{reg}__{s}.pkl'
            if os.path.exists(fn):
                continue
            c = tr.make_controller(ctx2, 'FSC', seed=s); c.name = 'On-policy split-conformal twin'
            t0 = time.time(); res = tr.run_episode(ctx2, c, reg, s, 'eval')
            res.update(wall_s=time.time() - t0, name='FSCp', regime=reg, seed=s)
            pickle.dump(res, open(fn, 'wb'))
            print('FSCp', reg, s, f'{res["wall_s"]:.0f}s', flush=True)
