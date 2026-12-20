"""Batch runner. Usage:
    python tether_experiments.py --exp main --part 0 --nparts 2
Experiments: main (7 controllers x 9 regimes x 5 seeds), ablation (7 x 4 x 3), sensitivity, transfer.
Each job writes one pickle to work/results/<exp>/.
"""
import os, sys, argparse, pickle, time
os.environ.setdefault('XLA_FLAGS', '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import jax, jax.numpy as jnp
import tether_run as tr
import tether_twin as tw
import tether_env as te
import tether_data as td

WORK = os.environ.get('TETHER_WORK', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'work'))
DATA = os.environ.get('TETHER_DATA', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')) + '/'
SEEDS = [0, 1, 2, 3, 4]
MAIN_CTRL = ['LLR', 'CGT', 'PFC', 'EPC', 'FSC', 'WSC', 'TETHER']
ABL_REGIMES = ['nominal', 'burst', 'gpu_degradation', 'workload_swap']
ABLATIONS = {
    'full': {},
    'frozen_calibration': dict(calib='frozen'),
    'flat_online_calibration': dict(calib='online_flat'),
    'no_detector_no_refit': dict(detector=None, refit=False),
    'refit_resets_calibration': dict(reset_calib=True),
    'global_refit': dict(localised=False),
    'spread_detector': dict(detector='spread', refit=False),
    'no_admission_degradation': dict(admission=False),
}
SENS = {'alpha': [0.05, 0.10, 0.20], 'eta': [0.01, 0.05, 0.20], 'c_alarm': [200.0, 2000.0, 20000.0]}


def load_context():
    ctx = tr.build_context(DATA)
    b = np.load(f'{WORK}/behaviour.npz')
    train = {k[3:]: b[k] for k in b.files if k.startswith('tr_')}
    ctx['ch_scale'] = train['X'].reshape(-1, 7).std(0) + 1e-3
    ctx['train'] = train
    ctx['params'] = jax.tree_util.tree_map(jnp.asarray, pickle.load(open(f'{WORK}/twin_params.pkl', 'rb')))
    cp = pickle.load(open(f'{WORK}/calibration.pkl', 'rb'))
    ctx.update(cp)
    ctx['cusum_h'] = cp['cusum_h']
    return ctx


def jobs(exp):
    J = []
    if exp == 'main':
        for reg in tr.REGIMES:
            for s in SEEDS:
                for c in MAIN_CTRL:
                    J.append((c, reg, s, {}))
    elif exp == 'ablation':
        for reg in ABL_REGIMES:
            for s in SEEDS[:3]:
                for name, over in ABLATIONS.items():
                    if name == 'full':
                        continue
                    J.append(('TETHER:' + name, reg, s, over))
    elif exp == 'sensitivity':
        for par, vals in SENS.items():
            for v in vals:
                if v == {'alpha': 0.10, 'eta': 0.05, 'c_alarm': 2000.0}[par]:
                    continue  # default setting: taken from the main benchmark
                for reg in ['nominal', 'gpu_degradation']:
                    for s in SEEDS[:2]:
                        J.append((f'TETHER:{par}={v}', reg, s, {par: v}))
    elif exp == 'transfer':
        for topo in ['geant', 'janos-us']:
            for s in SEEDS[:2]:
                for c in ['LLR', 'PFC', 'FSC', 'TETHER']:
                    J.append((c + '@' + topo, 'nominal', s, {}))
                    J.append((c + '@' + topo, 'gpu_degradation', s, {}))
    return J


def run_job(ctx, job, outdir):
    name, reg, seed, over = job
    fn = f"{outdir}/{name.replace(':', '__').replace('=', '-').replace('@', '_at_')}__{reg}__{seed}.pkl"
    if os.path.exists(fn):
        return
    base = name.split(':')[0].split('@')[0]
    estate = None
    if '@' in name:
        topo = td.load_topology(f"{DATA}topohub/data/sndlib/{name.split('@')[1]}.json")
        estate = te.Estate(topo, edge_gpus_total=int(320 * topo['n'] / 50))
        ctx = dict(ctx); ctx = adapt_context(ctx, estate)
    ctrl = tr.make_controller(ctx, base, seed=seed, **over)
    t0 = time.time()
    res = tr.run_episode(ctx, ctrl, reg, seed, 'eval', estate)
    res['wall_s'] = time.time() - t0; res['name'] = name; res['regime'] = reg; res['seed'] = seed
    pickle.dump(res, open(fn, 'wb'))


def adapt_context(ctx, E):
    """A fitted twin applied unchanged to another substrate: only static attributes are recomputed;
    mechanism codes are set to zero (no site of the new substrate was seen during fitting)."""
    import tether_calib as tc
    ctx['E'] = E; ctx['N'] = E.N
    rng = np.random.default_rng(0); pos = E.pos; M_e = 6
    cen = pos[rng.choice(E.ne, M_e, replace=False)]
    for _ in range(50):
        lab = np.argmin(((pos[:, None] - cen[None]) ** 2).sum(-1), 1)
        cen = np.array([pos[lab == k].mean(0) if (lab == k).any() else cen[k] for k in range(M_e)])
    cl = np.r_[lab, np.full(E.nc, M_e)].astype(np.int32)
    ctx['cl'] = jnp.asarray(cl); ctx['cl_np'] = cl
    ctx['s'] = jnp.asarray(np.stack([E.is_cloud.astype(np.float32), np.log1p(E.n_gpu) / np.log1p(E.n_gpu.max())], 1), jnp.float32)
    ctx['cn'] = jnp.asarray(E.n_gpu * td.DELTA, jnp.float32); ctx['ngpu'] = jnp.asarray(E.n_gpu, jnp.float32)
    ctx['pue'] = jnp.asarray(E.pue, jnp.float32)
    pw = E.n_gpu * E.pue; ctx['site_w_np'] = (pw / pw.mean()).astype(np.float32)
    p = dict(ctx['params']); p['z'] = jnp.zeros((E.N, tw.FZ)); ctx['params'] = p
    # monitor references: each new site takes the calibration residual and utilisation columns of a randomly drawn fitted site
    idx = rng.choice(ctx['ref_resid'].shape[2], E.N)
    ctx['ref_resid'] = ctx['ref_resid'][:, :, idx]; ctx['ref_util'] = ctx['ref_util'][:, :, idx]
    ctx['train'] = {k: v for k, v in ctx['train'].items()}
    tr_ = ctx['train']
    if tr_['X'].shape[2] != E.N:
        ctx['train'] = dict(X=np.zeros((4, 30, E.N, 7), np.float32), A=np.zeros((4, 29, E.N, 8), np.float32),
                            U=np.zeros((4, 29, E.N, tw.FU), np.float32))
    return ctx


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', default='main'); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
    a = ap.parse_args()
    outdir = f'{WORK}/results/{a.exp}'; os.makedirs(outdir, exist_ok=True)
    ctx = load_context()
    J = jobs(a.exp)[a.part::a.nparts]
    t0 = time.time()
    for k, j in enumerate(J):
        try:
            run_job(ctx, j, outdir)
        except Exception as e:
            import traceback
            open(f'{outdir}/ERR__{j[0].replace(":", "__")}__{j[1]}__{j[2]}.txt', 'w').write(traceback.format_exc())
        print(f'[{a.exp} part {a.part}] {k + 1}/{len(J)} {j[0]} {j[1]} {j[2]} {time.time() - t0:.0f}s', flush=True)
