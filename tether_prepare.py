"""Behaviour logging, twin fitting and calibration probes (run once before the experiments).
Writes behaviour.npz, twin_params.pkl and calibration.pkl to TETHER_WORK and prints the one-step
accuracy of the twin against persistence on the calibration episodes."""
import os, sys, time, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import jax, jax.numpy as jnp
import tether_twin as tw, tether_run as tr

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('TETHER_DATA', os.path.join(HERE, 'data')) + '/'
WORK = os.environ.get('TETHER_WORK', os.path.join(HERE, 'work'))

if __name__ == '__main__':
    os.makedirs(WORK, exist_ok=True)
    ctx = tr.build_context(DATA); E = ctx['E']
    t0 = time.time()
    train = tr.log_behaviour(ctx, 80, 'fit', {'nominal': 0.7, 'burst': 0.3}, 1000)
    cal = tr.log_behaviour(ctx, 14, 'cal', {'nominal': 0.7, 'burst': 0.3}, 5000)
    np.savez_compressed(f'{WORK}/behaviour.npz', **{f'tr_{k}': v for k, v in train.items()}, **{f'cal_{k}': v for k, v in cal.items()})
    print('logged', round(time.time() - t0, 1), 's; behaviour v/m', np.round(train['V'].mean((0, 1)), 3), flush=True)
    ctx['ch_scale'] = train['X'].reshape(-1, 7).std(0) + 1e-3
    pairf, mask = [jnp.asarray(v) for v in E.pair_attributes()]
    aphys = jnp.asarray(tr.aphys_fn(E)); rt = tr.rt_fn(E)
    p0 = tw.init_params(jax.random.PRNGKey(0), E.N); site_w = jnp.asarray(ctx['site_w_np'])
    t0 = time.time()
    params, hist = tw.fit(p0, train, ctx['s'], pairf, mask, aphys, site_w, rt, steps=3000, B=12, L=6, lr=1.0e-3, seed=0, log_every=500)
    fit_min = (time.time() - t0) / 60
    print('fit minutes', round(fit_min, 2), [(i, round(v, 1)) for i, v in hist], flush=True)
    pickle.dump(jax.tree_util.tree_map(np.asarray, params), open(f'{WORK}/twin_params.pkl', 'wb'))
    tw.one_step_mean = jax.jit(tw.one_step_mean)
    ctx['params'] = params; ctx['train'] = train
    cp = tr.calibration_probes(ctx, cal, H=12, stride=2)
    cp['cusum_h'] = 60.0; cp['fit_minutes'] = fit_min
    pickle.dump(cp, open(f'{WORK}/calibration.pkl', 'wb'))
    print('raw ensemble 90% coverage', round(cp['raw_cov_v'], 3), 'bias_v', np.round(cp['cal_bias_v'], 3))
    At, _ = tw.adjacency(params, pairf, mask, aphys)
    ev, ep_ = [], []
    for e in range(cal['A'].shape[0]):
        X, A, U = cal['X'][e], cal['A'][e], cal['U'][e]
        for t in range(1, 287):
            xm, _ = tw.one_step_mean(params, jnp.asarray(X[t]), jnp.asarray(A[t]), jnp.asarray(U[t]), ctx['s'], At, rt)
            ev.append(np.abs(np.asarray(xm) - X[t + 1]).mean(0)); ep_.append(np.abs(X[t] - X[t + 1]).mean(0))
    print('one-step MAE per channel: twin', np.round(np.mean(ev, 0), 3), 'persistence', np.round(np.mean(ep_, 0), 3))
