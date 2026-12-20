"""Experiment harness: data partitions, behaviour-policy logging, twin fitting, calibration
probes, episode runner and metric extraction."""
import time, json, os, pickle
import numpy as np
import jax
import jax.numpy as jnp
import networkx as nx
import tether_data as td
import tether_env as te
import tether_twin as tw
import tether_calib as tc
import tether_control as ct

FIT_DAYS = (0, 36); CAL_DAYS = (36, 42); EVAL_DAYS = (43, 60)
FIT_C = (0, 213); CAL_C = (213, 244); EVAL_C = (250, 362)
REGIMES = ['nominal', 'burst', 'drift', 'gpu_degradation', 'link_failure', 'workload_swap', 'tier_outage', 'stale', 'carbon_shock']
CHANGE_REGIMES = ['drift', 'gpu_degradation', 'link_failure', 'workload_swap', 'tier_outage']
T_EP = 288
LOAD = 0.60


class Episode:
    def __init__(self, ctx, regime, seed, part='eval', topo_estate=None):
        E = topo_estate if topo_estate is not None else ctx['E']
        days = {'fit': FIT_DAYS, 'cal': CAL_DAYS, 'eval': EVAL_DAYS}[part]
        cdays = {'fit': FIT_C, 'cal': CAL_C, 'eval': EVAL_C}[part]
        tag = REGIMES.index(regime) if regime in REGIMES else 99
        rng = np.random.default_rng(100003 * seed + 7 * tag + {'fit': 1, 'cal': 2, 'eval': 3}[part])
        dd = rng.choice(np.arange(*days), 4, replace=False)
        cday = int(rng.integers(*cdays))
        W = te.Workload(ctx['agg'], E, int(dd[0]) * 288, T_EP, ctx['carbon'], cday * 288, LOAD, rng,
                        extra_days=[int(d) * 288 for d in dd[1:]])
        self.env = te.Env(E, W, regime, rng)
        self.env.swap_fac = ctx['swap_fac']
        self.E, self.W, self.seed, self.regime = E, W, seed, regime

    def exo(self, t):
        return self.env.exo(min(t, self.W.T + 29))


def rt_fn(E):
    """Operator's nominal routing structures (peer map of the intact backbone)."""
    G = E.G0; ne = E.ne
    peer = np.arange(ne)
    for i in range(ne):
        nb = list(G.neighbors(i))
        if nb:
            peer[i] = nb[int(np.argmax(E.n_gpu[nb]))]
    P = np.zeros((ne, ne), np.float32); P[np.arange(ne), peer] = 1.0
    hop = dict(nx.all_pairs_shortest_path_length(G))
    dh = np.array([[hop[i][g] for g in E.gateways] for i in range(ne)], np.float32)
    return (jnp.asarray(P), jnp.asarray(dh), jnp.asarray(E.n_gpu * td.DELTA, jnp.float32))


def aphys_fn(E):
    N, ne = E.N, E.ne
    A = np.zeros((N, N), np.float32)
    for u, v in E.G.edges():
        A[u, v] = A[v, u] = 1.0
    return A


def behaviour_action(x, rng, state, M, cl):
    """Exogenously randomised base policy: random global and cluster offsets resampled every
    12 steps plus per-site noise, independent of the observed state."""
    if state.get('k', 0) % 12 == 0:
        state['g'] = rng.normal(0, 0.8, 8); state['c'] = rng.normal(0, 0.5, (M, 8))
        state['g'][4] = rng.normal(-0.5, 1.0); state['g'][7] = rng.normal(-1.0, 1.0); state['g'][6] = rng.normal(-0.5, 1.0)
    state['k'] = state.get('k', 0) + 1
    lg = np.asarray(ct.base_logits(jnp.asarray(x))) + state['g'][None] + state['c'][cl] + rng.normal(0, 0.4, (x.shape[0], 8))
    return 1 / (1 + np.exp(-lg))


def build_context(D, seed=0):
    agg, nb, braw = td.load_burstgpt(D + 'BurstGPT_1.csv')
    carbon = td.load_carbon(D + 'lwa/data')
    topo = td.load_topology(D + 'topohub/data/sndlib/germany50.json')
    E = te.Estate(topo)
    # clusters: k-means on edge coordinates (6) plus one cluster of cloud regions
    rng = np.random.default_rng(seed); pos = E.pos; M_e = 6
    cen = pos[rng.choice(E.ne, M_e, replace=False)]
    for _ in range(50):
        lab = np.argmin(((pos[:, None] - cen[None]) ** 2).sum(-1), 1)
        cen = np.array([pos[lab == k].mean(0) if (lab == k).any() else cen[k] for k in range(M_e)])
    cl = np.r_[lab, np.full(E.nc, M_e)].astype(np.int32)
    # workload-swap factors from the Azure mixes (per-request GPU demand and prompt length ratios)
    def cost(p, o):
        return (p / td.R_PREFILL + o / td.R_DECODE).mean()
    bS = braw[braw.cls == 0]; bB = braw[braw.cls == 1]
    pc, oc = td.token_mix(D + 'azure2023_code.csv'); pv, ov = td.token_mix(D + 'azure2023_conv.csv')
    fS = cost(pc, oc) / cost(bS['Request tokens'].values, bS['Response tokens'].values)
    fB = cost(pv, ov) / cost(bB['Request tokens'].values, bB['Response tokens'].values)
    fP = pc.mean() / bS['Request tokens'].mean()
    # diurnal profile of each class over the fitting days (for the arrival forecast)
    prof = np.zeros((2, 288))
    for c in (0, 1):
        w = (agg[(c, 0)]['w'] + agg[(c, 1)]['w'])[FIT_DAYS[0] * 288:FIT_DAYS[1] * 288].reshape(-1, 288).mean(0)
        k = np.ones(9) / 9; prof[c] = np.convolve(np.r_[w[-4:], w, w[:4]], k, 'valid')
    ci = carbon[FIT_C[0] * 288:FIT_C[1] * 288, 0]
    ctx = dict(agg=agg, carbon=carbon, topo=topo, E=E, N=E.N, M=M_e + 1, cl=jnp.asarray(cl), cl_np=cl,
               swap_fac=(fS, fB, fP), profile=prof, carbon_q60=float(np.quantile(ci, 0.6)), aphys_fn=aphys_fn,
               s=jnp.asarray(np.stack([E.is_cloud.astype(np.float32), np.log1p(E.n_gpu) / np.log1p(E.n_gpu.max())], 1), jnp.float32),
               cn=jnp.asarray(E.n_gpu * td.DELTA, jnp.float32), ngpu=jnp.asarray(E.n_gpu, jnp.float32),
               pue=jnp.asarray(E.pue, jnp.float32), n_requests_raw=len(braw), rt_fn=rt_fn)
    pw = E.n_gpu * E.pue; ctx['site_w_np'] = (pw / pw.mean()).astype(np.float32)
    ctx['feat_fn'] = lambda x, a: np.array([x[:, 2].mean(), x[:, 3].mean(), a[:, 3].mean(), a[:, 4].mean(),
                                            (a[:, 2] / a[:, :3].sum(1)).mean(), a[:, 6].mean()])
    return ctx


def log_behaviour(ctx, n_ep, part, regimes_p, seed0):
    X, A, U, V = [], [], [], []
    for e in range(n_ep):
        rng = np.random.default_rng(seed0 + e)
        reg = rng.choice(list(regimes_p.keys()), p=list(regimes_p.values()))
        ep = Episode(ctx, reg, seed0 + e, part)
        env = ep.env; x = env.reset(); st = {}
        xs, as_, us, vs = [x], [], [], []
        for t in range(T_EP):
            a = behaviour_action(x, rng, st, ctx['M'], ctx['cl_np']).astype(np.float32)
            u = env.exo(t)
            x, info = env.step(a)
            xs.append(x); as_.append(a); us.append(u); vs.append((info['v'], info['m']))
        X.append(np.stack(xs)); A.append(np.stack(as_)); U.append(np.stack(us)); V.append(np.array(vs))
    return dict(X=np.stack(X).astype(np.float32), A=np.stack(A), U=np.stack(U).astype(np.float32), V=np.stack(V))


import functools


@functools.partial(jax.jit, static_argnames=('H',))
def rollout_actions(p, x0, Uh, Aseq, s, At, cn, ngpu, pue, rt, H):
    """Open-loop rollout of a fixed action sequence (calibration probes). Returns (K,H,5)."""
    N = x0.shape[0]
    x = jnp.broadcast_to(x0, (tw.K, N, tw.FX)); sb = jnp.broadcast_to(s, (tw.K, N, tw.FS))

    def body(x, inp):
        uh, a = inp
        ab = jnp.broadcast_to(a, (tw.K, N, tw.FA))
        xn = tw.step_all(p, x, ab, jnp.broadcast_to(uh, (tw.K, N, tw.FU)), sb, At, rt)
        return xn, jnp.stack(ct.accounting(xn, ab, uh, cn, ngpu, pue), -1)
    _, out = jax.lax.scan(body, x, (Uh, Aseq))
    return jnp.moveaxis(out, 0, 1)


def calibration_probes(ctx, cal, H=12, stride=2):
    """Scores of the constraint forecasts under the behaviour policy on disjoint calibration episodes,
    together with one-step residuals and spreads used as monitor references."""
    E = ctx['E']; p = ctx['params']
    pairf, mask = [jnp.asarray(v) for v in E.pair_attributes()]
    At, _ = tw.adjacency(p, pairf, mask, jnp.asarray(aphys_fn(E)))
    rt = rt_fn(E)
    sv, sm, ev, em, feats, resid, spread = [], [], [], [], [], [], []
    for e in range(cal['A'].shape[0]):
        X, A, U, V = cal['X'][e], cal['A'][e], cal['U'][e], cal['V'][e]
        for t in range(1, T_EP):
            xm, xs = tw.one_step_mean(p, jnp.asarray(X[t]), jnp.asarray(A[t]), jnp.asarray(U[t]), ctx['s'], At, rt)
            resid.append((np.abs(np.asarray(xm) - X[t + 1]) / ctx['ch_scale']).mean(-1))
            spread.append((np.asarray(xs) / ctx['ch_scale']).mean(-1))
        for t in range(1, T_EP - H, stride):
            # exogenous forecast: seasonal persistence from the previous step, carbon and calendar known
            Uh = U[t:t + H].copy(); prev = U[t - 1]
            tod0 = t - 1
            for h in range(H):
                for c in (0, 1):
                    Uh[h, :, c] = prev[:, c] * np.clip(ctx['profile'][c, (tod0 + 1 + h) % 288] / max(ctx['profile'][c, tod0 % 288], 1e-9), 0.3, 3.0)
            acc = np.asarray(rollout_actions(p, jnp.asarray(X[t]), jnp.asarray(Uh), jnp.asarray(A[t:t + H]), ctx['s'], At,
                                             ctx['cn'], ctx['ngpu'], ctx['pue'], rt, H=H))
            vk, mk = acc[..., 1], acc[..., 2]
            ev.append(vk.mean(0) - V[t:t + H, 0]); em.append(mk.mean(0) - V[t:t + H, 1])
            sv.append((vk.mean(0), vk.std(0), V[t:t + H, 0])); sm.append((mk.mean(0), mk.std(0), V[t:t + H, 1]))
            feats.append(ctx['feat_fn'](X[t], A[t]))
    bias_v = np.mean(ev, 0); bias_m = np.mean(em, 0)
    Sv = np.array([np.abs(tr - (mu - bias_v)) / np.maximum(sd, tc.SIG0) for mu, sd, tr in sv])
    Sm = np.array([np.abs(tr - (mu - bias_m)) / np.maximum(sd, tc.SIG0) for mu, sd, tr in sm])
    raw_cov = np.mean([np.abs(tr - mu) <= 1.645 * np.maximum(sd, 1e-12) for mu, sd, tr in sv])
    return dict(cal_scores_v=Sv, cal_scores_m=Sm, cal_bias_v=bias_v, cal_bias_m=bias_m, cal_feats=np.array(feats),
                ref_resid=np.array(resid).reshape(cal['A'].shape[0], T_EP - 1, -1), ref_util=cal['X'][:, 2:T_EP + 1, :, 2], ref_spread=np.array(spread).mean(1), raw_cov_v=raw_cov)


def make_controller(ctx, name, seed=0, **over):
    if name == 'LLR':
        return ct.Reactive(ctx)
    if name == 'CGT':
        return ct.CarbonGreedy(ctx)
    base = dict(
        PFC=dict(name='Predict-then-optimise twin', calib='none', screen=False, detector=None, refit=False),
        EPC=dict(name='Ensemble-penalised twin', calib='none', screen=False, lam_u=1.0, detector=None, refit=False),
        FSC=dict(name='Frozen split-conformal twin', calib='frozen', detector='spread', refit=False),
        WSC=dict(name='Weighted split-conformal twin', calib='weighted', detector=None, refit=False),
        TETHER=dict(name='TETHER', calib='online', detector='ctm', refit=True),
    )[name]
    kw = dict(base); kw.update(over); nm = kw.pop('name')
    return ct.TwinMPC(ctx, nm, seed=seed, **kw)


def run_episode(ctx, ctrl, regime, seed, part='eval', estate=None):
    ep = Episode(ctx, regime, seed, part, estate)
    env = ep.env; x = env.reset()
    if hasattr(ctrl, 'ctx') and estate is not None:
        pass
    ctrl.reset(ep)
    info_l = []
    for t in range(T_EP):
        a = ctrl.act(x, t, ep)
        u = env.exo(t)
        x, info = env.step(a)
        ctrl.observe(t, x, info, u) if isinstance(ctrl, ct.TwinMPC) else None
        info_l.append({k: info[k] for k in ('v', 'm', 'q', 'shed', 'co2', 'kwh', 'ttft_mean')})
    return summarise(ctx, ctrl, env, info_l)


def summarise(ctx, ctrl, env, info_l):
    v = np.array([i['v'] for i in info_l]); m = np.array([i['m'] for i in info_l]); q = np.array([i['q'] for i in info_l])
    co2 = np.array([i['co2'] for i in info_l]); tt = np.array([i['ttft_mean'] for i in info_l])
    r = -co2 / ct.CO2_REF - 0.3 * tt / te.SLO_TTFT
    ret = (r - ct.LAM_V * np.maximum(v - ct.EPS_V, 0) - ct.LAM_M * np.maximum(m - ct.EPS_M, 0) - ct.LAM_Q * np.maximum(q - ct.EPS_Q, 0)).sum()
    out = dict(viol=v.mean(), miss=m.mean(), qloss=q.mean(), shed=np.mean([i['shed'] for i in info_l]),
               co2=co2.sum(), kwh=np.sum([i['kwh'] for i in info_l]), ttft=tt.mean(), ttft_p95=np.percentile(tt, 95),
               ret=ret, t0=env.t0, affected=env.affected.tolist(), v_series=v.astype(np.float32), m_series=m.astype(np.float32),
               co2_series=co2.astype(np.float32))
    if isinstance(ctrl, ct.TwinMPC):
        out.update(ctrl_ms=1000 * np.mean(ctrl.t_ctrl), n_screen=ctrl.n_screen, alarms=ctrl.alarms, refits=ctrl.refits,
                   cov=np.array(ctrl.cov_log, dtype=np.float32) if ctrl.cov_log else np.zeros((0, 6), np.float32))
        if ctrl.log_streams:
            out.update(r_stream=np.array(ctrl.stream_r, np.float16), s_stream=np.array(ctrl.stream_s, np.float16))
    return out
