"""Controllers: heuristic comparators and the twin-based model-predictive family, of which
TETHER is one configuration (online horizon-indexed calibration + conformal e-detector +
localised refit + admission/degradation)."""
from functools import partial
import time
import numpy as np
import jax
import jax.numpy as jnp
import tether_twin as tw
import tether_calib as tc
from tether_env import SLO_TTFT, DEADLINE_B, P_IDLE, P_PEAK, P_SLEEP
from tether_data import DELTA

CO2_REF = 10.0
EPS_V, EPS_M, EPS_Q = 0.05, 0.10, 0.10
LAM_V, LAM_M, LAM_Q = 20.0, 5.0, 10.0
DISC = 0.96
REG_DIMS = np.array([2, 3, 4, 6])
G_MAX, C_MAX = 2.0, 1.5                 # offsets stay inside the range covered by the behaviour data       # regional tier: cloud share, activation, hold, degradation


# ------------------------------------------------------------------ action composition
def base_logits(x):
    occ = x[..., 2]; z = 0.0 * occ
    return jnp.stack([2.0 - 4.0 * occ, -1.5 + 4.0 * (occ - 0.6), -1.0 + 4.0 * (occ - 0.5), 2.0 + z,
                      -2.0 + z, z, -3.0 + 6.0 * (occ - 0.9), -6.0 + z], -1)


def accounting(x, a, u, cn, ngpu, pue):
    """Analytic bookkeeping on predicted telemetry: carbon (kg), constraint values, quality loss, TTFT."""
    util = x[..., 2]; alpha = 0.15 + 0.85 * a[..., 3]
    P = ngpu * (alpha * (P_IDLE + (P_PEAK - P_IDLE) * util) + (1 - alpha) * P_SLEEP) * pue
    co2 = (P * DELTA / 3.6e6 * u[..., 4] * 300.0 / 1000.0).sum(-1)
    LamS = jnp.expm1(x[..., 5]) * cn; LamB = jnp.expm1(x[..., 6]) * cn
    v = (LamS * (x[..., 3] > 1.0)).sum(-1) / jnp.maximum(LamS.sum(-1), 1e-9)
    m = (LamB * (x[..., 4] > 1.0)).sum(-1) / jnp.maximum(LamB.sum(-1), 1e-9)
    lS = u[..., 0] * cn; lB = u[..., 1] * cn
    q = (lS * a[..., 7] + a[..., 6] * (u[..., 2] * lS + u[..., 3] * lB)).sum(-1) / jnp.maximum((lS + lB).sum(-1), 1e-9)
    ttft = (LamS * x[..., 3]).sum(-1) / jnp.maximum(LamS.sum(-1), 1e-9) * SLO_TTFT
    back = ((jnp.expm1(x[..., 0]) + jnp.expm1(x[..., 1])) * cn).sum(-1) / cn.sum()   # backlog in intervals of estate capacity
    return co2, v, m, q, ttft, back


def guard_hold(a, x):
    """Deferral is allowed only while the deferrable backlog is far from its deadline."""
    return a.at[..., 4].multiply(jnp.clip(2.0 - 2.0 * x[..., 4], 0.0, 1.0))


@partial(jax.jit, static_argnames=('H',))
def rollout(p, x0, Uh, G, C, s, At, cl, amask, afix, cn, ngpu, pue, rt, H):
    """x0 (N,FX); Uh (H,N,FU); G (P,FA); C (P,M,FA). Returns per-step accounting with shape (K,P,H)."""
    P = G.shape[0]; N = x0.shape[0]
    x = jnp.broadcast_to(x0, (tw.K, P, N, tw.FX))
    sb = jnp.broadcast_to(s, (tw.K, P, N, tw.FS))
    off = G[:, None, :] + C[:, cl, :]                       # (P,N,FA)

    def body(x, uh):
        a = guard_hold(jax.nn.sigmoid(base_logits(x) + off[None]) * amask + afix, x)
        xn = tw.step_all(p, x, a, jnp.broadcast_to(uh, (tw.K, P, N, tw.FU)), sb, At, rt)
        acc = accounting(xn, a, uh, cn, ngpu, pue)
        return xn, jnp.stack(acc, -1)                       # (K,P,6)
    _, out = jax.lax.scan(body, x, Uh)                      # (H,K,P,5)
    return jnp.moveaxis(out, 0, 2)                          # (K,P,H,5)


W_TERM = 2.0


def objective(acc, bias_v, H, lam_u=0.0):
    """acc (K,P,H,6) -> (P,) planner score on the debiased point forecast, with a terminal cost on
    the backlog left at the end of the horizon (work deferred beyond the horizon is not free)."""
    co2, v, m, q, tt, back = [acc[..., i] for i in range(6)]
    r = -co2 / CO2_REF - 0.3 * tt / SLO_TTFT
    d = DISC ** np.arange(H)
    vm = v.mean(0) - bias_v[None, :H]
    J = (d * (r.mean(0) - LAM_V * np.maximum(vm - EPS_V, 0) - LAM_M * np.maximum(m.mean(0) - EPS_M, 0)
              - LAM_Q * np.maximum(q.mean(0) - EPS_Q, 0))).sum(-1)
    J = J - W_TERM * back.mean(0)[..., -1]
    if lam_u > 0:
        J = J - lam_u * (r * d).sum(-1).std(0) - lam_u * LAM_V * v.std(0).sum(-1)
    return J


# ------------------------------------------------------------------ heuristics
class Reactive:
    name = 'Least-loaded reactive'

    def __init__(self, ctx):
        self.N = ctx['N']

    def reset(self, episode):
        pass

    def act(self, x, t, ep):
        occ = x[:, 2]; a = np.zeros((self.N, 8))
        a[:, 0] = np.clip(1.2 - occ, 0, 1); a[:, 1] = np.clip(occ - 0.6, 0, 1) * 0.6; a[:, 2] = np.clip(occ - 0.5, 0, 1)
        a[:, 3] = 1.0; a[:, 6] = np.clip((occ - 0.95) * 5, 0, 1) * 0.3
        return a

    def observe(self, *a, **k):
        pass


class CarbonGreedy(Reactive):
    name = 'Carbon-greedy threshold'

    def __init__(self, ctx):
        super().__init__(ctx); self.th = ctx['carbon_q60']

    def act(self, x, t, ep):
        a = super().act(x, t, ep); occ = x[:, 2]
        dirty = ep.W.carbon[t, 0] > self.th
        a[:, 4] = np.where(dirty & (x[:, 4] < 0.7), 0.8, 0.0)
        a[:, 5] = 1.0
        a[:, 3] = np.clip(occ + 0.25, 0.4, 1.0)
        a[:, 2] = np.clip(a[:, 2] + (0.3 if dirty else 0.0), 0, 1)
        return a


# ------------------------------------------------------------------ model-predictive family
class TwinMPC:
    """calib in {'none','frozen','weighted','online','online_flat'}; detector in {None,'ctm','spread',
    'cusum','thresh'}; refit: localised partial refit after an alarm; reset_calib: restart the
    calibration after a refit (ablation); admission: whether degradation and shedding are allowed."""

    def __init__(self, ctx, name, calib='online', screen=True, lam_u=0.0, detector='ctm', refit=True,
                 localised=True, reset_calib=False, admission=True, alpha=0.10, eta=0.05, c_alarm=2000.0,
                 Hc=12, Hr=4, pc=3, pop=16, iters=2, seed=0, log_streams=True):
        self.ctx = ctx; self.name = name; self.calib_kind = calib; self.screen = screen; self.lam_u = lam_u
        self.det_kind = detector; self.do_refit = refit; self.localised = localised; self.reset_calib = reset_calib
        self.admission = admission; self.alpha = alpha; self.eta = eta; self.c_alarm = c_alarm
        self.Hc, self.Hr, self.pc, self.pop, self.iters = Hc, Hr, pc, pop, iters
        self.seed = seed; self.log_streams = log_streams
        N = ctx['N']; self.N = N
        am = np.ones(8, np.float32); af = np.zeros(8, np.float32)
        if not admission:
            am[6] = 0; am[7] = 0
        self.amask = jnp.asarray(am); self.afix = jnp.asarray(af)

    # -------------------------------------------------- episode set-up
    def reset(self, ep):
        c = self.ctx
        self.p = c['params']; self.rng = np.random.default_rng(self.seed + 7919 * ep.seed)
        self.E = ep.E; self.ep = ep
        self.pairf, self.mask = [jnp.asarray(v) for v in self.E.pair_attributes()]
        self.aphys = jnp.asarray(c['aphys_fn'](self.E))
        self.At, _ = tw.adjacency(self.p, self.pairf, self.mask, self.aphys)
        self.rt = c['rt_fn'](self.E)
        self.g = np.zeros(8, np.float32); self.C = np.zeros((c['M'], 8), np.float32)
        H = self.Hc
        if self.calib_kind == 'frozen':
            self.cal_v = tc.FrozenSplit(c['cal_scores_v'], self.alpha, c['cal_bias_v'])
        elif self.calib_kind == 'weighted':
            self.cal_v = tc.WeightedSplit(c['cal_scores_v'], c['cal_feats'], self.alpha, c['cal_bias_v'])
        elif self.calib_kind in ('online', 'online_flat'):
            Q0 = tc.FrozenSplit(c['cal_scores_v'], self.alpha, c['cal_bias_v']).Q
            cls = tc.OnlineHorizon if self.calib_kind == 'online' else tc.OnlineFlat
            self.cal_v = cls(Q0, c['cal_bias_v'], self.alpha, self.eta)
        else:
            self.cal_v = None
        Q0m = tc.FrozenSplit(c['cal_scores_m'], self.alpha, c['cal_bias_m']).Q
        self.cal_m_online = tc.OnlineHorizon(Q0m, c['cal_bias_m'], self.alpha, self.eta)   # coverage bookkeeping only
        self.cal_m_frozen = Q0m
        self.pending = {}            # t_issue -> (mean_v (H,), spread_v (H,), mean_m, spread_m, bound_v, Qv)
        self.cov_log = []            # (t_issue, h, covered_v, width_v, covered_m)
        self.raw_log = []            # (h, v_true, v_mean, v_spread, m_true, m_mean, m_spread)
        # monitors
        ref = c['ref_resid']; self.det = None
        if self.det_kind == 'ctm':
            self.det = tc.ConformalSR(ref, c['ref_util'], c=self.c_alarm, seed=self.seed)
        elif self.det_kind == 'spread':
            self.det = tc.SpreadMonitor(c['ref_spread'])
        elif self.det_kind == 'cusum':
            self.det = tc.CusumMonitor(ref.reshape(-1, ref.shape[-1]), h=c['cusum_h'])
        elif self.det_kind == 'thresh':
            self.det = tc.ThresholdMonitor(ref.reshape(-1, ref.shape[-1]))
        self.alarms = []; self.refits = []; self.cons_sites = np.zeros(self.N, bool); self.refit_at = None
        self.buf_x, self.buf_a, self.buf_u = [], [], []
        self.stream_r, self.stream_s, self.stream_R = [], [], []
        self.last = None; self.n_screen = 0; self.t_ctrl = []
        self.u_prev = ep.exo(0)

    # -------------------------------------------------- exogenous forecast
    def forecast_exo(self, t, H):
        ep = self.ep; prof = self.ctx['profile']; T = len(ep.W.tod)
        U = np.repeat(self.u_prev[None], H, 0).copy()
        tod_prev = int(round(ep.W.tod[max(t - 1, 0)] * 288)) % 288
        for h in range(H):
            tt = min(t + h, T - 1); tod = int(round(ep.W.tod[tt] * 288)) % 288
            for c in (0, 1):
                ratio = np.clip(prof[c, tod] / max(prof[c, tod_prev], 1e-9), 0.3, 3.0)
                U[h, :, c] = self.u_prev[:, c] * ratio
            ex = ep.exo(tt); U[h, :, 4:] = ex[:, 4:]
        return U.astype(np.float32)

    def _roll(self, x, U, G, C, H):
        c = self.ctx
        return np.asarray(rollout(self.p, jnp.asarray(x), jnp.asarray(U[:H]), jnp.asarray(G), jnp.asarray(C),
                                  c['s'], self.At, c['cl'], self.amask, self.afix, c['cn'], c['ngpu'], c['pue'], self.rt, H=H))

    def _bias_v(self):
        if self.cal_v is None:
            return np.zeros(self.Hc)
        return self.cal_v.bias

    # -------------------------------------------------- planning
    def _cem_global(self, x, U):
        mu = self.g.copy(); sd = np.full(8, 0.6, np.float32)
        if not self.admission:
            sd[6:] = 0.0
        best = (None, -1e18)
        for it in range(self.iters):
            G = np.clip(mu[None] + sd[None] * self.rng.standard_normal((self.pop, 8)), -G_MAX, G_MAX).astype(np.float32)
            G[0] = self.g
            C = np.repeat(self.C[None], self.pop, 0)
            acc = self._roll(x, U, G, C, self.Hc)
            J = objective(acc, self._bias_v(), self.Hc, self.lam_u)
            el = np.argsort(-J)[:self.pop // 4]
            mu = 0.5 * mu + 0.5 * G[el].mean(0); sd = np.maximum(0.5 * sd + 0.5 * G[el].std(0), 0.05)
            if J[el[0]] > best[1]:
                best = (G[el[0]].copy(), J[el[0]])
        self.g = best[0]

    def _cem_regional(self, x, U):
        M = self.C.shape[0]; dims = REG_DIMS if self.admission else REG_DIMS[:3]
        mu = self.C[:, dims].copy(); sd = np.full_like(mu, 0.5)
        best = (self.C.copy(), -1e18)
        for it in range(1):
            Cs = np.repeat(self.C[None], self.pop, 0)
            Cs[:, :, dims] = np.clip(mu[None] + sd[None] * self.rng.standard_normal((self.pop,) + mu.shape), -C_MAX, C_MAX)
            Cs[0] = self.C
            G = np.repeat(self.g[None], self.pop, 0)
            acc = self._roll(x, U, G, Cs.astype(np.float32), self.Hr)
            J = objective(acc, self._bias_v(), self.Hr, self.lam_u)
            el = np.argsort(-J)[:self.pop // 4]
            mu = 0.5 * mu + 0.5 * Cs[el][:, :, dims].mean(0); sd = np.maximum(0.5 * sd + 0.5 * Cs[el][:, :, dims].std(0), 0.05)
            if J[el[0]] > best[1]:
                best = (Cs[el[0]].copy(), J[el[0]])
        self.C = best[0].astype(np.float32)

    def compose(self, x, G, C):
        off = G[None, :] + C[self.ctx['cl_np']]
        a = 1 / (1 + np.exp(-(np.asarray(base_logits(jnp.asarray(x))) + off)))
        a = a * np.asarray(self.amask) + np.asarray(self.afix)
        a[:, 4] *= np.clip(2.0 - 2.0 * x[:, 4], 0.0, 1.0)
        return a

    def act(self, x, t, ep):
        t_start = time.perf_counter()
        U = self.forecast_exo(t, self.Hc)
        if t % self.pc == 0:
            self._cem_global(x, U)
        self._cem_regional(x, U)
        G, C = self.g, self.C
        acc = self._roll(x, U, G[None], C[None], self.Hc)[:, 0]          # (K,H,5)
        v_k, m_k = acc[..., 1], acc[..., 2]
        mv, sv = v_k.mean(0), v_k.std(0); mm, sm = m_k.mean(0), m_k.std(0)
        a = self.compose(x, G, C)
        screened = False
        if self.screen and self.cal_v is not None:
            Q = self.cal_v.quantile(); b = self.cal_v.bias
            bound = mv - b + Q * np.maximum(sv, tc.SIG0)
            if bound.max() > EPS_V:
                Gc = G.copy(); Gc[2] += 1.0; Gc[3] += 3.0; Gc[4] -= 3.0
                if self.admission:
                    Gc[6] += 1.0
                accc = self._roll(x, U, Gc[None], C[None], self.Hc)[:, 0]
                bc = accc[..., 1].mean(0) - b + Q * np.maximum(accc[..., 1].std(0), tc.SIG0)
                if bound.max() - bc.max() > 0.005:
                    a = self.compose(x, Gc, C); screened = True; self.n_screen += 1
                    mv, sv, mm, sm = accc[..., 1].mean(0), accc[..., 1].std(0), accc[..., 2].mean(0), accc[..., 2].std(0)
        # spread monitor of the frozen-screen comparator acts as a conservative fallback
        if self.det_kind == 'spread' and self.cons_sites.any():
            a = self._conservative(a, np.ones(self.N, bool))
        elif self.cons_sites.any():
            a = self._conservative(a, self.cons_sites)
        Qv = self.cal_v.quantile().copy() if self.cal_v is not None else np.zeros(self.Hc)
        bv = self._bias_v().copy()
        self.pending[t] = (mv, sv, mm, sm, Qv, bv, self.cal_m_online.quantile().copy(), self.cal_m_online.bias.copy())
        self.last = (x.copy(), a.copy())
        self.t_ctrl.append(time.perf_counter() - t_start)
        return a

    def _conservative(self, a, sites):
        a = a.copy(); a[sites, 3] = 1.0; a[sites, 4] = 0.0
        a[sites, 0] = np.maximum(a[sites, 0], 0.6)
        return a

    # -------------------------------------------------- feedback
    def observe(self, t, x_next, info, u_t):
        H = self.Hc
        self.u_prev = u_t
        # matured forecasts: issued at t-h+1 for horizon index h-1 (h=1..H)
        for h in range(1, H + 1):
            ti = t - h + 1
            if ti in self.pending:
                mv, sv, mm, sm, Qv, bv, Qm, bm = self.pending[ti]
                k = h - 1
                cov_v = abs(info['v'] - (mv[k] - bv[k])) <= Qv[k] * max(sv[k], tc.SIG0)
                cov_m = abs(info['m'] - (mm[k] - bm[k])) <= Qm[k] * max(sm[k], tc.SIG0)
                cov_mf = abs(info['m'] - (mm[k] - self.ctx['cal_bias_m'][k])) <= self.cal_m_frozen[k] * max(sm[k], tc.SIG0)
                self.cov_log.append((ti, k, bool(cov_v), float(2 * Qv[k] * max(sv[k], tc.SIG0)), bool(cov_m), bool(cov_mf)))
                self.raw_log.append((k, float(info['v']), float(mv[k]), float(sv[k]), float(info['m']), float(mm[k]), float(sm[k])))
                if self.calib_kind in ('online', 'online_flat'):
                    self.cal_v.update(k, info['v'], mv[k], sv[k], ti)
                self.cal_m_online.update(k, info['m'], mm[k], sm[k], ti)
                if h == H:
                    del self.pending[ti]
        if self.calib_kind == 'weighted' and self.last is not None:
            xl, al = self.last
            self.cal_v.observe_features(self.ctx['feat_fn'](xl, al))
        # one-step residual and ensemble spread for the monitors
        xl, al = self.last
        c = self.ctx
        xm, xs = tw.one_step_mean(self.p, jnp.asarray(xl), jnp.asarray(al, jnp.float32), jnp.asarray(u_t), c['s'], self.At, self.rt)
        r = (np.abs(np.asarray(xm) - x_next) / c['ch_scale']).mean(-1)
        spr = (np.asarray(xs) / c['ch_scale']).mean(-1)
        self.buf_x.append(xl); self.buf_a.append(al); self.buf_u.append(u_t)
        if self.log_streams:
            self.stream_r.append(r.astype(np.float32)); self.stream_s.append(spr.astype(np.float32))
        if self.det is not None:
            if self.det_kind == 'ctm':
                alarm, R = self.det.update(r, x_next[:, 2])
            else:
                alarm, R = self.det.update(r if self.det_kind != 'spread' else spr)
            if self.log_streams:
                self.stream_R.append(np.asarray(R, np.float32))
            if self.det_kind == 'spread':
                self.cons_sites = alarm.copy()
            elif alarm.any() and self.refit_at is None:
                if self.det_kind == 'ctm':
                    loc = (R >= self.c_alarm / 10.0) | alarm
                else:
                    loc = alarm.copy()
                self.alarms.append((t, np.where(alarm)[0].tolist(), np.where(loc)[0].tolist()))
                self.loc_sites = loc
                self.cons_sites = loc.copy()
                if self.do_refit:
                    self.refit_at = t + 18
        if self.refit_at is not None and t >= self.refit_at:
            self._refit(t, x_next)

    def _refit(self, t, x_next):
        c = self.ctx; loc = self.loc_sites if self.localised else np.ones(self.N, bool)
        W = 24
        X = np.stack(self.buf_x[-W:] + [x_next])[None]; A = np.stack(self.buf_a[-W:])[None].astype(np.float32)
        U = np.stack(self.buf_u[-W:])[None].astype(np.float32)
        rep = c['train']
        data = dict(X=np.concatenate([X, rep['X'][:4, :W + 1]]), A=np.concatenate([A, rep['A'][:4, :W]]),
                    U=np.concatenate([U, rep['U'][:4, :W]]))
        site_w = np.ones(self.N, np.float32) * c['site_w_np']; site_w[loc] *= 4.0
        gm = jax.tree_util.tree_map(lambda v: jnp.zeros_like(v), self.p)
        zmask = np.zeros((self.N, tw.FZ), np.float32); zmask[loc] = 1.0
        gm['z'] = jnp.asarray(zmask)
        for k in ('gate1', 'gate2', 'head1', 'head2'):
            gm[k] = jax.tree_util.tree_map(jnp.ones_like, self.p[k])
        t0 = time.perf_counter()
        self.p, _ = tw.fit(self.p, data, c['s'], self.pairf, self.mask, self.aphys, jnp.asarray(site_w), self.rt,
                           steps=60, B=8, L=6, lr=1e-3, seed=self.seed + t, mask_grad=gm, log_every=10 ** 9)
        self.At, _ = tw.adjacency(self.p, self.pairf, self.mask, self.aphys)
        # rebuild the detector's reference for the relocated sites from residuals of the refitted twin
        rec = []
        for i in range(len(self.buf_a[-W:])):
            xm, _ = tw.one_step_mean(self.p, jnp.asarray(self.buf_x[-W + i]), jnp.asarray(self.buf_a[-W + i], jnp.float32),
                                     jnp.asarray(self.buf_u[-W + i]), c['s'], self.At, self.rt)
            nxt = self.buf_x[-W + i + 1] if i + 1 < W else x_next
            rec.append((np.abs(np.asarray(xm) - nxt) / c['ch_scale']).mean(-1))
        rec = np.array(rec)
        idx = np.where(loc)[0]
        if hasattr(self.det, 'reset_sites'):
            self.det.reset_sites(idx, rec)
        if self.reset_calib and self.cal_v is not None:
            Q0 = tc.FrozenSplit(c['cal_scores_v'], self.alpha, c['cal_bias_v']).Q
            self.cal_v.theta = np.log(np.maximum(Q0, 1e-6)); self.cal_v.bias = c['cal_bias_v'].copy()
        self.refits.append((t, idx.tolist(), time.perf_counter() - t0))
        self.cons_sites[:] = False; self.refit_at = None
