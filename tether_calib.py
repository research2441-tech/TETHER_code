"""Calibration and monitoring components of TETHER and of the comparators.

FrozenSplit       split-conformal quantiles fitted once on behaviour-policy probes
WeightedSplit     covariate-shift weighted split conformal (density ratio by logistic regression)
OnlineHorizon     horizon-indexed online quantile tracking driven by matured forecasts (TETHER)
OnlineFlat        one online quantile shared by all horizons, updated on one-step errors only
ConformalSR       per-site Shiryaev-Roberts e-detector on conformal p-values of residuals (TETHER)
SpreadMonitor     ensemble-dispersion threshold (99th percentile of calibration)
CusumMonitor      Page CUSUM on standardised residuals
"""
import numpy as np

SIG0 = 1e-3


def score(c_true, c_mean, spread):
    return np.abs(c_true - c_mean) / np.maximum(spread, SIG0)


class FrozenSplit:
    def __init__(self, scores, alpha, bias):
        """scores (n, H) normalised nonconformity scores of the calibration probes; bias (H,)."""
        n = scores.shape[0]
        lev = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
        self.Q = np.quantile(scores, lev, axis=0, method='higher')
        self.bias = bias

    def quantile(self, ctx=None):
        return self.Q

    def update(self, *a, **k):
        pass


class WeightedSplit:
    """Tibshirani et al. weighted conformal: calibration scores reweighted by an estimated
    likelihood ratio between the deployment and calibration feature distributions."""

    def __init__(self, scores, feats, alpha, bias, refresh=12, window=48):
        self.s = scores; self.f = feats; self.alpha = alpha; self.bias = bias
        self.refresh = refresh; self.window = window; self.recent = []
        self.Q = FrozenSplit(scores, alpha, bias).Q.copy(); self.k = 0

    def _fit_ratio(self):
        from numpy.linalg import solve
        F0 = self.f; F1 = np.array(self.recent[-self.window:])
        X = np.vstack([F0, F1]); y = np.r_[np.zeros(len(F0)), np.ones(len(F1))]
        mu = X.mean(0); sd = X.std(0) + 1e-6; Xs = np.c_[(X - mu) / sd, np.ones(len(X))]
        w = np.zeros(Xs.shape[1]); cw = np.where(y == 1, len(F0) / len(F1), 1.0)
        for _ in range(25):                                        # IRLS, L2-regularised
            p = 1 / (1 + np.exp(-Xs @ w)); Wd = cw * p * (1 - p) + 1e-6
            g = Xs.T @ (cw * (p - y)) + 1.0 * w; Hm = (Xs * Wd[:, None]).T @ Xs + np.eye(len(w))
            w -= solve(Hm, g)
        def ratio(F):
            z = np.c_[(F - mu) / sd, np.ones(len(F))] @ w
            return np.exp(np.clip(z, -8, 8))
        return ratio

    def observe_features(self, f):
        self.recent.append(f); self.k += 1
        if self.k % self.refresh == 0 and len(self.recent) >= 12:
            r = self._fit_ratio(); wc = r(self.f); wt = r(np.array([self.recent[-1]]))[0]
            for h in range(self.s.shape[1]):
                o = np.argsort(self.s[:, h]); sc = self.s[o, h]; ww = wc[o]
                cdf = np.cumsum(ww) / (ww.sum() + wt)
                j = np.searchsorted(cdf, 1 - self.alpha)
                self.Q[h] = sc[j] if j < len(sc) else sc[-1] * 1.5

    def quantile(self, ctx=None):
        return self.Q

    def update(self, *a, **k):
        pass


class OnlineHorizon:
    """theta_h <- theta_h + eta (err - alpha) applied when the horizon-h forecast matures;
    Q_h = exp(theta_h). The bias is tracked by an exponential average of matured signed errors."""

    def __init__(self, Q0, bias0, alpha, eta=0.05, rho=0.02):
        self.theta = np.log(np.maximum(Q0, 1e-6)); self.alpha = alpha; self.eta = eta
        self.bias = bias0.copy(); self.rho = rho
        self.err_log = []        # (t_issue, h, err)

    def quantile(self, ctx=None):
        return np.exp(self.theta)

    def update(self, h, c_true, c_mean, spread, t_issue=None):
        Q = np.exp(self.theta[h])
        s = abs(c_true - (c_mean - self.bias[h])) / max(spread, SIG0)
        err = float(s > Q)
        self.theta[h] += self.eta * (err - self.alpha)
        self.bias[h] = (1 - self.rho) * self.bias[h] + self.rho * (c_mean - c_true)
        self.err_log.append((t_issue, h, err))
        return err


class OnlineFlat(OnlineHorizon):
    """Ablation: one quantile for all horizons, updated only from one-step errors."""

    def quantile(self, ctx=None):
        return np.full_like(self.theta, np.exp(self.theta[0]))

    def update(self, h, c_true, c_mean, spread, t_issue=None):
        if h != 0:
            Q = np.exp(self.theta[0]); s = abs(c_true - (c_mean - self.bias[h])) / max(spread, SIG0)
            self.err_log.append((t_issue, h, float(s > Q)))
            self.bias[h] = (1 - self.rho) * self.bias[h] + self.rho * (c_mean - c_true)
            return float(s > Q)
        return super().update(h, c_true, c_mean, spread, t_issue)


def mixture_bet(p):
    """Betting function obtained by mixing p^(e-1) e over e ~ U(0,1); integrates to one under U(0,1)."""
    p = np.clip(p, 1e-12, 1.0)
    lp = np.log(p)
    out = (1 - p + p * lp) / (p * lp ** 2)
    return np.where(p > 0.999, 0.5, out)


UTIL_BINS = np.array([0.5, 0.8, 0.95])


class ConformalSR:
    """Per-site Shiryaev-Roberts e-detector on Mondrian conformal p-values.
    The residual of each site is averaged over non-overlapping blocks of `block` control steps and
    divided by that site's median calibration residual. Each completed block mean is ranked only
    against reference blocks that fall in the same utilisation category (Mondrian taxonomy), which
    removes the load dependence of twin error from the test. R_i <- (1 + R_i) f(p_i). Blocks join the
    reference only after a guard of `guard` blocks. Under within-category exchangeability, the
    expected time to a false alarm of each site is at least c blocks."""

    def __init__(self, ref, ref_util, c=2000.0, block=6, guard=4, bag=4000, seed=0):
        Ep, T, N = ref.shape; n = (T // block) * block
        bm = ref[:, :n].reshape(Ep, -1, block, N).mean(2).reshape(-1, N)
        bu = ref_util[:, :n].reshape(Ep, -1, block, N).mean(2).reshape(-1, N)
        self.scale = np.median(bm, 0) + 1e-6
        z = bm / self.scale; cat = np.digitize(bu, UTIL_BINS)
        self.bag = [list(z[cat == k][-bag:]) for k in range(len(UTIL_BINS) + 1)]
        self.bag0 = [list(b) for b in self.bag]
        self.R = np.zeros(N); self.c = c; self.L = bag; self.block = block; self.guard = guard
        self.acc = np.zeros(N); self.accu = np.zeros(N); self.k = 0; self.queue = []
        self.rng = np.random.default_rng(seed); self.log_R = []
        self.sorted = [np.sort(b) for b in self.bag]

    def pvalues(self, z, cat):
        p = np.empty(len(z))
        for i in range(len(z)):
            b = self.sorted[cat[i]]
            gt = len(b) - np.searchsorted(b, z[i], 'right'); eq = np.searchsorted(b, z[i], 'right') - np.searchsorted(b, z[i], 'left')
            p[i] = (gt + self.rng.uniform() * (eq + 1)) / (len(b) + 1)
        return p

    def update(self, r, util):
        self.acc += r; self.accu += util; self.k += 1
        if self.k < self.block:
            self.log_R.append(self.R.copy())
            return np.zeros(len(r), bool), self.R.copy()
        z = self.acc / self.block / self.scale; cat = np.digitize(self.accu / self.block, UTIL_BINS)
        self.acc[:] = 0.0; self.accu[:] = 0.0; self.k = 0
        p = self.pvalues(z, cat)
        self.R = (1 + self.R) * mixture_bet(p)
        self.queue.append((z, cat))
        if len(self.queue) > self.guard:
            oz, oc = self.queue.pop(0)
            for k in range(len(self.bag)):
                v = oz[(oc == k) & ~np.isnan(oz)]
                if len(v):
                    self.bag[k].extend(v.tolist()); self.bag[k] = self.bag[k][-self.L:]
                    self.sorted[k] = np.sort(self.bag[k])
        self.log_R.append(self.R.copy())
        return self.R >= self.c, self.R.copy()

    def reset_sites(self, idx, recent=None):
        """After a refit the affected sites restart with R = 0, and their blocks still waiting to
        join the reference (recorded under the old twin) are discarded."""
        self.R[idx] = 0.0
        for j, (z, c) in enumerate(self.queue):
            z = z.copy(); z[idx] = np.nan; self.queue[j] = (z, c)


class SpreadMonitor:
    def __init__(self, ref_spread, q=0.99):
        self.tau = np.quantile(ref_spread, q)

    def update(self, spread_sites):
        a = spread_sites.mean() > self.tau
        return np.full(len(spread_sites), a), spread_sites


class CusumMonitor:
    def __init__(self, ref, k=0.5, h=12.0):
        self.mu = ref.mean(0); self.sd = ref.std(0) + 1e-9; self.S = np.zeros(ref.shape[1]); self.k = k; self.h = h

    def update(self, r):
        z = (r - self.mu) / self.sd
        self.S = np.maximum(0.0, self.S + z - self.k)
        return self.S >= self.h, self.S.copy()

    def reset_sites(self, idx, recent=None):
        self.S[idx] = 0.0
        if recent is not None:
            self.mu[idx] = recent[:, idx].mean(0); self.sd[idx] = recent[:, idx].std(0) + 1e-9


class ThresholdMonitor:
    def __init__(self, ref, nsd=4.0, run=3):
        self.mu = ref.mean(0); self.sd = ref.std(0) + 1e-9; self.cnt = np.zeros(ref.shape[1]); self.nsd = nsd; self.run = run

    def update(self, r):
        over = r > self.mu + self.nsd * self.sd
        self.cnt = np.where(over, self.cnt + 1, 0)
        return self.cnt >= self.run, self.cnt.copy()

    def reset_sites(self, idx, recent=None):
        self.cnt[idx] = 0
        if recent is not None:
            self.mu[idx] = recent[:, idx].mean(0); self.sd[idx] = recent[:, idx].std(0) + 1e-9
