"""Statistics used in the manuscript: paired Wilcoxon signed-rank tests with Holm-Bonferroni
correction, Cliff's delta, bias-corrected bootstrap intervals of paired differences, Friedman test,
and the run-length summaries of the change detectors."""
import numpy as np
from scipy import stats


def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * p[i])); adj[i] = run
    return adj


def cliffs_delta(a, b):
    a = np.asarray(a); b = np.asarray(b)
    gt = (a[:, None] > b[None, :]).sum(); lt = (a[:, None] < b[None, :]).sum()
    return (gt - lt) / (len(a) * len(b))


def bca_ci(d, B=10000, alpha=0.05, seed=0):
    """Bias-corrected and accelerated bootstrap interval of the mean of paired differences d."""
    d = np.asarray(d, float); n = len(d); rng = np.random.default_rng(seed)
    th = d.mean(); bs = d[rng.integers(0, n, (B, n))].mean(1)
    z0 = stats.norm.ppf(np.clip((bs < th).mean(), 1e-6, 1 - 1e-6))
    jk = np.array([np.delete(d, i).mean() for i in range(n)]); jm = jk.mean()
    acc = ((jm - jk) ** 3).sum() / (6 * (((jm - jk) ** 2).sum()) ** 1.5 + 1e-12)
    zl, zu = stats.norm.ppf(alpha / 2), stats.norm.ppf(1 - alpha / 2)
    al = stats.norm.cdf(z0 + (z0 + zl) / (1 - acc * (z0 + zl))); au = stats.norm.cdf(z0 + (z0 + zu) / (1 - acc * (z0 + zu)))
    return np.quantile(bs, al), np.quantile(bs, au)


def wilcoxon(a, b):
    d = np.asarray(a) - np.asarray(b)
    if np.allclose(d, 0):
        return np.nan, 1.0
    r = stats.wilcoxon(a, b, zero_method='wilcox', alternative='two-sided', method='auto')
    return r.statistic, r.pvalue


def friedman(*cols):
    return stats.friedmanchisquare(*cols)
