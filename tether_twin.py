"""Action-conditioned graph twin of the serving estate (JAX).

One-step transition  x(t+1) = x(t) + Delta_k(x(t), a(t), u(t), s, z; Gamma)
  x : endogenous telemetry per site (7)      a : action (8)
  u : exogenous context during the step (6)  s : static site attributes (2)
  z : per-site mechanism code (free, regularised; re-estimated by localised refit)
  Gamma : gated latent couplings, amortised over static pair attributes
K heads share the trunk; bootstrap weighting during fitting keeps them distinct.
"""
from functools import partial
import numpy as np
import jax
import jax.numpy as jnp

FX, FA, FU, FS, FZ, FR, HID, K = 7, 8, 7, 2, 4, 2, 64, 5
CH_W = jnp.array([1.0, 1.0, 1.5, 2.0, 1.5, 1.0, 1.0])   # channel weights (util, TTFT, deadline up-weighted)


def _dense(key, i, o, scale=1.0):
    return dict(W=jax.random.normal(key, (i, o)) * scale / np.sqrt(i), b=jnp.zeros(o))


def init_params(key, N):
    ks = jax.random.split(key, 12)
    p = dict(
        enc=_dense(ks[0], FX + FA + FU + FS + FZ + FR, HID),
        blk=[dict(Ws=_dense(ks[1 + 2 * b], HID, HID), Wn=_dense(ks[2 + 2 * b], HID, HID),
                  g=jnp.ones(HID), beta=jnp.zeros(HID)) for b in range(2)],
        gate1=_dense(ks[5], 9, 32), gate2=_dense(ks[6], 32, 1),
        head1=dict(W=jax.random.normal(ks[7], (K, HID, HID)) / np.sqrt(HID), b=jnp.zeros((K, HID))),
        head2=dict(W=jax.random.normal(ks[8], (K, HID, FX)) * 0.1 / np.sqrt(HID), b=jnp.zeros((K, FX))),
        z=jnp.zeros((N, FZ)))
    p['gate2']['b'] = jnp.array([-1.0])
    return p


def _ln(h, g, b):
    m = h.mean(-1, keepdims=True); v = h.var(-1, keepdims=True)
    return (h - m) / jnp.sqrt(v + 1e-5) * g + b


def gates(p, pairf, mask):
    h = jax.nn.silu(pairf @ p['gate1']['W'] + p['gate1']['b'])
    return jax.nn.sigmoid((h @ p['gate2']['W'] + p['gate2']['b'])[..., 0]) * mask


def adjacency(p, pairf, mask, aphys):
    G = gates(p, pairf, mask)
    A = aphys + G + jnp.eye(aphys.shape[0])
    return A / A.sum(1, keepdims=True), G


def route(a, u, rt):
    """Analytic routing of the operator's own policy (nominal peer map and region choice): offered
    work of both classes arriving at every site, log1p of multiples of one interval of its capacity.
    rt = (Ppeer (ne,ne) one-hot peer map, dhop (ne,nc), cn (N,))."""
    Ppeer, dhop, cn = rt
    ne = Ppeer.shape[0]
    cne = cn[:ne]
    lS = u[..., :ne, 0] * cne; lB = u[..., :ne, 1] * cne
    gS = u[..., :ne, 2]; gB = u[..., :ne, 3]
    d = a[..., :ne, 6]; s = a[..., :ne, 7]
    WS = lS * (1 - 0.75 * d * gS) * (1 - s); WB = lB * (1 - 0.75 * d * gB)
    sh = a[..., :ne, 0:3] + 1e-3; sh = sh / sh.sum(-1, keepdims=True)
    kap = u[..., ne:, 4]; kap = kap / jnp.maximum(kap.mean(-1, keepdims=True), 1e-6) - 1.0     # (..., nc)
    lg = -6.0 * a[..., :ne, 5:6] * kap[..., None, :] - 0.35 * dhop
    om = jax.nn.softmax(lg, -1)                                                              # (..., ne, nc)
    out = []
    for W in (WS, WB):
        loc = sh[..., 0] * W
        peer = jnp.einsum('...i,ij->...j', sh[..., 1] * W, Ppeer)
        cld = jnp.einsum('...i,...ir->...r', sh[..., 2] * W, om)
        out.append(jnp.concatenate([loc + peer, cld], -1))
    return jnp.log1p(jnp.stack(out, -1) / cn[:, None])


def trunk(p, x, a, u, s, At, rt):
    """x (...,N,FX) etc.; At (N,N) row-normalised adjacency. Returns hidden (...,N,HID)."""
    z = jnp.broadcast_to(p['z'], x.shape[:-1] + (FZ,))
    h = jax.nn.silu(jnp.concatenate([x, a, u, s, z, route(a, u, rt)], -1) @ p['enc']['W'] + p['enc']['b'])
    for b in p['blk']:
        m = jnp.einsum('ij,...jh->...ih', At, h)
        h = _ln(h + jax.nn.silu(h @ b['Ws']['W'] + b['Ws']['b'] + m @ b['Wn']['W'] + b['Wn']['b']), b['g'], b['beta'])
    return h


def heads(p, h):
    """h (...,N,HID) -> (K,...,N,FX) increments."""
    h1 = jax.nn.silu(jnp.einsum('...nh,khg->k...ng', h, p['head1']['W'])
                     + p['head1']['b'].reshape((K,) + (1,) * (h.ndim - 1) + (HID,)))
    return jnp.einsum('k...ng,kgf->k...nf', h1, p['head2']['W']) + p['head2']['b'].reshape((K,) + (1,) * (h.ndim - 1) + (FX,))


def step_all(p, x, a, u, s, At, rt):
    """One step for every head when each head carries its own state: x (K,...,N,FX)."""
    h = trunk(p, x, a, u, s, At, rt)                       # (K,...,N,HID)
    h1 = jax.nn.silu(jnp.einsum('k...nh,khg->k...ng', h, p['head1']['W'])
                     + p['head1']['b'].reshape((K,) + (1,) * (h.ndim - 2) + (HID,)))
    d = jnp.einsum('k...ng,kgf->k...nf', h1, p['head2']['W']) + p['head2']['b'].reshape((K,) + (1,) * (h.ndim - 2) + (FX,))
    return jnp.maximum(x + d, 0.0)


def one_step_mean(p, x, a, u, s, At, rt):
    """Mean one-step prediction and per-site ensemble spread (used by monitors)."""
    h = trunk(p, x, a, u, s, At, rt)
    xn = jnp.maximum(x[None] + heads(p, h), 0.0)       # (K,N,FX)
    return xn.mean(0), xn.std(0)


# ------------------------------------------------------------------ fitting
def seq_loss(p, X, A, U, s, At, wboot, site_w, rt):
    """X (B,L+1,N,FX), A (B,L,N,FA), U (B,L,N,FU); wboot (K,B). Open-loop multi-step loss."""
    L = A.shape[1]
    x = jnp.broadcast_to(X[:, 0], (K,) + X[:, 0].shape)
    loss = 0.0
    for l in range(L):
        x = step_all(p, x, jnp.broadcast_to(A[:, l], (K,) + A[:, l].shape),
                     jnp.broadcast_to(U[:, l], (K,) + U[:, l].shape), jnp.broadcast_to(s, (K,) + X[:, 0].shape[:-1] + (FS,)), At, rt)
        err = ((x - X[None, :, l + 1]) ** 2 * CH_W).sum(-1)           # (K,B,N)
        err = (err * site_w).sum(-1)                                 # (K,B)
        loss = loss + (1.0 + 0.5 * l / L) * (err * wboot).sum() / wboot.sum()
    return loss / L


def total_loss(p, X, A, U, s, pairf, mask, aphys, wboot, site_w, rt, lam_gate=0.02, lam_z=1e-3):
    At, G = adjacency(p, pairf, mask, aphys)
    return seq_loss(p, X, A, U, s, At, wboot, site_w, rt) + lam_gate * G.sum() / mask.sum() + lam_z * (p['z'] ** 2).mean()


def adam_init(p):
    z = jax.tree_util.tree_map(jnp.zeros_like, p)
    return dict(m=z, v=jax.tree_util.tree_map(jnp.zeros_like, p), t=0)


@partial(jax.jit, static_argnames=('lr',))
def _adam_step(p, opt_m, opt_v, t, g, lr):
    b1, b2 = 0.9, 0.999
    m = jax.tree_util.tree_map(lambda m, g: b1 * m + (1 - b1) * g, opt_m, g)
    v = jax.tree_util.tree_map(lambda v, g: b2 * v + (1 - b2) * g * g, opt_v, g)
    mh = jax.tree_util.tree_map(lambda m: m / (1 - b1 ** t), m)
    vh = jax.tree_util.tree_map(lambda v: v / (1 - b2 ** t), v)
    p = jax.tree_util.tree_map(lambda p, m, v: p - lr * m / (jnp.sqrt(v) + 1e-8), p, mh, vh)
    return p, m, v


_grad = jax.jit(jax.value_and_grad(total_loss))


def clip_grads(g, c=8.0):
    n = jnp.sqrt(sum(jnp.sum(x ** 2) for x in jax.tree_util.tree_leaves(g)))
    f = jnp.minimum(1.0, c / (n + 1e-9))
    return jax.tree_util.tree_map(lambda x: x * f, g), n


def fit(params, data, s, pairf, mask, aphys, site_w, rt, steps=2500, B=12, L=6, lr=1.2e-3, seed=0,
        mask_grad=None, log_every=500):
    """data: dict X (E,T+1,N,FX), A (E,T,N,FA), U (E,T,N,FU). mask_grad: pytree of 0/1 (partial refit)."""
    rng = np.random.default_rng(seed)
    X, A, U = data['X'], data['A'], data['U']
    nE, T = A.shape[0], A.shape[1]
    opt = adam_init(params); hist = []
    for it in range(1, steps + 1):
        e = rng.integers(0, nE, B); t0 = rng.integers(0, T - L, B)
        Xb = np.stack([X[e[i], t0[i]:t0[i] + L + 1] for i in range(B)])
        Ab = np.stack([A[e[i], t0[i]:t0[i] + L] for i in range(B)])
        Ub = np.stack([U[e[i], t0[i]:t0[i] + L] for i in range(B)])
        wb = rng.poisson(1.0, (K, B)).astype(np.float32) + 1e-3
        val, g = _grad(params, jnp.asarray(Xb), jnp.asarray(Ab), jnp.asarray(Ub), s, pairf, mask, aphys, jnp.asarray(wb), site_w, rt)
        g, gn = clip_grads(g)
        if mask_grad is not None:
            g = jax.tree_util.tree_map(lambda a, m: a * m, g, mask_grad)
        params, opt['m'], opt['v'] = _adam_step(params, opt['m'], opt['v'], it, g, lr)
        if it % log_every == 0 or it == 1:
            hist.append((it, float(val)))
    return params, hist
