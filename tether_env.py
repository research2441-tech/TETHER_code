"""Trace-driven fluid emulator of an edge-cloud generative-AI serving estate.

Sites: every node of the backbone hosts an edge GPU pool; four cloud regions are
attached to the highest-degree nodes and draw on four electricity systems.
Two request classes (latency-critical S, deferrable B) and two model tiers
(small, large) are carried separately through routing so that degradation,
admission and tier outages act on the work actually served.

Per-site action a_i in [0,1]^8:
  0,1,2  local / peer / cloud routing logits (normalised to shares)
  3      capacity activation
  4      hold fraction of deferrable backlog
  5      carbon bias of the cloud-region choice
  6      degradation fraction (large-tier requests served by the small tier)
  7      admission shed fraction of latency-critical arrivals
"""
import numpy as np
import networkx as nx
from tether_data import DELTA, KAPPA_SMALL, R_PREFILL_STREAM

A_DIM = 8
SLO_TTFT = 2.0          # s, time-to-first-token target of class S
DEADLINE_B = 7200.0     # s, completion deadline of class B
P_IDLE, P_PEAK, P_SLEEP = 100.0, 700.0, 30.0   # W per GPU
PUE_EDGE, PUE_CLOUD = 1.5, 1.1
REGION_EXTRA_RTT = {'DE': 0.004, 'FR': 0.012, 'GB': 0.018, 'CA': 0.150}  # s
GRID_INDEX = {'DE': 0, 'FR': 1, 'GB': 2, 'CA': 3}
PHI_S = 0.85            # capacity share reserved for class S when B is pending
GAMMA_B = 0.6           # fraction of served class-B work that blocks class-S admission


class Estate:
    """Static description of the substrate and compute layer."""

    def __init__(self, topo, edge_gpus_total=320, cloud_gpus=96, seed=0):
        G = topo['G']; self.G0 = G.copy(); self.topo = topo
        self.ne = topo['n']; self.nc = len(topo['gateways']); self.N = self.ne + self.nc
        w = topo['w']
        ng = np.maximum(2, np.round(w / w.max() * 24)).astype(float)
        ng = ng * edge_gpus_total / ng.sum()
        self.n_gpu = np.concatenate([np.maximum(2.0, np.round(ng)), np.full(self.nc, float(cloud_gpus))])
        self.is_cloud = np.r_[np.zeros(self.ne), np.ones(self.nc)].astype(bool)
        self.weight = w
        self.gateways = topo['gateways']; self.regions = topo['regions']
        self.grid = np.r_[np.zeros(self.ne, int), np.array([GRID_INDEX[r] for r in self.regions])]
        self.pue = np.where(self.is_cloud, PUE_CLOUD, PUE_EDGE)
        self.pos = np.array([G.nodes[i]['pos'] for i in range(self.ne)])
        self.set_graph(G)

    def set_graph(self, G):
        """(Re)compute paths after a structural change of the substrate."""
        self.G = G
        ne = self.ne
        hop = np.full((ne, ne), 99.0); km = np.full((ne, ne), 5000.0)
        for s, d in nx.all_pairs_shortest_path_length(G):
            for t, h in d.items():
                hop[s, t] = h
        for s, d in nx.all_pairs_dijkstra_path_length(G, weight='dist'):
            for t, L in d.items():
                km[s, t] = L
        self.hop, self.km = hop, km
        # nearest peer: one-hop neighbour with the largest GPU pool (fallback: self)
        peer = np.arange(ne)
        for i in range(ne):
            nb = list(G.neighbors(i))
            if nb:
                peer[i] = nb[int(np.argmax(self.n_gpu[nb]))]
        self.peer = peer
        gw = self.gateways
        self.d_cloud_hop = hop[:, gw]                       # (ne, nc)
        extra = np.array([REGION_EXTRA_RTT[r] for r in self.regions])
        self.rtt_cloud = 2 * km[:, gw] / 2e5 + extra[None, :] + 0.002
        self.rtt_peer = 2 * km[np.arange(ne), peer] / 2e5 + 0.002
        self.rtt_local = 0.002

    def pair_attributes(self):
        """Static attributes of every ordered site pair (used by the twin's gate scorer)."""
        N, ne = self.N, self.ne
        hop = np.zeros((N, N)); km = np.zeros((N, N))
        hop[:ne, :ne] = self.hop; km[:ne, :ne] = self.km
        for r, g in enumerate(self.gateways):
            hop[:ne, ne + r] = self.hop[:, g] + 1; hop[ne + r, :ne] = hop[:ne, ne + r]
            km[:ne, ne + r] = self.km[:, g]; km[ne + r, :ne] = km[:ne, ne + r]
        for r in range(self.nc):
            for q in range(self.nc):
                hop[ne + r, ne + q] = 0 if r == q else 3; km[ne + r, ne + q] = 0 if r == q else 1500
        capn = np.log1p(self.n_gpu) / np.log1p(self.n_gpu.max())
        cl = self.is_cloud.astype(float)
        isp = np.zeros((N, N)); isp[np.arange(ne), self.peer] = 1.0
        f = np.stack([1 / (1 + hop), np.minimum(km / 1000, 3), capn[:, None].repeat(N, 1),
                      capn[None, :].repeat(N, 0), cl[:, None].repeat(N, 1), cl[None, :].repeat(N, 0),
                      (hop <= 1).astype(float), isp, isp.T], -1)
        mask = ((hop <= 2) | cl[:, None].astype(bool) | cl[None, :].astype(bool)).astype(float)
        np.fill_diagonal(mask, 0.0)
        return f.astype(np.float32), mask.astype(np.float32)


class Workload:
    """Exogenous arrivals for one episode, assembled from the binned trace."""

    def __init__(self, agg, estate, start_bin, T, carbon, carbon_start, load_scale, rng,
                 site_sigma=0.25, step_sigma=0.10, extra_days=()):
        """start_bin: first bin of the primary trace day. extra_days: further day offsets (in
        bins) whose traces are superposed, aligned on time of day, so that one episode carries
        several independent request populations sharing the estate."""
        self.T = T; N, ne = estate.N, estate.ne
        starts = [start_bin] + list(extra_days)
        L = T + 30

        def piece(arr):
            return sum(arr[s:s + L] for s in starts)
        if load_scale is None or load_scale <= 1.0:
            # per-episode volume normalisation: the trace's within-day shape (burstiness, diurnal
            # cycle, class and tier mix) is kept, its daily volume is scaled to a target utilisation
            target = 0.55 if load_scale is None else load_scale
            tot = sum(piece(agg[k]['w'])[:T].sum() for k in agg) / T
            load_scale = target * estate.n_gpu.sum() * DELTA / max(tot, 1e-9)
        self.load_scale = load_scale
        fac = rng.lognormal(0.0, site_sigma, ne)
        w = estate.weight * fac; w = w / w.sum()
        noise = rng.lognormal(0.0, step_sigma, (L, ne))
        self.lam = np.zeros((L, ne, 2, 2))   # [t, site, class, tier] GPU-s at nominal tier
        self.req = np.zeros((L, ne, 2, 2))   # request counts
        self.ptok = np.zeros((L, ne, 2))     # prompt tokens (for prefill latency)
        for c in (0, 1):
            for k in (0, 1):
                a = agg[(c, k)]
                self.lam[:, :, c, k] = load_scale * piece(a['w'])[:, None] * w[None, :] * noise
                self.req[:, :, c, k] = load_scale * piece(a['n'])[:, None] * w[None, :] * noise
                self.ptok[:, :, c] += load_scale * piece(a['p'])[:, None] * w[None, :] * noise
        self.carbon = carbon[carbon_start: carbon_start + T + 30].copy()     # (T+30, 4)
        self.start_bin = start_bin
        self.tod = ((start_bin + np.arange(T + 30)) % 288) / 288.0


class Env:
    def __init__(self, estate, workload, regime='nominal', rng=None, t0_frac=None):
        self.E = estate; self.W = workload; self.T = workload.T
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.regime = regime
        N = estate.N
        self.health = np.ones(N); self.small_out = np.zeros(N, bool)
        self.t0 = int((t0_frac if t0_frac is not None else self.rng.uniform(0.3, 0.5)) * self.T)
        self.affected = np.zeros(N, bool); self.changed = False
        self.stale_k = 0
        self._setup_regime()
        self.reset()

    # ------------------------------------------------------------------ regimes
    def _setup_regime(self):
        r, rng, T, W, E = self.regime, self.rng, self.T, self.W, self.E
        if r == 'burst':
            L = int(0.15 * T); s = rng.integers(int(0.2 * T), int(0.7 * T))
            W.lam[s:s + L] *= rng.uniform(4, 7); W.req[s:s + L] *= 1.0; W.ptok[s:s + L] *= 1.0
            self.burst = (s, s + L)
        elif r == 'drift':
            ramp = np.linspace(1.0, 1.6, T + 30)[:, None, None, None]
            W.lam *= ramp
            self.affected[:] = True
        elif r == 'carbon_shock':
            L = int(0.18 * T); s = rng.integers(int(0.2 * T), int(0.7 * T)); f = rng.uniform(1.8, 2.8)
            W.carbon[s:s + L, 0] *= f; W.carbon[s:s + L, 2] *= 1 + (f - 1) * 0.6
        elif r == 'stale':
            self.stale_k = 1
        elif r == 'gpu_degradation':
            big = np.argsort(-E.n_gpu[:E.ne])[:12]
            self.deg_sites = rng.choice(big, 6, replace=False)
            self.affected[self.deg_sites] = True
        elif r == 'link_failure':
            G = E.G0.copy(); edges = list(G.edges())
            for _ in range(200):
                idx = rng.choice(len(edges), 18, replace=False)
                H = G.copy(); H.remove_edges_from([edges[i] for i in idx])
                if nx.is_connected(H):
                    break
            self.H_fail = H
        elif r == 'workload_swap':
            self.affected[:] = True
        elif r == 'tier_outage':
            big = np.argsort(-E.n_gpu[:E.ne])[:16]
            self.out_sites = rng.choice(big, 8, replace=False)
            self.affected[self.out_sites] = True

    def _apply_change(self):
        r, E = self.regime, self.E
        if r == 'gpu_degradation':
            self.health[self.deg_sites] = 0.5
        elif r == 'link_failure':
            old_peer = E.peer.copy(); E.set_graph(self.H_fail)
            ch = np.where(old_peer != E.peer)[0]
            self.affected[ch] = True; self.affected[old_peer[ch]] = True; self.affected[E.peer[ch]] = True
        elif r == 'tier_outage':
            self.small_out[self.out_sites] = True
        self.changed = True

    def _workload_swap(self, t):
        """From the change point on, class S follows the Azure code mix (long prompts, short
        outputs) and class B the Azure conversation mix; the per-request GPU demand shifts."""
        if self.regime != 'workload_swap' or t < self.t0:
            return 1.0, 1.0, 1.0
        return self.swap_fac

    # ------------------------------------------------------------------ dynamics
    def reset(self):
        N = self.E.N
        self.qS = np.zeros(N); self.qB = np.zeros(N); self.t = 0
        self.alpha = np.ones(N)
        self.obs_hist = []
        self.E.set_graph(self.E.G0)
        self.peer_nominal = self.E.peer.copy()
        self.swap_fac = getattr(self, 'swap_fac', (1.0, 1.0, 1.0))
        x = self._telemetry(np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N))
        self.x = x
        return self.observe()

    def exo(self, t):
        """Exogenous context for step t: per-site arrivals (edge only), tier share, carbon, calendar."""
        E, W = self.E, self.W
        N, ne = E.N, E.ne
        lam = W.lam[t]; lamS = lam[:, 0].sum(1); lamB = lam[:, 1].sum(1)
        gS = lam[:, 0, 1] / np.maximum(lamS, 1e-9); gB = lam[:, 1, 1] / np.maximum(lamB, 1e-9)
        cn = E.n_gpu * DELTA
        u = np.zeros((N, 7), np.float32)
        u[:ne, 0] = lamS / cn[:ne]; u[:ne, 1] = lamB / cn[:ne]; u[:ne, 2] = gS; u[:ne, 3] = gB
        u[:, 4] = W.carbon[t][E.grid] / 300.0
        u[:, 5] = np.sin(2 * np.pi * W.tod[t]); u[:, 6] = np.cos(2 * np.pi * W.tod[t])
        return u

    def step(self, a):
        E, W, t = self.E, self.W, self.t
        if not self.changed and self.regime in ('gpu_degradation', 'link_failure', 'tier_outage') and t >= self.t0:
            self._apply_change()
        N, ne, nc = E.N, E.ne, E.nc
        a = np.clip(a, 0.0, 1.0)
        lam = W.lam[t].copy(); req = W.req[t]
        fS, fB, fP = 1.0, 1.0, 1.0
        if self.regime == 'workload_swap' and t >= self.t0:
            fS, fB, fP = self.swap_fac
            lam[:, 0] *= fS; lam[:, 1] *= fB
        ae = a[:ne]
        sh = ae[:, 0:3] + 1e-3; sh = sh / sh.sum(1, keepdims=True)
        d = ae[:, 6]; s = ae[:, 7]
        # tier streams at origin, in nominal GPU-s; degradation moves large-tier work to the small tier
        S_small = np.stack([lam[:, c, 0] + KAPPA_SMALL * d * lam[:, c, 1] for c in (0, 1)], 1)   # (ne,2)
        S_large = np.stack([(1 - d) * lam[:, c, 1] for c in (0, 1)], 1)
        S_small[:, 0] *= (1 - s); S_large[:, 0] *= (1 - s)
        # cloud-region choice
        kap = W.carbon[t] / W.carbon[t].mean() - 1.0
        logits = -6.0 * ae[:, 5:6] * kap[None, :] - 0.35 * E.d_cloud_hop
        om = np.exp(logits - logits.max(1, keepdims=True)); om /= om.sum(1, keepdims=True)
        inc_small = np.zeros((N, 2)); inc_large = np.zeros((N, 2)); delay_w = np.zeros(N)
        for St, inc in ((S_small, inc_small), (S_large, inc_large)):
            loc = sh[:, 0:1] * St; peer = sh[:, 1:2] * St; cld = sh[:, 2:3] * St
            inc[:ne] += loc
            np.add.at(inc, E.peer, peer)
            inc[ne:] += om.T @ cld
        # mean network RTT of the latency-critical flows received by each site
        flowS = (S_small[:, 0] + S_large[:, 0])
        rtt_in = np.zeros(N); fin = np.zeros(N)
        rtt_in[:ne] += sh[:, 0] * flowS * E.rtt_local; fin[:ne] += sh[:, 0] * flowS
        np.add.at(rtt_in, E.peer, sh[:, 1] * flowS * E.rtt_peer); np.add.at(fin, E.peer, sh[:, 1] * flowS)
        cflow = (sh[:, 2:3] * flowS[:, None]) * om
        rtt_in[ne:] += (cflow * E.rtt_cloud).sum(0); fin[ne:] += cflow.sum(0)
        eta = rtt_in / np.maximum(fin, 1e-9)
        mult = np.where(self.small_out, 1.0 / KAPPA_SMALL, 1.0)
        LamS = inc_large[:, 0] + mult * inc_small[:, 0]
        LamB = inc_large[:, 1] + mult * inc_small[:, 1]
        # capacity and service
        alpha = 0.15 + 0.85 * a[:, 3]
        gpus = alpha * E.n_gpu * self.health
        C = gpus * DELTA
        wS = self.qS + LamS
        hold = a[:, 4]
        availB = (1 - hold) * self.qB + LamB
        phi = np.where(availB > 1e-9, PHI_S, 1.0)
        sigS = np.minimum(wS, phi * C)
        sigB = np.minimum(availB, C - sigS)
        qS = wS - sigS; qB = hold * self.qB + availB - sigB
        # time-outs: latency-critical requests are abandoned after two intervals of waiting and
        # deferrable work older than about two hours is dropped (both count as violations)
        cn_nom = E.n_gpu * DELTA
        dropS = np.maximum(qS - 2 * cn_nom, 0.0); dropB = np.maximum(qB - 24 * cn_nom, 0.0)
        qS = qS - dropS; qB = qB - dropB
        util = (sigS + sigB) / np.maximum(C, 1e-9)
        # latency of class S: backlog clearance + multi-server queueing (Sakasegawa) + prefill + network
        nS_req = np.zeros(N)
        reqS = req[:, 0].sum(1) * (1 - s)
        nS_req[:ne] += sh[:, 0] * reqS
        np.add.at(nS_req, E.peer, sh[:, 1] * reqS)
        nS_req[ne:] += ((sh[:, 2:3] * reqS[:, None]) * om).sum(0)
        sbar = LamS / np.maximum(nS_req, 1e-6)
        sbar = np.clip(sbar, 0.05, 20.0)
        # decode batches are not pre-empted, so served deferrable work occupies part of the pool
        rho = np.clip((wS + GAMMA_B * sigB) / np.maximum(C, 1e-9), 0.0, 0.995)
        c = np.maximum(gpus, 1.0)
        Wq = sbar * rho ** (np.sqrt(2 * (c + 1)) - 1) / (c * (1 - rho))
        ptk = W.ptok[t, :, 0].sum() / max(W.req[t, :, 0].sum(), 1e-9) * fP
        prefill = ptk / R_PREFILL_STREAM * np.where(self.small_out, 1.0, 0.6)
        ttft = qS / np.maximum(phi * gpus, 1e-6) + Wq + prefill + eta
        ttft = np.where(LamS > 1e-9, ttft, 0.0)
        rateB = sigB / DELTA
        RB = np.where(qB > 1e-9, qB / np.maximum(rateB, 0.02 * gpus) + DELTA, 0.0)
        # energy and carbon
        Pw = E.n_gpu * (alpha * (P_IDLE + (P_PEAK - P_IDLE) * util) + (1 - alpha) * P_SLEEP) * E.pue
        kwh = Pw * DELTA / 3600.0 / 1000.0
        co2 = kwh * W.carbon[t][E.grid] / 1000.0             # kg
        # constraint values
        vS = min(1.0, ((LamS * (ttft > SLO_TTFT)).sum() + dropS.sum()) / max(LamS.sum(), 1e-9))
        mB = min(1.0, ((LamB * (RB > DEADLINE_B)).sum() + dropB.sum()) / max(LamB.sum(), 1e-9))
        # response-quality loss: share of offered work (nominal GPU-s) that is shed or served by the
        # degraded tier, the same accounting the planner uses
        lam_all = lam.sum()
        qloss = ((lam[:, 0].sum(1) * s).sum() + (d * lam[:, :, 1].sum(1)).sum()) / max(lam_all, 1e-9)
        shed = (req[:, 0].sum(1) * s).sum() / max(req[:, 0].sum(), 1e-9)
        self.qS, self.qB, self.alpha = qS, qB, alpha
        x = self._telemetry(qS, qB, util, ttft, RB, LamS, LamB)
        self.x = x
        info = dict(v=vS, m=mB, q=qloss, shed=shed, co2=co2.sum(), kwh=kwh.sum(), ttft_mean=(LamS * ttft).sum() / max(LamS.sum(), 1e-9),
                    ttft=ttft, RB=RB, util=util, LamS=LamS, LamB=LamB)
        self.t += 1
        return self.observe(), info

    def _telemetry(self, qS, qB, util, ttft, RB, LamS, LamB):
        cn = self.E.n_gpu * DELTA
        x = np.stack([np.log1p(qS / cn), np.log1p(qB / cn), util, np.minimum(ttft / SLO_TTFT, 8.0),
                      np.minimum(RB / DEADLINE_B, 6.0), np.log1p(LamS / cn), np.log1p(LamB / cn)], 1).astype(np.float32)
        return x

    def observe(self):
        """Telemetry as the controller sees it (delayed and noisy in the stale regime)."""
        self.obs_hist.append(self.x.copy())
        if self.stale_k and len(self.obs_hist) > 1:
            k = int(self.rng.integers(2, 5))
            x = self.obs_hist[max(0, len(self.obs_hist) - 1 - k)].copy()
            x *= self.rng.lognormal(0, 0.05, x.shape).astype(np.float32)
            return x
        return self.x.copy()


def constraint_from_telemetry(x, estate):
    """Analytic accounting shared by planner and evaluation: the two service constraints
    computed from (predicted) telemetry. Works on (..., N, F) arrays."""
    cn = estate.n_gpu * DELTA
    LamS = np.expm1(x[..., 5]) * cn; LamB = np.expm1(x[..., 6]) * cn
    v = (LamS * (x[..., 3] > 1.0)).sum(-1) / np.maximum(LamS.sum(-1), 1e-9)
    m = (LamB * (x[..., 4] > DEADLINE_B / DEADLINE_B)).sum(-1) / np.maximum(LamB.sum(-1), 1e-9)
    return v, m
