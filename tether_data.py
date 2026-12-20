"""Data preparation for TETHER.

Builds every exogenous input of the evaluation from public sources:
  * BurstGPT (Azure OpenAI GPT serving trace, first release file) -> 5-minute
    request and token aggregates split by log type (conversation = latency-
    critical, API = deferrable) and by model (ChatGPT = small tier, GPT-4 =
    large tier).
  * Azure LLM inference traces (Nov. 2023, code and conversation) -> token
    mixes used by the workload-swap regime.
  * Grid carbon intensity for DE, FR, GB and CA (2020), released with the
    "Let's Wait Awhile" study, resampled to the control interval.
  * SNDlib germany50 (TopoHub redistribution) and further SNDlib instances.
"""
import json
import numpy as np
import pandas as pd
import networkx as nx

DELTA = 300.0                      # control interval [s]
BINS_PER_DAY = int(86400 / DELTA)  # 288
# service-demand model (stated assumptions, see manuscript Table IV)
R_PREFILL = 5000.0     # prefill tokens per GPU-second, large tier
R_DECODE = 600.0       # batched decode tokens per GPU-second, large tier
KAPPA_SMALL = 0.25     # small-tier cost relative to the large tier
R_PREFILL_STREAM = 2500.0   # per-request prefill speed, large tier [tok/s]


def load_burstgpt(path):
    b = pd.read_csv(path)
    b = b[b['Response tokens'] > 0].copy()          # drop failed requests
    b['bin'] = (b['Timestamp'] // DELTA).astype(int)
    b['cls'] = np.where(b['Log Type'].str.startswith('Conv'), 0, 1)   # 0 = S, 1 = B
    b['tier'] = np.where(b['Model'] == 'GPT-4', 1, 0)                 # 1 = large
    cost_large = b['Request tokens'] / R_PREFILL + b['Response tokens'] / R_DECODE
    b['work'] = np.where(b['tier'] == 1, cost_large, KAPPA_SMALL * cost_large)
    nb = int(b['bin'].max()) + 1
    out = {}
    for c in (0, 1):
        for k in (0, 1):
            m = (b['cls'] == c) & (b['tier'] == k)
            g = b[m].groupby('bin')
            n = np.zeros(nb); w = np.zeros(nb); p = np.zeros(nb)
            n[g.size().index] = g.size().values
            w[g['work'].sum().index] = g['work'].sum().values
            p[g['Request tokens'].sum().index] = g['Request tokens'].sum().values
            out[(c, k)] = dict(n=n, w=w, p=p)
    return out, nb, b


def token_mix(path):
    a = pd.read_csv(path)
    return a['ContextTokens'].values.astype(float), a['GeneratedTokens'].values.astype(float)


def load_carbon(dirpath, n_steps_2020=None):
    """Return a (T, 4) array of gCO2/kWh at 5-minute resolution for 2020: DE, FR, GB, CA."""
    out = []
    for g in ('ger', 'fr', 'gb', 'cal'):
        c = pd.read_csv(f'{dirpath}/{g}_ci.csv', parse_dates=['Time']).set_index('Time')['Carbon Intensity']
        c = c[~c.index.duplicated()]
        idx = pd.date_range('2020-01-01', '2020-12-31 23:55', freq='5min')
        c = c.reindex(c.index.union(idx)).interpolate('time').reindex(idx)
        out.append(c.values)
    return np.stack(out, 1)


def load_topology(path, n_cloud=4, seed_cloud_regions=('DE', 'FR', 'GB', 'CA')):
    t = json.load(open(path))
    G = nx.Graph()
    for nd in t['nodes']:
        G.add_node(nd['id'], pos=tuple(nd['pos']))
    for e in t['edges']:
        G.add_edge(e['source'], e['target'], dist=float(e.get('dist', 100.0)))
    n = G.number_of_nodes()
    # demand weight from the measured traffic matrix
    w = np.zeros(n)
    dem = t['graph'].get('demands', {})
    for s, d in dem.items():
        for tt, v in d.items():
            w[int(s)] += v; w[int(tt)] += v
    if w.sum() == 0:
        w = np.array([G.degree(i) for i in range(n)], float)
    w = w / w.sum()
    deg = np.array([G.degree(i) for i in range(n)])
    gw = np.lexsort((-w, -deg))[:n_cloud]         # highest degree, ties by demand
    return dict(G=G, n=n, w=w, deg=deg, gateways=gw, regions=list(seed_cloud_regions),
                stats=t['graph'].get('stats', {}), name=t['graph'].get('name', ''))


def edge_list(G):
    return [(u, v) for u, v in G.edges()]
