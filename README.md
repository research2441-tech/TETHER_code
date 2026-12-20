# TETHER

Code for the manuscript "TETHER: Closed-Loop Conformal Risk Control and Martingale Mechanism-Shift Detection for Self-Calibrating Causal Digital Twins in Carbon-Adaptive Cloud–Edge Orchestration of Generative-AI Inference".

Everything sits in one flat folder. The files are:

| File | Role |
|---|---|
| `tether_data.py` | Loads BurstGPT, the Azure 2023 LLM traces, the grid carbon series and the SNDlib backbone. |
| `tether_env.py` | Fluid-queue emulator of the cloud–edge estate: two service classes, two model tiers, TTFT, energy, carbon and the nine operating regimes. |
| `tether_twin.py` | Action-conditioned graph twin in JAX: gated couplings, site mechanism codes, five heads, fitting with Adam. |
| `tether_calib.py` | Frozen, weighted and horizon-indexed online calibrators; Shiryaev–Roberts conformal e-detector; spread, CUSUM and threshold monitors. |
| `tether_control.py` | Hierarchical cross-entropy planner, admissibility screen, localised refit, reactive and carbon-greedy heuristics. |
| `tether_run.py` | Partitions, episode construction, behaviour policy, calibration probes, controller factory, episode runner. |
| `tether_prepare.py` | Logs behaviour episodes, fits the twin and computes the calibration probes. |
| `tether_experiments.py` | Main benchmark, ablations, sensitivity and transfer runs (one result file per episode). |
| `tether_onpolicy.py` | On-policy split-conformal comparator (FSC-π). |
| `tether_detect.py` | Detection study on logged residual streams. |
| `tether_analysis.py`, `tether_stats.py` | Summaries, coverage, paired tests (Wilcoxon with Holm correction, Cliff's delta, BCa bootstrap, Friedman). |
| `tether_figures.py` | Result figures of the manuscript (benchmark, coverage, change-aligned miscoverage, detection), drawn from the result files. |
| `tether_fig_arch.py` | Architecture schematic (Fig. 1). |
| `get_data.sh`, `SHA256SUMS.txt` | Download script and checksums of the public input files. |

## Data

All inputs are public:

* BurstGPT, file `BurstGPT_1.csv` (HPMLL/BurstGPT on GitHub).
* Azure LLM inference traces, November 2023: `AzureLLMInferenceTrace_code.csv` and `AzureLLMInferenceTrace_conv.csv` (Azure/AzurePublicDataset).
* Carbon intensity of Germany, France, Great Britain and California for 2020 from dos-group/lets-wait-awhile (`data/*_ci.csv`).
* SNDlib backbones from piotrjurkiewicz/topohub (`data/sndlib/germany50.json`, plus `geant`, `nobel-eu` and `janos-us` for the transfer study).

`get_data.sh` fetches them into `./data`. Check them against `SHA256SUMS.txt` before running.

## Running

```
pip install -r requirements.txt
bash get_data.sh
python tether_prepare.py                 # behaviour logs, twin fit, calibration (about 10 min on two cores)
for e in main ablation sensitivity transfer; do python tether_experiments.py --exp $e; done
python tether_onpolicy.py
python tether_detect.py log && python tether_detect.py score
python tether_detect.py logcal && python tether_detect.py score_onpolicy   # on-policy monitor reference
python tether_figures.py                 # figures from work/results into ./figs
```

`TETHER_DATA` and `TETHER_WORK` override the data and output folders (default `./data` and `./work`). `tether_experiments.py --part k --nparts n` splits a batch over n processes. No accelerator is needed. All randomness is seeded; seeds fix the trace days, the site factors, the regime event times and the planner's sampling.

## Licence

MIT, see `LICENSE`.
