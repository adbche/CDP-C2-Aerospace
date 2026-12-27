# CDP-C2: Commitment-Aware Dual-Process Command Agents

Official code, synthetic benchmark datasets, and statistical verification scripts for:

> **Commitment-Aware Dual-Process Command Agents: Metacognitive Policy Synthesis and In-Flight State Tracking in Constructive Multi-Agent Simulation**  
> Guannan Chen<sup>1</sup>, Rundong Liu<sup>2</sup>, Wenyu Zhang<sup>1</sup>, Shengxuan Yan<sup>2</sup>, Jingjing Li<sup>1</sup>, Ronghua Zhang<sup>1,*</sup>, and Yuanhong Li<sup>1,*</sup>  
> <sup>1</sup> Department of Information, Guangyuan Central Hospital, Guangyuan 628000, Sichuan, China  
> <sup>2</sup> School of Computer Science and Engineering, Xi'an Technological University, Xi'an 710021, Shaanxi, China  
> Submitted to *IEEE Access*

---

## Repository Structure

```text
CDP-C2-Aerospace/
├── command_agent/             # Core CDP-C2 modules (M1-M4) and lockstep gateway interfaces
│   ├── bics_state.py          # M1: Dive-conditioned Bayesian belief filter (M1a) & tri-state ToF commitment ledger (M1b)
│   ├── cdp_agent.py           # M2-M4: Metacognitive escalation gate, safe-box lease projection, and System-1 optimizer
│   ├── llm_backends.py        # Deadline-bounded cloud (DeepSeek) and local Ollama (Qwen3) LLM adapters
│   ├── us_iads_lockstep.py    # Sealed 420 s cognitive IADS lockstep environment & baseline controllers
│   ├── perception.py          # Deterministic fog-of-war radar/datalink perception & threat scoring
│   ├── metrics.py             # Episode evaluation metrics (DA, LBR, EE, TEA, S_comp)
│   ├── da.py                  # Decision accuracy validator (label_react + cdp-inflight-hold)
│   └── ...                    # Supporting domain, execution, protocol, and baseline modules
├── scripts/
│   ├── analyze_paper2_stats.py         # Benchmarks 1-3 CRN sign-flip permutation & Holm-Bonferroni audit
│   ├── analyze_paper2_roe_stats.py     # Benchmark 4 (dynamic ROE / mid-episode shift) exact 2^10 CRN audit
│   ├── build_paper2_figures.py         # Publication figure generation scripts from archived CSVs
│   ├── run_paper2_iads_suite.py        # Benchmark 1 & 3 (IADS 30-seed, ablations, prior sensitivity, 6 s / 12 s edge tests)
│   ├── run_paper2_bvr_suite.py         # Benchmark 2 (4v4, 6v6, 8v8 BVR UCAV multi-scale suite)
│   ├── run_paper2_nonstationary_roe.py # Benchmark 4 (dynamic natural-language ROE & t = 220 s mid-episode shift)
│   └── run_paper2_all_formal.py        # Top-level benchmark orchestrator
├── data/                      # All held-out benchmark CSV datasets (1,630 unique episodes / 1,640 executed runs) & SHA-256 manifests
│   ├── iads_30seed_main.csv
│   ├── iads_qwen8b_ablation.csv
│   ├── iads_prior_sensitivity.csv
│   ├── bvr_lockstep_main.csv
│   ├── bvr_unfinished_enemy_kills_errata.csv
│   ├── edge_budget_8b_vs_32b.csv
│   ├── iads_nonstationary_roe.csv
│   ├── seed20261201_trajectory_trace.csv
│   ├── seed20261201_mission_events.csv
│   ├── statistical_audit.json
│   ├── statistical_audit_roe.json
│   └── README.md              # Full schema documentation and SHA-256 checksum manifest
├── tests/                     # Standalone CDP-C2 unit tests (run without AFSIM)
│   ├── test_bics_state.py
│   ├── test_cdp_agent.py
│   └── test_us_iads_lockstep.py
└── pyproject.toml
```

---

## Reproducing Statistical Audits & Unit Tests (No External Simulator Required)

All statistical tests, confidence intervals, and unit tests can be reproduced directly in Python 3.10+ without installing any external constructive simulation software:

```bash
# 1. Install lightweight Python dependencies
pip install -e . pytest numpy pandas scipy matplotlib

# 2. Run unit & module-orthogonality tests
pytest tests/

# 3. Reproduce Benchmarks 1-3 CRN permutation & Holm-Bonferroni statistical audit from archived CSVs
python scripts/analyze_paper2_stats.py \
  --iads-csv data/iads_30seed_main.csv \
  --iads-qwen-csv data/iads_qwen8b_ablation.csv \
  --sens-csv data/iads_prior_sensitivity.csv \
  --edge-csv data/edge_budget_8b_vs_32b.csv \
  --bvr-csv data/bvr_lockstep_main.csv \
  --out-json data/reproduced_statistical_audit.json

# 4. Reproduce Benchmark 4 (Dynamic ROE & Mid-Episode Regime Shift) exact 2^10 CRN statistical audit
python scripts/analyze_paper2_roe_stats.py \
  --csv data/iads_nonstationary_roe.csv \
  --out-json data/reproduced_statistical_audit_roe.json
```

---

## External Software & Research Scope Notice

- **No External Simulator Redistribution**: The third-party Advanced Framework for Simulation, Integration and Modeling (AFSIM 2.9) constructive simulation framework is external software not distributed in this repository. All lockstep experiment runners communicate over a standard ZeroMQ (`observe` / `submit` / `advance`) barrier protocol.
- **Synthetic Academic Benchmarks**: All scenario geometries, platform envelopes, radar parameters, and engagement cost weights evaluated in this study are synthetic academic testbed configurations containing no classified, proprietary, or real-world operational military specifications.
- **Environment Configuration**: Cloud API keys (e.g., `DEEPSEEK_API_KEY`) must be supplied strictly via local environment variables and are never stored in this repository.

---

## License

Released under the **MIT License**.
