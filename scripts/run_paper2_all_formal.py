"""Master Orchestrator for Paper 2 (CDP-C2) Formal Held-Out Experiments.

Strict Train/Test Split
-----------------------
- Dev calibration seeds (excluded here): IADS {20261116, 20261117}, BVR {1}.
- Formal held-out test seeds:
  * Exp 1 (Sealed 420s Cognitive IADS): S = 30 seeds (20261201..20261230).
  * Exp 2 (Scalable 4v4/6v6/8v8 BVR):   S = 10 seeds (101..110) x R = 5 replicates.
  * Exp 3 (Edge 8B vs 32B 6s Budget):   S = 10 seeds (20261201..20261210), budget=6000ms, drop.

All runs use resume-safe per-case caching so interrupted stages can be resumed
idempotently without repeating completed AFSIM episodes.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "lunwen" / "cdp_c2_paper" / "data"
RUNS_DIR = ROOT / "runs" / "paper2_cdp_c2" / "formal"

IADS_SEEDS_30 = [str(s) for s in range(20261201, 20261231)]
IADS_SEEDS_10 = [str(s) for s in range(20261201, 20261211)]
BVR_SEEDS_10 = [str(s) for s in range(101, 111)]


def _run_cmd(label: str, cmd: list[str]) -> None:
    print(f"\n{'=' * 78}\n[STAGE START] {label}\nCMD: {' '.join(cmd)}\n{'=' * 78}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
    dt = time.perf_counter() - t0
    print(f"[STAGE END] {label} | exit={proc.returncode} | elapsed={dt:.1f}s", flush=True)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def run_cloud_phase(py: str) -> None:
    # 1. IADS 30-seed Cloud + Deterministic Main & Full Orthogonal Ablations (240 episodes)
    _run_cmd(
        "Exp1-Cloud: 30-Seed Sealed IADS Main & Orthogonal Ablations (workers=6)",
        [
            py, "-u", "scripts/run_paper2_iads_suite.py",
            "--arms",
            "rule_only",
            "cdp_wo_system2",
            "direct_l1_deepseek",
            "static_arbiter_deepseek",
            "cdp_full_deepseek",
            "cdp_wo_belief_deepseek",
            "cdp_wo_commitment_deepseek",
            "cdp_wo_gate_deepseek",
            "--seeds", *IADS_SEEDS_30,
            "--workers", "6",
            "--out", str(RUNS_DIR / "iads_main"),
            "--csv", str(DATA_DIR / "iads_30seed_cloud_partial.csv"),
        ],
    )

    # 2. BVR 4v4 / 6v6 / 8v8 Cloud + Deterministic (5 arms x 3 scales x 10 seeds x 5 reps = 750 episodes)
    _run_cmd(
        "Exp2-Cloud: Scalable 4v4/6v6/8v8 BVR Suite (workers=6)",
        [
            py, "-u", "scripts/run_paper2_bvr_suite.py",
            "--arms",
            "rule_only",
            "cdp_wo_system2",
            "direct_l1_deepseek",
            "command_agent_kb_deepseek",
            "cdp_full_deepseek",
            "--scales", "4v4", "6v6", "8v8",
            "--seeds", *BVR_SEEDS_10,
            "--replicates", "5",
            "--workers", "6",
            "--out", str(RUNS_DIR / "bvr_main"),
            "--csv", str(DATA_DIR / "bvr_cloud_partial.csv"),
        ],
    )


def run_edge_iads_phase(py: str) -> None:
    # 1. Local Qwen3-8B CDP-C2 Full across all 30 held-out seeds + export complete 9-arm x 30-seed CSV!
    _run_cmd(
        "Exp1-Edge-Main: 30-Seed Local Qwen3-8B CDP-C2 Full + Complete 270-Row Main CSV (workers=1)",
        [
            py, "-u", "scripts/run_paper2_iads_suite.py",
            "--arms",
            "rule_only",
            "cdp_wo_system2",
            "direct_l1_deepseek",
            "static_arbiter_deepseek",
            "cdp_full_deepseek",
            "cdp_wo_belief_deepseek",
            "cdp_wo_commitment_deepseek",
            "cdp_wo_gate_deepseek",
            "cdp_full_qwen8b",
            "--seeds", *IADS_SEEDS_30,
            "--workers", "1",
            "--out", str(RUNS_DIR / "iads_main"),
            "--csv", str(DATA_DIR / "iads_30seed_main.csv"),
        ],
    )

    # 2. Local Qwen3-8B 10-Seed Orthogonal Ablation & Direct-L1 Comparison
    _run_cmd(
        "Exp1-Edge-Ablation: 10-Seed Local Qwen3-8B Orthogonal Ablation Suite (workers=1)",
        [
            py, "-u", "scripts/run_paper2_iads_suite.py",
            "--arms",
            "rule_only",
            "direct_l1_qwen8b",
            "cdp_full_qwen8b",
            "cdp_wo_system2",
            "cdp_wo_belief_qwen8b",
            "cdp_wo_commitment_qwen8b",
            "cdp_wo_gate_qwen8b",
            "--seeds", *IADS_SEEDS_10,
            "--workers", "1",
            "--out", str(RUNS_DIR / "iads_main"),
            "--csv", str(DATA_DIR / "iads_qwen8b_ablation.csv"),
        ],
    )


def run_edge_bvr_phase(py: str) -> None:
    # Local Qwen3-8B across 4v4 / 6v6 / 8v8 + export complete 8-arm x 3-scale x 50-run = 1,200-row CSV!
    _run_cmd(
        "Exp2-Edge: Scalable 4v4/6v6/8v8 Local Qwen3-8B + Complete 1200-Row BVR CSV (workers=1)",
        [
            py, "-u", "scripts/run_paper2_bvr_suite.py",
            "--arms",
            "rule_only",
            "cdp_wo_system2",
            "direct_l1_deepseek",
            "command_agent_kb_deepseek",
            "cdp_full_deepseek",
            "direct_l1_qwen8b",
            "cdp_full_qwen8b",
            "cdp_wo_commitment_qwen8b",
            "--scales", "4v4", "6v6", "8v8",
            "--seeds", *BVR_SEEDS_10,
            "--replicates", "5",
            "--workers", "1",
            "--out", str(RUNS_DIR / "bvr_main"),
            "--csv", str(DATA_DIR / "bvr_lockstep_main.csv"),
        ],
    )


def run_edge_budget_phase(py: str) -> None:
    # Run 32B first (single-model residency), then 8B, then export unified 4-arm CSV (resume-cached)
    _run_cmd(
        "Exp3-Edge-Budget-32B: Qwen3-32B under 6000ms Lockstep Deadline (workers=1)",
        [
            py, "-u", "scripts/run_paper2_iads_suite.py",
            "--arms", "cdp_full_qwen32b", "direct_l1_qwen32b",
            "--seeds", *IADS_SEEDS_10,
            "--budget-ms", "6000",
            "--timeout-policy", "drop",
            "--workers", "1",
            "--out", str(RUNS_DIR / "edge_budget_6s"),
        ],
    )
    _run_cmd(
        "Exp3-Edge-Budget-8B+Export: Qwen3-8B under 6000ms Lockstep Deadline + Unified CSV (workers=1)",
        [
            py, "-u", "scripts/run_paper2_iads_suite.py",
            "--arms",
            "direct_l1_qwen8b",
            "cdp_full_qwen8b",
            "direct_l1_qwen32b",
            "cdp_full_qwen32b",
            "--seeds", *IADS_SEEDS_10,
            "--budget-ms", "6000",
            "--timeout-policy", "drop",
            "--workers", "1",
            "--out", str(RUNS_DIR / "edge_budget_6s"),
            "--csv", str(DATA_DIR / "edge_budget_8b_vs_32b.csv"),
        ],
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Paper 2 Formal Held-Out Experiments")
    ap.add_argument(
        "--phase",
        choices=["all", "cloud", "edge_iads", "edge_bvr", "edge_budget"],
        default="all",
    )
    args = ap.parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    if args.phase in ("all", "cloud"):
        run_cloud_phase(py)
    if args.phase in ("all", "edge_iads"):
        run_edge_iads_phase(py)
    if args.phase in ("all", "edge_bvr"):
        run_edge_bvr_phase(py)
    if args.phase in ("all", "edge_budget"):
        run_edge_budget_phase(py)

    print("\n[ALL REQUESTED FORMAL PHASES COMPLETED SUCCESSFULLY]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
