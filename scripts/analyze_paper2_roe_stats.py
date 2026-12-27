"""Exact CRN Sign-Flip Permutation & Holm-Bonferroni Audit for Benchmark 4 (Dynamic ROE).

Reads ``iads_nonstationary_roe.csv`` (70 held-out AFSIM 2.9 episodes: 7 arms x 10 CRN seeds
20261201-20261210), computes per-arm summary statistics with Wilson 95% survival CIs,
exact 2^10 paired sign-flip permutation p-values, paired Cohen's d_z, and within-family
Holm-Bonferroni adjusted p-values, and saves structured JSON output.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def exact_sign_flip(diffs: np.ndarray) -> tuple[float, float | None, float]:
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    if np.allclose(d, 0.0):
        return 0.0, 0.0, 1.0
    obs = abs(float(d.mean()))
    sd = float(d.std(ddof=1))
    dz = float(d.mean() / sd) if sd > 1e-12 else None
    ge = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        m = abs(float(np.dot(d, signs)) / n)
        if m >= obs - 1e-12:
            ge += 1
    return float(d.mean()), dz, ge / float(2**n)


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running = max(running, val)
        adj[idx] = running
    return adj


def run_audit(csv_path: Path) -> dict[str, Any]:
    df = pd.read_csv(csv_path)
    arm_order = [
        "cdp_wo_system2_roe_blind",
        "cdp_roe_austerity_deepseek",
        "cdp_roe_vip_deepseek",
        "cdp_roe_shift_deepseek",
        "direct_roe_austerity_deepseek",
        "direct_roe_vip_deepseek",
        "direct_roe_shift_deepseek",
    ]
    arms: dict[str, Any] = {}
    for arm in arm_order:
        g = df[df["arm"] == arm].sort_values("seed")
        n = len(g)
        surv = int(g["Asset_Survived"].sum())
        wlo, whi = wilson_ci(surv, n)
        arms[arm] = {
            "n_seeds": n,
            "survived": surv,
            "survival_rate": round(surv / n, 4),
            "wilson_95_ci": [wlo, whi],
            "hp_mean": round(float(g["Asset_Final_HP"].mean()), 2),
            "hp_sd": round(float(g["Asset_Final_HP"].std(ddof=1)), 2),
            "total_cost_mean": round(float(g["Total_Defense_Cost"].mean()), 2),
            "total_cost_sd": round(float(g["Total_Defense_Cost"].std(ddof=1)), 2),
            "decoy_pct_mean": round(float(100.0 * g["Decoy_Waste_Ratio"].mean()), 2),
            "decoy_pct_sd": round(float(100.0 * g["Decoy_Waste_Ratio"].std(ddof=1)), 2),
            "leakers_mean": round(float(g["Leaker_Count"].mean()), 2),
            "leakers_sd": round(float(g["Leaker_Count"].std(ddof=1)), 2),
            "llm_calls_mean": round(float(g["llm_calls"].mean()), 2),
            "llm_calls_sd": round(float(g["llm_calls"].std(ddof=1)), 2),
            "area_orders_mean": round(float(g["area_orders"].mean()), 2),
            "medium_orders_mean": round(float(g["medium_orders"].mean()), 2),
            "w_cost_mean": None if g["mean_w_cost"].isna().all() else round(float(g["mean_w_cost"].mean()), 3),
            "w_cost_pre220_mean": None if g["mean_w_cost_pre220"].isna().all() else round(float(g["mean_w_cost_pre220"].mean()), 3),
            "w_cost_post220_mean": None if g["mean_w_cost_post220"].isna().all() else round(float(g["mean_w_cost_post220"].mean()), 3),
            "decoy_hold_prob_mean": None if g["mean_decoy_hold_prob"].isna().all() else round(float(g["mean_decoy_hold_prob"].mean()), 3),
            "orders_submitted": int(g["orders_submitted"].sum()),
            "kernel_rejections": int(g["kernel_rejections"].sum()),
            "model_resolved": str(g["model_resolved"].iloc[0]),
        }

    families: dict[str, list[tuple[str, str, str]]] = {
        "roe_austerity_cdp_vs_direct": [
            ("cdp_roe_austerity_deepseek", "direct_roe_austerity_deepseek", "Asset_Final_HP"),
            ("cdp_roe_austerity_deepseek", "direct_roe_austerity_deepseek", "Total_Defense_Cost"),
            ("cdp_roe_austerity_deepseek", "direct_roe_austerity_deepseek", "llm_calls"),
        ],
        "roe_vip_cdp_vs_direct": [
            ("cdp_roe_vip_deepseek", "direct_roe_vip_deepseek", "Asset_Final_HP"),
            ("cdp_roe_vip_deepseek", "direct_roe_vip_deepseek", "Total_Defense_Cost"),
            ("cdp_roe_vip_deepseek", "direct_roe_vip_deepseek", "Decoy_Waste_Ratio"),
            ("cdp_roe_vip_deepseek", "direct_roe_vip_deepseek", "llm_calls"),
        ],
        "roe_shift_cdp_vs_direct": [
            ("cdp_roe_shift_deepseek", "direct_roe_shift_deepseek", "Asset_Final_HP"),
            ("cdp_roe_shift_deepseek", "direct_roe_shift_deepseek", "Total_Defense_Cost"),
            ("cdp_roe_shift_deepseek", "direct_roe_shift_deepseek", "Decoy_Waste_Ratio"),
            ("cdp_roe_shift_deepseek", "direct_roe_shift_deepseek", "llm_calls"),
        ],
        "roe_steerability_and_vs_static": [
            ("cdp_roe_austerity_deepseek", "cdp_wo_system2_roe_blind", "Asset_Final_HP"),
            ("cdp_roe_austerity_deepseek", "cdp_wo_system2_roe_blind", "Total_Defense_Cost"),
            ("cdp_roe_austerity_deepseek", "cdp_roe_vip_deepseek", "mean_w_cost"),
            ("cdp_roe_austerity_deepseek", "cdp_roe_vip_deepseek", "Total_Defense_Cost"),
            ("cdp_roe_austerity_deepseek", "cdp_roe_vip_deepseek", "Asset_Final_HP"),
            ("cdp_roe_shift_deepseek", "cdp_wo_system2_roe_blind", "Asset_Final_HP"),
            ("cdp_roe_shift_deepseek", "cdp_wo_system2_roe_blind", "Total_Defense_Cost"),
        ],
    }

    contrasts: list[dict[str, Any]] = []
    for fam, pairs in families.items():
        fam_rows: list[dict[str, Any]] = []
        for a, b, col in pairs:
            ga = df[df["arm"] == a].sort_values("seed")[col].to_numpy(dtype=float)
            gb = df[df["arm"] == b].sort_values("seed")[col].to_numpy(dtype=float)
            scale = 100.0 if col == "Decoy_Waste_Ratio" else 1.0
            md, dz, p = exact_sign_flip((ga - gb) * scale)
            fam_rows.append({
                "family": fam,
                "arm_a": a,
                "arm_b": b,
                "endpoint": col,
                "n_paired_seeds": len(ga),
                "mean_diff": round(md, 3),
                "dz": None if dz is None else round(dz, 4),
                "p_unadjusted": round(p, 9),
            })
        adjs = holm_adjust([r["p_unadjusted"] for r in fam_rows])
        for r, ph in zip(fam_rows, adjs):
            r["p_holm"] = round(ph, 9)
            contrasts.append(r)

    # Within-episode mid-battle shift manipulation check (t>=220s minus t<220s)
    gsh = df[df["arm"] == "cdp_roe_shift_deepseek"].sort_values("seed")
    sh_md, sh_dz, sh_p = exact_sign_flip(
        gsh["mean_w_cost_post220"].to_numpy(dtype=float) - gsh["mean_w_cost_pre220"].to_numpy(dtype=float)
    )

    return {
        "csv_file": csv_path.name,
        "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "total_episodes": int(len(df)),
        "seeds": [int(x) for x in sorted(df["seed"].unique())],
        "arms": arms,
        "contrasts": contrasts,
        "mid_episode_shift_manipulation_check": {
            "arm": "cdp_roe_shift_deepseek",
            "endpoint": "w_cost_post220_minus_pre220",
            "n_paired_seeds": int(len(gsh)),
            "mean_diff": round(sh_md, 4),
            "dz": None if sh_dz is None else round(sh_dz, 4),
            "p_unadjusted": round(sh_p, 9),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze Benchmark 4 Dynamic ROE CRN statistics")
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    res = run_audit(args.csv)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Total episodes: {res['total_episodes']} | SHA-256: {res['csv_sha256']}")
    print("\n=== ARM SUMMARIES ===")
    for arm, s in res["arms"].items():
        wlo, whi = [round(100 * x, 1) for x in s["wilson_95_ci"]]
        print(
            f"{arm:30s} | Surv={100*s['survival_rate']:5.1f}% [{wlo:4.1f},{whi:5.1f}] "
            f"| HP={s['hp_mean']:5.1f}+-{s['hp_sd']:4.1f} | Cost={s['total_cost_mean']:6.1f}+-{s['total_cost_sd']:6.1f} "
            f"| Decoy={s['decoy_pct_mean']:4.1f}+-{s['decoy_pct_sd']:4.1f}% | Calls={s['llm_calls_mean']:4.1f}+-{s['llm_calls_sd']:3.1f} "
            f"| Area={s['area_orders_mean']:4.1f} Med={s['medium_orders_mean']:4.1f} | w={s['w_cost_mean']} ({s['w_cost_pre220_mean']}->{s['w_cost_post220_mean']})"
        )
    print("\n=== PAIRED EXACT 2^10 SIGN-FLIP PERMUTATION CONTRASTS ===")
    for c in res["contrasts"]:
        dz_s = "  n/a " if c["dz"] is None else f"{c['dz']:6.2f}"
        print(
            f"[{c['family']:32s}] {c['arm_a']:28s} vs {c['arm_b']:28s} | {c['endpoint']:18s} "
            f"| diff={c['mean_diff']:8.2f} dz={dz_s} p={c['p_unadjusted']:.5f} p_Holm={c['p_holm']:.5f}"
        )
    mc = res["mid_episode_shift_manipulation_check"]
    print(f"\nMID-EPISODE SWITCH CHECK: diff={mc['mean_diff']} dz={mc['dz']} exact_p={mc['p_unadjusted']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
