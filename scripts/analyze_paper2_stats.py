"""Exact & Monte-Carlo CRN Statistical Verification for Paper 2 (CDP-C2).

Computes:
1. Paired CRN sign-flip permutation p-values (exact 2^S enumeration for S <= 18;
   100,000-draw Phipson-Smyth plus-one corrected Monte Carlo sign-flip for S > 18) with
   standardized paired effect size d_z and Holm-Bonferroni step-down adjustment.
2. Wilson 95% binomial confidence intervals for survival/completion proportions.
3. Strictly sampling-unit-consistent within-seed pass@k and pass^k (1 <= k <= R)
   alongside dual composite scores (S_scoreable and S_zero_fail) and munition
   overkill diagnostics for BVR formations.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from pathlib import Path
import random
import statistics
from typing import Any


def wilson_ci_95(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def paired_sign_flip_p(
    diffs: list[float],
    *,
    mc_samples: int = 100_000,
    rng_seed: int = 20261125,
) -> tuple[float, float]:
    """Two-sided paired sign-flip permutation p-value (full float64 precision) and standardized effect d_z."""
    s = len(diffs)
    if s == 0:
        return 1.0, 0.0
    mean_d = sum(diffs) / s
    sd_d = statistics.stdev(diffs) if s > 1 else 0.0
    dz = (mean_d / sd_d) if sd_d > 1e-12 else 0.0
    obs = abs(sum(diffs))
    if obs <= 1e-12:
        return 1.0, 0.0

    if s <= 18:
        total = 1 << s
        extreme = 0
        for signs in itertools.product((-1.0, 1.0), repeat=s):
            val = abs(sum(sgn * d for sgn, d in zip(signs, diffs)))
            if val >= obs - 1e-12:
                extreme += 1
        return extreme / total, round(dz, 4)

    rng = random.Random(rng_seed)
    extreme = 0
    for _ in range(mc_samples):
        val = abs(sum((d if rng.getrandbits(1) else -d) for d in diffs))
        if val >= obs - 1e-12:
            extreme += 1
    # Phipson & Smyth (2010) plus-one corrected Monte Carlo permutation estimator
    p_val = (extreme + 1.0) / (mc_samples + 1.0)
    return min(1.0, p_val), round(dz, 4)


def holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = round(running_max, 9)
    return adjusted


def comb_exact(n: int, k: int) -> int:
    if k < 0 or k > n:
        return 0
    return math.comb(n, k)


def within_seed_pass_k(seed_completions: list[tuple[int, int]], k: int) -> tuple[float, float]:
    """Compute within-seed pass@k and pass^k strictly when k <= R_s for all seeds."""
    if not seed_completions:
        return 0.0, 0.0
    at_vals: list[float] = []
    hat_vals: list[float] = []
    for c_s, r_s in seed_completions:
        if k > r_s or k < 1:
            raise ValueError(f"SAMPLING_UNIT_VIOLATION: requested k={k} > replicates R={r_s}")
        denom = comb_exact(r_s, k)
        p_at = 1.0 - (comb_exact(r_s - c_s, k) / denom)
        p_hat = comb_exact(c_s, k) / denom
        at_vals.append(p_at)
        hat_vals.append(p_hat)
    return round(sum(at_vals) / len(at_vals), 4), round(sum(hat_vals) / len(hat_vals), 4)


def analyze_iads_csv(csv_path: Path) -> dict[str, Any]:
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    by_arm: dict[str, dict[int, dict[str, Any]]] = {}
    for r in rows:
        arm = r["arm"]
        seed = int(r["seed"])
        by_arm.setdefault(arm, {})[seed] = r

    arm_summaries: dict[str, Any] = {}
    for arm, seed_map in sorted(by_arm.items()):
        items = [seed_map[s] for s in sorted(seed_map)]
        n = len(items)
        surv = sum(int(x["Asset_Survived"]) for x in items)
        ci_lo, ci_hi = wilson_ci_95(surv, n)
        hps = [float(x["Asset_Final_HP"]) for x in items]
        costs = [float(x["Total_Defense_Cost"]) for x in items]
        d_costs = [float(x["Decoy_Wasted_Cost"]) for x in items]
        d_ratios = [float(x["Decoy_Waste_Ratio"]) * 100.0 for x in items]
        leakers = [float(x["Leaker_Count"]) for x in items]
        calls = [float(x["llm_calls"]) for x in items]
        timeouts = [int(x["llm_timeouts"]) for x in items]
        p_toks = [int(x["total_prompt_tokens"]) for x in items]
        c_toks = [int(x["total_completion_tokens"]) for x in items]
        walls = [float(x["wall_time_s"]) for x in items]
        lats = [float(x["mean_llm_latency_ms"]) for x in items if float(x["mean_llm_latency_ms"]) > 0]
        sub_ord = sum(int(x["orders_submitted"]) for x in items)
        rej_ord = sum(int(x["kernel_rejections"]) for x in items)

        def _ms(vals: list[float]) -> tuple[float, float]:
            m = sum(vals) / len(vals)
            se = (statistics.stdev(vals) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0
            return round(m, 2), round(se, 2)

        hp_m, hp_se = _ms(hps)
        cost_m, cost_se = _ms(costs)
        dc_m, dc_se = _ms(d_costs)
        dr_m, dr_se = _ms(d_ratios)
        lk_m, lk_se = _ms(leakers)
        call_m, call_se = _ms(calls)
        wall_m, wall_se = _ms(walls)

        arm_summaries[arm] = {
            "n_seeds": n,
            "survived": surv,
            "survival_rate": round(surv / n, 4),
            "wilson_95_ci": [ci_lo, ci_hi],
            "hp_mean": hp_m,
            "hp_se": hp_se,
            "total_cost_mean": cost_m,
            "total_cost_se": cost_se,
            "decoy_cost_mean": dc_m,
            "decoy_cost_se": dc_se,
            "decoy_pct_mean": dr_m,
            "decoy_pct_se": dr_se,
            "leakers_mean": lk_m,
            "leakers_se": lk_se,
            "llm_calls_mean": call_m,
            "llm_calls_se": call_se,
            "total_timeouts": sum(timeouts),
            "timeout_rate_pct": round(100.0 * sum(timeouts) / sum(calls), 2) if sum(calls) > 0 else 0.0,
            "tokens_per_run_mean": round((sum(p_toks) + sum(c_toks)) / n, 1),
            "mean_llm_latency_ms": round(sum(lats) / len(lats), 1) if lats else 0.0,
            "wall_time_s_mean": wall_m,
            "wall_time_s_se": wall_se,
            "orders_submitted": sub_ord,
            "kernel_rejections": rej_ord,
            "model_digest": items[0].get("model_digest", ""),
            "model_resolved": items[0].get("model_resolved", ""),
        }

    # Pre-specified paired contrasts
    contrasts: list[dict[str, Any]] = []

    def _add_family(family_name: str, pairs: list[tuple[str, str, str, float]]):
        raw_ps: list[float] = []
        records: list[dict[str, Any]] = []
        for arm_a, arm_b, col, scale in pairs:
            if arm_a not in by_arm or arm_b not in by_arm:
                continue
            shared = sorted(set(by_arm[arm_a]) & set(by_arm[arm_b]))
            if not shared:
                continue
            diffs = [
                (float(by_arm[arm_a][s][col]) - float(by_arm[arm_b][s][col])) * scale
                for s in shared
            ]
            p_raw, dz = paired_sign_flip_p(diffs)
            raw_ps.append(p_raw)
            records.append({
                "family": family_name,
                "arm_a": arm_a,
                "arm_b": arm_b,
                "endpoint": col,
                "n_paired_seeds": len(shared),
                "mean_diff": round(sum(diffs) / len(diffs), 3),
                "dz": dz,
                "p_unadjusted": round(p_raw, 9),
            })
        if records:
            adj_ps = holm_bonferroni(raw_ps)
            for rec, p_adj in zip(records, adj_ps):
                rec["p_holm"] = p_adj
                contrasts.append(rec)

    # Family 1: Proposed CDP-C2 (both backbones) vs Static Rule-Only
    _add_family("vs_rule_only", [
        ("cdp_full_qwen8b", "rule_only", "Decoy_Waste_Ratio", 100.0),
        ("cdp_full_qwen8b", "rule_only", "Total_Defense_Cost", 1.0),
        ("cdp_full_qwen8b", "rule_only", "Asset_Final_HP", 1.0),
        ("cdp_full_deepseek", "rule_only", "Decoy_Waste_Ratio", 100.0),
        ("cdp_full_deepseek", "rule_only", "Total_Defense_Cost", 1.0),
        ("cdp_full_deepseek", "rule_only", "Asset_Final_HP", 1.0),
    ])

    # Family 2: Same-Backbone Architecture Contrast (CDP-C2 vs Direct-Action + L1)
    _add_family("vs_direct_l1", [
        ("cdp_full_qwen8b", "direct_l1_qwen8b", "Total_Defense_Cost", 1.0),
        ("cdp_full_qwen8b", "direct_l1_qwen8b", "Decoy_Waste_Ratio", 100.0),
        ("cdp_full_qwen8b", "direct_l1_qwen8b", "Asset_Final_HP", 1.0),
        ("cdp_full_qwen8b", "direct_l1_qwen8b", "llm_calls", 1.0),
        ("cdp_full_deepseek", "direct_l1_deepseek", "Total_Defense_Cost", 1.0),
        ("cdp_full_deepseek", "direct_l1_deepseek", "Decoy_Waste_Ratio", 100.0),
        ("cdp_full_deepseek", "direct_l1_deepseek", "Asset_Final_HP", 1.0),
        ("cdp_full_deepseek", "direct_l1_deepseek", "llm_calls", 1.0),
    ])

    # Family 3: Contrast vs Static 3-Tier Arbiter & Cross-Tier Edge vs Cloud
    _add_family("vs_static_arbiter_and_cross_tier", [
        ("cdp_full_deepseek", "static_arbiter_deepseek", "Total_Defense_Cost", 1.0),
        ("cdp_full_deepseek", "static_arbiter_deepseek", "Decoy_Waste_Ratio", 100.0),
        ("cdp_full_deepseek", "static_arbiter_deepseek", "Asset_Final_HP", 1.0),
        ("cdp_full_deepseek", "static_arbiter_deepseek", "llm_calls", 1.0),
        ("cdp_full_qwen8b", "static_arbiter_deepseek", "Total_Defense_Cost", 1.0),
        ("cdp_full_qwen8b", "static_arbiter_deepseek", "Decoy_Waste_Ratio", 100.0),
        ("cdp_full_qwen8b", "static_arbiter_deepseek", "Asset_Final_HP", 1.0),
        ("cdp_full_qwen8b", "direct_l1_deepseek", "Total_Defense_Cost", 1.0),
        ("cdp_full_qwen8b", "direct_l1_deepseek", "Decoy_Waste_Ratio", 100.0),
        ("cdp_full_qwen8b", "direct_l1_deepseek", "Asset_Final_HP", 1.0),
        ("cdp_full_qwen8b", "direct_l1_deepseek", "llm_calls", 1.0),
    ])

    # Family 4: Single-Factor Orthogonal Ablations (30-Seed DeepSeek)
    _add_family("orthogonal_ablations_deepseek", [
        ("cdp_full_deepseek", "cdp_wo_system2", "Asset_Final_HP", 1.0),
        ("cdp_full_deepseek", "cdp_wo_system2", "Total_Defense_Cost", 1.0),
        ("cdp_full_deepseek", "cdp_wo_belief_deepseek", "Decoy_Waste_Ratio", 100.0),
        ("cdp_full_deepseek", "cdp_wo_belief_deepseek", "Total_Defense_Cost", 1.0),
        ("cdp_full_deepseek", "cdp_wo_belief_deepseek", "Asset_Final_HP", 1.0),
        ("cdp_full_deepseek", "cdp_wo_commitment_deepseek", "Asset_Final_HP", 1.0),
        ("cdp_full_deepseek", "cdp_wo_commitment_deepseek", "Total_Defense_Cost", 1.0),
        ("cdp_full_deepseek", "cdp_wo_gate_deepseek", "llm_calls", 1.0),
        ("cdp_full_deepseek", "cdp_wo_gate_deepseek", "Asset_Final_HP", 1.0),
    ])

    # Family 5: Single-Factor Orthogonal Ablations & Edge Budget (Qwen3-8B / 32B)
    _add_family("orthogonal_ablations_and_edge_qwen", [
        ("cdp_full_qwen8b", "cdp_wo_system2", "Asset_Final_HP", 1.0),
        ("cdp_full_qwen8b", "cdp_wo_system2", "Total_Defense_Cost", 1.0),
        ("cdp_full_qwen8b", "cdp_wo_belief_qwen8b", "Decoy_Waste_Ratio", 100.0),
        ("cdp_full_qwen8b", "cdp_wo_belief_qwen8b", "Total_Defense_Cost", 1.0),
        ("cdp_full_qwen8b", "cdp_wo_belief_qwen8b", "Asset_Final_HP", 1.0),
        ("cdp_full_qwen8b", "cdp_wo_commitment_qwen8b", "Asset_Final_HP", 1.0),
        ("cdp_full_qwen8b", "cdp_wo_commitment_qwen8b", "Total_Defense_Cost", 1.0),
        ("cdp_full_qwen8b", "cdp_wo_gate_qwen8b", "llm_calls", 1.0),
        ("cdp_full_qwen32b", "direct_l1_qwen32b", "Asset_Final_HP", 1.0),
        ("cdp_full_qwen32b", "direct_l1_qwen32b", "llm_calls", 1.0),
    ])

    # Family 6: Initial-Prior Mis-Specification Robustness (Online System-2 Self-Correction)
    _add_family("prior_sensitivity_misprior", [
        ("cdp_full_deepseek_misprior", "cdp_wo_system2_misprior", "Decoy_Waste_Ratio", 100.0),
        ("cdp_full_deepseek_misprior", "cdp_wo_system2_misprior", "Total_Defense_Cost", 1.0),
        ("cdp_full_deepseek_misprior", "cdp_wo_system2_misprior", "Asset_Final_HP", 1.0),
    ])

    return {"arms": arm_summaries, "contrasts": contrasts}


def analyze_bvr_csv(csv_path: Path) -> dict[str, Any]:
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        grouped.setdefault((r["scale"], r["arm"]), []).append(r)

    summaries: list[dict[str, Any]] = []
    for (scale, arm), items in sorted(grouped.items()):
        by_seed: dict[int, list[dict[str, Any]]] = {}
        for x in items:
            by_seed.setdefault(int(x["seed"]), []).append(x)

        n_total = len(items)
        n_comp = sum(int(x["completed"]) for x in items)
        comp_scores = [
            float(x["S_comp"])
            for x in items
            if int(x["completed"]) == 1 and x.get("S_comp") not in ("", None, "None")
        ]
        all_scores = [float(x["S_comp"]) for x in items if x.get("S_comp") not in ("", None, "None")]
        s_scoreable = round(sum(comp_scores) / len(comp_scores), 4) if comp_scores else None
        s_all_runs = round(sum(all_scores) / len(all_scores), 4) if all_scores else None
        s_zero_fail = round(sum(comp_scores) / n_total, 4)
        fires = [float(x["missiles_fired"]) for x in items]
        spk = [float(x["shots_per_kill"]) for x in items if x.get("shots_per_kill") not in ("", None, "None")]
        calls = [float(x["llm_calls"]) for x in items]
        ees = [float(x["EE_s"]) for x in items if x.get("EE_s") not in ("", None, "None")]
        das = [float(x["DA_pct"]) for x in items if x.get("DA_pct") not in ("", None, "None")]
        teas = [100.0 * float(x["TEA_pct"]) for x in items if x.get("TEA_pct") not in ("", None, "None")]

        seed_vec = [(sum(int(r["completed"]) for r in s_items), len(s_items)) for _, s_items in sorted(by_seed.items())]
        min_r = min(r_s for _, r_s in seed_vec)
        pass_metrics: dict[str, float] = {}
        for k in range(1, min_r + 1):
            pat, phat = within_seed_pass_k(seed_vec, k)
            pass_metrics[f"pass@{k}"] = pat
            pass_metrics[f"pass^{k}"] = phat

        seed_rates = [c / r_s for c, r_s in seed_vec]
        rng_ci = random.Random(42)
        boot_means = sorted(
            sum(rng_ci.choices(seed_rates, k=len(seed_rates))) / len(seed_rates)
            for _ in range(2000)
        )
        ci_lo = round(boot_means[int(0.025 * len(boot_means))], 4)
        ci_hi = round(boot_means[int(0.975 * len(boot_means))], 4)
        summaries.append({
            "scale": scale,
            "arm": arm,
            "n_runs": n_total,
            "n_seeds": len(by_seed),
            "replicates_per_seed": min_r,
            "completed": n_comp,
            "completion_rate": round(n_comp / n_total, 4),
            "seed_cluster_95_ci": [ci_lo, ci_hi],
            "seed_completion_vector": [c for c, _ in seed_vec],
            "S_scoreable": s_scoreable,
            "S_all_runs": s_all_runs,
            "S_zero_fail": s_zero_fail,
            "missiles_fired_mean": round(sum(fires) / n_total, 2),
            "shots_per_kill_mean": round(sum(spk) / len(spk), 3) if spk else None,
            "TEA_pct_mean": round(sum(teas) / len(teas), 2) if teas else None,
            "llm_calls_mean": round(sum(calls) / n_total, 2),
            "DA_pct_mean": round(sum(das) / len(das), 2) if das else None,
            "EE_s_mean": round(sum(ees) / len(ees), 2) if ees else None,
            **pass_metrics,
        })

    # Seed-level CRN paired sign-flip permutation contrasts (cluster unit = seed mean over R=5 replicates)
    seed_means: dict[tuple[str, str, int], dict[str, float]] = {}
    for (scale, arm), items in grouped.items():
        by_seed_local: dict[int, list[dict[str, Any]]] = {}
        for x in items:
            by_seed_local.setdefault(int(x["seed"]), []).append(x)
        for s_id, s_items in by_seed_local.items():
            r_len = len(s_items)
            m_fires = sum(float(z["missiles_fired"]) for z in s_items) / r_len
            m_tea_vals = [100.0 * float(z["TEA_pct"]) for z in s_items if z.get("TEA_pct") not in ("", None, "None")]
            m_tea = sum(m_tea_vals) / len(m_tea_vals) if m_tea_vals else 0.0
            m_szero = sum(
                float(z["S_comp"]) if int(z["completed"]) == 1 and z.get("S_comp") not in ("", None, "None") else 0.0
                for z in s_items
            ) / r_len
            m_comp = sum(int(z["completed"]) for z in s_items) / r_len
            seed_means[(scale, arm, s_id)] = {
                "missiles_fired": m_fires,
                "TEA_pct": m_tea,
                "S_zero_fail": m_szero,
                "completion_rate": m_comp,
            }

    bvr_contrasts: list[dict[str, Any]] = []
    for scale in sorted({k[0] for k in grouped}):
        pairs = [
            ("cdp_full_deepseek", "direct_l1_deepseek", "missiles_fired"),
            ("cdp_full_deepseek", "direct_l1_deepseek", "TEA_pct"),
            ("cdp_full_deepseek", "direct_l1_deepseek", "S_zero_fail"),
            ("cdp_full_deepseek", "command_agent_kb_deepseek", "missiles_fired"),
            ("cdp_full_deepseek", "command_agent_kb_deepseek", "TEA_pct"),
            ("cdp_full_deepseek", "command_agent_kb_deepseek", "S_zero_fail"),
            ("cdp_full_deepseek", "cdp_wo_system2", "S_zero_fail"),
            ("cdp_full_deepseek", "cdp_wo_system2", "completion_rate"),
            ("cdp_full_qwen8b", "cdp_wo_commitment_qwen8b", "missiles_fired"),
            ("cdp_full_qwen8b", "cdp_wo_commitment_qwen8b", "TEA_pct"),
            ("cdp_full_qwen8b", "direct_l1_qwen8b", "missiles_fired"),
            ("cdp_full_qwen8b", "direct_l1_qwen8b", "TEA_pct"),
        ]
        raw_ps: list[float] = []
        recs: list[dict[str, Any]] = []
        for arm_a, arm_b, metric in pairs:
            seeds_a = {k[2] for k in seed_means if k[0] == scale and k[1] == arm_a}
            seeds_b = {k[2] for k in seed_means if k[0] == scale and k[1] == arm_b}
            shared_s = sorted(seeds_a & seeds_b)
            if not shared_s:
                continue
            diffs = [
                seed_means[(scale, arm_a, s)][metric] - seed_means[(scale, arm_b, s)][metric]
                for s in shared_s
            ]
            p_raw, dz = paired_sign_flip_p(diffs)
            raw_ps.append(p_raw)
            recs.append({
                "scale": scale,
                "arm_a": arm_a,
                "arm_b": arm_b,
                "endpoint": metric,
                "n_paired_seeds": len(shared_s),
                "mean_diff": round(sum(diffs) / len(diffs), 3),
                "dz": dz,
                "p_unadjusted": round(p_raw, 9),
            })
        if recs:
            adj_ps = holm_bonferroni(raw_ps)
            for rec, p_adj in zip(recs, adj_ps):
                rec["p_holm"] = p_adj
                bvr_contrasts.append(rec)

    return {"bvr_summaries": summaries, "bvr_contrasts": bvr_contrasts}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Analyze Paper 2 CRN statistical results")
    ap.add_argument("--iads-csv", type=Path, default=None)
    ap.add_argument("--iads-qwen-csv", type=Path, default=None)
    ap.add_argument("--sens-csv", type=Path, default=None)
    ap.add_argument("--edge-csv", type=Path, default=None)
    ap.add_argument("--bvr-csv", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args(argv)

    out: dict[str, Any] = {}
    if args.iads_csv and args.iads_csv.exists():
        out["iads"] = analyze_iads_csv(args.iads_csv)
    if args.iads_qwen_csv and args.iads_qwen_csv.exists():
        out["iads_qwen_ablation"] = analyze_iads_csv(args.iads_qwen_csv)
    if args.sens_csv and args.sens_csv.exists():
        out["iads_prior_sensitivity"] = analyze_iads_csv(args.sens_csv)
    if args.edge_csv and args.edge_csv.exists():
        out["edge_budget"] = analyze_iads_csv(args.edge_csv)
    if args.bvr_csv and args.bvr_csv.exists():
        out["bvr"] = analyze_bvr_csv(args.bvr_csv)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Saved Statistical Audit] {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
