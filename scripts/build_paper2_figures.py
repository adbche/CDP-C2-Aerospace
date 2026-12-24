"""Generate Publication-Grade Vector Figures & LaTeX Tables for Paper 2 (CDP-C2).

Produces:
- 6 vector PDF figures (+ 300-DPI PNG previews for visual QC) in ``lunwen/cdp_c2_paper/figures/``:
  1. ``fig1_motivated_example.pdf``       : Conceptual failure-vs-resolution contrast
  2. ``fig2_cdp_architecture.pdf``        : Modular CDP-C2 neuro-symbolic architecture
  3. ``fig3_iads_pareto_and_raincloud.pdf``: 30-seed IADS Pareto frontier, cost raincloud & call efficiency
  4. ``fig4_orthogonal_ablation.pdf``     : Single-factor orthogonal ablation with Holm-adjusted significance
  5. ``fig5_episode_trajectory_case.pdf`` : Held-out seed microscopic timeline (cost, commitments, posture, HP)
  6. ``fig6_bvr_and_edge_budget.pdf``     : 4v4-8v8 BVR overkill/pass^5 & 12s/6s 8B-vs-32B edge budget test
- 4 auto-generated LaTeX booktabs tables in ``lunwen/cdp_c2_paper/tables/`` directly from CSVs & stats JSON.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import random
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "lunwen" / "cdp_c2_paper"
DATA_DIR = PAPER_DIR / "data"
FIG_DIR = PAPER_DIR / "figures"
TAB_DIR = PAPER_DIR / "tables"
RUNS_DIR = ROOT / "runs" / "paper2_cdp_c2" / "formal"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.2,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

PALETTE = {
    "cdp_ds": "#0B6E4F",       # Deep emerald (CDP-C2 DeepSeek)
    "cdp_q8": "#1D70B8",       # Royal academic blue (CDP-C2 Qwen3-8B)
    "cdp_q32": "#4C5B9B",      # Indigo slate (CDP-C2 Qwen3-32B)
    "arbiter": "#D97706",      # Warm amber (Static 3-Tier Arbiter)
    "direct_ds": "#C84B31",    # Muted vermilion (Direct-Action DeepSeek)
    "direct_q8": "#E07A5F",    # Soft terracotta (Direct-Action Qwen3-8B)
    "direct_q32": "#9B2226",   # Dark crimson (Direct-Action Qwen3-32B)
    "kb_ds": "#8E5572",        # Muted plum (Command-Agent+KB)
    "rule": "#5C677D",         # Neutral slate gray (Rule-Only)
    "wo_s2": "#6C757D",        # Slate
    "wo_bel": "#BC4749",       # Muted brick red
    "wo_cmt": "#E09F3E",       # Muted gold
    "wo_gate": "#7B2CBF",      # Muted violet
}


def _save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Figure Saved] {stem}.pdf / .png")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _mean_ci(vals: list[float], seed: int = 42) -> tuple[float, float, float]:
    if not vals:
        return 0.0, 0.0, 0.0
    n = len(vals)
    m = sum(vals) / n
    if n < 2:
        return m, m, m
    rng = random.Random(seed)
    boots = sorted(sum(rng.choices(vals, k=n)) / n for _ in range(2000))
    return m, boots[int(0.025 * 2000)], boots[int(0.975 * 2000)]


def _mean_sd(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    m = sum(vals) / len(vals)
    if len(vals) < 2:
        return m, 0.0
    var = sum((x - m) ** 2 for x in vals) / (len(vals) - 1)
    return m, math.sqrt(var)


def _draw_box(
    ax, x, y, w, h, title, body,
    fc="#F8FAFC", ec="#334155", title_c="#0F172A",
    lw=1.25, radius=0.018, title_fs=8.1, body_fs=7.2, title_y_frac=0.72, body_y_frac=0.31,
):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.006,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2,
    )
    ax.add_patch(patch)
    if title and body:
        ax.text(x + w / 2, y + h * title_y_frac, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_c, zorder=3)
        ax.text(x + w / 2, y + h * body_y_frac, body, ha="center", va="center",
                fontsize=body_fs, color="#334155", zorder=3, linespacing=1.22)
    elif title:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_c, zorder=3)


def _arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.35, style="-|>", rad=0.0, ls="-", label="", lx=0.0, ly=0.0, fs=7.2):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=11,
        linewidth=lw, linestyle=ls, color=color,
        connectionstyle=f"arc3,rad={rad}", zorder=4,
    )
    ax.add_patch(arr)
    if label:
        mx, my = (x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly
        ax.text(mx, my, label, ha="center", va="center", fontsize=fs, color=color, fontweight="bold",
                bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.92}, zorder=5)


# =============================================================================
# Figure 1: Motivated Example (Before vs After Architectural Failure Analysis)
# =============================================================================
def build_fig1_motivated_example() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.2), gridspec_kw={"wspace": 0.06})
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    # Panel (a): Stateless Synchronous Direct-Action C2 Paradigm
    ax = axes[0]
    ax.add_patch(FancyBboxPatch((0.01, 0.02), 0.98, 0.95, boxstyle="round,pad=0.008,rounding_size=0.02",
                                facecolor="#FFF8F6", edgecolor="#DC2626", linewidth=1.35))
    ax.text(0.03, 0.928, "(a) Single-Frame Synchronous Direct-Action Baselines (Tested)",
            fontsize=9.2, fontweight="bold", color="#991B1B", va="center")
    ax.text(0.03, 0.875, "LLM planner queried on active 5 s steps with stateless single-frame prompts",
            fontsize=7.5, color="#64748B", va="center")

    _draw_box(ax, 0.035, 0.61, 0.43, 0.20, "1. Standoff Decoy Baiting",
              "Unconfirmed MALD loiter (>12 km)\ntriggers Area SAM (Cost = 400)",
              fc="#FEE2E2", ec="#DC2626", title_c="#991B1B", title_fs=8.0, body_fs=7.1)
    _draw_box(ax, 0.535, 0.61, 0.43, 0.20, "13.8% Mean Decoy Waste",
              "Direct-Action, DeepSeek (39.5% on\n12.0 s Qwen3-8B); SAMs spent early",
              fc="#FFFFFF", ec="#EF4444", title_c="#B91C1C", title_fs=7.8, body_fs=7.0)
    _arrow(ax, 0.468, 0.71, 0.532, 0.71, color="#DC2626")

    _draw_box(ax, 0.035, 0.345, 0.43, 0.20, "2. Weapon ToF Blindness",
              "Missile ToF (18 s) > 5 s cycle;\ntarget still alive -> re-fires!",
              fc="#FEF3C7", ec="#D97706", title_c="#92400E", title_fs=8.0, body_fs=7.1)
    _draw_box(ax, 0.535, 0.345, 0.43, 0.20, "Salvo Exhaustion Overkill",
              "Cloud 8v8: 14.6-14.9 FIRE orders;\npass^5 = 0.50-0.70, TEA 76.7%-77.9%",
              fc="#FFFFFF", ec="#D97706", title_c="#92400E", title_fs=8.0, body_fs=7.1)
    _arrow(ax, 0.468, 0.445, 0.532, 0.445, color="#D97706")

    _draw_box(ax, 0.035, 0.08, 0.43, 0.20, "3. Edge Loop Stall & Cold-IR",
              "8B/32B LLM > 6 s cycle budget;\ndiving cold AGM misread as decoy",
              fc="#FEE2E2", ec="#991B1B", title_c="#7F1D1D", title_fs=8.0, body_fs=7.1)
    _draw_box(ax, 0.535, 0.08, 0.43, 0.20, "70% Asset Destruction",
              "99%-100% deadline timeouts drop\nfire-control frames (HP -> 3.0)",
              fc="#FFFFFF", ec="#991B1B", title_c="#7F1D1D", title_fs=8.0, body_fs=7.1)
    _arrow(ax, 0.468, 0.18, 0.532, 0.18, color="#991B1B")

    # Panel (b): Commitment-Aware Dual-Process C2 (CDP-C2)
    ax = axes[1]
    ax.add_patch(FancyBboxPatch((0.01, 0.02), 0.98, 0.95, boxstyle="round,pad=0.008,rounding_size=0.02",
                                facecolor="#F3FAF7", edgecolor="#0B6E4F", linewidth=1.35))
    ax.text(0.03, 0.928, "(b) Commitment-Aware Dual-Process C2 (Proposed CDP-C2)",
            fontsize=9.3, fontweight="bold", color="#065F46", va="center")
    ax.text(0.03, 0.875, "On-demand System-2 synthesizes macro-policy lease; <1 ms mean latency System-1 solves over BICS",
            fontsize=7.0, color="#475569", va="center")

    _draw_box(ax, 0.035, 0.61, 0.43, 0.20, "1. Multi-Modal Belief + VoI",
              "Fuses RCS var & vertical dive rate;\ndefers loiterers to 12 km EO/IR",
              fc="#DCFCE7", ec="#0B6E4F", title_c="#065F46", title_fs=8.0, body_fs=7.1)
    _draw_box(ax, 0.535, 0.61, 0.43, 0.20, "0.0% Decoy Waste (30/30)",
              "Saves standoff SAMs & unmasks\ndiving cold-body glide munitions",
              fc="#FFFFFF", ec="#0B6E4F", title_c="#065F46", title_fs=8.0, body_fs=7.1)
    _arrow(ax, 0.468, 0.71, 0.532, 0.71, color="#0B6E4F")

    _draw_box(ax, 0.035, 0.345, 0.43, 0.20, "2. In-Flight Ledger (C_t)",
              "Tracks ToF & residual P_rem(i|C_t);\ntri-state: PENDING/CONFIRMED/MIS",
              fc="#DBEAFE", ec="#1D70B8", title_c="#1E3A8A", title_fs=8.0, body_fs=7.1)
    _draw_box(ax, 0.535, 0.345, 0.43, 0.20, "-30.5% Accepted FIRE (vs w/o M1b)",
              "8v8 Qwen3-8B: 10.7 vs 15.4 FIRE;\nlifts TEA from 48.3% to 97.8%",
              fc="#FFFFFF", ec="#1D70B8", title_c="#1E3A8A", title_fs=7.6, body_fs=7.1)
    _arrow(ax, 0.468, 0.445, 0.532, 0.445, color="#1D70B8")

    _draw_box(ax, 0.035, 0.08, 0.43, 0.20, "3. Meta-Gate & Lease Split",
              "Cuts 70% calls vs w/o M2 (68%-78%\nvs baselines); <1 ms mean latency",
              fc="#DCFCE7", ec="#0B6E4F", title_c="#065F46", title_fs=8.0, body_fs=7.1)
    _draw_box(ax, 0.535, 0.08, 0.43, 0.20, "10/10 Survival (6 s Budget)",
              "Retains default policy when 8B/32B\ncalls hit 6.0 s query timeout",
              fc="#FFFFFF", ec="#0B6E4F", title_c="#065F46", title_fs=8.0, body_fs=7.1)
    _arrow(ax, 0.468, 0.18, 0.532, 0.18, color="#0B6E4F")

    _save(fig, "fig1_motivated_example")


# =============================================================================
# Figure 2: CDP-C2 Architecture Overview (M1 - M4 Closed-Loop Pipeline)
# =============================================================================
def build_fig2_architecture() -> None:
    fig, ax = plt.subplots(figsize=(13.8, 6.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Outer grouping containers
    ax.add_patch(FancyBboxPatch((0.44, 0.58), 0.54, 0.38, boxstyle="round,pad=0.008,rounding_size=0.02",
                                facecolor="#EFF6FF", edgecolor="#93C5FD", linewidth=1.1, linestyle="--", zorder=1))
    ax.text(0.455, 0.935, "Slow Deliberative Path (On-Demand System-2, 18.9%-19.3% of 84 Barriers)",
            fontsize=8.5, fontweight="bold", color="#1E40AF")

    ax.add_patch(FancyBboxPatch((0.44, 0.20), 0.54, 0.34, boxstyle="round,pad=0.008,rounding_size=0.02",
                                facecolor="#ECFDF5", edgecolor="#6EE7B7", linewidth=1.1, linestyle="--", zorder=1))
    ax.text(0.455, 0.514, "Fast Reactive Path (Every 5 s Cycle System-1, <1 ms mean latency)",
            fontsize=8.5, fontweight="bold", color="#065F46")

    # Left: AFSIM Lockstep Environment
    _draw_box(ax, 0.015, 0.36, 0.145, 0.38, "AFSIM 2.9\nZeroMQ Lockstep",
              "5 s Barrier Sync\nFog-of-War Tracks\nShooter Magazines\nRadar EMCON State",
              fc="#F1F5F9", ec="#334155", title_c="#0F172A", title_fs=8.2, body_fs=7.2)

    # M1: BICS State
    _draw_box(ax, 0.20, 0.58, 0.20, 0.26, "M1a: Epistemic Belief (b_t)",
              "Sequential Bayesian Filter\n(P_real, P_decoy, P_arm)\nDive-Conditioned IR Fusion\n12 km EO/IR VoI Margin",
              fc="#FEFCE8", ec="#CA8A04", title_c="#854D0E", title_fs=8.0, body_fs=7.0)
    _draw_box(ax, 0.20, 0.26, 0.20, 0.26, "M1b: Commitment Ledger (C_t)",
              "Weapon ToF & Impact Window\nResidual P_rem(i | C_t)\nTri-State Attribution:\nPENDING / CONFIRMED / MIS",
              fc="#FEFCE8", ec="#CA8A04", title_c="#854D0E", title_fs=8.0, body_fs=7.0)

    # M2: Metacognitive Gate (Diamond)
    gx, gy, gw, gh = 0.465, 0.68, 0.155, 0.21
    diamond = Polygon([
        (gx, gy + gh / 2),
        (gx + gw / 2, gy + gh),
        (gx + gw, gy + gh / 2),
        (gx + gw / 2, gy),
    ], closed=True, facecolor="#F3E8FF", edgecolor="#7E22CE", linewidth=1.35, zorder=3)
    ax.add_patch(diamond)
    ax.text(gx + gw / 2, gy + gh / 2, "M2: Meta-\nCognitive Gate\n(Gamma_t)",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color="#581C87", zorder=4)

    # M3: System-2 LLM Policy Synthesizer & Safe Lease Register
    _draw_box(ax, 0.685, 0.70, 0.275, 0.20, "M3: System-2 Policy Synthesizer",
              "Cloud DeepSeek / Edge Qwen3\nSynthesizes Posture, w_cost,\ntau_decoy, tau_sat, Blink Cap\nProjected onto Safe Box Theta_safe",
              fc="#DBEAFE", ec="#1D4ED8", title_c="#1E3A8A", title_fs=8.0, body_fs=7.0)

    _draw_box(ax, 0.685, 0.595, 0.275, 0.08, "Active Macro-Policy Lease (theta_t)",
              "", fc="#E0E7FF", ec="#4338CA", title_c="#312E81", title_fs=8.0)

    # M4: System-1 Symbolic Optimizer
    _draw_box(ax, 0.48, 0.22, 0.48, 0.26, "M4: System-1 Commitment- & Belief-Aware Optimizer",
              "1. Hard Physical Envelopes (Range, Ceiling, Reload, Ammo -> 0% Reject)\n"
              "2. Shoot-Look-Shoot Guard: Suppress if P_rem(i | C_t) <= tau_sat\n"
              "3. Belief-Weighted Cost Utility & Sensor-Fires Blind-Window Lock",
              fc="#D1FAE5", ec="#059669", title_c="#065F46", title_fs=8.1, body_fs=7.1)

    # Clean non-overlapping forward arrows
    _arrow(ax, 0.16, 0.64, 0.20, 0.70, color="#334155", label="o_t", ly=0.032)
    _arrow(ax, 0.16, 0.45, 0.20, 0.40, color="#334155", label="Alive IDs", ly=-0.036)
    _arrow(ax, 0.40, 0.75, 0.465, 0.79, color="#854D0E", label="H(b_t), Surge", ly=0.036)
    _arrow(ax, 0.40, 0.46, 0.485, 0.73, color="#854D0E", rad=-0.06, label="Mismatch", lx=0.015, ly=0.072)
    _arrow(ax, 0.62, 0.785, 0.685, 0.785, color="#1D4ED8", label="Gamma_t=1", ly=0.032)
    _arrow(
        ax, 0.542, 0.68, 0.542, 0.48, color="#059669", ls="--",
        label="Gamma_t=0: 80.7%-81.1% of 84 barriers\n(-69.8% to -69.9% calls vs w/o M2;\n-77.9% to -78.3% vs Runtime Shield)",
        lx=0.052, ly=0.022, fs=6.2,
    )
    _arrow(ax, 0.822, 0.70, 0.822, 0.675, color="#4338CA")
    _arrow(ax, 0.89, 0.595, 0.89, 0.48, color="#059669", label="theta_t", lx=0.034)
    _arrow(ax, 0.40, 0.61, 0.48, 0.41, color="#059669", rad=0.05, label="b_t", lx=-0.022, ly=-0.038)
    _arrow(ax, 0.40, 0.34, 0.48, 0.34, color="#059669", label="P_rem", ly=0.028)

    # Dedicated non-overlapping orthogonal feedback channels below y=0.20
    ax.plot([0.66, 0.66, 0.30], [0.22, 0.145, 0.145], color="#0F766E", lw=1.4, zorder=4)
    _arrow(ax, 0.30, 0.145, 0.30, 0.26, color="#0F766E")
    ax.text(0.48, 0.145, "Register Accepted ToF Commitments", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color="#0F766E",
            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.95}, zorder=5)

    ax.plot([0.82, 0.82, 0.085], [0.22, 0.065, 0.065], color="#0F172A", lw=1.4, zorder=4)
    _arrow(ax, 0.085, 0.065, 0.085, 0.36, color="#0F172A")
    ax.text(0.45, 0.065, "Verified C2 Orders (submit -> advance)", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color="#0F172A",
            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.95}, zorder=5)

    _save(fig, "fig2_cdp_architecture")


# =============================================================================
# Figure 3: Main 30-Seed IADS Pareto Frontier, Cost Raincloud & LLM Call Efficiency
# =============================================================================
def build_fig3_iads_main(rows: list[dict[str, str]]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3), gridspec_kw={"wspace": 0.34})

    main_arms = [
        ("rule_only", "Rule-Only", "Rule\nOnly", PALETTE["rule"], "s"),
        ("direct_l1_deepseek", "Direct-Filter (DS)", "Direct\nFilter", PALETTE["direct_ds"], "^"),
        ("static_arbiter_deepseek", "Runtime Shield (DS)", "Runtime\nShield", PALETTE["arbiter"], "D"),
        ("cdp_full_deepseek", "CDP-C2 Full (DS)", "CDP-C2\n(DS)", PALETTE["cdp_ds"], "o"),
        ("cdp_full_qwen8b", "CDP-C2 Full (Qwen8B)", "CDP-C2\n(Qwen8B)", PALETTE["cdp_q8"], "P"),
    ]

    by_arm: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        by_arm.setdefault(r["arm"], []).append(r)

    # (a) Cost vs HP Pareto Frontier
    ax = axes[0]
    for arm_id, leg_lbl, _, col, mk in main_arms:
        sub = by_arm.get(arm_id, [])
        if not sub:
            continue
        costs = [float(x["Total_Defense_Cost"]) for x in sub]
        hps = [float(x["Asset_Final_HP"]) for x in sub]
        cm, clo, chi = _mean_ci(costs)
        hm, hlo, hhi = _mean_ci(hps)
        ax.errorbar(
            cm, hm,
            xerr=[[cm - clo], [chi - cm]],
            yerr=[[hm - hlo], [hhi - hm]],
            fmt=mk, color=col, markersize=8.2, capsize=3.5, lw=1.45, label=leg_lbl, zorder=4,
        )
    ax.set_ylim(22, 84)
    ax.set_xlabel("Total Defense Cost (lower is better)")
    ax.set_ylabel("Protected Asset Final HP (higher is better)")
    ax.set_title("(a) Asset Integrity vs. Defense Cost (S=30)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=7.4)

    # (b) Paired Seed Distribution of Total Defense Cost & Decoy Waste
    ax = axes[1]
    short_labels, cost_lists, decoy_means, cols = [], [], [], []
    for arm_id, _, tick_lbl, col, _ in main_arms:
        sub = by_arm.get(arm_id, [])
        if not sub:
            continue
        short_labels.append(tick_lbl)
        cost_lists.append([float(x["Total_Defense_Cost"]) for x in sub])
        decoy_means.append(sum(float(x["Decoy_Wasted_Cost"]) for x in sub) / len(sub))
        cols.append(col)

    positions = list(range(len(cost_lists)))
    bp = ax.boxplot(cost_lists, positions=positions, widths=0.45, patch_artist=True, showfliers=False, zorder=2)
    for patch, col in zip(bp["boxes"], cols):
        patch.set_facecolor(col)
        patch.set_alpha(0.28)
        patch.set_edgecolor(col)
        patch.set_linewidth(1.25)
    for med in bp["medians"]:
        med.set_color("#0F172A")
        med.set_linewidth(1.55)

    rng = random.Random(2026)
    for idx, (vals, col, dm) in enumerate(zip(cost_lists, cols, decoy_means)):
        xs = [idx + rng.uniform(-0.13, 0.13) for _ in vals]
        ax.scatter(xs, vals, color=col, s=14, alpha=0.68, edgecolors="none", zorder=3)
        ax.bar(idx, dm, width=0.25, color="#DC2626", alpha=0.44, zorder=1,
               label="Mean Decoy Waste Cost" if idx == 0 else None)

    ax.set_xticks(positions)
    ax.set_xticklabels(short_labels, fontsize=7.8)
    ax.set_ylabel("Expenditure Cost Units")
    ax.set_title("(b) Cost Spread & Decoy Waste (S=30)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper left", frameon=True, fontsize=7.5)

    # (c) LLM Calls per 84-Cycle Episode vs Decoy Waste %
    ax = axes[2]
    call_means, decoy_pcts, bar_names = [], [], []
    for arm_id, _, tick_lbl, _, _ in main_arms:
        sub = by_arm.get(arm_id, [])
        if not sub:
            continue
        call_means.append(sum(float(x["llm_calls"]) for x in sub) / len(sub))
        decoy_pcts.append(100.0 * sum(float(x["Decoy_Waste_Ratio"]) for x in sub) / len(sub))
        bar_names.append(tick_lbl)

    w = 0.36
    xs = list(range(len(call_means)))
    b1 = ax.bar([x - w / 2 for x in xs], call_means, width=w, color="#2B5B84", alpha=0.88, label="LLM Calls / Episode")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    b2 = ax2.bar([x + w / 2 for x in xs], decoy_pcts, width=w, color="#E11D48", alpha=0.45, hatch="//", label="Decoy Waste (%)")

    for rect, v in zip(b1, call_means):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#1E3A8A")
    for rect, v in zip(b2, decoy_pcts):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2, color="#9F1239")

    ax.set_xticks(xs)
    ax.set_xticklabels(bar_names, fontsize=7.8)
    ax.set_ylabel("Mean LLM Queries (out of 84 cycles)", color="#1E3A8A")
    ax2.set_ylabel("Decoy Waste Ratio (%)", color="#9F1239")
    ax.set_ylim(0, max(call_means + [70]) * 1.22)
    ax2.set_ylim(0, max(decoy_pcts + [55]) * 1.25)
    ax.set_title("(c) Query Sparsity & Deception Immunity")
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right", frameon=True, fontsize=7.4)

    _save(fig, "fig3_iads_pareto_and_raincloud")


# =============================================================================
# Figure 4: Single-Factor Orthogonal Ablation (S = 30 Seeds)
# =============================================================================
def build_fig4_ablation(rows: list[dict[str, str]], stats: dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 6.8), gridspec_kw={"hspace": 0.36, "wspace": 0.26})

    abl_arms = [
        ("cdp_full_deepseek", "CDP-C2\nFull", PALETTE["cdp_ds"]),
        ("cdp_wo_system2", "w/o System-2\n(M3)", PALETTE["wo_s2"]),
        ("cdp_wo_belief_deepseek", "w/o Belief\n(M1a)", PALETTE["wo_bel"]),
        ("cdp_wo_commitment_deepseek", "w/o Commit\n(M1b)", PALETTE["wo_cmt"]),
        ("cdp_wo_gate_deepseek", "w/o Gate\n(M2)", PALETTE["wo_gate"]),
    ]

    by_arm: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        by_arm.setdefault(r["arm"], []).append(r)

    p_lookup: dict[tuple[str, str], float] = {}
    for item in (stats.get("iads") or {}).get("contrasts", []):
        if item.get("arm_a") == "cdp_full_deepseek":
            p_lookup[(item["endpoint"], item["arm_b"])] = float(item.get("p_holm", 1.0))

    panels = [
        (axes[0, 0], "Asset_Final_HP", "(a) Protected Asset Final HP (higher is better)", 1.0),
        (axes[0, 1], "Total_Defense_Cost", "(b) Total Defense Cost (lower is better)", 1.0),
        (axes[1, 0], "Decoy_Waste_Ratio", "(c) Decoy Waste Ratio % (lower is better)", 100.0),
        (axes[1, 1], "llm_calls", "(d) System-2 LLM Calls / Episode (lower is better)", 1.0),
    ]

    for ax, metric, title, scale in panels:
        means, los, his, cols, names, arms_present = [], [], [], [], [], []
        for arm_id, label, col in abl_arms:
            sub = by_arm.get(arm_id, [])
            if not sub:
                continue
            vals = [float(x[metric]) * scale for x in sub]
            m, lo, hi = _mean_ci(vals)
            means.append(m)
            los.append(m - lo)
            his.append(hi - m)
            cols.append(col)
            names.append(label)
            arms_present.append(arm_id)

        xs = list(range(len(means)))
        bars = ax.bar(xs, means, yerr=[los, his], capsize=4, width=0.52, color=cols, alpha=0.87, edgecolor="#1E293B", linewidth=0.8)
        top_y = max((m + h for m, h in zip(means, his)), default=1.0)
        ax.set_ylim(0, max(top_y * 1.24, 1.0))

        for rect, m, h, arm_id in zip(bars, means, his, arms_present):
            star = ""
            if arm_id != "cdp_full_deepseek":
                pv = p_lookup.get((metric, arm_id), 1.0)
                if pv < 0.001:
                    star = " ***"
                elif pv < 0.01:
                    star = " **"
                elif pv < 0.05:
                    star = " *"
            fmt = f"{m:.1f}{star}"
            ax.text(rect.get_x() + rect.get_width() / 2, m + h + top_y * 0.025, fmt,
                    ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0F172A")

        ax.set_xticks(xs)
        ax.set_xticklabels(names, fontsize=8.2)
        ax.set_title(title)
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)

    _save(fig, "fig4_orthogonal_ablation")


# =============================================================================
# Figure 5: Microscopic Episode Trajectory on Held-Out Seed 20261201
# =============================================================================
def build_fig5_trajectory_case(seed: int = 20261201) -> None:
    events_csv = DATA_DIR / f"seed{seed}_mission_events.csv"
    trace_csv = DATA_DIR / f"seed{seed}_trajectory_trace.csv"
    ev_rows = _read_csv(events_csv) if events_csv.exists() else []
    tr_rows = _read_csv(trace_csv) if trace_csv.exists() else []

    def _cost_curve_from_events(arm_id: str) -> tuple[list[float], list[float], list[float]]:
        ts, tot, dec = [0.0], [0.0], [0.0]
        c_tot, c_dec = 0.0, 0.0
        for r in ev_rows:
            if r["arm"] != arm_id or r["event_type"] not in ("COG_FIRE", "COG_DECOY_COST"):
                continue
            t_s = float(r["sim_time_s"])
            c_tot = float(r["cumulative_cost"])
            c_dec = float(r["cumulative_decoy_cost"])
            ts.append(t_s)
            tot.append(c_tot)
            dec.append(c_dec)
        ts.append(420.0)
        tot.append(c_tot)
        dec.append(c_dec)
        return ts, tot, dec

    def _hp_curve_from_events(arm_id: str) -> tuple[list[float], list[float]]:
        hts, hps = [0.0], [100.0]
        cur_hp = 100.0
        for r in ev_rows:
            if r["arm"] != arm_id or r["event_type"] != "COG_ASSET_DAMAGE":
                continue
            t_s = float(r["sim_time_s"])
            cur_hp = float(r["asset_hp"])
            hts.append(t_s)
            hps.append(cur_hp)
        hts.append(420.0)
        hps.append(cur_hp)
        return hts, hps

    fig, axes = plt.subplots(3, 1, figsize=(11.8, 6.9), sharex=True, gridspec_kw={"hspace": 0.22, "height_ratios": [1.18, 1.05, 0.85]})

    ax = axes[0]
    for arm_id, lbl, col, ls in [
        ("rule_only", "Rule-Only Total Cost", PALETTE["rule"], "--"),
        ("direct_l1_deepseek", "Direct-Filter (DeepSeek) Total Cost", PALETTE["direct_ds"], "-."),
        ("cdp_full_qwen8b", "CDP-C2 Full (Qwen3-8B) Total Cost", PALETTE["cdp_q8"], "-"),
    ]:
        ts, tot, dec = _cost_curve_from_events(arm_id)
        ax.step(ts, tot, where="post", label=lbl, color=col, linewidth=1.8, linestyle=ls)
        if "Rule" in lbl and max(dec) > 0:
            ax.fill_between(ts, 0, dec, step="post", color="#EF4444", alpha=0.16, label="Rule-Only Decoy Waste")

    ax.set_ylabel("Cumulative Cost")
    ax.set_title(f"Microscopic Closed-Loop Trajectory on Held-Out Seed {seed} (420 s Multi-Wave Engagement)")
    ax.legend(loc="upper left", ncol=2, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.5)

    ax = axes[1]
    if tr_rows:
        c_ts = [float(c.get("sim_time_s") or 0.0) for c in tr_rows]
        in_fl = [int(c.get("in_flight_pending") or 0) for c in tr_rows]
        sub_o = [int(c.get("orders_accepted") or 0) for c in tr_rows]
        top_c = max(in_fl + sub_o + [4])
        ax.step(c_ts, in_fl, where="mid", color=PALETTE["cdp_q8"], lw=1.7, label=r"Active Pending Commitments $|\tilde{C}_t^{\mathrm{pend}}|$")
        ax.bar(c_ts, sub_o, width=3.4, color=PALETTE["cdp_ds"], alpha=0.38, label="Accepted Orders / 5 s Cycle")

        trig_ts = [float(c["sim_time_s"]) for c in tr_rows if str(c.get("llm_called")).lower() in ("true", "1")]
        trig_ys = [top_c * 1.03 for _ in trig_ts]
        ax.scatter(trig_ts, trig_ys, marker="v", s=48, color="#7E22CE", zorder=5,
                   label=f"Metacognitive System-2 Triggers (n={len(trig_ts)}/84)")
        ax.set_ylim(0, top_c * 1.34)
    ax.set_ylabel("Commitments / Orders")
    ax.legend(loc="upper left", ncol=3, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.5)

    ax = axes[2]
    for arm_id, lbl, col, ls in [
        ("rule_only", "Rule-Only Asset HP", PALETTE["rule"], "--"),
        ("direct_l1_deepseek", "Direct-Filter (DeepSeek) Asset HP", PALETTE["direct_ds"], "-."),
        ("cdp_full_qwen8b", "CDP-C2 Full (Qwen3-8B) Asset HP", PALETTE["cdp_q8"], "-"),
    ]:
        hts, hps = _hp_curve_from_events(arm_id)
        ax.step(hts, hps, where="post", label=lbl, color=col, lw=1.8, linestyle=ls)

    ax.set_ylim(-6, 110)
    ax.set_xlim(0, 420)
    ax.set_xlabel("Simulation Time t (s)")
    ax.set_ylabel("Asset HP")
    ax.legend(loc="lower left", ncol=3, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.5)

    _save(fig, "fig5_episode_trajectory_case")


# =============================================================================
# Figure 6: Multi-Platform BVR Scaling & Edge 12s/6s 8B-vs-32B Stress Test
# =============================================================================
def _cluster_bootstrap_ci(
    rows_sub: list[dict[str, str]],
    stat_fn,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap 95% CI resampling independent scenario seeds (keeping all 5 replicates per seed)."""
    if not rows_sub:
        return 0.0, 0.0, 0.0
    m = stat_fn(rows_sub)
    by_seed: dict[int, list[dict[str, str]]] = {}
    for r in rows_sub:
        by_seed.setdefault(int(r["seed"]), []).append(r)
    seed_keys = sorted(by_seed.keys())
    if len(seed_keys) < 2:
        return m, m, m
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(2000):
        sampled_seeds = rng.choices(seed_keys, k=len(seed_keys))
        sampled_rows = [row for sk in sampled_seeds for row in by_seed[sk]]
        val = stat_fn(sampled_rows)
        if val is not None:
            boots.append(val)
    if not boots:
        return m, m, m
    boots.sort()
    return m, boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))]


def build_fig6_bvr_and_edge(
    bvr_rows: list[dict[str, str]],
    qwen12_rows: list[dict[str, str]],
    edge6_rows: list[dict[str, str]],
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.35), gridspec_kw={"wspace": 0.31})

    # (a) BVR TEA (%) across 4v4, 6v6, 8v8 (95% seed-cluster bootstrap CI over S=10 seeds)
    ax = axes[0]
    scales = ["4v4", "6v6", "8v8"]
    bvr_plot_arms = [
        ("cdp_full_deepseek", "CDP-C2 (DS)", PALETTE["cdp_ds"], "o", "-"),
        ("cdp_full_qwen8b", "CDP-C2 (Qwen8B)", PALETTE["cdp_q8"], "P", "-"),
        ("command_agent_kb_deepseek", "Command-Agent+KB", PALETTE["kb_ds"], "D", "--"),
        ("direct_l1_deepseek", "Direct-Filter (DS)", PALETTE["direct_ds"], "^", "-."),
        ("cdp_wo_commitment_qwen8b", "CDP w/o Commit", PALETTE["wo_cmt"], "v", ":"),
        ("rule_only", "Rule-Only", PALETTE["rule"], "s", "--"),
    ]
    def _tea_stat(rs: list[dict[str, str]]) -> float | None:
        vs = [100.0 * float(x["TEA_pct"]) for x in rs if x.get("TEA_pct") not in ("", None)]
        return sum(vs) / len(vs) if vs else None

    for arm_id, lbl, col, mk, ls in bvr_plot_arms:
        ys, los, his, xs_ok = [], [], [], []
        for idx, sc in enumerate(scales):
            sub_rs = [r for r in bvr_rows if r["arm"] == arm_id and r["scale"] == sc]
            if sub_rs:
                m, lo, hi = _cluster_bootstrap_ci(sub_rs, _tea_stat)
                xs_ok.append(idx)
                ys.append(m)
                los.append(m - lo)
                his.append(hi - m)
        if xs_ok:
            ax.errorbar(xs_ok, ys, yerr=[los, his], fmt=mk, linestyle=ls, color=col, capsize=3, lw=1.6, markersize=6.6, label=lbl)

    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(scales)
    ax.set_xlabel("Formation Scale (UCAVs vs Targets)")
    ax.set_ylabel("All-Run Tool Exec. Acc. TEA (%)")
    ax.set_title("(a) BVR Tool Execution Accuracy")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.36), frameon=True, fontsize=7.1)

    # (b) 8v8 BVR Completed-Run Composite Score (95% seed-cluster bootstrap CI over S=10 seeds)
    ax = axes[1]
    s8_arms = [
        ("rule_only", "Rule\nOnly", PALETTE["rule"]),
        ("direct_l1_deepseek", "Direct\n(DS)", PALETTE["direct_ds"]),
        ("direct_l1_qwen8b", "Direct\n(Q8B)", PALETTE["direct_q8"]),
        ("command_agent_kb_deepseek", "Cmd+KB\n(DS)", PALETTE["kb_ds"]),
        ("cdp_wo_commitment_qwen8b", "w/o\nCommit", PALETTE["wo_cmt"]),
        ("cdp_full_deepseek", "CDP-C2\n(DS)", PALETTE["cdp_ds"]),
        ("cdp_full_qwen8b", "CDP-C2\n(Q8B)", PALETTE["cdp_q8"]),
    ]
    def _scomp_completed_stat(rs: list[dict[str, str]]) -> float | None:
        vs = [float(x["S_comp"]) for x in rs if int(x["completed"]) == 1 and x.get("S_comp") not in ("", None)]
        return sum(vs) / len(vs) if vs else None

    s_means, s_lo, s_hi, s_cols, s_lbls = [], [], [], [], []
    for arm_id, lbl, col in s8_arms:
        sub_rs = [r for r in bvr_rows if r["arm"] == arm_id and r["scale"] == "8v8"]
        if sub_rs:
            m, lo, hi = _cluster_bootstrap_ci(sub_rs, _scomp_completed_stat)
            s_means.append(m)
            s_lo.append(m - lo)
            s_hi.append(hi - m)
            s_cols.append(col)
            s_lbls.append(lbl)
    xs = list(range(len(s_means)))
    bars = ax.bar(xs, s_means, yerr=[s_lo, s_hi], capsize=3, width=0.55, color=s_cols, alpha=0.88, edgecolor="#1E293B", lw=0.7)
    for rect, m, h in zip(bars, s_means, s_hi):
        ax.text(rect.get_x() + rect.get_width() / 2, m + h + 0.08, f"{m:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(s_lbls, fontsize=7.2)
    ax.set_ylim(0, 11.1)
    ax.set_ylabel("Completed-Run Score S_completed (0-10)")
    ax.set_title("(b) 8v8 BVR Completed-Run Score")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)

    # (c) Edge Compute Transition: 12s Qwen8B -> 6s Qwen8B -> 6s Qwen32B (Direct-L1 vs CDP-C2)
    ax = axes[2]
    regimes = [
        ("Qwen3-8B\n(12 s Budget)", qwen12_rows, "direct_l1_qwen8b", "cdp_full_qwen8b"),
        ("Qwen3-8B\n(6 s Strict)", edge6_rows, "direct_l1_qwen8b", "cdp_full_qwen8b"),
        ("Qwen3-32B\n(6 s Strict)", edge6_rows, "direct_l1_qwen32b", "cdp_full_qwen32b"),
    ]
    dir_hps, dir_lo, dir_hi = [], [], []
    cdp_hps, cdp_lo, cdp_hi = [], [], []
    reg_labels = []
    for r_lbl, src, d_arm, c_arm in regimes:
        d_vals = [float(r["Asset_Final_HP"]) for r in src if r["arm"] == d_arm]
        c_vals = [float(r["Asset_Final_HP"]) for r in src if r["arm"] == c_arm]
        if d_vals and c_vals:
            dm, dlo, dhi = _mean_ci(d_vals)
            cm, clo, chi = _mean_ci(c_vals)
            dir_hps.append(dm)
            dir_lo.append(dm - dlo)
            dir_hi.append(dhi - dm)
            cdp_hps.append(cm)
            cdp_lo.append(cm - clo)
            cdp_hi.append(chi - cm)
            reg_labels.append(r_lbl)

    xs = list(range(len(reg_labels)))
    w = 0.34
    b_dir = ax.bar([x - w / 2 for x in xs], dir_hps, yerr=[dir_lo, dir_hi], capsize=3.5, width=w,
                   color=PALETTE["direct_ds"], alpha=0.88, edgecolor="#1E293B", lw=0.7, label="Direct-Action + Filter")
    b_cdp = ax.bar([x + w / 2 for x in xs], cdp_hps, yerr=[cdp_lo, cdp_hi], capsize=3.5, width=w,
                   color=PALETTE["cdp_q8"], alpha=0.90, edgecolor="#1E293B", lw=0.7, label="CDP-C2 Full (Ours)")

    for rect, m, h in zip(b_dir, dir_hps, dir_hi):
        ax.text(rect.get_x() + rect.get_width() / 2, m + h + 2.0, f"{m:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#991B1B")
    for rect, m, h in zip(b_cdp, cdp_hps, cdp_hi):
        ax.text(rect.get_x() + rect.get_width() / 2, m + h + 2.0, f"{m:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1E3A8A")

    ax.set_xticks(xs)
    ax.set_xticklabels(reg_labels, fontsize=7.8)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Mean Protected Asset Final HP")
    ax.set_title("(c) Edge Scale & Deadline Robustness (S=10)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", frameon=True, fontsize=7.5)

    _save(fig, "fig6_bvr_and_edge_budget")


# =============================================================================
# Auto-Generate LaTeX Booktabs Tables Directly from CSVs & Statistical Audit
# =============================================================================
def build_latex_tables(
    iads_rows: list[dict[str, str]],
    qwen12_rows: list[dict[str, str]],
    sens_rows: list[dict[str, str]],
    bvr_rows: list[dict[str, str]],
    edge_rows: list[dict[str, str]],
    stats: dict[str, Any],
) -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    # Table 0: Complete Weapon Kinematics, Hyperparameters, and Safe-Box Specification
    lines0 = [
        "\\begin{tabular}{llll}",
        "\\toprule",
        "Component / Tier & Parameter Symbol \\& Physical Meaning & Value / Safe-Box Interval $\\Theta_{\\mathrm{safe}}$ & Default $\\theta_0$ \\\\",
        "\\midrule",
        "\\multicolumn{4}{l}{\\textit{(A) Own-Force Weapon Kinematics \\& Envelope Specifications (M1b \\& M4; 2 Launchers per IADS Tier)}} \\\\",
        "IADS Area SAM ($\\times 2$) & $v_{\\mathrm{wpn}}, \\hat{P}_k, \\delta_{\\mathrm{fire}}, \\delta_{\\mathrm{res}}, R_{\\max}, H_{\\max}, q_{\\min}, c(u)$ & $950\\,\\text{m/s},\\; 0.65,\\; 1.0\\,\\text{s},\\; 8.0\\,\\text{s},\\; 75\\,\\text{km},\\; 20\\,\\text{km},\\; 1,\\; 400$ & -- \\\\",
        "IADS Medium SAM ($\\times 2$) & $v_{\\mathrm{wpn}}, \\hat{P}_k, \\delta_{\\mathrm{fire}}, \\delta_{\\mathrm{res}}, R_{\\max}, H_{\\max}, q_{\\min}, c(u)$ & $850\\,\\text{m/s},\\; 0.65,\\; 1.0\\,\\text{s},\\; 8.0\\,\\text{s},\\; 38\\,\\text{km},\\; 16\\,\\text{km},\\; 1,\\; 120$ & -- \\\\",
        "IADS SHORAD ($\\times 2$) & $v_{\\mathrm{wpn}}, \\hat{P}_k, \\delta_{\\mathrm{fire}}, \\delta_{\\mathrm{res}}, R_{\\max}, H_{\\max}, q_{\\min}, c(u)$ & $680\\,\\text{m/s},\\; 0.78,\\; 0.8\\,\\text{s},\\; 7.0\\,\\text{s},\\; 12\\,\\text{km},\\; 8\\,\\text{km},\\; 1,\\; 15$ & -- \\\\",
        "IADS Coyote UAV ($\\times 2$) & $v_{\\mathrm{wpn}}, \\hat{P}_k, \\delta_{\\mathrm{fire}}, \\delta_{\\mathrm{res}}, R_{\\max}, H_{\\max}, q_{\\min}, c(u)$ & $130\\,\\text{m/s},\\; 0.72,\\; 1.0\\,\\text{s},\\; 10.0\\,\\text{s},\\; 12\\,\\text{km},\\; 3\\,\\text{km},\\; 1,\\; 10$ & -- \\\\",
        "IADS C-RAM Burst ($\\times 2$) & $v_{\\mathrm{wpn}}, \\hat{P}_k, \\delta_{\\mathrm{fire}}, \\delta_{\\mathrm{res}}, R_{\\max}, H_{\\max}, q_{\\min}, c(u)$ & $1000\\,\\text{m/s},\\; 0.55,\\; 0.5\\,\\text{s},\\; 2.5\\,\\text{s},\\; 4.5\\,\\text{km},\\; 3\\,\\text{km},\\; 6,\\; 2$ & -- \\\\",
        "BVR Active AAM ($4$ in 4v4; $2$ in 6v6/8v8) & $v_{\\mathrm{wpn}}, \\hat{P}_k, \\delta_{\\mathrm{fire}}, \\delta_{\\mathrm{res}}, R_{\\max}, q_{\\min}, c(u)$ & $980\\,\\text{m/s},\\; 0.82,\\; 0.5\\,\\text{s},\\; 8.0\\,\\text{s},\\; 30\\,\\text{km},\\; 1,\\; 1$ & -- \\\\",
        "\\midrule",
        "\\multicolumn{4}{l}{\\textit{(B) Fixed BICS, Metacognitive Gate, and System-1 Utility Constants (Frozen on Dev Seeds)}} \\\\",
        "M1a Belief \\& VoI & Tempering $\\gamma$, EO/IR radius $R_{\\mathrm{eoir}}$, margin $\\tau_{\\mathrm{margin}}$ & $\\gamma = 0.92,\\; R_{\\mathrm{eoir}} = 12\\,\\text{km},\\; \\tau_{\\mathrm{margin}} = 22.0\\,\\text{s}$ & Fixed \\\\",
        "M2 Escalation Gate & $\\eta_H,\\; \\tau_{\\mathrm{urg}},\\; \\nu_{\\mathrm{surge}},\\; W_{\\max},\\; \\Delta t_{\\mathrm{gap}},\\; \\Delta t_{\\mathrm{ent}}$ & $0.68,\\; 42\\,\\text{s},\\; 2,\\; 8,\\; 2\\; (\\text{entropy gap } 3)$ & Fixed \\\\",
        "M4 Utility \\& Ranking & $V_0,\\; \\alpha,\\; \\beta,\\; \\gamma_d,\\; \\lambda_{\\mathrm{load}},\\; W_{\\min}$ & $V_0 = 380,\\; \\alpha = 7.5,\\; \\beta = 6.5,\\; \\gamma_d = 0.85,\\; \\lambda_{\\mathrm{load}} = 6.0,\\; W_{\\min} = 7.5$ & Fixed \\\\",
        "\\midrule",
        "\\multicolumn{4}{l}{\\textit{(C) System-2 Safe Macro-Policy Projection Box $\\Theta_{\\mathrm{safe}}$ and Neutral Default Lease $\\theta_0$ (M3)}} \\\\",
        "IADS Macro-Policy & $w_{\\mathrm{cost}},\\; \\tau_{\\mathrm{decoy}},\\; \\tau_{\\mathrm{eoir}},\\; \\tau_{\\mathrm{sat}},\\; \\Delta_{\\mathrm{blink}}^{\\max}$ & $[0.45, 2.50],\\; [0.35, 0.85],\\; [32, 85]\\,\\text{s},\\; [0.23, 0.42],\\; [10, 30]\\,\\text{s}^*$ & $(0.95, 0.62, 46, 0.26, 24)$ \\\\",
        "BVR Macro-Policy & $\\rho_{\\mathrm{range}},\\; \\psi_{\\max},\\; \\tau_{\\mathrm{sat}},\\; F_{\\max}$ & $[0.40, 0.95],\\; [12^\\circ, 75^\\circ],\\; [0.12, 0.45],\\; [1, M_{\\mathrm{steps}}]$ & $(0.72, 35^\\circ, 0.25, \\min(4, \\lfloor(M_{\\mathrm{steps}}+1)/2\\rfloor))$ \\\\",
        "\\bottomrule",
        "\\end{tabular}",
    ]
    (TAB_DIR / "tab0_params.tex").write_text("\n".join(lines0) + "\n", encoding="utf-8")

    # Table 1: Main 30-Seed Sealed IADS Comparison
    by_iads: dict[str, list[dict[str, str]]] = {}
    for r in iads_rows:
        by_iads.setdefault(r["arm"], []).append(r)

    t1_arms = [
        ("rule_only", "Deterministic Rule-Only", "None"),
        ("direct_l1_deepseek", "Direct-Action + Contract Filter", "DeepSeek"),
        ("static_arbiter_deepseek", "Reactive 3-Tier Runtime Shield", "DeepSeek"),
        ("cdp_full_deepseek", "\\textbf{CDP-C2 Full (Ours)}", "DeepSeek"),
        ("cdp_full_qwen8b", "\\textbf{CDP-C2 Full (Ours, Edge)}", "Qwen3-8B"),
    ]
    lines = [
        "\\begin{tabular}{llcccccc}",
        "\\toprule",
        "Architecture Arm ($S=30$ / row) & Backbone & Surv.\\ (\\%) & Asset HP $\\uparrow$ & Defense Cost $\\downarrow$ & Decoy Waste (\\%) $\\downarrow$ & Leakers $\\downarrow$ & LLM Calls $\\downarrow$ \\\\",
        "\\midrule",
    ]
    for arm_id, name, bb in t1_arms:
        sub = by_iads.get(arm_id, [])
        if not sub:
            continue
        surv = 100.0 * sum(int(x["Asset_Survived"]) for x in sub) / len(sub)
        hp_m, hp_s = _mean_sd([float(x["Asset_Final_HP"]) for x in sub])
        co_m, co_s = _mean_sd([float(x["Total_Defense_Cost"]) for x in sub])
        dw_m, dw_s = _mean_sd([100.0 * float(x["Decoy_Waste_Ratio"]) for x in sub])
        lk_m, lk_s = _mean_sd([float(x["Leaker_Count"]) for x in sub])
        cl_m, cl_s = _mean_sd([float(x["llm_calls"]) for x in sub])
        lines.append(
            f"{name} & {bb} & {surv:.1f} & ${hp_m:.1f} \\pm {hp_s:.1f}$ & "
            f"${co_m:.0f} \\pm {co_s:.0f}$ & ${dw_m:.1f} \\pm {dw_s:.1f}$ & "
            f"${lk_m:.2f} \\pm {lk_s:.2f}$ & ${cl_m:.1f} \\pm {cl_s:.1f}$ \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB_DIR / "tab1_iads_main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Table 2: Single-Factor Orthogonal Ablation (S=30 DeepSeek + S=10 Qwen3-8B + S=10 Prior Sensitivity)
    by_q12: dict[str, list[dict[str, str]]] = {}
    for r in qwen12_rows:
        by_q12.setdefault(r["arm"], []).append(r)

    by_sens: dict[str, list[dict[str, str]]] = {}
    for r in sens_rows:
        by_sens.setdefault(r["arm"], []).append(r)

    lines2 = [
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        "Orthogonal Ablation / Prior Variant & Backbone ($S$) & Surv.\\ (\\%) & Asset HP $\\uparrow$ & Defense Cost $\\downarrow$ & Decoy Waste (\\%) $\\downarrow$ & LLM Calls $\\downarrow$ \\\\",
        "\\midrule",
    ]
    for src, arm_id, name, bb in [
        (by_iads, "cdp_full_deepseek", "\\textbf{CDP-C2 Full (Neutral $\\theta_0$)}", "DeepSeek (30)"),
        (by_iads, "cdp_wo_system2", "w/o M3 System-2 (Static Neutral $\\theta_0$)", "None (30)"),
        (by_iads, "cdp_wo_belief_deepseek", "w/o M1a Sequential Epistemic Belief", "DeepSeek (30)"),
        (by_iads, "cdp_wo_commitment_deepseek", "w/o M1b In-Flight Commitment Ledger", "DeepSeek (30)"),
        (by_iads, "cdp_wo_gate_deepseek", "w/o M2 Metacognitive Gate (Every Active Cycle)", "DeepSeek (30)"),
        (by_q12, "cdp_full_qwen8b", "\\midrule \\textbf{CDP-C2 Full (Edge Cohort)}", "Qwen3-8B (10)"),
        (by_q12, "direct_l1_qwen8b", "Direct-Action + Contract Filter (Edge)", "Qwen3-8B (10)"),
        (by_q12, "cdp_wo_belief_qwen8b", "w/o M1a Sequential Epistemic Belief", "Qwen3-8B (10)"),
        (by_q12, "cdp_wo_commitment_qwen8b", "w/o M1b In-Flight Commitment Ledger", "Qwen3-8B (10)"),
        (by_q12, "cdp_wo_gate_qwen8b", "w/o M2 Metacognitive Gate (Every Active Cycle)", "Qwen3-8B (10)"),
        (by_q12, "cdp_wo_system2", "\\midrule w/o M3 System-2 (Calibrated Neutral $\\theta_0$)", "None (10)"),
        (by_sens, "cdp_wo_system2_misprior", "w/o M3 System-2 (Uncalibrated Boundary $\\theta_0^{\\mathrm{agg}}$)", "None (10)"),
        (by_sens, "cdp_full_deepseek_misprior", "\\textbf{CDP-C2 Full (Uncalibrated Boundary $\\theta_0^{\\mathrm{agg}}$)}", "DeepSeek (10)"),
    ]:
        sub = src.get(arm_id, [])
        if not sub:
            continue
        surv = 100.0 * sum(int(x["Asset_Survived"]) for x in sub) / len(sub)
        hp_m, hp_s = _mean_sd([float(x["Asset_Final_HP"]) for x in sub])
        co_m, co_s = _mean_sd([float(x["Total_Defense_Cost"]) for x in sub])
        dw_m, dw_s = _mean_sd([100.0 * float(x["Decoy_Waste_Ratio"]) for x in sub])
        cl_m, cl_s = _mean_sd([float(x["llm_calls"]) for x in sub])
        prefix = ""
        disp = name
        if name.startswith("\\midrule "):
            prefix = "\\midrule\n"
            disp = name[len("\\midrule "):]
        lines2.append(
            f"{prefix}{disp} & {bb} & {surv:.1f} & ${hp_m:.1f} \\pm {hp_s:.1f}$ & "
            f"${co_m:.0f} \\pm {co_s:.0f}$ & ${dw_m:.1f} \\pm {dw_s:.1f}$ & "
            f"${cl_m:.1f} \\pm {cl_s:.1f}$ \\\\"
        )
    lines2 += ["\\bottomrule", "\\end{tabular}"]
    (TAB_DIR / "tab2_ablation.tex").write_text("\n".join(lines2) + "\n", encoding="utf-8")

    # Table 3: Complete Multi-Scale BVR Formation Results (4v4, 6v6, and 8v8; 1,200 episodes total)
    bvr_stats = {
        (item["scale"], item["arm"]): item
        for item in (stats.get("bvr") or {}).get("bvr_summaries", [])
    }
    t3_arms = [
        ("rule_only", "Deterministic Rule-Only"),
        ("direct_l1_deepseek", "Direct-Action + Contract Filter (DeepSeek)"),
        ("direct_l1_qwen8b", "Direct-Action + Contract Filter (Qwen3-8B)"),
        ("command_agent_kb_deepseek", "Command-Agent + KB (DeepSeek)"),
        ("cdp_wo_system2", "CDP-C2 w/o System-2 (Static Policy)"),
        ("cdp_wo_commitment_qwen8b", "CDP-C2 w/o Commitment (Qwen3-8B)"),
        ("cdp_full_deepseek", "\\textbf{CDP-C2 Full (DeepSeek)}"),
        ("cdp_full_qwen8b", "\\textbf{CDP-C2 Full (Qwen3-8B)}"),
    ]
    lines3 = [
        "\\begin{tabular}{llcccccccc}",
        "\\toprule",
        "Scale & BVR Architecture ($N=50$ / row) & Compl. & $\\text{pass}@1$ & $\\text{pass}^5$ & Accepted FIRE $\\downarrow$ & All-Run TEA (\\%) $\\uparrow$ & Calls $\\downarrow$ & $S_{\\mathrm{completed}}$ $\\uparrow$ & $S_{\\mathrm{zero\\_fail}}$ $\\uparrow$ \\\\",
        "\\midrule",
    ]
    for s_idx, sc in enumerate(["4v4", "6v6", "8v8"]):
        if s_idx > 0:
            lines3.append("\\midrule")
        for a_idx, (arm_id, name) in enumerate(t3_arms):
            sub = [r for r in bvr_rows if r["arm"] == arm_id and r["scale"] == sc]
            if not sub:
                continue
            st_a = bvr_stats.get((sc, arm_id), {})
            comp_r = float(st_a.get("completion_rate", sum(int(r["completed"]) for r in sub) / len(sub)))
            p1 = float(st_a.get("pass@1", comp_r))
            p5 = st_a.get("pass^5")
            p5_str = f"{float(p5):.3f}" if p5 is not None else "--"
            fi_m, fi_s = _mean_sd([float(r["missiles_fired"]) for r in sub])
            tea_m, tea_s = _mean_sd([100.0 * float(r["TEA_pct"]) for r in sub if r.get("TEA_pct") not in ("", None)])
            cl_m, _ = _mean_sd([float(r["llm_calls"]) for r in sub])
            sc_m = float(st_a.get("S_scoreable") or 0.0)
            sz_m = float(st_a.get("S_zero_fail") or 0.0)
            sc_disp = sc if a_idx == 0 else ""
            lines3.append(
                f"{sc_disp} & {name} & {comp_r:.3f} & {p1:.3f} & {p5_str} & ${fi_m:.1f} \\pm {fi_s:.1f}$ & "
                f"${tea_m:.1f} \\pm {tea_s:.1f}$ & ${cl_m:.1f}$ & {sc_m:.2f} & {sz_m:.2f} \\\\"
            )
    lines3 += ["\\bottomrule", "\\end{tabular}"]
    (TAB_DIR / "tab3_bvr_multiscale.tex").write_text("\n".join(lines3) + "\n", encoding="utf-8")

    # Table 4: Edge Compute Budget & Scale Transition (12s vs 6s across Qwen3-8B and Qwen3-32B, S=10)
    lines4 = [
        "\\begin{tabular}{llllccccccc}",
        "\\toprule",
        "Deadline & Architecture & Local Model & CPU/GPU & Timeout (\\%) & Surv.\\ (\\%) & Asset HP $\\uparrow$ & Cost $\\downarrow$ & Decoy (\\%) & Calls & Wall (s) \\\\",
        "\\midrule",
    ]
    for b_lbl, src_rows, arm_id, arch, mdl, split_str in [
        ("12.0 s", qwen12_rows, "direct_l1_qwen8b", "Direct-Action + Filter", "Qwen3-8B", "25\\%/75\\%"),
        ("12.0 s", qwen12_rows, "cdp_full_qwen8b", "\\textbf{CDP-C2 Full (Ours)}", "Qwen3-8B", "25\\%/75\\%"),
        ("\\midrule 6.0 s", edge_rows, "direct_l1_qwen8b", "Direct-Action + Filter", "Qwen3-8B", "25\\%/75\\%"),
        ("6.0 s", edge_rows, "direct_l1_qwen32b", "Direct-Action + Filter", "Qwen3-32B", "81\\%/19\\%"),
        ("6.0 s", edge_rows, "cdp_full_qwen8b", "\\textbf{CDP-C2 Full (Ours)}", "Qwen3-8B", "25\\%/75\\%"),
        ("6.0 s", edge_rows, "cdp_full_qwen32b", "\\textbf{CDP-C2 Full (Ours)}", "Qwen3-32B", "81\\%/19\\%"),
    ]:
        sub = [r for r in src_rows if r["arm"] == arm_id]
        if not sub:
            continue
        surv = 100.0 * sum(int(r["Asset_Survived"]) for r in sub) / len(sub)
        hp_m, hp_s = _mean_sd([float(r["Asset_Final_HP"]) for r in sub])
        co_m, co_s = _mean_sd([float(r["Total_Defense_Cost"]) for r in sub])
        dw_m = 100.0 * sum(float(r["Decoy_Waste_Ratio"]) for r in sub) / len(sub)
        tot_calls = sum(float(r["llm_calls"]) for r in sub)
        tot_to = sum(float(r["llm_timeouts"]) for r in sub)
        to_pct = 100.0 * tot_to / tot_calls if tot_calls > 0 else 0.0
        cl_m = tot_calls / len(sub)
        wl_m = sum(float(r["wall_time_s"]) for r in sub) / len(sub)
        pref = ""
        disp_b = b_lbl
        if b_lbl.startswith("\\midrule "):
            pref = "\\midrule\n"
            disp_b = b_lbl[len("\\midrule "):]
        lines4.append(
            f"{pref}{disp_b} & {arch} & {mdl} & {split_str} & {to_pct:.1f} & {surv:.1f} & "
            f"${hp_m:.1f} \\pm {hp_s:.1f}$ & ${co_m:.0f} \\pm {co_s:.0f}$ & {dw_m:.1f} & {cl_m:.1f} & {wl_m:.0f} \\\\"
        )
    lines4 += ["\\bottomrule", "\\end{tabular}"]
    (TAB_DIR / "tab4_edge_budget.tex").write_text("\n".join(lines4) + "\n", encoding="utf-8")
    print("[Tables Saved] tab0_params.tex .. tab4_edge_budget.tex")


def main() -> int:
    build_fig1_motivated_example()
    build_fig2_architecture()

    iads_csv = DATA_DIR / "iads_30seed_main.csv"
    qwen12_csv = DATA_DIR / "iads_qwen8b_ablation.csv"
    sens_csv = DATA_DIR / "iads_prior_sensitivity.csv"
    bvr_csv = DATA_DIR / "bvr_lockstep_main.csv"
    edge_csv = DATA_DIR / "edge_budget_8b_vs_32b.csv"
    stats_json = DATA_DIR / "statistical_audit.json"

    stats = json.loads(stats_json.read_text(encoding="utf-8")) if stats_json.exists() else {}
    iads_rows = _read_csv(iads_csv) if iads_csv.exists() else []
    qwen12_rows = _read_csv(qwen12_csv) if qwen12_csv.exists() else []
    sens_rows = _read_csv(sens_csv) if sens_csv.exists() else []
    bvr_rows = _read_csv(bvr_csv) if bvr_csv.exists() else []
    edge_rows = _read_csv(edge_csv) if edge_csv.exists() else []

    if iads_rows:
        build_fig3_iads_main(iads_rows)
        build_fig4_ablation(iads_rows, stats)
        build_fig5_trajectory_case(20261201)
    if bvr_rows and edge_rows:
        build_fig6_bvr_and_edge(bvr_rows, qwen12_rows, edge_rows)
    if iads_rows:
        build_latex_tables(iads_rows, qwen12_rows, sens_rows, bvr_rows, edge_rows, stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
