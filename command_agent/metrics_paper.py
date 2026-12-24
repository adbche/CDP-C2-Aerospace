"""Paper-caliber metrics v1.

This module preserves the existing ``metrics-v1`` working definition and adds
the paper's equations (12)-(16) on the same ReACT result.

Boundary policy:
- S_LBR = clamp(10 - 5 * LBR, 0, 10)
- S_EE  = clamp(10 - EE / 15, 0, 10)

The paper's formula gives S_EE = 9 at EE = 15 s; it is not rescaled to 10.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import comb
from statistics import stdev
from typing import Iterable, Sequence

from command_agent.metrics import compute_metrics
from command_agent.react import ReactResult


def _clamp_score(value: float) -> float:
    return round(max(0.0, min(10.0, value)), 4)


def paper_scores(
    *,
    da_percent: float | None,
    lbr: float | None,
    ee_s: float | None,
    tea_percent: float | None,
) -> dict[str, float | None]:
    """The four normalized scores and their weighted composite.

    Split out of :func:`compute_paper_metrics` so an archived run can be
    re-scored from its stored raw metrics alone: that is what the pilot-matrix
    reproduction check does, and it must not need a live ReACT result.
    """
    s_da = None if da_percent is None else round(da_percent / 10.0, 4)
    s_tea = None if tea_percent is None else round(tea_percent / 10.0, 4)
    s_lbr = None if lbr is None else _clamp_score(10.0 - lbr * 5.0)
    s_ee = None if ee_s is None else _clamp_score(10.0 - ee_s / 15.0)
    composite = None
    if None not in (s_da, s_lbr, s_ee, s_tea):
        composite = round(
            0.3 * s_da + 0.3 * s_lbr + 0.2 * s_ee + 0.2 * s_tea,
            4,
        )
    return {
        "s_da": s_da,
        "s_lbr": s_lbr,
        "s_ee": s_ee,
        "s_tea": s_tea,
        "composite": composite,
    }


@dataclass(frozen=True)
class PaperMetricsResult:
    schema_version: str
    run_id: str
    formula_version: str
    da_percent: float | None
    lbr: float | None
    ee_s: float | None
    tea_percent: float | None
    s_da: float | None
    s_lbr: float | None
    s_ee: float | None
    s_tea: float | None
    composite: float | None
    status: str
    notes: tuple[str, ...]

    def to_dict(self) -> dict:
        return asdict(self)


def _mean_std(values: Iterable[float]) -> tuple[float | None, float | None]:
    present = [float(value) for value in values]
    if not present:
        return None, None
    mean = sum(present) / len(present)
    deviation = stdev(present) if len(present) > 1 else None
    return round(mean, 4), None if deviation is None else round(deviation, 4)


def pass_hat_k(successes: int, total: int, k: int) -> float | None:
    """Unbiased ``pass^k`` of τ-bench: C(c, k) / C(N, k).

    The question it answers is "would a user who repeats this task k times see k
    successes?" — not "what is the success rate". ``None`` means the group is too
    small for that k (N < k), ``0.0`` means it is big enough and impossible.
    """
    if k < 1:
        raise ValueError("INVALID_K")
    if total < 1 or total < k:
        return None
    if successes < k:
        return 0.0
    return round(comb(successes, k) / comb(total, k), 6)


def pass_at_k(successes: int, total: int, k: int) -> float | None:
    """Unbiased ``pass@k`` (Chen et al., Codex): 1 - C(N - c, k) / C(N, k).

    Probability that *at least one* of k independent trials succeeds. Complements
    ``pass^k`` (all k succeed): raw stochastic LLMs often score high ``pass@k``
    while collapsing on ``pass^k``.
    """
    if k < 1:
        raise ValueError("INVALID_K")
    if total < 1 or total < k:
        return None
    failures = total - successes
    if failures < k:
        return 1.0
    return round(1.0 - (comb(failures, k) / comb(total, k)), 6)


def pass_curve(successes: int, total: int,
               ks: Sequence[int] = (1, 3, 5)) -> dict[str, float | None]:
    """CSV-safe keys (``pass_1``) for the quantity written ``pass^k`` in a paper."""
    return {f"pass_{k}": pass_hat_k(successes, total, k) for k in ks}


def pass_at_curve(successes: int, total: int,
                  ks: Sequence[int] = (1, 3, 5)) -> dict[str, float | None]:
    """CSV-safe keys (``pass_at_1``) for unbiased ``pass@k``."""
    return {f"pass_at_{k}": pass_at_k(successes, total, k) for k in ks}


def dual_composite(
    composites: Sequence[float | None],
    successes: Sequence[bool],
) -> dict[str, float | int | None]:
    """Both composite-score conventions, with their denominators spelled out.

    ``S_survivor`` only averages runs whose four components all exist; ``S_zero_fail``
    scores every unfinished mission 0.0 and divides by *all* runs. Reporting one
    number without the other is how a 4/5 group ends up looking better than a
    5/5 group, so both travel together.
    """
    if len(composites) != len(successes):
        raise ValueError("DUAL_COMPOSITE_LENGTH_MISMATCH")
    total = len(composites)
    valid = [float(value) for value in composites if value is not None]
    zero_fail = [
        float(value) if (value is not None and bool(ok)) else 0.0
        for value, ok in zip(composites, successes)
    ]
    survivor_mean, survivor_std = _mean_std(valid)
    zero_mean, zero_std = _mean_std(zero_fail)
    return {
        "S_valid_n": len(valid),
        "S_total_n": total,
        "S_survivor_mean": survivor_mean,
        "S_survivor_std": survivor_std,
        "S_zero_fail_mean": zero_mean,
        "S_zero_fail_std": zero_std,
    }


def takeover_rates(runs: Sequence[dict]) -> dict[str, float | int | None]:
    """Transparent takeover attribution.

    Every rate names its denominator: runs for ``run_takeover_rate``, cycles for
    ``cycle_takeover_rate`` and the tier rates, and *taken-over runs* for
    ``salvage_rate``. A salvage rate computed over all runs would answer a
    different question ("how often does an intervention coincide with success").

    A run whose transcript has no cycle log cannot say whether the arbiter acted.
    Those runs are excluded from every rate (and reported as
    ``n_runs_measurable``), because counting them as "no takeover" would turn a
    missing measurement into a zero — which is exactly how the pilot batch would
    have looked like a batch without interventions.
    """
    measurable = [
        run for run in runs if run.get("takeover_measurable", True)
    ]
    total_runs = len(measurable)
    total_cycles = 0
    taken_cycles = 0
    taken_runs = 0
    salvaged = 0
    per_tier = {
        "L1_syntax_contract": 0,
        "L2_time_budget": 0,
        "L3_tactical_stagnation": 0,
    }
    for run in measurable:
        cycles = int(run.get("cycles") or 0)
        total_cycles += cycles
        taken = int(run.get("taken_cycles") or 0)
        taken_cycles += taken
        if taken > 0:
            taken_runs += 1
            if str(run.get("status") or "").lower() == "success":
                salvaged += 1
        for tier, count in (run.get("triggers") or {}).items():
            if tier in per_tier:
                per_tier[tier] += int(count)

    def rate(numerator: float, denominator: float) -> float | None:
        if denominator <= 0:
            return None
        return round(numerator / denominator, 4)

    return {
        "n_runs": total_runs,
        "n_runs_measurable": total_runs,
        "n_runs_total": len(runs),
        "n_takeover_runs": taken_runs,
        "cycles_total": total_cycles,
        "cycles_taken": taken_cycles,
        "run_takeover_rate": rate(taken_runs, total_runs),
        "cycle_takeover_rate": rate(taken_cycles, total_cycles),
        "L1_rate": rate(per_tier["L1_syntax_contract"], total_cycles),
        "L2_rate": rate(per_tier["L2_time_budget"], total_cycles),
        "L3_rate": rate(per_tier["L3_tactical_stagnation"], total_cycles),
        "L1_cycles": per_tier["L1_syntax_contract"],
        "L2_cycles": per_tier["L2_time_budget"],
        "L3_cycles": per_tier["L3_tactical_stagnation"],
        "salvage_n": taken_runs,
        "salvage_rate": rate(salvaged, taken_runs),
    }


def compute_paper_metrics(
    react: ReactResult,
    da_labels: Iterable[bool] | None = None,
    wall_clock_s: float | None = None,
) -> PaperMetricsResult:
    raw = compute_metrics(react, da_labels=da_labels, wall_clock_s=wall_clock_s)
    notes: list[str] = [
        "DA and TEA are converted from fractions to percent before eq. (12)/(15).",
        "LBR/EE scores use explicit clamp[0,10]; no EE rescaling at 15 s.",
    ]
    da_percent = None if raw.da is None else raw.da * 100.0
    tea_percent = None if raw.tea is None else raw.tea * 100.0
    scores = paper_scores(
        da_percent=da_percent,
        lbr=raw.lbr,
        ee_s=raw.ee,
        tea_percent=tea_percent,
    )
    if scores["composite"] is None:
        notes.append("paper composite requires DA, LBR, EE and TEA")
    status = "OK" if scores["composite"] is not None else "INCOMPLETE"
    return PaperMetricsResult(
        schema_version="metrics-paper-v1",
        run_id=react.run_id,
        formula_version="paper-eq-12-16-v1",
        da_percent=None if da_percent is None else round(da_percent, 4),
        lbr=None if raw.lbr is None else round(raw.lbr, 4),
        ee_s=None if raw.ee is None else round(raw.ee, 4),
        tea_percent=None if tea_percent is None else round(tea_percent, 4),
        s_da=scores["s_da"],
        s_lbr=scores["s_lbr"],
        s_ee=scores["s_ee"],
        s_tea=scores["s_tea"],
        composite=scores["composite"],
        status=status,
        notes=tuple(notes),
    )
