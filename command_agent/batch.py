"""Batch metrics v1: aggregate DA/LBR/EE/TEA across ReACT transcripts."""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from collections import Counter


@dataclass(frozen=True)
class BatchCase:
    case_id: str
    variant: str
    status: str
    metrics: dict
    scenario: str | None
    seed: int | None
    paper_metrics: dict = field(default_factory=dict)


def _mean(values: Iterable[float | None]) -> tuple[float | None, int]:
    present = [float(value) for value in values if value is not None]
    if not present:
        return None, 0
    return round(sum(present) / len(present), 4), len(present)


def _stats(values: Iterable[float | None]) -> dict:
    present = [float(value) for value in values if value is not None]
    if not present:
        return {"n": 0, "mean": None, "std": None, "ci95": None}
    mean = sum(present) / len(present)
    std = statistics.stdev(present) if len(present) > 1 else None
    ci95 = 1.96 * std / math.sqrt(len(present)) if std is not None else None
    return {
        "n": len(present),
        "mean": round(mean, 4),
        "std": None if std is None else round(std, 4),
        "ci95": None if ci95 is None else round(ci95, 4),
    }


def compare_variants(cases: Iterable[BatchCase], baseline: str, candidate: str,
                     metric: str = "composite") -> dict:
    paper = metric == "paper_composite"
    raw_metric = "composite" if paper else metric
    if raw_metric not in {"da", "lbr", "ee", "tea", "composite"}:
        raise ValueError("BATCH_INVALID_METRIC")
    by_key: dict[tuple[str, int], dict[str, float]] = {}
    for case in cases:
        if case.seed is None:
            continue
        key = (case.scenario or "unknown", case.seed)
        source = case.paper_metrics if paper else case.metrics
        value = source.get(raw_metric)
        if value is None:
            continue
        by_key.setdefault(key, {})[case.variant] = float(value)
    differences = [
        item[candidate] - item[baseline]
        for item in by_key.values()
        if baseline in item and candidate in item
    ]
    stats = _stats(differences)
    wins = sum(1 for value in differences if value > 0)
    losses = sum(1 for value in differences if value < 0)
    ties = sum(1 for value in differences if value == 0)
    return {
        "schema_version": "comparison-v1",
        "baseline": baseline,
        "candidate": candidate,
        "metric": metric,
        "pairs": len(differences),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "mean_difference": stats["mean"],
        "std": stats["std"],
        "ci95": stats["ci95"],
    }


def dedupe_cases(cases: Iterable[BatchCase]) -> tuple[BatchCase, ...]:
    """Keep one case per (variant, scenario, seed), the last one seen."""
    latest: dict[tuple[str, str, int | None], BatchCase] = {}
    for case in cases:
        latest[(case.variant, case.scenario or "unknown", case.seed)] = case
    return tuple(latest.values())


def filter_cases(cases: Iterable[BatchCase], variants: Iterable[str] | None = None,
                 scenarios: Iterable[str] | None = None) -> tuple[BatchCase, ...]:
    variant_set = set(variants) if variants else None
    scenario_set = set(scenarios) if scenarios else None
    return tuple(
        case for case in cases
        if (variant_set is None or case.variant in variant_set)
        and (scenario_set is None or case.scenario in scenario_set)
    )


def _group_key(case: BatchCase, group_by: str) -> str:
    if group_by == "variant":
        return case.variant
    if group_by == "scenario":
        return case.scenario or "unknown"
    if group_by == "variant+scenario":
        return f"{case.variant}|{case.scenario or 'unknown'}"
    raise ValueError("BATCH_INVALID_GROUP_BY")


def aggregate(cases: Iterable[BatchCase], group_by: str = "variant") -> dict:
    if group_by not in {"variant", "scenario", "variant+scenario"}:
        raise ValueError("BATCH_INVALID_GROUP_BY")
    grouped: dict[str, list[BatchCase]] = {}
    all_cases = list(cases)
    for case in all_cases:
        key = _group_key(case, group_by)
        grouped.setdefault(key, []).append(case)

    variants = {}
    for variant, items in sorted(grouped.items()):
        successes = sum(1 for item in items if item.status == "success")
        da, da_n = _mean(item.metrics.get("da") for item in items)
        lbr, lbr_n = _mean(item.metrics.get("lbr") for item in items)
        ee, ee_n = _mean(item.metrics.get("ee") for item in items)
        tea, tea_n = _mean(item.metrics.get("tea") for item in items)
        composite, composite_n = _mean(item.metrics.get("composite") for item in items)
        paper_composite, paper_n = _mean(
            item.paper_metrics.get("composite") for item in items
        )
        variants[variant] = {
            "cases": len(items),
            "successes": successes,
            "success_rate": round(successes / len(items), 4),
            "ee_status_counts": dict(Counter(
                str(item.metrics.get("ee_status") or "MISSING")
                for item in items
            )),
            "mean_da": da,
            "mean_lbr": lbr,
            "mean_ee": ee,
            "mean_tea": tea,
            "mean_composite": composite,
            "mean_paper_composite": paper_composite,
            "paper_composite_n": paper_n,
            "da_n": da_n,
            "lbr_n": lbr_n,
            "ee_n": ee_n,
            "tea_n": tea_n,
            "composite_n": composite_n,
            "stats": {
                "da": _stats(item.metrics.get("da") for item in items),
                "lbr": _stats(item.metrics.get("lbr") for item in items),
                "ee": _stats(item.metrics.get("ee") for item in items),
                "tea": _stats(item.metrics.get("tea") for item in items),
                "composite": _stats(item.metrics.get("composite") for item in items),
                "paper_composite": _stats(
                    item.paper_metrics.get("composite") for item in items
                ),
            },
        }
    return {
        "schema_version": "batch-summary-v1",
        "group_by": group_by,
        "case_count": len(all_cases),
        "variants": variants,
        "cases": [
            {
                "case_id": case.case_id,
                "variant": case.variant,
                "status": case.status,
                "scenario": case.scenario,
                "seed": case.seed,
                "metrics": case.metrics,
            }
            for case in all_cases
        ],
    }


def load_transcript(path: str | Path) -> BatchCase:
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    metrics = data.get("metrics")
    if not isinstance(metrics, dict):
        metrics = {}
    paper_metrics = data.get("metrics_paper")
    if not isinstance(paper_metrics, dict):
        paper_metrics = {}
    variant = data.get("variant") or data.get("planner") or "unknown"
    return BatchCase(
        case_id=str(data.get("run_id") or path.parent.name or path.stem),
        variant=str(variant),
        status=str(data.get("status") or "FAILED"),
        metrics=metrics,
        scenario=data.get("scenario"),
        seed=int(data["seed"]) if data.get("seed") is not None else None,
        paper_metrics=paper_metrics,
    )


def load_transcripts(paths: Iterable[str | Path]) -> tuple[BatchCase, ...]:
    found: dict[Path, BatchCase] = {}
    for value in paths:
        path = Path(value)
        candidates = sorted(path.glob("**/transcript.json")) if path.is_dir() else [path]
        for candidate in candidates:
            if candidate.is_file():
                found[candidate.resolve()] = load_transcript(candidate)
    return tuple(found.values())
