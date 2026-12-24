"""Dual-denominator summary of a matrix of transcripts (paper-caliber tables).

Why this exists
---------------
``batch.aggregate`` answers "what is the mean of each column", which is exactly
the question that produced the pilot paradox: three of the 25 model runs have no
composite at all, so a column-wise mean silently compares a 4-run mean against a
5-run mean and reports the 4-run group as better. The paper needs the denominators
visible, the failed runs scored both ways, and the takeovers attributed by tier.

This module turns a directory of transcripts into rows that carry:

* ``success_count``/``total_runs`` and ``SR (%)``;
* ``pass^1``/``pass^3``/``pass^5`` (蟿-bench's unbiased all-k-successes metric);
* ``S_survivor`` (valid-denominator mean and std) next to ``S_zero_fail``
  (unfinished missions scored 0.0, divided by all runs);
* auxiliary battle outcomes ``own_loss_rate`` and ``enemy_clear_rate``, because
  ``LBR`` is 0 in every pilot run and therefore cannot separate anything;
* takeover attribution: ``run_takeover_rate``, ``cycle_takeover_rate`` split into
  ``L1``/``L2``/``L3``, and ``salvage_rate``.

Usage::

    python -m command_agent.paper_summary --cases runs/arbiter-v2 \\
        --output docs/afsim-arbiter-v2.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

from command_agent.metrics_paper import (
    dual_composite,
    pass_at_curve,
    pass_at_k,
    pass_curve,
    pass_hat_k,
    takeover_rates,
)
from command_agent.run_metadata import scale_from_scenario

ROOT = Path(__file__).resolve().parents[1]

FIELDS = (
    "scale",
    "arm",
    "arbiter_mode",
    "n",
    "success_count",
    "sr_percent",
    "pass_1",
    "pass_3",
    "pass_5",
    "pass_at_1",
    "pass_at_3",
    "pass_at_5",
    "seed_pass_hat_1",
    "seed_pass_hat_3",
    "seed_pass_hat_5",
    "seed_pass_at_1",
    "seed_pass_at_3",
    "seed_pass_at_5",
    "da_percent",
    "lbr",
    "ee_s",
    "tea_percent",
    "S_survivor_mean",
    "S_survivor_std",
    "S_valid_n",
    "S_total_n",
    "S_zero_fail_mean",
    "S_zero_fail_std",
    "own_loss_rate",
    "enemy_clear_rate",
    "n_takeover_runs",
    "n_runs_measurable",
    "run_takeover_rate",
    "cycle_takeover_rate",
    "L1_rate",
    "L2_rate",
    "L3_rate",
    "salvage_n",
    "salvage_rate",
    "cycles_total",
)


def _mean(values: Iterable[float | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    if not present:
        return None
    return round(sum(present) / len(present), 4)


def _run_record(data: dict, path: Path) -> dict[str, Any]:
    """Everything the summary needs from one transcript, including legacy ones."""
    metadata = data.get("run_metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    log = data.get("cycles_log")
    log = log if isinstance(log, list) else []
    metrics = data.get("metrics") if isinstance(data.get("metrics"), dict) else {}
    paper = (
        data.get("metrics_paper")
        if isinstance(data.get("metrics_paper"), dict) else {}
    )
    scenario = data.get("scenario") or ""
    status = str(data.get("status") or "").lower()

    triggers = {
        "L1_syntax_contract": 0,
        "L2_time_budget": 0,
        "L3_tactical_stagnation": 0,
    }
    taken_cycles = 0
    for idx, entry in enumerate(log):
        if not isinstance(entry, dict) or not entry.get("arbiter_triggered"):
            continue
        # Post-cycle L1-XIO / L3 detections set arbiter_action="schedule_next_replan"
        # on cycle t and execute the actual rule_replan on cycle t+1. Count that
        # intervention once (on t+1) when t+1 exists so cycle rates are never doubled.
        if (
            entry.get("arbiter_action") == "schedule_next_replan"
            and idx + 1 < len(log)
            and isinstance(log[idx + 1], dict)
            and log[idx + 1].get("arbiter_triggered")
        ):
            continue
        taken_cycles += 1
        tier = entry.get("arbiter_tier")
        if tier in triggers:
            triggers[tier] += 1

    own_platforms = None
    if log:
        summary = log[0].get("obs_summary") if isinstance(log[0], dict) else None
        if isinstance(summary, dict):
            own_platforms = summary.get("own_platforms_total")
    # Legacy transcripts have no cycle log, and the first observation was never
    # persisted, so their own-loss denominator stays unknown instead of guessed.

    own_losses = metrics.get("own_losses")
    enemy_losses = metrics.get("enemy_losses")
    target_count = data.get("target_count")
    cycles = (
        len(log)
        or len(data.get("da_labels") or [])
        or int(data.get("cycles") or 0)
    )
    return {
        "path": str(path),
        "arm": data.get("variant") or data.get("planner") or "unknown",
        "arbiter_mode": metadata.get("arbiter_mode") or "",
        "scale": metadata.get("scale") or scale_from_scenario(scenario),
        "seed": data.get("seed"),
        "replicate_idx": metadata.get("replicate_idx") or 1,
        "status": status,
        "success": status == "success",
        "cycles": int(cycles),
        "taken_cycles": taken_cycles,
        "triggers": triggers,
        # Without a cycle log the arbiter's behaviour is unknown, not zero.
        "takeover_measurable": bool(log),
        "composite": paper.get("composite"),
        "da_percent": paper.get("da_percent"),
        "lbr": paper.get("lbr"),
        "ee_s": paper.get("ee_s"),
        "tea_percent": paper.get("tea_percent"),
        "own_losses": own_losses,
        "enemy_losses": enemy_losses,
        "own_platforms": own_platforms,
        "target_count": target_count,
        "llm_model_resolved": metadata.get("llm_model_resolved") or "",
    }


def load_runs(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for value in paths:
        path = Path(value)
        candidates = (
            sorted(path.glob("**/transcript.json")) if path.is_dir() else [path]
        )
        for candidate in candidates:
            if not candidate.is_file():
                continue
            data = json.loads(candidate.read_text(encoding="utf-8"))
            runs.append(_run_record(data, candidate))
    return runs


def _rate(numerator: float, denominator: float) -> float | None:
    if not denominator:
        return None
    return round(numerator / denominator, 4)


def _seed_pass_metrics(
    items: Sequence[dict], ks: Sequence[int] = (1, 3, 5)
) -> dict[str, float | None]:
    """Compute same-seed replicate ``pass^k`` and ``pass@k``, averaged across seeds."""
    by_seed: dict[Any, list[bool]] = {}
    for item in items:
        by_seed.setdefault(item.get("seed"), []).append(bool(item["success"]))
    out: dict[str, float | None] = {}
    for k in ks:
        hats = [
            val
            for outcomes in by_seed.values()
            if (val := pass_hat_k(sum(1 for x in outcomes if x), len(outcomes), k)) is not None
        ]
        ats = [
            val
            for outcomes in by_seed.values()
            if (val := pass_at_k(sum(1 for x in outcomes if x), len(outcomes), k)) is not None
        ]
        out[f"seed_pass_hat_{k}"] = round(sum(hats) / len(hats), 6) if hats else None
        out[f"seed_pass_at_{k}"] = round(sum(ats) / len(ats), 6) if ats else None
    return out


def summarize(
    runs: Sequence[dict],
    *,
    group_keys: Sequence[str] = ("scale", "arm", "arbiter_mode"),
) -> list[dict[str, Any]]:
    grouped: dict[tuple, list[dict]] = {}
    for run in runs:
        key = tuple(str(run.get(name) or "") for name in group_keys)
        grouped.setdefault(key, []).append(run)

    rows: list[dict[str, Any]] = []
    for key in sorted(grouped):
        items = grouped[key]
        row: dict[str, Any] = dict(zip(group_keys, key))
        successes = [bool(item["success"]) for item in items]
        success_count = sum(1 for value in successes if value)
        composites = [item["composite"] for item in items]
        row.update({
            "n": len(items),
            "success_count": success_count,
            "sr_percent": round(100.0 * success_count / len(items), 2),
        })
        row.update(pass_curve(success_count, len(items)))
        row.update(pass_at_curve(success_count, len(items)))
        row.update(_seed_pass_metrics(items))
        row.update({
            "da_percent": _mean(item["da_percent"] for item in items),
            "lbr": _mean(item["lbr"] for item in items),
            "ee_s": _mean(item["ee_s"] for item in items),
            "tea_percent": _mean(item["tea_percent"] for item in items),
        })
        row.update(dual_composite(composites, [bool(item["success"]) for item in items]))
        row.update({
            "own_loss_rate": _mean(
                _rate(item["own_losses"], item["own_platforms"])
                for item in items
            ),
            "enemy_clear_rate": _mean(
                _rate(item["enemy_losses"], item["target_count"])
                for item in items
            ),
        })
        row.update(takeover_rates(items))
        rows.append(row)
    return rows


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None or value == "":
        return "N/A"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_table(rows: Sequence[dict[str, Any]]) -> str:
    """Two markdown tables: outcomes with both denominators, then attribution."""
    header = (
        "| scale | arm | mode | n | SR % | pass^1 | pass^3 | pass^5 | DA% | LBR "
        "| EE s | TEA% | S_survivor (n/N) | S_zero_fail | own_loss | enemy_clear |\n"
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|\n"
    )
    lines = [header]
    for row in rows:
        lines.append(
            "| {scale} | {arm} | {mode} | {n} | {sr} | {p1} | {p3} | {p5} "
            "| {da} | {lbr} | {ee} | {tea} | {surv} ({vn}/{tn}) | {zero} "
            "| {own} | {clear} |\n".format(
                scale=_fmt(row.get("scale")),
                arm=_fmt(row.get("arm")),
                mode=_fmt(row.get("arbiter_mode")),
                n=_fmt(row.get("n")),
                sr=_fmt(row.get("sr_percent"), 1),
                p1=_fmt(row.get("pass_1")),
                p3=_fmt(row.get("pass_3")),
                p5=_fmt(row.get("pass_5")),
                da=_fmt(row.get("da_percent")),
                lbr=_fmt(row.get("lbr")),
                ee=_fmt(row.get("ee_s")),
                tea=_fmt(row.get("tea_percent")),
                surv=_fmt(row.get("S_survivor_mean")),
                vn=_fmt(row.get("S_valid_n")),
                tn=_fmt(row.get("S_total_n")),
                zero=_fmt(row.get("S_zero_fail_mean")),
                own=_fmt(row.get("own_loss_rate")),
                clear=_fmt(row.get("enemy_clear_rate")),
            )
        )
    attribution = (
        "\n| scale | arm | mode | runs taken (measurable) | run_takeover "
        "| cycle_takeover | L1 | L2 | L3 | salvage (n) |\n"
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|\n"
    )
    lines.append(attribution)
    for row in rows:
        measurable = row.get("n_runs_measurable")
        lines.append(
            "| {scale} | {arm} | {mode} | {taken}/{meas} | {run_rate} | {cycle_rate} "
            "| {l1} | {l2} | {l3} | {salv} ({sn}) |\n".format(
                scale=_fmt(row.get("scale")),
                arm=_fmt(row.get("arm")),
                mode=_fmt(row.get("arbiter_mode")),
                taken=_fmt(row.get("n_takeover_runs")),
                meas=_fmt(measurable),
                run_rate=_fmt(row.get("run_takeover_rate")),
                cycle_rate=_fmt(row.get("cycle_takeover_rate")),
                l1=_fmt(row.get("L1_rate")),
                l2=_fmt(row.get("L2_rate")),
                l3=_fmt(row.get("L3_rate")),
                salv=_fmt(row.get("salvage_rate")),
                sn=_fmt(row.get("salvage_n")),
            )
        )
    return "".join(lines)


def write_csv(rows: Sequence[dict[str, Any]], output: str | Path) -> None:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in FIELDS})


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="Summarise a transcript matrix with dual denominators.",
    )
    parser.add_argument("--cases", nargs="+", required=True,
                        help="directories or transcript.json files")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--group-by", default="scale,arm,arbiter_mode",
        help="comma-separated grouping keys (scale, arm, arbiter_mode)",
    )
    args = parser.parse_args(argv)
    group_keys = tuple(
        item.strip() for item in args.group_by.split(",") if item.strip()
    )
    runs = load_runs(args.cases)
    rows = summarize(runs, group_keys=group_keys)
    print(render_table(rows))
    if args.output:
        write_csv(rows, args.output)
        print(f"\nwritten: {args.output} ({len(rows)} groups, {len(runs)} runs)")
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
