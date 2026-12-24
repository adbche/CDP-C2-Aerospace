"""Metrics v1: DA / LBR / EE / TEA from a ReACT result.

These are working definitions for the AFSIM reproduction.  They are not a
claim to reproduce the paper's Table 3; DA still needs an explicit rubric or
human labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

from command_agent.react import ReactResult


@dataclass(frozen=True)
class MetricsResult:
    schema_version: str
    run_id: str
    da: float | None
    da_status: str
    lbr: float | None
    lbr_status: str
    ee: float | None
    ee_status: str
    tea: float | None
    tea_status: str
    composite: float | None
    decisions: int
    actions: int
    successful_actions: int
    own_losses: int
    enemy_losses: int
    notes: tuple[str, ...]
    decision_latency_s: float | None = None
    decision_latency_status: str = "NO_DECISIONS"


def _own_platform_ids(react: ReactResult) -> frozenset[str]:
    if not react.cycles:
        return frozenset()
    ids = {
        platform.platform_id
        for platform in react.cycles[0].observation.own_platforms
    }
    return frozenset(
        item for item in ids
        if not any(other != item and item.startswith(other + "_") for other in ids)
    )


def _losses(react: ReactResult, own_ids: frozenset[str]) -> tuple[int, int]:
    own = 0
    enemy = 0
    side = react.cycles[0].situation.side if react.cycles else ""
    own_prefixes = (f"{side}_", f"{side}-") if side else ()
    for cycle in react.cycles:
        for event in cycle.events:
            if event.kind != "killed":
                continue
            if event.actor_id in own_ids:
                own += 1
            elif own_prefixes and event.actor_id.startswith(own_prefixes):
                # A destroyed own weapon/missile is not an enemy platform loss.
                continue
            else:
                enemy += 1
    return own, enemy


def _effect_times(react: ReactResult, own_ids: frozenset[str]) -> list[float]:
    side = react.cycles[0].situation.side if react.cycles else ""
    times: set[float] = set()
    for cycle in react.cycles:
        for event in cycle.events:
            if event.kind == "hit":
                times.add(event.sim_time_s)
            elif event.kind == "killed":
                actor = event.actor_id
                own = actor in own_ids or (
                    bool(side) and actor.startswith((f"{side}_", f"{side}-"))
                )
                if not own:
                    times.add(event.sim_time_s)
    return sorted(times)


def _fire_starts(react: ReactResult) -> list[float]:
    starts: list[float] = []
    for cycle in react.cycles:
        fire_ids = {
            action.action_id for action in cycle.execution.actions
            if action.tool_id == "FIRE"
        }
        for receipt in cycle.receipts:
            if (receipt.accepted and receipt.action_id in fire_ids
                    and receipt.sim_time_at_send_s is not None):
                starts.append(receipt.sim_time_at_send_s)
    return sorted(starts)


def _time_to_effect(react: ReactResult) -> tuple[float | None, str]:
    own_ids = _own_platform_ids(react)
    starts = _fire_starts(react)
    effects = _effect_times(react, own_ids)
    if not effects:
        return None, "NO_EFFECT"
    durations: list[float] = []
    for effect in effects:
        candidates = [start for start in starts if start <= effect]
        if not candidates:
            continue
        durations.append(max(0.0, effect - max(candidates)))
    if not durations:
        return None, "NO_EFFECT"
    ee = sum(durations) / len(durations)
    return ee, "OK_ZERO_DELTA" if ee == 0 else "OK"


def _decision_latency(react: ReactResult) -> float | None:
    samples: list[float] = []
    for cycle in react.cycles:
        plan = next(
            (item.plan for item in cycle.decision.candidates
             if item.plan.plan_id == cycle.decision.selected_plan_id),
            None,
        )
        if plan is None:
            continue
        try:
            observed = datetime.fromisoformat(
                cycle.observation.captured_at_utc.replace("Z", "+00:00")
            )
            created = datetime.fromisoformat(
                plan.created_at_utc.replace("Z", "+00:00")
            )
        except ValueError:
            continue
        samples.append(max(0.0, (created - observed).total_seconds()))
    if not samples:
        return None
    return sum(samples) / len(samples)


def _tool_success(react: ReactResult) -> tuple[int, int, int]:
    """Count tool calls and the ones the gateway accepted.

    TEA is a property of the *call*, not of the cycle that happens to be marked
    successful: the accepted shot is usually issued one cycle before the hit
    arrives, so restricting the count to the success cycle reports 0/2 for a run
    that in fact fired once and killed once. Acceptance is taken from the gateway
    receipt, never from the agent's own narration.
    """
    actions = 0
    successful = 0
    for cycle in react.cycles:
        actions += len(cycle.execution.actions)
        successful += sum(1 for receipt in cycle.receipts if receipt.accepted)
    return actions, successful, actions


def compute_metrics(react: ReactResult,
                    da_labels: Iterable[bool] | None = None,
                    wall_clock_s: float | None = None) -> MetricsResult:
    cycles = len(react.cycles)
    own_ids = _own_platform_ids(react)
    own_losses, enemy_losses = _losses(react, own_ids)
    actions, successful_actions, _ = _tool_success(react)
    notes: list[str] = []

    labels = tuple(bool(item) for item in da_labels) if da_labels is not None else None
    if labels is None:
        da = None
        da_status = "NOT_LABELED"
        notes.append("DA requires an explicit rubric or human labels")
    else:
        if len(labels) != cycles:
            raise ValueError("DA_LABEL_COUNT_MISMATCH")
        da = sum(1 for item in labels if item) / cycles if cycles else None
        da_status = "OK" if da is not None else "NO_DECISIONS"

    if enemy_losses == 0:
        lbr = None
        lbr_status = "NO_ENEMY_LOSS"
    else:
        lbr = own_losses / enemy_losses
        lbr_status = "OK"

    ee, ee_status = _time_to_effect(react)
    if ee is None:
        ee_status = "NO_EFFECT"
    elif wall_clock_s is not None:
        successes = sum(1 for cycle in react.cycles if cycle.outcome == "success")
        ee = wall_clock_s / successes if successes else None
        ee_status = "OK" if ee is not None else "NO_EFFECT"
    elif ee_status == "OK_ZERO_DELTA":
        notes.append("EE is zero: effect at the same sim time as command")
    else:
        ee_status = "OK_SIM_TIME"

    tea = successful_actions / actions if actions else None
    tea_status = "OK" if tea is not None else "NO_ACTIONS"

    composite = None
    if None not in (da, lbr, ee, tea):
        lbr_score = 1.0 / (1.0 + lbr)
        ee_score = 1.0 / (1.0 + max(0.0, ee) / 60.0)
        composite = round(
            0.30 * da + 0.30 * lbr_score + 0.20 * ee_score + 0.20 * tea,
            4,
        )
    else:
        notes.append("composite requires DA, LBR, EE and TEA")

    if ee_status == "OK_SIM_TIME":
        notes.append("EE uses simulation seconds; wall-clock EE requires wall_clock_s")

    latency = _decision_latency(react)
    return MetricsResult(
        schema_version="metrics-v1",
        run_id=react.run_id,
        da=None if da is None else round(da, 4),
        da_status=da_status,
        lbr=None if lbr is None else round(lbr, 4),
        lbr_status=lbr_status,
        ee=None if ee is None else round(ee, 4),
        ee_status=ee_status,
        tea=None if tea is None else round(tea, 4),
        tea_status=tea_status,
        composite=composite,
        decisions=cycles,
        actions=actions,
        successful_actions=successful_actions,
        own_losses=own_losses,
        enemy_losses=enemy_losses,
        notes=tuple(notes),
        decision_latency_s=None if latency is None else round(latency, 4),
        decision_latency_status="OK" if latency is not None else "NO_DECISIONS",
    )
