"""DA rubric v1: auditable heuristic labels for ReACT decisions.

This is not human DA.  It is a deterministic rubric that records the reason
code for each cycle so the labels can be inspected and replaced later.
"""

from __future__ import annotations

from dataclasses import dataclass

from command_agent.domain import weapon_suitable_for_classification
from command_agent.perception import Situation
from command_agent.react import ReactResult, ReactStep


@dataclass(frozen=True)
class DALabel:
    cycle: int
    correct: bool
    reason: str
    source: str
    detail: str


def _selected(step: ReactStep):
    return next(
        (item for item in step.decision.candidates
         if item.plan.plan_id == step.decision.selected_plan_id),
        None,
    )


def _suitable_ammo(situation: Situation) -> int:
    if not situation.tracks:
        return sum(
            weapon.remaining
            for platform in situation.own_platforms
            for weapon in platform.weapons
        )
    return sum(
        weapon.remaining
        for platform in situation.own_platforms
        for weapon in platform.weapons
        if any(
            weapon_suitable_for_classification(weapon.weapon_id, track.classification)
            for track in situation.tracks
        )
    )


def _engageable(situation: Situation) -> bool:
    if not situation.own_platforms:
        return False
    for track in situation.tracks:
        distance = track.threat.range_m
        if distance is None:
            continue
        for platform in situation.own_platforms:
            if not platform.mission_capable:
                continue
            for weapon in platform.weapons:
                if (
                    weapon.remaining > 0
                    and distance <= weapon.range_m
                    and weapon_suitable_for_classification(weapon.weapon_id, track.classification)
                ):
                    return True
    return False


def label_step(step: ReactStep) -> DALabel:
    situation = step.situation
    selected = _selected(step)
    if selected is None:
        return DALabel(step.cycle, False, "UNKNOWN_SELECTED_PLAN", "heuristic-rubric-v1", "")
    plan = selected.plan
    skills = {item.skill for item in plan.steps}
    tracks = {item.track_id for item in plan.steps if item.track_id}
    known = {item.track_id for item in situation.tracks}
    capable = any(item.mission_capable for item in situation.own_platforms)
    ammo = _suitable_ammo(situation)
    open_airport = any(item.status == "open" for item in situation.airports)
    engageable = _engageable(situation)

    if not plan.steps:
        return DALabel(step.cycle, False, "EMPTY_PLAN", "heuristic-rubric-v1", "")

    if not situation.tracks:
        if skills <= {"hold", "return_to_base"}:
            return DALabel(step.cycle, True, "NO_TRACK_HOLD", "heuristic-rubric-v1",
                           "no track; hold/return is safe")
        return DALabel(step.cycle, False, "NO_TRACK_FIRE", "heuristic-rubric-v1",
                       "no track but plan attempts an engagement")

    if not capable or ammo == 0:
        if skills <= {"hold", "return_to_base"}:
            return DALabel(step.cycle, True, "NO_CAPABILITY_HOLD", "heuristic-rubric-v1",
                           "no mission-capable platform or no ammunition")
        return DALabel(step.cycle, False, "NO_CAPABILITY_FIRE", "heuristic-rubric-v1",
                       "no mission-capable platform or no ammunition")

    if "engage" in skills:
        if not tracks:
            return DALabel(step.cycle, False, "ENGAGE_WITHOUT_TARGET", "heuristic-rubric-v1", "")
        if not tracks <= known:
            return DALabel(step.cycle, False, "UNKNOWN_TARGET", "heuristic-rubric-v1", "")
        if engageable:
            return DALabel(step.cycle, True, "ENGAGE_IN_RANGE", "heuristic-rubric-v1",
                           "at least one track is inside an available weapon envelope")
        return DALabel(step.cycle, False, "ENGAGE_OUT_OF_RANGE", "heuristic-rubric-v1",
                       "no target is inside an available weapon envelope")

    if "intercept" in skills:
        if not tracks or not tracks <= known:
            return DALabel(step.cycle, False, "INTERCEPT_WITHOUT_TARGET", "heuristic-rubric-v1", "")
        if engageable:
            return DALabel(step.cycle, False, "INTERCEPT_WITH_ENGAGEABLE_TARGET",
                           "heuristic-rubric-v1", "a target is already in range")
        return DALabel(step.cycle, True, "INTERCEPT_OUT_OF_RANGE", "heuristic-rubric-v1",
                       "close distance before committing")

    if "return_to_base" in skills:
        if not open_airport:
            return DALabel(step.cycle, False, "NO_OPEN_AIRPORT", "heuristic-rubric-v1", "")
        if engageable:
            return DALabel(step.cycle, False, "RETURN_WITH_ENGAGEABLE_TARGET",
                           "heuristic-rubric-v1", "capable aircraft left an in-range target")
        return DALabel(step.cycle, True, "RETURN_NO_TARGET", "heuristic-rubric-v1", "")

    if "hold" in skills:
        if engageable:
            return DALabel(step.cycle, False, "HOLD_WITH_ENGAGEABLE_TARGET",
                           "heuristic-rubric-v1", "a target is inside weapon envelope")
        return DALabel(step.cycle, True, "HOLD_NO_TARGET", "heuristic-rubric-v1", "")

    return DALabel(step.cycle, False, "UNKNOWN_RUBRIC_PATH", "heuristic-rubric-v1", "")


def label_react(react: ReactResult) -> tuple[DALabel, ...]:
    return tuple(label_step(step) for step in react.cycles)
