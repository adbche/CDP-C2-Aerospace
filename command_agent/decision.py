"""Decision-agent v1: deterministic three-candidate planning from a situation.

This is the decision layer's first, non-LLM baseline.  It consumes only
``situation-v1`` and emits a ``decision-v1`` result containing three candidate
``plan-v1`` plans and the selected plan.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import inf
from typing import Iterable

from command_agent import geo
from command_agent.domain import Plan, PlanStep, utc_now, weapon_suitable_for_classification
from command_agent.perception import MAX_THREATS, OwnPlatformAssessment, Situation, TrackAssessment


MAX_STEPS = 3
ENGAGE_SKILLS = frozenset({"engage", "intercept"})
# An intercept step closes the distance instead of firing.
CLOSING_CREDIT = 0.6


@dataclass(frozen=True)
class CandidatePlan:
    name: str
    plan: Plan
    score: float
    explanation: str


@dataclass(frozen=True)
class DecisionResult:
    schema_version: str
    run_id: str
    observation_id: str
    situation_source: str
    selected_plan_id: str
    candidates: tuple[CandidatePlan, ...]


def _platform_track_distance(
    platform: OwnPlatformAssessment, track: TrackAssessment
) -> float | None:
    if platform.latitude_deg is not None and platform.longitude_deg is not None:
        return geo.distance_m(
            platform.latitude_deg,
            platform.longitude_deg,
            track.latitude_deg,
            track.longitude_deg,
        )
    return track.threat.range_m


def _off_boresight_deg(
    platform: OwnPlatformAssessment, track: TrackAssessment
) -> float:
    if (
        platform.latitude_deg is None
        or platform.longitude_deg is None
        or platform.heading_deg is None
    ):
        return 0.0
    bearing = geo.bearing_deg(
        platform.latitude_deg,
        platform.longitude_deg,
        track.latitude_deg,
        track.longitude_deg,
    )
    diff = abs((bearing - platform.heading_deg + 180.0) % 360.0 - 180.0)
    return diff


def _engage_options(situation: Situation, track: TrackAssessment) -> list[tuple[str, str, float]]:
    options: list[tuple[str, str, float]] = []
    for platform in situation.own_platforms:
        if not platform.mission_capable:
            continue
        dist = _platform_track_distance(platform, track)
        remaining = dist if dist is not None else inf
        off_angle = _off_boresight_deg(platform, track)
        for weapon in platform.weapons:
            if weapon.remaining <= 0:
                continue
            if not weapon_suitable_for_classification(weapon.weapon_id, track.classification):
                continue
            if remaining <= weapon.range_m:
                # High-speed Mach-5 BVR missiles (R_min ~ 10 km at 30g) achieve highest Pk
                # when launched from >= 13 km standoff and small off-boresight angles.
                standoff_bonus = 0.0
                if weapon.range_m >= 30_000.0:
                    if remaining >= 13_500.0:
                        standoff_bonus += 25_000.0
                    elif remaining < 10_000.0 and off_angle > 12.0:
                        standoff_bonus -= 20_000.0
                    standoff_bonus -= off_angle * 150.0
                options.append((platform.platform_id, weapon.weapon_id,
                                (weapon.range_m - remaining) + standoff_bonus))
    options.sort(key=lambda item: (-item[2], item[0], item[1]))
    return options


def _closing_options(situation: Situation, track: TrackAssessment) -> list[tuple[str, str, float]]:
    """Platforms that could engage the track after closing the distance.

    ``_engage_options`` only lists platforms already inside weapon range, so an
    out-of-range track used to leave the aggressive candidate with nothing to do
    (it fell back to HOLD) while the conservative candidate offered RETURN. Closing
    the gap is the missing option between the two: it keeps the engagement alive
    without firing outside the envelope.
    """
    options: list[tuple[str, str, float]] = []
    for platform in situation.own_platforms:
        if not platform.mission_capable:
            continue
        remaining = _platform_track_distance(platform, track)
        if remaining is None:
            continue
        for weapon in platform.weapons:
            if weapon.remaining <= 0:
                continue
            if not weapon_suitable_for_classification(weapon.weapon_id, track.classification):
                continue
            if remaining > weapon.range_m:
                options.append((
                    platform.platform_id, weapon.weapon_id,
                    remaining - weapon.range_m,
                ))
    # Smallest deficit first: that platform reaches firing range soonest.
    options.sort(key=lambda item: (item[2], item[0], item[1]))
    return options


def _plan(situation: Situation, name: str, intent: str,
          steps: tuple[PlanStep, ...], rationale: str) -> Plan:
    return Plan(
        schema_version="plan-v1",
        plan_id=f"plan-{situation.observation_id}-{name}",
        observation_id=situation.observation_id,
        intent=intent,
        steps=steps,
        knowledge_refs=(),
        rationale_summary=rationale,
        created_at_utc=utc_now(),
    )


def _hold(situation: Situation, name: str, rationale: str) -> Plan:
    return _plan(
        situation,
        name,
        "hold",
        (PlanStep("step-1", "hold", None, {}),),
        rationale,
    )


def _return(situation: Situation, name: str) -> Plan:
    airport = next((item for item in situation.airports if item.status == "open"), None)
    if airport is None:
        return _hold(situation, name, "no usable airport; hold")
    platform = next((item for item in situation.own_platforms if item.mission_capable), None)
    if platform is None:
        return _hold(situation, name, "no mission-capable platform; hold")
    return _plan(
        situation,
        name,
        "return_to_base",
        (PlanStep("step-1", "return_to_base", None,
                  {"platform_id": platform.platform_id}),),
        f"return {platform.platform_id} to an open airport",
    )


def excluded_targets(memory: dict | None) -> frozenset[str]:
    """Targets already destroyed in a successful cycle, from SharedMemory.summary()."""
    if not memory:
        return frozenset()
    excluded: set[str] = set()
    for record in memory.get("recent_records", []):
        if record.get("outcome") != "success":
            continue
        for target_id in record.get("target_ids", []):
            if target_id:
                excluded.add(str(target_id))
    return frozenset(excluded)


def apply_memory(situation: Situation, memory: dict | None) -> Situation:
    excluded = excluded_targets(memory)
    if not excluded:
        return situation
    tracks = tuple(item for item in situation.tracks if item.track_id not in excluded)
    threats = tuple(item.threat for item in tracks[:MAX_THREATS])
    return replace(situation, tracks=tracks, threats=threats)


def _aggressive(situation: Situation, max_steps: int = MAX_STEPS) -> CandidatePlan:
    limit = max(1, int(max_steps))
    steps: list[PlanStep] = []
    for track in situation.tracks:
        if len(steps) >= limit:
            break
        used = {step.parameters.get("platform_id") for step in steps}
        options = [
            item for item in _engage_options(situation, track)
            if item[0] not in used
        ]
        if options:
            platform_id, _, _ = options[0]
            steps.append(PlanStep(
                f"step-{len(steps) + 1}",
                "engage",
                track.track_id,
                {"platform_id": platform_id},
            ))
            continue
        closing = [
            item for item in _closing_options(situation, track)
            if item[0] not in used
        ]
        if closing:
            platform_id, _, _ = closing[0]
            steps.append(PlanStep(
                f"step-{len(steps) + 1}",
                "intercept",
                track.track_id,
                {"platform_id": platform_id},
            ))
    if not steps:
        return CandidatePlan("aggressive", _hold(situation, "aggressive", "no target to engage or close"),
                             0.0, "no engage option")
    plan = _plan(
        situation,
        "aggressive",
        "engage",
        tuple(steps),
        f"engage {len(steps)} highest-threat target(s) with available AAMs",
    )
    return CandidatePlan("aggressive", plan, 0.0, "maximum threat reduction")


def _balanced(situation: Situation) -> CandidatePlan:
    track = next(
        (item for item in situation.tracks
         if item.threat.level in {"high", "medium"}),
        None,
    )
    if track is None:
        return CandidatePlan("balanced", _hold(situation, "balanced", "no high/medium threat"),
                             0.0, "hold until a threat appears")
    options = _engage_options(situation, track)
    if options:
        platform_id, _, _ = options[0]
        plan = _plan(
            situation,
            "balanced",
            "engage",
            (PlanStep("step-1", "engage", track.track_id,
                      {"platform_id": platform_id}),),
            f"engage the highest-priority {track.threat.level} threat",
        )
        return CandidatePlan("balanced", plan, 0.0, "one high-value engagement")
    platform = next((item for item in situation.own_platforms if item.mission_capable), None)
    if platform is None:
        return CandidatePlan("balanced", _hold(situation, "balanced", "no mission-capable platform"),
                             0.0, "hold")
    plan = _plan(
        situation,
        "balanced",
        "intercept",
        (PlanStep("step-1", "intercept", track.track_id,
                  {"platform_id": platform.platform_id}),),
        "close to weapon range before committing",
    )
    return CandidatePlan("balanced", plan, 0.0, "preserve ammo while closing")


def _conservative(situation: Situation) -> CandidatePlan:
    """One commit at a time, but never idle or leave with a live target.

    The DA rubric marks both RETURN_WITH_ENGAGEABLE_TARGET and
    HOLD_WITH_ENGAGEABLE_TARGET as wrong decisions, so "conservative" has to mean
    *one* engagement (or one closing leg), not inaction: an aircraft that holds or
    flies home while a target sits inside its envelope is making a bad call no
    matter which label the plan carries.
    """
    for level in ("high", "medium", "low"):
        track = next(
            (item for item in situation.tracks if item.threat.level == level),
            None,
        )
        if track is None:
            continue
        options = _engage_options(situation, track)
        if not options:
            continue
        platform_id, _, _ = options[0]
        plan = _plan(
            situation,
            "conservative",
            "engage",
            (PlanStep("step-1", "engage", track.track_id,
                      {"platform_id": platform_id}),),
            f"single engagement against the nearest {level} threat in range",
        )
        return CandidatePlan("conservative", plan, 0.0, "limited commit")
    closing = sorted(
        (
            (item, _closing_options(situation, item))
            for item in situation.tracks
        ),
        key=lambda pair: pair[1][0][2] if pair[1] else inf,
    )
    for track, options in closing:
        if not options:
            continue
        platform_id, _, _ = options[0]
        plan = _plan(
            situation,
            "conservative",
            "intercept",
            (PlanStep("step-1", "intercept", track.track_id,
                      {"platform_id": platform_id}),),
            "close to weapon range on the nearest threat",
        )
        return CandidatePlan("conservative", plan, 0.0, "close before committing")
    return CandidatePlan("conservative", _return(situation, "conservative"),
                         0.0, "return: nothing to engage or close")


def _suitable_total_ammo(situation: Situation) -> int:
    if not situation.tracks:
        return sum(
            weapon.remaining
            for platform in situation.own_platforms
            for weapon in platform.weapons
            if weapon_suitable_for_classification(weapon.weapon_id, "air")
        ) or sum(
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


def score_candidate(
    situation: Situation,
    candidate: CandidatePlan,
    *,
    max_steps: int = MAX_STEPS,
) -> float:
    limit = max(1, int(max_steps))
    engaged = [
        step for step in candidate.plan.steps if step.skill in ENGAGE_SKILLS
    ]
    threat_ids = {step.track_id for step in engaged}
    # A closing step is progress, not a kill: weight it below an actual engage so
    # an in-range shot always outranks closing to a different target.
    credit = sum(
        1.0 if step.skill == "engage" else CLOSING_CREDIT for step in engaged
    )
    value = sum(
        item.threat.score for item in situation.tracks
        if item.track_id in threat_ids
    )
    value = value * (credit / len(engaged)) if engaged else 0.0
    coverage = min(limit, len(engaged)) / limit
    total_ammo = _suitable_total_ammo(situation)
    used = len([step for step in engaged if step.skill == "engage"])
    ammo_penalty = (used / total_ammo) if total_ammo else 0.0
    risk = {
        "aggressive": 0.15,
        "balanced": 0.08,
        "conservative": 0.03,
    }.get(candidate.name, 0.02)
    if candidate.plan.intent == "hold":
        risk = 0.02
    elif candidate.plan.intent == "return_to_base":
        risk = 0.03
    score = 0.65 * value + 0.15 * coverage - 0.15 * ammo_penalty - risk
    return round(max(-1.0, min(1.0, score)), 4)


def _hit_id(hit: object) -> str:
    if isinstance(hit, dict):
        return str(hit.get("id", ""))
    return str(getattr(hit, "id", ""))


def knowledge_penalties(situation: Situation,
                        knowledge_hits: Iterable[object] | None = None) -> dict[str, float]:
    """Interpretable score adjustments derived from retrieved knowledge IDs."""
    if knowledge_hits is None:
        return {}
    ids = {_hit_id(item) for item in knowledge_hits}
    penalties: dict[str, float] = {}
    fallback = any(
        track.location_source == "fallback" for track in situation.tracks
    )
    if "kb-track-uncertainty" in ids and fallback:
        penalties["aggressive"] = penalties.get("aggressive", 0.0) + 0.20
        penalties["balanced"] = penalties.get("balanced", 0.0) + 0.10
    total_ammo = _suitable_total_ammo(situation)
    if "kb-ammo-reserve" in ids and total_ammo <= 2:
        penalties["aggressive"] = penalties.get("aggressive", 0.0) + 0.15
        penalties["balanced"] = penalties.get("balanced", 0.0) + 0.05
    return penalties


def decide(
    situation: Situation,
    memory: dict | None = None,
    knowledge_hits: Iterable[object] | None = None,
    *,
    max_steps: int = MAX_STEPS,
) -> DecisionResult:
    """Produce three deterministic candidates and select the highest score."""
    situation = apply_memory(situation, memory)
    candidates = [
        _aggressive(situation, max_steps=max_steps),
        _balanced(situation),
        _conservative(situation),
    ]
    penalties = knowledge_penalties(situation, knowledge_hits)
    scored = tuple(
        CandidatePlan(
            item.name,
            item.plan,
            round(
                score_candidate(situation, item, max_steps=max_steps)
                - penalties.get(item.name, 0.0),
                4,
            ),
            item.explanation,
        )
        for item in candidates
    )
    selected = max(scored, key=lambda item: item.score)
    return DecisionResult(
        schema_version="decision-v1",
        run_id=situation.run_id,
        observation_id=situation.observation_id,
        situation_source=situation.source,
        selected_plan_id=selected.plan.plan_id,
        candidates=scored,
    )


def decide_stagnation_remedy(
    situation: Situation,
    memory: dict | None = None,
    knowledge_hits: Iterable[object] | None = None,
    *,
    max_steps: int = MAX_STEPS,
) -> DecisionResult:
    """L3 stagnation takeover remedy: commit in-range shooters and converge idle ones.

    Standard ``decide()`` penalizes multi-step ``aggressive`` plans via ``ammo_penalty``
    and ``risk=0.15``, often selecting a single-platform ``balanced``/``conservative``
    plan that leaves remaining UAVs drifting out of range. Under L3 stagnation, all
    capable armed platforms up to ``max_steps`` are actively assigned either an
    in-envelope ``engage`` or a closing ``intercept`` leg.
    """
    situation = apply_memory(situation, memory)
    limit = max(1, int(max_steps))
    steps: list[PlanStep] = []
    used_platforms: set[str] = set()

    # Pass 1: assign one shooter per in-range threat in priority order.
    for track in situation.tracks:
        if len(steps) >= limit:
            break
        options = [
            item for item in _engage_options(situation, track)
            if item[0] not in used_platforms
        ]
        if options:
            platform_id, _, _ = options[0]
            used_platforms.add(platform_id)
            steps.append(PlanStep(
                f"step-{len(steps) + 1}",
                "engage",
                track.track_id,
                {"platform_id": platform_id},
            ))

    # Pass 2: converge remaining capable armed platforms onto out-of-range threats.
    if situation.tracks and len(steps) < limit:
        capable_left = [
            p.platform_id
            for p in situation.own_platforms
            if p.mission_capable and p.platform_id not in used_platforms
        ]
        for idx, platform_id in enumerate(capable_left):
            if len(steps) >= limit:
                break
            # Pick the threat that this platform can close onto soonest, or highest threat.
            best_track = None
            best_deficit = inf
            for track in situation.tracks:
                for cand_pid, _, deficit in _closing_options(situation, track):
                    if cand_pid == platform_id and deficit < best_deficit:
                        best_deficit = deficit
                        best_track = track
            if best_track is None:
                best_track = situation.tracks[idx % len(situation.tracks)]
            used_platforms.add(platform_id)
            steps.append(PlanStep(
                f"step-{len(steps) + 1}",
                "intercept",
                best_track.track_id,
                {"platform_id": platform_id},
            ))

    if not steps:
        return decide(situation, memory=None, knowledge_hits=knowledge_hits, max_steps=limit)

    intent = "engage" if any(s.skill == "engage" for s in steps) else "intercept"
    remedy_plan = _plan(
        situation,
        "aggressive",
        intent,
        tuple(steps),
        f"L3 stagnation remedy: {len(steps)} coordinated engage/intercept step(s)",
    )
    remedy_cand = CandidatePlan(
        "aggressive",
        remedy_plan,
        score_candidate(situation, CandidatePlan("aggressive", remedy_plan, 0.0, ""), max_steps=limit),
        "L3 coordinated closing and engagement",
    )
    bal = _balanced(situation)
    cons = _conservative(situation)
    scored = (
        remedy_cand,
        CandidatePlan("balanced", bal.plan, score_candidate(situation, bal, max_steps=limit), bal.explanation),
        CandidatePlan("conservative", cons.plan, score_candidate(situation, cons, max_steps=limit), cons.explanation),
    )
    return DecisionResult(
        schema_version="decision-v1",
        run_id=situation.run_id,
        observation_id=situation.observation_id,
        situation_source=situation.source,
        selected_plan_id=remedy_cand.plan.plan_id,
        candidates=scored,
    )
