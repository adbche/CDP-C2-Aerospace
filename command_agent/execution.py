"""Execution v1: convert the selected decision plan into whitelisted actions.

This layer does not call AFSIM.  It only maps ``decision-v1`` + ``situation-v1``
+ the current observation into ``action-v1`` values for the gateway.
"""

from __future__ import annotations

from dataclasses import dataclass

from command_agent import geo
from command_agent.decision import CandidatePlan, DecisionResult
from command_agent.domain import (
    Action,
    Observation,
    PlanStep,
    Platform,
    Track,
    Weapon,
    utc_now,
)
from command_agent.perception import Situation


SKILLS = frozenset({"intercept", "engage", "return_to_base", "hold", "move_to"})


@dataclass(frozen=True)
class ExecutionResult:
    plan_id: str
    actions: tuple[Action, ...]


def _selected(decision: DecisionResult) -> CandidatePlan:
    match = next(
        (item for item in decision.candidates
         if item.plan.plan_id == decision.selected_plan_id),
        None,
    )
    if match is None:
        raise ValueError("UNKNOWN_SELECTED_PLAN")
    return match


def _movable(platform: Platform) -> bool:
    kind = (platform.kind or "").upper()
    return not any(token in kind for token in ("RADAR", "SENSOR", "FACILITY", "SITE"))


def _target_domain(track: Track) -> str:
    classification = (track.classification or "").lower()
    if any(token in classification for token in ("ground", "surface", "land", "building")):
        return "ground"
    return "air"


def _weapon_suitable(weapon: Weapon, track: Track) -> bool:
    weapon_id = weapon.weapon_id.lower()
    air = any(token in weapon_id for token in ("aam", "mrm", "sam", "air", "missile"))
    ground = any(token in weapon_id for token in ("bomb", "gps", "agm", "ground", "gbu"))
    if _target_domain(track) == "ground":
        return ground or not air
    return air or not ground


def _weapon_priority(weapon: Weapon, track: Track) -> tuple[int, int, str]:
    weapon_id = weapon.weapon_id.lower()
    air = any(token in weapon_id for token in ("aam", "mrm", "sam", "air", "missile"))
    ground = any(token in weapon_id for token in ("bomb", "gps", "agm", "ground", "gbu"))
    if _target_domain(track) == "air":
        domain = 0 if air else (2 if ground else 1)
    else:
        domain = 0 if ground else (2 if air else 1)
    return domain, -weapon.remaining, weapon.weapon_id


def _platform(observation: Observation, platform_id: str | None, *,
              skill: str = "hold", track: Track | None = None,
              reserved: dict[tuple[str, str], int] | None = None,
              strict_platform: bool = False) -> Platform:
    reserved = reserved or {}
    alive = [
        item for item in observation.own_platforms
        if item.alive and item.status != "destroyed"
    ]
    if not alive:
        raise ValueError("NO_AVAILABLE_PLATFORM")
    if platform_id is not None:
        platform = next(
            (item for item in alive if item.platform_id == platform_id), None
        )
        if platform is None:
            raise ValueError("UNKNOWN_PLATFORM")
        if skill in {"intercept", "return_to_base", "move_to"} and not _movable(platform):
            if strict_platform:
                raise ValueError("PLATFORM_NOT_MOVABLE")
            alternatives = [item for item in alive if _movable(item)]
            if alternatives:
                return alternatives[0]
            raise ValueError("PLATFORM_NOT_MOVABLE")
        if skill == "engage" and track is not None and not strict_platform:
            if platform_id is not None and any(
                item_platform == platform.platform_id for item_platform, _ in reserved
            ):
                alternatives = [
                    item for item in alive
                    if item.platform_id != platform.platform_id
                    and not any(key[0] == item.platform_id for key in reserved)
                    and any(
                        weapon.remaining > reserved.get((item.platform_id, weapon.weapon_id), 0)
                        and weapon.range_m >= geo.distance_m(
                            item.latitude_deg, item.longitude_deg,
                            track.latitude_deg, track.longitude_deg,
                        )
                        and _weapon_suitable(weapon, track)
                        for weapon in item.weapons
                    )
                ]
                if alternatives:
                    return alternatives[0]
            has_weapon = any(
                weapon.remaining > reserved.get((platform.platform_id, weapon.weapon_id), 0)
                and _weapon_suitable(weapon, track)
                for weapon in platform.weapons
            )
            if not has_weapon:
                alternatives = [
                    item for item in alive
                    if any(
                        weapon.remaining > reserved.get((item.platform_id, weapon.weapon_id), 0)
                        and _weapon_suitable(weapon, track)
                        for weapon in item.weapons
                    )
                ]
                if alternatives:
                    return alternatives[0]
        return platform
    if skill == "engage" and track is not None:
        candidates = [
            item for item in alive
            if any(
                weapon.remaining > reserved.get((item.platform_id, weapon.weapon_id), 0)
                and _weapon_suitable(weapon, track)
                for weapon in item.weapons
            )
        ]
    elif skill in {"intercept", "return_to_base", "move_to"}:
        candidates = [item for item in alive if _movable(item)]
    else:
        candidates = alive
    if not candidates:
        raise ValueError("NO_AVAILABLE_PLATFORM")
    return candidates[0]


def _track(observation: Observation, track_id: str | None) -> Track:
    if track_id is None:
        raise ValueError("MISSING_TRACK")
    track = next((item for item in observation.tracks if item.track_id == track_id), None)
    if track is None:
        raise ValueError("UNKNOWN_TRACK")
    return track


def _local_track(observation: Observation, platform: Platform,
                 track: Track) -> Track:
    """Prefer a track owned by the firing platform for the same target."""
    if not track.target_id:
        return track
    prefix = platform.platform_id + ":"
    return next(
        (
            item for item in observation.tracks
            if item.track_id.startswith(prefix)
            and item.target_id == track.target_id
        ),
        track,
    )


def _weapon(platform: Platform, track: Track, weapon_id: str | None,
            *, salvo: int = 1,
            reserved: dict[tuple[str, str], int] | None = None) -> Weapon:
    if salvo < 1:
        raise ValueError("INVALID_SALVO")
    reserved = reserved or {}
    if not platform.weapons:
        raise ValueError("UNKNOWN_WEAPON")
    distance = geo.distance_m(
        platform.latitude_deg, platform.longitude_deg,
        track.latitude_deg, track.longitude_deg,
    )
    def available(weapon: Weapon) -> int:
        return weapon.remaining - reserved.get(
            (platform.platform_id, weapon.weapon_id), 0
        )

    candidates = [
        weapon for weapon in platform.weapons
        if available(weapon) >= salvo
        and weapon.range_m >= distance
        and _weapon_suitable(weapon, track)
    ]
    if weapon_id is not None:
        requested = next(
            (weapon for weapon in platform.weapons
             if weapon.weapon_id == weapon_id),
            None,
        )
        if requested is None:
            raise ValueError("UNKNOWN_WEAPON")
        if available(requested) < salvo:
            raise ValueError("INSUFFICIENT_AMMUNITION")
        if not _weapon_suitable(requested, track):
            raise ValueError("NO_SUITABLE_WEAPON")
        if requested.range_m < distance:
            raise ValueError("OUT_OF_RANGE")
        return requested
    if not candidates:
        in_range = [
            weapon for weapon in platform.weapons
            if weapon.range_m >= distance
        ]
        if in_range:
            if any(
                available(weapon) > 0 and _weapon_suitable(weapon, track)
                for weapon in in_range
            ):
                raise ValueError("INSUFFICIENT_AMMUNITION")
            if any(available(weapon) > 0 for weapon in in_range):
                raise ValueError("NO_SUITABLE_WEAPON")
            raise ValueError("INSUFFICIENT_AMMUNITION")
        raise ValueError("OUT_OF_RANGE")
    return sorted(candidates, key=lambda item: _weapon_priority(item, track))[0]


def _intercept_point(platform: Platform, track: Track,
                     cruise_speed_mps: float) -> tuple[float, float, float]:
    distance = geo.distance_m(
        platform.latitude_deg, platform.longitude_deg,
        track.latitude_deg, track.longitude_deg,
    )
    time_s = distance / max(cruise_speed_mps, 1.0)
    east, north = geo.velocity_east_north(track.heading_deg, track.speed_mps)
    latitude, longitude = geo.offset_m(
        track.latitude_deg, track.longitude_deg,
        east * time_s, north * time_s,
    )
    return latitude, longitude, track.altitude_m


def _arguments(step: PlanStep, observation: Observation,
               cruise_speed_mps: float,
               reserved: dict[tuple[str, str], int],
               *,
               strict_platform: bool = False) -> tuple[str, dict]:
    parameters = step.parameters

    if step.skill == "hold":
        platform = _platform(
            observation, parameters.get("platform_id"), skill="hold",
            strict_platform=strict_platform,
        )
        return "HOLD", {"platform_id": platform.platform_id}

    if step.skill == "return_to_base":
        platform = _platform(
            observation, parameters.get("platform_id"), skill="return_to_base",
            strict_platform=strict_platform,
        )
        airport_id = parameters.get("airport_id")
        open_airports = [
            item for item in observation.airports if item.status == "open"
        ]
        if airport_id is not None:
            airport = next(
                (item for item in open_airports if item.airport_id == airport_id),
                None,
            )
        else:
            airport = open_airports[0] if open_airports else None
        if airport is None:
            raise ValueError("UNKNOWN_AIRPORT")
        return "RTB", {
            "platform_id": platform.platform_id,
            "airport_id": airport.airport_id,
        }

    if step.skill == "move_to":
        platform = _platform(
            observation, parameters.get("platform_id"), skill="move_to",
            strict_platform=strict_platform,
        )
        latitude = float(parameters["latitude_deg"])
        longitude = float(parameters["longitude_deg"])
        altitude = float(parameters.get("altitude_m", platform.altitude_m))
        speed = float(parameters.get("speed_mps", cruise_speed_mps))
        if not -90.0 <= latitude <= 90.0 or not -180.0 <= longitude <= 180.0:
            raise ValueError("INVALID_COORDINATE")
        if speed <= 0:
            raise ValueError("INVALID_SPEED")
        return "MOVE_TO", {
            "platform_id": platform.platform_id,
            "latitude_deg": latitude,
            "longitude_deg": longitude,
            "altitude_m": altitude,
            "speed_mps": speed,
        }

    track = _track(observation, step.track_id)
    platform = _platform(
        observation, parameters.get("platform_id"), skill=step.skill,
        track=track, reserved=reserved, strict_platform=strict_platform,
    )
    track = _local_track(observation, platform, track)

    if step.skill == "intercept":
        latitude, longitude, altitude = _intercept_point(
            platform, track, cruise_speed_mps
        )
        return "MOVE_TO", {
            "platform_id": platform.platform_id,
            "latitude_deg": latitude,
            "longitude_deg": longitude,
            "altitude_m": altitude,
            "speed_mps": cruise_speed_mps,
        }

    if step.skill == "engage":
        salvo = int(parameters.get("salvo", 1))
        weapon = _weapon(
            platform, track, parameters.get("weapon_id"),
            salvo=salvo, reserved=reserved,
        )
        if salvo < 1:
            raise ValueError("INVALID_SALVO")
        key = (platform.platform_id, weapon.weapon_id)
        reserved[key] = reserved.get(key, 0) + salvo
        return "FIRE", {
            "platform_id": platform.platform_id,
            "weapon_id": weapon.weapon_id,
            "track_id": track.track_id,
            "salvo": salvo,
        }

    raise ValueError(f"UNKNOWN_SKILL:{step.skill}")


def execute_decision(decision: DecisionResult, situation: Situation,
                     observation: Observation,
                     cruise_speed_mps: float = 250.0,
                     *,
                     max_steps: int = 3,
                     strict_platform: bool = False) -> ExecutionResult:
    """Map the selected plan to actions, validating identity and resources.

    When ``strict_platform`` is True (used for the unguarded ``raw_llm`` arm),
    silent platform reallocation and empty-magazine HOLD rewriting are disabled
    so invalid model platform assignments are faithfully exposed rather than
    masked by hidden symbolic fallbacks.
    """
    if decision.schema_version != "decision-v1":
        raise ValueError("UNSUPPORTED_DECISION_SCHEMA")
    if decision.observation_id != observation.observation_id:
        raise ValueError("STALE_DECISION")
    if situation.observation_id != observation.observation_id:
        raise ValueError("STALE_SITUATION")

    selected = _selected(decision)
    plan = selected.plan
    if plan.observation_id != observation.observation_id:
        raise ValueError("STALE_PLAN")
    if not plan.steps or len(plan.steps) > max(1, int(max_steps)):
        raise ValueError("INVALID_STEP_COUNT")

    actions: list[Action] = []
    reserved: dict[tuple[str, str], int] = {}
    engaged_targets: set[str] = set()
    for step in plan.steps:
        if step.skill not in SKILLS:
            raise ValueError(f"UNKNOWN_SKILL:{step.skill}")
        if step.skill == "engage" and step.track_id in engaged_targets:
            platform = _platform(
                observation, step.parameters.get("platform_id"), skill="hold",
                strict_platform=strict_platform,
            )
            tool_id, arguments = "HOLD", {"platform_id": platform.platform_id}
        else:
            try:
                tool_id, arguments = _arguments(
                    step, observation, cruise_speed_mps, reserved,
                    strict_platform=strict_platform,
                )
            except ValueError as exc:
                if (
                    not strict_platform
                    and step.skill == "engage"
                    and str(exc) in {
                        "INSUFFICIENT_AMMUNITION", "NO_SUITABLE_WEAPON",
                        "OUT_OF_RANGE",
                    }
                ):
                    platform = _platform(
                        observation, step.parameters.get("platform_id"), skill="hold"
                    )
                    tool_id, arguments = "HOLD", {"platform_id": platform.platform_id}
                else:
                    raise
        if tool_id == "FIRE" and step.track_id is not None:
            engaged_targets.add(step.track_id)
        actions.append(
            Action(
                schema_version="action-v1",
                action_id=f"{plan.plan_id}-{step.step_id}",
                run_id=observation.run_id,
                plan_id=plan.plan_id,
                step_id=step.step_id,
                observation_id=observation.observation_id,
                approval_ref=None,
                created_at_utc=utc_now(),
                tool_id=tool_id,
                arguments=arguments,
            )
        )
    return ExecutionResult(plan.plan_id, tuple(actions))
