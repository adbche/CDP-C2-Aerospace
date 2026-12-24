"""Immutable values shared by the command-agent ports and adapters."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@dataclass(frozen=True)
class Weapon:
    weapon_id: str
    remaining: int
    range_m: float
    source: str = "loadout"


@dataclass(frozen=True)
class Platform:
    platform_id: str
    kind: str
    latitude_deg: float
    longitude_deg: float
    altitude_m: float
    heading_deg: float
    speed_mps: float
    alive: bool
    status: str
    weapons: tuple[Weapon, ...]


@dataclass(frozen=True)
class Track:
    track_id: str
    classification: str
    latitude_deg: float
    longitude_deg: float
    altitude_m: float
    heading_deg: float
    speed_mps: float
    quality: float
    age_s: float
    source: str
    target_id: str = ""


@dataclass(frozen=True)
class Airport:
    airport_id: str
    latitude_deg: float
    longitude_deg: float
    status: str
    uav_ready: int


@dataclass(frozen=True)
class Event:
    event_id: str
    sim_time_s: float
    kind: str
    actor_id: str
    target_id: str | None
    detail: str


@dataclass(frozen=True)
class Freshness:
    age_s: float
    status: str


@dataclass(frozen=True)
class Observation:
    schema_version: str
    run_id: str
    observation_id: str
    revision: int
    side: str
    sim_time_s: float
    captured_at_utc: str
    source: str
    simulation_state: str
    freshness: Freshness
    own_platforms: tuple[Platform, ...]
    tracks: tuple[Track, ...]
    airports: tuple[Airport, ...]
    events: tuple[Event, ...]
    controller_id: str = ""


@dataclass(frozen=True)
class PlanStep:
    step_id: str
    skill: str
    track_id: str | None
    parameters: dict


@dataclass(frozen=True)
class Plan:
    schema_version: str
    plan_id: str
    observation_id: str
    intent: str
    steps: tuple[PlanStep, ...]
    knowledge_refs: tuple[str, ...]
    rationale_summary: str
    created_at_utc: str


@dataclass(frozen=True)
class Action:
    schema_version: str
    action_id: str
    run_id: str
    plan_id: str
    step_id: str
    observation_id: str
    approval_ref: str | None
    created_at_utc: str
    tool_id: str
    arguments: dict


@dataclass(frozen=True)
class Receipt:
    schema_version: str
    action_id: str
    accepted: bool
    send_status: str
    effect_status: str
    reason: str
    revision: int
    sim_time_at_send_s: float
    sim_time_at_result_s: float | None
    evidence_refs: tuple[str, ...]
    duplicate: bool


def to_dict(value) -> dict:
    return asdict(value)


def target_domain_from_classification(classification: str | None) -> str:
    text = (classification or "").lower()
    if any(token in text for token in ("ground", "surface", "land", "building")):
        return "ground"
    return "air"


def weapon_suitable_for_classification(
    weapon_id: str, classification: str | None = None
) -> bool:
    """Whether ``weapon_id`` matches the target domain implied by ``classification``."""
    wid = (weapon_id or "").lower()
    air = any(token in wid for token in ("aam", "mrm", "sam", "air", "missile", "gun", "cram", "shorad", "coyote"))
    ground = any(token in wid for token in ("bomb", "gps", "agm", "ground", "gbu"))
    if target_domain_from_classification(classification) == "ground":
        return ground or not air
    return air or not ground


def platform_kind_is_movable(kind: str | None) -> bool:
    text = (kind or "").upper()
    return not any(token in text for token in ("RADAR", "SENSOR", "FACILITY", "SITE"))

