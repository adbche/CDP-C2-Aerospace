"""Perception v1: turn a raw observation into a structured situation report.

The perception layer is deliberately independent of the simulator and of the
decision layer.  It consumes only ``observation-v1`` data (red-side visible
information) and emits a deterministic ``situation-v1`` value.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, degrees, radians, sin, sqrt

from command_agent.domain import (
    Airport,
    Event,
    Freshness,
    Observation,
    Platform,
    Track,
    Weapon,
    utc_now,
    weapon_suitable_for_classification,
)


EARTH_RADIUS_M = 6_371_000.0
FUSION_RADIUS_M = 2_000.0
FRESH_AGE_S = 5.0
STALE_AGE_S = 15.0
MAX_THREATS = 5


@dataclass(frozen=True)
class OwnPlatformAssessment:
    platform_id: str
    alive: bool
    status: str
    mission_capable: bool
    weapons: tuple[Weapon, ...]
    latitude_deg: float | None = None
    longitude_deg: float | None = None
    heading_deg: float | None = None
    kind: str = ""


@dataclass(frozen=True)
class ThreatAssessment:
    level: str
    score: float
    range_m: float | None
    closing_speed_mps: float


@dataclass(frozen=True)
class TrackAssessment:
    track_id: str
    contributing_track_ids: tuple[str, ...]
    classification: str
    latitude_deg: float
    longitude_deg: float
    altitude_m: float
    heading_deg: float
    speed_mps: float
    quality: float
    age_s: float
    source: str
    location_source: str
    freshness: str
    uncertainty: str
    threat: ThreatAssessment


@dataclass(frozen=True)
class EventSummary:
    counts: dict[str, int]
    last_event_id: str | None
    last_kind: str | None
    own_losses: int
    hits_on_own: int


@dataclass(frozen=True)
class Situation:
    schema_version: str
    run_id: str
    observation_id: str
    revision: int
    side: str
    sim_time_s: float
    captured_at_utc: str
    source: str
    freshness: Freshness
    own_platforms: tuple[OwnPlatformAssessment, ...]
    tracks: tuple[TrackAssessment, ...]
    threats: tuple[ThreatAssessment, ...]
    airports: tuple[Airport, ...]
    constraints: dict[str, object]
    event_summary: EventSummary


def _has_location(track: Track) -> bool:
    return abs(track.latitude_deg) > 1e-9 or abs(track.longitude_deg) > 1e-9


def _distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1 = radians(lat1)
    p2 = radians(lat2)
    dp = p2 - p1
    dl = radians(lon2 - lon1)
    a = sin(dp / 2.0) ** 2 + cos(p1) * cos(p2) * sin(dl / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * atan2(sqrt(a), sqrt(max(0.0, 1.0 - a)))


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1 = radians(lat1)
    p2 = radians(lat2)
    dl = radians(lon2 - lon1)
    y = sin(dl) * cos(p2)
    x = cos(p1) * sin(p2) - sin(p1) * cos(p2) * cos(dl)
    return (degrees(atan2(y, x)) + 360.0) % 360.0


def _same_target(a: Track, b: Track) -> bool:
    if a.track_id == b.track_id:
        return True
    if not (_has_location(a) and _has_location(b)):
        return False
    if a.classification != b.classification:
        return False
    if abs(a.age_s - b.age_s) > FRESH_AGE_S:
        return False
    return _distance_m(a.latitude_deg, a.longitude_deg,
                       b.latitude_deg, b.longitude_deg) <= FUSION_RADIUS_M


def _primary(group: tuple[Track, ...]) -> Track:
    def rank(track: Track) -> tuple:
        return (
            track.source != "dis-truth-fallback",
            _has_location(track),
            track.quality,
            -track.age_s,
            track.track_id,
        )

    return max(group, key=rank)


def _freshness(age_s: float) -> str:
    if age_s <= FRESH_AGE_S:
        return "fresh"
    if age_s <= STALE_AGE_S:
        return "aging"
    return "stale"


def _threat(track: Track, own: tuple[Platform, ...]) -> ThreatAssessment:
    nearest: tuple[float, Platform] | None = None
    for platform in own:
        if not platform.alive or platform.status == "destroyed":
            continue
        distance = _distance_m(platform.latitude_deg, platform.longitude_deg,
                               track.latitude_deg, track.longitude_deg)
        if nearest is None or distance < nearest[0]:
            nearest = (distance, platform)

    if nearest is None or not _has_location(track):
        return ThreatAssessment("low", 0.0, None, 0.0)

    distance, platform = nearest
    bearing = _bearing_deg(platform.latitude_deg, platform.longitude_deg,
                           track.latitude_deg, track.longitude_deg)
    angle = radians((track.heading_deg - bearing + 540.0) % 360.0 - 180.0)
    closing = max(0.0, track.speed_mps * cos(angle))

    proximity = max(0.0, 1.0 - max(0.0, distance) / 100_000.0)
    closing_factor = min(1.0, closing / 300.0)
    freshness_factor = 1.0 if track.age_s <= FRESH_AGE_S else 0.35
    score = (0.50 * proximity + 0.25 * closing_factor
             + 0.15 * max(0.0, min(1.0, track.quality))
             + 0.10 * freshness_factor)
    if track.source == "dis-truth-fallback":
        score *= 0.85
    score = max(0.0, min(1.0, score))
    if score >= 0.65:
        level = "high"
    elif score >= 0.40:
        level = "medium"
    else:
        level = "low"
    return ThreatAssessment(level, round(score, 4), round(distance, 1), round(closing, 1))


def _assess_track(primary: Track, group: tuple[Track, ...],
                  own: tuple[Platform, ...]) -> TrackAssessment:
    fresh = _freshness(primary.age_s)
    fallback = primary.source == "dis-truth-fallback"
    if fallback or primary.quality < 0.35:
        uncertainty = "high"
    elif fresh != "fresh" or primary.quality < 0.75:
        uncertainty = "medium"
    else:
        uncertainty = "low"
    return TrackAssessment(
        track_id=primary.track_id,
        contributing_track_ids=tuple(sorted(item.track_id for item in group)),
        classification=primary.classification,
        latitude_deg=primary.latitude_deg,
        longitude_deg=primary.longitude_deg,
        altitude_m=primary.altitude_m,
        heading_deg=primary.heading_deg,
        speed_mps=primary.speed_mps,
        quality=primary.quality,
        age_s=primary.age_s,
        source=primary.source,
        location_source="fallback" if fallback else "sensor",
        freshness=fresh,
        uncertainty=uncertainty,
        threat=_threat(primary, own),
    )


def _summarize_events(events: tuple[Event, ...], own_ids: frozenset[str]) -> EventSummary:
    counts: dict[str, int] = {}
    last: Event | None = None
    own_losses = 0
    hits_on_own = 0
    for event in events:
        counts[event.kind] = counts.get(event.kind, 0) + 1
        if last is None or (event.sim_time_s, event.event_id) > (last.sim_time_s, last.event_id):
            last = event
        if event.kind == "killed" and event.actor_id in own_ids:
            own_losses += 1
        if event.kind in {"hit", "killed"} and event.target_id in own_ids:
            hits_on_own += 1
    return EventSummary(
        counts=dict(sorted(counts.items())),
        last_event_id=last.event_id if last else None,
        last_kind=last.kind if last else None,
        own_losses=own_losses,
        hits_on_own=hits_on_own,
    )


def _platform_mission_capable(platform: Platform, tracks: tuple[Track, ...]) -> bool:
    if not platform.alive or platform.status == "destroyed":
        return False
    if tracks:
        return any(
            weapon.remaining > 0
            and any(
                weapon_suitable_for_classification(weapon.weapon_id, track.classification)
                for track in tracks
            )
            for weapon in platform.weapons
        )
    has_air_weapon_slot = any(
        weapon_suitable_for_classification(weapon.weapon_id, "air")
        for weapon in platform.weapons
    )
    if has_air_weapon_slot:
        return any(
            weapon.remaining > 0
            and weapon_suitable_for_classification(weapon.weapon_id, "air")
            for weapon in platform.weapons
        )
    return any(weapon.remaining > 0 for weapon in platform.weapons)


def perceive(observation: Observation) -> Situation:
    """Build a deterministic situation report from one observation."""
    own_ids = frozenset(platform.platform_id for platform in observation.own_platforms)
    own_assessments = tuple(
        OwnPlatformAssessment(
            platform_id=platform.platform_id,
            alive=platform.alive,
            status=platform.status,
            mission_capable=_platform_mission_capable(platform, observation.tracks),
            weapons=platform.weapons,
            latitude_deg=platform.latitude_deg,
            longitude_deg=platform.longitude_deg,
            heading_deg=platform.heading_deg,
            kind=platform.kind,
        )
        for platform in sorted(observation.own_platforms, key=lambda item: item.platform_id)
    )

    groups: list[list[Track]] = []
    for track in sorted(observation.tracks, key=lambda item: item.track_id):
        for group in groups:
            if _same_target(group[0], track):
                group.append(track)
                break
        else:
            groups.append([track])

    track_assessments = tuple(
        _assess_track(_primary(tuple(group)), tuple(group), observation.own_platforms)
        for group in groups
    )
    ordered_tracks = tuple(sorted(
        track_assessments,
        key=lambda item: (-item.threat.score, item.track_id),
    ))
    threats = tuple(
        item.threat for item in ordered_tracks[:MAX_THREATS]
    )

    ranges: dict[str, float] = {}
    for platform in observation.own_platforms:
        for weapon in platform.weapons:
            ranges[weapon.weapon_id] = max(ranges.get(weapon.weapon_id, 0.0), weapon.range_m)
    constraints = {
        "weapon_range_m": dict(sorted(ranges.items())),
        "usable_airports": float(sum(1 for airport in observation.airports if airport.status == "open")),
    }

    return Situation(
        schema_version="situation-v1",
        run_id=observation.run_id,
        observation_id=observation.observation_id,
        revision=observation.revision,
        side=observation.side,
        sim_time_s=observation.sim_time_s,
        captured_at_utc=observation.captured_at_utc or utc_now(),
        source="perception-v1",
        freshness=observation.freshness,
        own_platforms=own_assessments,
        tracks=ordered_tracks,
        threats=threats,
        airports=tuple(sorted(observation.airports, key=lambda item: item.airport_id)),
        constraints=constraints,
        event_summary=_summarize_events(observation.events, own_ids),
    )
