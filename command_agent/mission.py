"""Mission-level objective and state machine.

The mission layer is deliberately outside ReACT and outside AFSIM platform
processors.  It owns cross-platform objective state (destroy all / time limit /
ammunition exhaustion), while ReACT owns per-cycle intent and the action layer
owns executable tool arguments.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

from command_agent.domain import Event, Observation
from command_agent import geo
from command_agent.perception import Situation


@dataclass(frozen=True)
class MissionSpec:
    mission_id: str = "mission-1"
    objective: str = "destroy_all"
    target_count: int = 1
    target_ids: tuple[str, ...] = ()
    protected_ids: tuple[str, ...] = ()
    time_limit_s: float | None = None
    weapon_domain: str = "air"
    area_lat_deg: float | None = None
    area_lon_deg: float | None = None
    area_radius_m: float = 1_000.0

    @classmethod
    def from_dict(cls, data: dict) -> "MissionSpec":
        return cls(
            mission_id=str(data.get("mission_id", "mission-1")),
            objective=str(data.get("objective", "destroy_all")),
            target_count=int(data.get("target_count", 1)),
            target_ids=tuple(str(item) for item in data.get("target_ids", ())),
            protected_ids=tuple(
                str(item) for item in data.get("protected_ids", ())
            ),
            time_limit_s=(
                None if data.get("time_limit_s") is None
                else float(data["time_limit_s"])
            ),
            weapon_domain=str(data.get("weapon_domain", "air")),
            area_lat_deg=(
                None if data.get("area_lat_deg") is None
                else float(data["area_lat_deg"])
            ),
            area_lon_deg=(
                None if data.get("area_lon_deg") is None
                else float(data["area_lon_deg"])
            ),
            area_radius_m=float(data.get("area_radius_m", 1_000.0)),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "MissionSpec":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class MissionStatus:
    schema_version: str
    mission_id: str
    phase: str
    success: bool
    terminal: bool
    failure_reason: str | None
    destroyed_targets: tuple[str, ...]
    remaining_targets: int
    elapsed_s: float
    notes: tuple[str, ...]

    @property
    def complete(self) -> bool:
        return self.phase == "COMPLETE"


def _own_ids(observation: Observation) -> frozenset[str]:
    return frozenset(item.platform_id for item in observation.own_platforms)


def _is_own_asset(identifier: str, own_ids: frozenset[str]) -> bool:
    if identifier in own_ids:
        return True
    return any(identifier.startswith(item + "_") for item in own_ids)


def _is_air_weapon(weapon_id: str) -> bool:
    lowered = weapon_id.lower()
    return not any(token in lowered for token in ("bomb", "gps", "agm", "ground", "gbu"))


class MissionTracker:
    """Consume observations/events and maintain mission phase and success."""

    def __init__(self, spec: MissionSpec):
        if spec.objective not in {"destroy_all", "defend", "reach", "escort"}:
            raise ValueError(f"UNSUPPORTED_MISSION_OBJECTIVE:{spec.objective}")
        if spec.target_count < 0:
            raise ValueError("INVALID_TARGET_COUNT")
        if spec.objective == "destroy_all" and spec.target_count < 1:
            raise ValueError("INVALID_TARGET_COUNT")
        if spec.objective == "defend" and (
            spec.time_limit_s is None or spec.time_limit_s <= 0
        ):
            raise ValueError("DEFEND_REQUIRES_TIME_LIMIT")
        if spec.objective == "reach" and (
            spec.area_lat_deg is None or spec.area_lon_deg is None
        ):
            raise ValueError("REACH_REQUIRES_AREA")
        if spec.objective == "escort" and (
            not spec.protected_ids
            or spec.time_limit_s is None
            or spec.time_limit_s <= 0
        ):
            raise ValueError("ESCORT_REQUIRES_PROTECTED_IDS_AND_TIME")
        self.spec = spec
        self.target_count = len(spec.target_ids) if spec.target_ids else spec.target_count
        self.started_at_s: float | None = None
        self.destroyed: set[str] = set()
        self.own_lost = False
        self.protected_lost = False
        self.last_phase = "INGRESS"
        self.failure_reason: str | None = None
        self.last_status: MissionStatus | None = None
        # "Out of ammunition" only means something after ammunition was seen:
        # a scenario that spawns its aircraft a few seconds late shows a
        # weaponless radar first, and treating that as an empty magazine turns
        # every mission into a premature RTB.
        self._weapons_seen = False

    def _targets_destroyed(self, observation: Observation, events: tuple[Event, ...]) -> None:
        own_ids = _own_ids(observation)
        for event in events:
            if event.kind != "killed":
                continue
            actor = event.actor_id
            if self.spec.protected_ids and actor in self.spec.protected_ids:
                self.protected_lost = True
                continue
            if actor in own_ids:
                self.own_lost = True
                continue
            if _is_own_asset(actor, own_ids):
                continue
            if self.spec.target_ids and actor not in self.spec.target_ids:
                continue
            self.destroyed.add(actor)

    def _ammunition_available(self, observation: Observation) -> bool:
        for platform in observation.own_platforms:
            if not platform.alive or platform.status == "destroyed":
                continue
            for weapon in platform.weapons:
                if weapon.remaining <= 0:
                    continue
                if self.spec.weapon_domain == "air" and not _is_air_weapon(weapon.weapon_id):
                    continue
                self._weapons_seen = True
                return True
        return False

    def update(self, observation: Observation, events: tuple[Event, ...],
               situation: Situation) -> MissionStatus:
        if self.started_at_s is None:
            self.started_at_s = observation.sim_time_s
        # Evaluate ammunition every update so ``_weapons_seen`` reflects whether
        # the force has ever been armed; the verdict below only uses it when it
        # has.
        ammunition_available = self._ammunition_available(observation)
        self._targets_destroyed(observation, events)
        elapsed = max(0.0, observation.sim_time_s - self.started_at_s)
        destroyed_count = len(self.destroyed)
        remaining = max(0, self.target_count - destroyed_count)
        notes: list[str] = []

        if self.spec.objective == "escort":
            remaining = 0
            if self.protected_lost:
                phase, success, terminal, reason = (
                    "FAILED", False, True, "PROTECTED_PLATFORM_LOST"
                )
            elif self.own_lost:
                phase, success, terminal, reason = (
                    "FAILED", False, True, "OWN_PLATFORM_LOST"
                )
            elif elapsed >= self.spec.time_limit_s:
                phase, success, terminal, reason = "COMPLETE", True, True, None
            elif situation.tracks:
                phase, success, terminal, reason = "ESCORT", False, False, None
            else:
                phase, success, terminal, reason = "INGRESS", False, False, None
        elif self.spec.objective == "reach":
            remaining = 0
            reached = any(
                platform.alive and
                geo.distance_m(
                    platform.latitude_deg, platform.longitude_deg,
                    self.spec.area_lat_deg, self.spec.area_lon_deg,
                ) <= self.spec.area_radius_m
                for platform in observation.own_platforms
            )
            if reached:
                phase, success, terminal, reason = "COMPLETE", True, True, None
            elif (self.spec.time_limit_s is not None
                  and elapsed > self.spec.time_limit_s):
                phase, success, terminal, reason = (
                    "FAILED", False, True, "TIME_LIMIT"
                )
            else:
                phase, success, terminal, reason = (
                    "TRANSIT", False, False, None
                )
        elif self.spec.objective == "defend":
            remaining = 0
            if self.own_lost:
                phase, success, terminal, reason = (
                    "FAILED", False, True, "OWN_PLATFORM_LOST"
                )
            elif elapsed >= self.spec.time_limit_s:
                phase, success, terminal, reason = "COMPLETE", True, True, None
            elif events and any(event.kind in {"hit", "killed", "missed"} for event in events):
                phase, success, terminal, reason = "DEFEND", False, False, None
            elif situation.tracks:
                phase, success, terminal, reason = "DEFEND", False, False, None
            else:
                phase, success, terminal, reason = "INGRESS", False, False, None
        elif self.own_lost:
            phase, success, terminal, reason = (
                "FAILED", False, True, "OWN_PLATFORM_LOST"
            )
        elif remaining == 0:
            phase, success, terminal, reason = "COMPLETE", True, True, None
        elif (self.spec.time_limit_s is not None
              and elapsed > self.spec.time_limit_s):
            phase, success, terminal, reason = "FAILED", False, True, "TIME_LIMIT"
        elif self._weapons_seen and not ammunition_available:
            phase, success, terminal, reason = "RTB", False, True, "NO_AMMUNITION"
        elif events and any(event.kind in {"hit", "killed", "missed"} for event in events):
            phase, success, terminal, reason = "BDA", False, False, None
        elif situation.tracks:
            phase, success, terminal, reason = "ENGAGE", False, False, None
        else:
            phase, success, terminal, reason = "INGRESS", False, False, None

        if self.last_phase == "BDA" and phase == "ENGAGE":
            notes.append("REATTACK_AFTER_BDA")
        if phase == "RTB":
            notes.append("RTB_REQUIRED")
        self.last_phase = phase
        self.failure_reason = reason
        status = MissionStatus(
            schema_version="mission-status-v1",
            mission_id=self.spec.mission_id,
            phase=phase,
            success=success,
            terminal=terminal,
            failure_reason=reason,
            destroyed_targets=tuple(sorted(self.destroyed)),
            remaining_targets=remaining,
            elapsed_s=round(elapsed, 4),
            notes=tuple(notes),
        )
        self.last_status = status
        return status
