"""Deterministic 1v1 test double for the AFSIM gateway.

It is not an AFSIM adapter. It exercises the same observation/action/receipt
contracts so the Python orchestrator can be built and tested before P1.
"""

from __future__ import annotations

from dataclasses import asdict
import math
from typing import Any

from . import geo
from .domain import (
    Action,
    Airport,
    Event,
    Freshness,
    Observation,
    Platform,
    Receipt,
    Track,
    Weapon,
    utc_now,
)


DEFAULT_SCENARIO: dict[str, Any] = {
    "base_latitude_deg": 23.15,
    "base_longitude_deg": 114.20,
    "airport": {"airport_id": "A", "offset_east_m": 0.0, "offset_north_m": 0.0},
    "red": {
        "platform_id": "red-1",
        "altitude_m": 5000.0,
        "speed_mps": 250.0,
        "radar_range_m": 90_000.0,
        "weapon_id": "aam-1",
        "weapon_range_m": 30_000.0,
        "missile_speed_mps": 800.0,
        "ammo": 2,
    },
    "blue": {
        "platform_id": "blue-1",
        "offset_east_m": 45_000.0,
        "offset_north_m": 5_000.0,
        "altitude_m": 6000.0,
        "speed_mps": 220.0,
        "heading_deg": 270.0,
        "weapon_range_m": 8_000.0,
    },
    "step_seconds": 2,
    "max_steps": 180,
}


class FakeGateway:
    backend = "fake-1v1"

    def __init__(self, scenario: dict[str, Any] | None = None, run_id: str = "fake-run"):
        self.scenario = _merge(DEFAULT_SCENARIO, scenario or {})
        self.run_id = run_id
        self.base_lat = float(self.scenario["base_latitude_deg"])
        self.base_lon = float(self.scenario["base_longitude_deg"])

        airport = self.scenario["airport"]
        self.airport_id = str(airport["airport_id"])
        self.airport_x = float(airport["offset_east_m"])
        self.airport_y = float(airport["offset_north_m"])

        red = self.scenario["red"]
        self.red_id = str(red["platform_id"])
        self.red_alt = float(red["altitude_m"])
        self.red_speed = float(red["speed_mps"])
        self.red_radar = float(red["radar_range_m"])
        self.red_weapon_id = str(red["weapon_id"])
        self.red_weapon_range = float(red["weapon_range_m"])
        self.missile_speed = float(red["missile_speed_mps"])
        self.red_ammo = int(red["ammo"])

        blue = self.scenario["blue"]
        self.blue_id = str(blue["platform_id"])
        self.blue_alt = float(blue["altitude_m"])
        self.blue_speed = float(blue["speed_mps"])
        self.blue_heading = float(blue["heading_deg"])
        self.blue_weapon_range = float(blue["weapon_range_m"])

        self.red_x = self.airport_x
        self.red_y = self.airport_y
        self.blue_x = float(blue["offset_east_m"])
        self.blue_y = float(blue["offset_north_m"])
        self.red_waypoint: tuple[float, float, float, float] | None = None
        self.red_status = "airborne"
        self.blue_alive = True
        self.detected = False
        self.missile: dict[str, float] | None = None

        self.sim_time_s = 0.0
        self.revision = 0
        self.mission_status = "running"
        self._event_counter = 0
        self._event_queue: list[Event] = []
        self._action_records: dict[str, dict] = {}
        self._observation_counter = 0
        self._last_observation_id: str | None = None
        self.step_seconds = int(self.scenario["step_seconds"])
        self.max_steps = int(self.scenario["max_steps"])

    # ------------------------------------------------------------------ ports

    def observe(self) -> Observation:
        red_heading = self._red_heading()
        red = Platform(
            platform_id=self.red_id,
            kind="ucav",
            latitude_deg=self._lat(self.red_y),
            longitude_deg=self._lon(self.red_x),
            altitude_m=self.red_alt,
            heading_deg=red_heading,
            speed_mps=self.red_speed if self.red_waypoint else 0.0,
            alive=self.red_status != "destroyed",
            status=self.red_status,
            weapons=(Weapon(self.red_weapon_id, self.red_ammo, self.red_weapon_range),),
        )
        tracks: list[Track] = []
        if self.detected and self.blue_alive:
            tracks.append(
                Track(
                    track_id=self._track_id(),
                    classification="unknown",
                    latitude_deg=self._lat(self.blue_y),
                    longitude_deg=self._lon(self.blue_x),
                    altitude_m=self.blue_alt,
                    heading_deg=self.blue_heading,
                    speed_mps=self.blue_speed,
                    quality=0.9,
                    age_s=0.0,
                    source="radar",
                )
            )
        airport = Airport(
            airport_id=self.airport_id,
            latitude_deg=self._lat(self.airport_y),
            longitude_deg=self._lon(self.airport_x),
            status="open",
            uav_ready=1,
        )
        observation = Observation(
            schema_version="observation-v1",
            run_id=self.run_id,
            observation_id=f"obs-{self._observation_counter}",
            revision=self.revision,
            side="red",
            sim_time_s=self.sim_time_s,
            captured_at_utc=utc_now(),
            source=f"fake-gateway:{self.backend}",
            simulation_state="ended" if self.is_terminal() else "running",
            freshness=Freshness(age_s=0.0, status="fresh"),
            own_platforms=(red,),
            tracks=tuple(tracks),
            airports=(airport,),
            events=tuple(self._event_queue),
        )
        self._observation_counter += 1
        self._last_observation_id = observation.observation_id
        self._event_queue.clear()
        return observation

    def submit(self, action: Action) -> Receipt:
        payload = asdict(action)
        previous = self._action_records.get(action.action_id)
        if previous is not None:
            if previous == payload:
                return self._receipt(action, True, "accepted", "pending", "DUPLICATE_ACTION", duplicate=True)
            return self._receipt(action, False, "rejected", "not_observed", "ACTION_ID_CONFLICT")

        if action.observation_id != self._last_observation_id:
            return self._receipt(action, False, "rejected", "not_observed", "STALE_OBSERVATION")
        if action.run_id != self.run_id:
            return self._receipt(action, False, "rejected", "not_observed", "RUN_ID_MISMATCH")
        if self.is_terminal():
            return self._receipt(action, False, "rejected", "not_observed", "MISSION_ENDED")

        handler = {
            "MOVE_TO": self._move_to,
            "FIRE": self._fire,
            "RTB": self._rtb,
            "HOLD": self._hold,
        }.get(action.tool_id)
        if handler is None:
            return self._receipt(action, False, "rejected", "not_observed", "UNKNOWN_TOOL")

        accepted, reason, effect = handler(action.arguments)
        if not accepted:
            return self._receipt(action, False, "rejected", "not_observed", reason)

        self._action_records[action.action_id] = payload
        self.revision += 1
        return self._receipt(action, True, "accepted", effect, reason)

    def advance(self, seconds: int) -> tuple[Event, ...]:
        if type(seconds) is not int or seconds <= 0:
            raise ValueError("advance seconds must be a positive integer")
        events = list(self._event_queue)
        self._event_queue.clear()
        for _ in range(seconds):
            if self.is_terminal():
                break
            self.sim_time_s += 1.0
            self._move_red()
            self._move_blue(events)
            self._detect(events)
            self._progress_missile(events)
        self.revision += 1
        return tuple(events)

    def close(self) -> None:
        return None

    def is_terminal(self) -> bool:
        return self.mission_status in {"red_win", "red_loss", "timeout"}

    def summary(self) -> dict:
        return {
            "backend": self.backend,
            "status": self.mission_status,
            "sim_time_s": self.sim_time_s,
            "revision": self.revision,
            "red_status": self.red_status,
            "red_ammo": self.red_ammo,
            "blue_alive": self.blue_alive,
            "detected": self.detected,
        }

    # --------------------------------------------------------------- handlers

    def _move_to(self, arguments: dict) -> tuple[bool, str, str]:
        if arguments.get("platform_id") != self.red_id:
            return False, "UNKNOWN_PLATFORM", "not_observed"
        if self.red_status in {"landed", "destroyed"}:
            return False, "PLATFORM_UNAVAILABLE", "not_observed"
        try:
            lat = float(arguments["latitude_deg"])
            lon = float(arguments["longitude_deg"])
            alt = float(arguments["altitude_m"])
            speed = float(arguments["speed_mps"])
        except (KeyError, TypeError, ValueError):
            return False, "INVALID_ARGUMENTS", "not_observed"
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            return False, "INVALID_COORDINATES", "not_observed"
        if not (0 <= alt <= 15_000 and 50 <= speed <= 400):
            return False, "INVALID_ARGUMENTS", "not_observed"
        east, north = geo.local_offset_m(self.base_lat, self.base_lon, lat, lon)
        self.red_waypoint = (east, north, alt, speed)
        self.red_status = "airborne"
        return True, "ACCEPTED", "pending"

    def _fire(self, arguments: dict) -> tuple[bool, str, str]:
        if arguments.get("platform_id") != self.red_id:
            return False, "UNKNOWN_PLATFORM", "not_observed"
        if arguments.get("weapon_id") != self.red_weapon_id:
            return False, "UNKNOWN_WEAPON", "not_observed"
        if arguments.get("track_id") != self._track_id():
            return False, "UNKNOWN_TRACK", "not_observed"
        try:
            salvo = int(arguments["salvo"])
        except (KeyError, TypeError, ValueError):
            return False, "INVALID_ARGUMENTS", "not_observed"
        if salvo < 1 or salvo > 2:
            return False, "INVALID_SALVO", "not_observed"
        if not self.detected or not self.blue_alive:
            return False, "TRACK_UNAVAILABLE", "not_observed"
        if self.missile is not None:
            return False, "WEAPON_ALREADY_IN_FLIGHT", "not_observed"
        if self.red_ammo < salvo:
            return False, "INSUFFICIENT_AMMUNITION", "not_observed"
        distance = self._red_blue_distance()
        if distance > self.red_weapon_range:
            return False, "OUT_OF_RANGE", "not_observed"
        self.red_ammo -= salvo
        self.missile = {
            "impact_time": self.sim_time_s + distance / self.missile_speed,
            "track_id": self._track_id(),
        }
        self._queue("fired", self.red_id, self._track_id(), f"range_m={distance:.1f}")
        return True, "ACCEPTED", "pending"

    def _rtb(self, arguments: dict) -> tuple[bool, str, str]:
        if arguments.get("platform_id") != self.red_id:
            return False, "UNKNOWN_PLATFORM", "not_observed"
        if arguments.get("airport_id") != self.airport_id:
            return False, "UNKNOWN_AIRPORT", "not_observed"
        if self.red_status in {"landed", "destroyed"}:
            return False, "PLATFORM_UNAVAILABLE", "not_observed"
        self.red_waypoint = (self.airport_x, self.airport_y, 0.0, self.red_speed)
        self.red_status = "returning"
        return True, "ACCEPTED", "pending"

    def _hold(self, arguments: dict) -> tuple[bool, str, str]:
        if arguments.get("platform_id") != self.red_id:
            return False, "UNKNOWN_PLATFORM", "not_observed"
        return True, "ACCEPTED", "observed"

    # --------------------------------------------------------------- movement

    def _move_red(self) -> None:
        if self.red_waypoint is None:
            return
        target_x, target_y, target_alt, speed = self.red_waypoint
        dx, dy = target_x - self.red_x, target_y - self.red_y
        distance = math.hypot(dx, dy)
        if distance <= 1.0:
            self.red_x, self.red_y, self.red_alt = target_x, target_y, target_alt
            self.red_waypoint = None
            if self.red_status == "returning":
                self.red_status = "landed"
                self._queue("landed", self.red_id, None, "airport")
            return
        step = min(speed, distance)
        self.red_x += dx / distance * step
        self.red_y += dy / distance * step
        self.red_alt = target_alt

    def _move_blue(self, events: list[Event]) -> None:
        east, north = geo.velocity_east_north(self.blue_heading, self.blue_speed)
        self.blue_x += east
        self.blue_y += north
        if self._blue_airport_distance() <= self.blue_weapon_range:
            self.mission_status = "red_loss"
            self._queue("mission_end", self.blue_id, None, "blue_reached_airport")
            events.extend(self._drain_events())

    def _detect(self, events: list[Event]) -> None:
        if self.mission_status != "running" or not self.blue_alive:
            return
        if self._red_blue_distance() > self.red_radar:
            return
        if not self.detected:
            self.detected = True
            self._queue("detected", self.red_id, self._track_id(), "radar")
            events.extend(self._drain_events())

    def _progress_missile(self, events: list[Event]) -> None:
        if self.mission_status != "running" or self.missile is None:
            return
        if self.sim_time_s < self.missile["impact_time"]:
            return
        self.missile = None
        self.blue_alive = False
        self._queue("hit", self.red_id, self._track_id(), "aam")
        # Event convention: killed.actor_id is the destroyed platform.
        self._queue("killed", self.blue_id, self._track_id(), "aam")
        self.mission_status = "red_win"
        self._queue("mission_end", self.red_id, self._track_id(), "blue_killed")
        events.extend(self._drain_events())

    # --------------------------------------------------------------- helpers

    def _queue(self, kind: str, actor_id: str, target_id: str | None, detail: str) -> None:
        self._event_counter += 1
        self._event_queue.append(
            Event(
                event_id=f"evt-{self._event_counter}",
                sim_time_s=self.sim_time_s,
                kind=kind,
                actor_id=actor_id,
                target_id=target_id,
                detail=detail,
            )
        )

    def _drain_events(self) -> list[Event]:
        events = list(self._event_queue)
        self._event_queue.clear()
        return events

    def _receipt(
        self,
        action: Action,
        accepted: bool,
        send_status: str,
        effect_status: str,
        reason: str,
        *,
        duplicate: bool = False,
    ) -> Receipt:
        return Receipt(
            schema_version="receipt-v1",
            action_id=action.action_id,
            accepted=accepted,
            send_status=send_status,
            effect_status=effect_status,
            reason=reason,
            revision=self.revision,
            sim_time_at_send_s=self.sim_time_s,
            sim_time_at_result_s=None,
            evidence_refs=(),
            duplicate=duplicate,
        )

    def _track_id(self) -> str:
        return f"track-{self.blue_id}"

    def _red_blue_distance(self) -> float:
        return math.hypot(self.red_x - self.blue_x, self.red_y - self.blue_y)

    def _blue_airport_distance(self) -> float:
        return math.hypot(self.blue_x - self.airport_x, self.blue_y - self.airport_y)

    def _red_heading(self) -> float:
        if self.red_waypoint is not None:
            dx = self.red_waypoint[0] - self.red_x
            dy = self.red_waypoint[1] - self.red_y
            if dx or dy:
                return (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0
        return 0.0

    def _lat(self, north_m: float) -> float:
        lat, _ = geo.offset_m(self.base_lat, self.base_lon, 0.0, north_m)
        return lat

    def _lon(self, east_m: float) -> float:
        _, lon = geo.offset_m(self.base_lat, self.base_lon, east_m, 0.0)
        return lon


def _merge(base: dict, override: dict) -> dict:
    result = {}
    for key, value in base.items():
        if isinstance(value, dict):
            result[key] = _merge(value, override.get(key, {}))
        else:
            result[key] = override.get(key, value)
    return result
