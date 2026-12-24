"""Client adapter for the long-running AFSIM XIO gateway."""

from __future__ import annotations

import json
import socket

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
    to_dict,
)


class AfsimGateway:
    backend = "afsim-xio"

    def __init__(self, host: str, port: int, run_id: str, timeout: float = 90.0):
        self.run_id = run_id
        self._socket = socket.create_connection((host, port), timeout=timeout)
        self._socket.settimeout(timeout)
        self._buffer = b""
        self._counter = 0
        self._last: Observation | None = None
        self._terminal = False
        self._receipt_updates: list[Receipt] = []

    def observe(self) -> Observation:
        response = self._request({"type": "observe"})
        self._last = _parse_observation(response["observation"])
        return self._last

    def submit(self, action: Action) -> Receipt:
        response = self._request({"type": "submit", "action": to_dict(action)})
        receipt = response.get("receipt")
        if not isinstance(receipt, dict):
            raise RuntimeError(f"gateway submit response lacks a receipt: {response}")
        return _parse_receipt(receipt)

    def advance(self, seconds: int) -> tuple[Event, ...]:
        response = self._request({"type": "advance", "seconds": seconds})
        return self._consume_events(response)

    def step(self, seconds: int) -> tuple[Event, ...]:
        """Deterministic frame-step; requires gateway --pause-on-start."""
        response = self._request({"type": "step", "seconds": seconds})
        return self._consume_events(response)

    def pause(self) -> dict:
        return self._request({"type": "pause"})

    def resume(self) -> dict:
        return self._request({"type": "resume"})

    def status(self) -> dict:
        return self._request({"type": "status"})

    def _consume_events(self, response: dict) -> tuple[Event, ...]:
        events = tuple(_parse_event(item) for item in response.get("events", []))
        for item in response.get("receipts", []):
            self._receipt_updates.append(_parse_receipt(item))
        if any(event.kind == "mission_end" for event in events):
            self._terminal = True
        return events

    def pop_receipt_updates(self) -> list[Receipt]:
        updates = self._receipt_updates
        self._receipt_updates = []
        return updates

    def close(self) -> None:
        try:
            self._request({"type": "close"})
        except (OSError, RuntimeError):
            pass
        self._socket.close()

    def is_terminal(self) -> bool:
        return self._terminal or (self._last is not None and self._last.simulation_state == "ended")

    def summary(self) -> dict:
        if self._last is None:
            return {"backend": self.backend, "status": "no-observation"}
        return {
            "backend": self.backend,
            "sim_time_s": self._last.sim_time_s,
            "revision": self._last.revision,
            "own_platforms": len(self._last.own_platforms),
            "tracks": len(self._last.tracks),
        }

    def _request(self, payload: dict) -> dict:
        self._counter += 1
        request = {"request_id": str(self._counter), **payload}
        self._socket.sendall((json.dumps(request, ensure_ascii=False) + "\n").encode("utf-8"))
        while b"\n" not in self._buffer:
            chunk = self._socket.recv(65536)
            if not chunk:
                raise RuntimeError("gateway closed the connection")
            self._buffer += chunk
        line, self._buffer = self._buffer.split(b"\n", 1)
        response = json.loads(line.decode("utf-8"))
        if not response.get("ok", False):
            raise RuntimeError(f"gateway error: {response.get('code')} {response.get('error')}")
        return response


def parse_observation(data: dict) -> Observation:
    """Parse an observation-v1 JSON object for offline perception tests."""
    return _parse_observation(data)


def _parse_observation(data: dict) -> Observation:
    freshness = data["freshness"]
    return Observation(
        schema_version=data["schema_version"],
        run_id=data["run_id"],
        observation_id=data["observation_id"],
        revision=int(data["revision"]),
        side=data["side"],
        sim_time_s=float(data["sim_time_s"]),
        captured_at_utc=data["captured_at_utc"],
        source=data["source"],
        simulation_state=data["simulation_state"],
        freshness=Freshness(float(freshness["age_s"]), freshness["status"]),
        own_platforms=tuple(_parse_platform(item) for item in data["own_platforms"]),
        tracks=tuple(_parse_track(item) for item in data["tracks"]),
        airports=tuple(_parse_airport(item) for item in data["airports"]),
        events=tuple(_parse_event(item) for item in data["events"]),
        controller_id=str(data.get("controller_id", "")),
    )


def _parse_platform(data: dict) -> Platform:
    return Platform(
        platform_id=data["platform_id"],
        kind=data["kind"],
        latitude_deg=float(data["latitude_deg"]),
        longitude_deg=float(data["longitude_deg"]),
        altitude_m=float(data["altitude_m"]),
        heading_deg=float(data["heading_deg"]),
        speed_mps=float(data["speed_mps"]),
        alive=bool(data["alive"]),
        status=data["status"],
        weapons=tuple(
            Weapon(
                item["weapon_id"],
                int(item["remaining"]),
                float(item["range_m"]),
                str(item.get("source", "loadout")),
            )
            for item in data.get("weapons", [])
        ),
    )


def _parse_track(data: dict) -> Track:
    return Track(
        track_id=data["track_id"],
        classification=data["classification"],
        latitude_deg=float(data["latitude_deg"]),
        longitude_deg=float(data["longitude_deg"]),
        altitude_m=float(data["altitude_m"]),
        heading_deg=float(data["heading_deg"]),
        speed_mps=float(data["speed_mps"]),
        quality=float(data["quality"]),
        age_s=float(data["age_s"]),
        source=data["source"],
        target_id=str(data.get("target_id", "")),
    )


def _parse_airport(data: dict) -> Airport:
    return Airport(
        airport_id=data["airport_id"],
        latitude_deg=float(data["latitude_deg"]),
        longitude_deg=float(data["longitude_deg"]),
        status=data["status"],
        uav_ready=int(data["uav_ready"]),
    )


def _parse_event(data: dict) -> Event:
    return Event(
        event_id=data["event_id"],
        sim_time_s=float(data["sim_time_s"]),
        kind=data["kind"],
        actor_id=data["actor_id"],
        target_id=data.get("target_id"),
        detail=data.get("detail", ""),
    )


def _parse_receipt(data: dict) -> Receipt:
    return Receipt(
        schema_version=data["schema_version"],
        action_id=data["action_id"],
        accepted=bool(data["accepted"]),
        send_status=data["send_status"],
        effect_status=data["effect_status"],
        reason=data["reason"],
        revision=int(data["revision"]),
        sim_time_at_send_s=float(data["sim_time_at_send_s"]),
        sim_time_at_result_s=(
            None if data.get("sim_time_at_result_s") is None else float(data["sim_time_at_result_s"])
        ),
        evidence_refs=tuple(data.get("evidence_refs", [])),
        duplicate=bool(data.get("duplicate", False)),
    )
