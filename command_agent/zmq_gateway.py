"""ZeroMQ deterministic lockstep gateway and session harness for AFSIM 2.9."""

from __future__ import annotations

import json
import re
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import zmq

from .afsim_gateway import (
    _parse_event,
    _parse_observation,
    _parse_receipt,
)
from .afsim_harness import afsim_root, app_dir, bin_dir
from .domain import Action, Event, Observation, Receipt, to_dict
from .gateway_protocol import GatewayCapabilities


_BLOCK_PATTERNS = (
    re.compile(r"(?ms)^\s*dis_interface\b.*?^\s*end_dis_interface\s*$"),
    re.compile(r"(?ms)^\s*xio_interface\b.*?^\s*end_xio_interface\s*$"),
)
_REALTIME_PATTERN = re.compile(r"(?m)^\s*realtime\s*$")
_SEED_PATTERN = re.compile(r"(?m)^(\s*random_seed\s+)\d+(\s*)$")


def _wsf_quote(path_or_value: str | Path) -> str:
    text = str(path_or_value).replace("\\", "/")
    return f'"{text}"'


def materialize_lockstep_scenario(
    source_scenario: str | Path,
    seed: int,
    destination: str | Path,
    *,
    run_id: str,
    port_file: str | Path,
    side: str = "red",
    observer: str = "red_uav_1",
    initial_sim_time_s: float = 3.5,
    result_timeout_s: float = 30.0,
    weapon_ranges_file: str | Path | None = None,
    airports_file: str | Path | None = None,
    rep_endpoint: str = "tcp://127.0.0.1:0",
    pub_endpoint: str | None = "tcp://127.0.0.1:0",
    minimum_mover_timestep_s: float = 0.05,
    domain_state_platform: str | None = None,
    domain_state_processor: str | None = None,
    domain_state_script: str | None = None,
) -> Path:
    """Materialize a non-realtime deterministic lockstep WSF scenario copy.

    Strips legacy UDP ``dis_interface`` / ``xio_interface`` blocks and ``realtime``
    throttling so multiple workers can run concurrently without port collisions or
    wall-clock drift, while preserving 20 Hz mover integration parity via
    ``minimum_mover_timestep``.
    """
    if seed < 1:
        raise ValueError("seed must be >= 1")
    src = Path(source_scenario)
    dst = Path(destination)
    text = src.read_text(encoding="utf-8")

    for pattern in _BLOCK_PATTERNS:
        text = pattern.sub("# [stripped for zmq lockstep]", text)
    text = _REALTIME_PATTERN.sub("# [realtime disabled for deterministic lockstep]", text)

    if _SEED_PATTERN.search(text):
        text = _SEED_PATTERN.sub(rf"\g<1>{seed}\2", text, count=1)
    else:
        text = text.rstrip() + f"\nrandom_seed {seed}\n"

    block_lines = [
        "",
        f"minimum_mover_timestep {minimum_mover_timestep_s} sec",
        "zmq_lockstep_interface",
        f"   rep_endpoint {_wsf_quote(rep_endpoint)}",
    ]
    if pub_endpoint:
        block_lines.append(f"   pub_endpoint {_wsf_quote(pub_endpoint)}")
    block_lines.extend([
        f"   port_file {_wsf_quote(Path(port_file).resolve())}",
        f"   run_id {_wsf_quote(run_id)}",
        f"   side {side}",
        f"   observer {observer}",
        f"   initial_sim_time {initial_sim_time_s} sec",
        f"   result_timeout {result_timeout_s} sec",
    ])
    if weapon_ranges_file is not None and Path(weapon_ranges_file).exists():
        block_lines.append(f"   weapon_ranges_file {_wsf_quote(Path(weapon_ranges_file).resolve())}")
    if airports_file is not None and Path(airports_file).exists():
        block_lines.append(f"   airports_file {_wsf_quote(Path(airports_file).resolve())}")
    if domain_state_platform:
        block_lines.append(f"   domain_state_platform {domain_state_platform}")
    if domain_state_processor:
        block_lines.append(f"   domain_state_processor {domain_state_processor}")
    if domain_state_script:
        block_lines.append(f"   domain_state_script {domain_state_script}")
    block_lines.append("end_zmq_lockstep_interface\n")

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(text.rstrip() + "\n" + "\n".join(block_lines), encoding="utf-8")
    return dst


@dataclass(frozen=True)
class ZmqLockstepAssets:
    mission_exe: Path
    plugin_dll: Path
    scenario: Path
    weapon_ranges: Path
    airports: Path

    def missing(self) -> list[str]:
        checks = {
            "mission_exe": self.mission_exe,
            "plugin_dll": self.plugin_dll,
            "scenario": self.scenario,
            "weapon_ranges": self.weapon_ranges,
            "airports": self.airports,
        }
        return [name for name, path in checks.items() if not path.exists()]


def resolve_zmq_assets(scenario: str | Path = "red_uav_1v1.txt") -> ZmqLockstepAssets:
    app = app_dir()
    binary = bin_dir()
    scen = Path(scenario) if Path(scenario).is_absolute() else app / "scenario" / scenario
    return ZmqLockstepAssets(
        mission_exe=binary / "mission.exe",
        plugin_dll=binary / "wsf_plugins" / "wsf_zmq_lockstep.dll",
        scenario=scen,
        weapon_ranges=app / "config" / "weapon-ranges.json",
        airports=app / "config" / "airports.json",
    )


def zmq_afsim_available(scenario: str | Path = "red_uav_1v1.txt") -> tuple[bool, list[str]]:
    assets = resolve_zmq_assets(scenario)
    return (not assets.missing()), assets.missing()


class AfsimZmqLockstepGateway:
    """Synchronous REQ/REP lockstep client for ``wsf_zmq_lockstep.dll``."""

    backend = "afsim-zmq-lockstep"

    def __init__(
        self,
        rep_endpoint: str,
        run_id: str,
        *,
        pub_endpoint: str | None = None,
        timeout_ms: int = 90000,
    ):
        self.rep_endpoint = rep_endpoint
        self.pub_endpoint = pub_endpoint or ""
        self.run_id = run_id
        self._ctx = zmq.Context.instance()
        self._socket = self._ctx.socket(zmq.REQ)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.setsockopt(zmq.RCVTIMEO, int(timeout_ms))
        self._socket.setsockopt(zmq.SNDTIMEO, int(timeout_ms))
        self._socket.connect(rep_endpoint)
        self._counter = 0
        self._last: Observation | None = None
        self._last_domain_state: dict[str, Any] | None = None
        self._terminal = False
        self._closed = False
        self._receipt_updates: list[Receipt] = []

    @property
    def capabilities(self) -> GatewayCapabilities:
        return GatewayCapabilities(
            backend_id=self.backend,
            clock_mode="lockstep_event",
            deterministic_step=True,
            max_platforms_supported=None,
            supports_late_receipts=True,
            supports_pub_telemetry=bool(self.pub_endpoint),
        )

    @property
    def last_domain_state(self) -> dict[str, Any] | None:
        return self._last_domain_state

    def observe(self) -> Observation:
        response = self._request({"type": "observe"})
        raw_obs = response["observation"]
        domain_state = raw_obs.get("domain_state")
        self._last_domain_state = dict(domain_state) if isinstance(domain_state, dict) else None
        self._last = _parse_observation(raw_obs)
        if self._last.simulation_state == "ended":
            self._terminal = True
        return self._last

    def submit(self, action: Action) -> Receipt:
        response = self._request({"type": "submit", "action": to_dict(action)})
        receipt = response.get("receipt")
        if not isinstance(receipt, dict):
            raise RuntimeError(f"zmq gateway submit response lacks receipt: {response}")
        return _parse_receipt(receipt)

    def advance(self, seconds: int | float) -> tuple[Event, ...]:
        response = self._request({"type": "advance", "seconds": float(seconds)})
        if response.get("ended", False):
            self._terminal = True
        events = tuple(_parse_event(item) for item in response.get("events", []))
        for item in response.get("receipts", []):
            self._receipt_updates.append(_parse_receipt(item))
        if any(event.kind == "mission_end" for event in events):
            self._terminal = True
        return events

    def step(self, seconds: int | float) -> tuple[Event, ...]:
        return self.advance(seconds)

    def status(self) -> dict[str, Any]:
        return self._request({"type": "status"})

    def pop_receipt_updates(self) -> list[Receipt]:
        updates = self._receipt_updates
        self._receipt_updates = []
        return updates

    def is_terminal(self) -> bool:
        return self._terminal or (
            self._last is not None and self._last.simulation_state == "ended"
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if not self._terminal:
                self._socket.setsockopt(zmq.RCVTIMEO, 2000)
                self._socket.setsockopt(zmq.SNDTIMEO, 2000)
                self._request({"type": "close"})
            else:
                self._socket.setsockopt(zmq.RCVTIMEO, 1000)
                self._socket.setsockopt(zmq.SNDTIMEO, 1000)
                self._request({"type": "close"})
        except Exception:  # noqa: BLE001 - best-effort shutdown handshake
            pass
        finally:
            self._socket.close(linger=0)

    def summary(self) -> dict[str, Any]:
        if self._last is None:
            return {"backend": self.backend, "status": "no-observation"}
        return {
            "backend": self.backend,
            "rep_endpoint": self.rep_endpoint,
            "pub_endpoint": self.pub_endpoint,
            "sim_time_s": self._last.sim_time_s,
            "revision": self._last.revision,
            "own_platforms": len(self._last.own_platforms),
            "tracks": len(self._last.tracks),
        }

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._counter += 1
        req = {"request_id": str(self._counter), **payload}
        raw = json.dumps(req, ensure_ascii=False).encode("utf-8")
        try:
            self._socket.send(raw)
            reply_bytes = self._socket.recv()
        except zmq.ZMQError as exc:
            raise RuntimeError(f"ZMQ_GATEWAY_IO_ERROR:{exc}") from exc
        response = json.loads(reply_bytes.decode("utf-8"))
        if not response.get("ok", False):
            raise RuntimeError(
                f"gateway error: {response.get('code')} {response.get('error')}"
            )
        return response


class AfsimZmqLockstepSession:
    """Launch ``mission.exe`` with ``wsf_zmq_lockstep.dll`` and yield a lockstep client."""

    def __init__(
        self,
        *,
        scenario: str | Path,
        seed: int = 1,
        log_dir: Path,
        run_id: str | None = None,
        side: str = "red",
        observer: str = "red_uav_1",
        initial_sim_time_s: float = 3.5,
        result_timeout_s: float = 30.0,
        startup_timeout_s: float = 25.0,
        already_materialized: bool = False,
        port_file: Path | None = None,
        cwd: Path | None = None,
        pub_endpoint: str | None = "tcp://127.0.0.1:0",
    ):
        self.source_scenario = Path(scenario)
        self.seed = seed
        self.log_dir = Path(log_dir)
        self.run_id = run_id or str(uuid.uuid4())
        self.side = side
        self.observer = observer
        self.initial_sim_time_s = initial_sim_time_s
        self.result_timeout_s = result_timeout_s
        self.startup_timeout_s = startup_timeout_s
        self.already_materialized = already_materialized
        self.port_file = port_file or (self.log_dir / "zmq_port_handshake.json")
        self.cwd = Path(cwd) if cwd is not None else (afsim_root() / "swdev")
        self.pub_endpoint = pub_endpoint

        self.assets = resolve_zmq_assets(self.source_scenario)
        if not self.assets.mission_exe.exists() or not self.assets.plugin_dll.exists():
            raise FileNotFoundError(
                f"AFSIM_ZMQ_ASSETS_MISSING:{self.assets.missing()}"
            )
        if not self.source_scenario.exists():
            raise FileNotFoundError(f"SCENARIO_NOT_FOUND:{self.source_scenario}")

        self.mission: subprocess.Popen | None = None
        self.gateway: AfsimZmqLockstepGateway | None = None
        self._log_handle = None
        self.handshake: dict[str, Any] = {}

    def __enter__(self) -> AfsimZmqLockstepGateway:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        if self.port_file.exists():
            self.port_file.unlink()

        if self.already_materialized:
            scenario_to_run = self.source_scenario.resolve()
        else:
            scenario_to_run = materialize_lockstep_scenario(
                self.assets.scenario,
                self.seed,
                self.log_dir / f"scenario-seed{self.seed}-lockstep.txt",
                run_id=self.run_id,
                port_file=self.port_file,
                side=self.side,
                observer=self.observer,
                initial_sim_time_s=self.initial_sim_time_s,
                result_timeout_s=self.result_timeout_s,
                weapon_ranges_file=self.assets.weapon_ranges,
                airports_file=self.assets.airports,
                pub_endpoint=self.pub_endpoint,
            ).resolve()

        self._log_handle = (self.log_dir / "mission.log").open("w", encoding="utf-8")
        self.mission = subprocess.Popen(
            [str(self.assets.mission_exe), str(scenario_to_run)],
            cwd=str(self.cwd),
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
        )

        deadline = time.monotonic() + self.startup_timeout_s
        while time.monotonic() < deadline:
            if self.port_file.exists():
                try:
                    data = json.loads(self.port_file.read_text(encoding="utf-8"))
                    if data.get("rep_endpoint"):
                        self.handshake = data
                        break
                except (OSError, json.JSONDecodeError):
                    pass
            if self.mission.poll() is not None:
                rc = self.mission.returncode
                self._cleanup()
                raise RuntimeError(f"AFSIM_ZMQ_MISSION_EXITED_AT_STARTUP:{rc}")
            time.sleep(0.05)

        if not self.handshake.get("rep_endpoint"):
            self._cleanup()
            raise TimeoutError("AFSIM_ZMQ_HANDSHAKE_TIMEOUT")

        self.gateway = AfsimZmqLockstepGateway(
            self.handshake["rep_endpoint"],
            self.run_id,
            pub_endpoint=self.handshake.get("pub_endpoint"),
        )
        return self.gateway

    def __exit__(self, exc_type, exc, tb) -> None:
        self._cleanup()

    def _cleanup(self) -> None:
        if self.gateway is not None:
            try:
                self.gateway.close()
            except Exception:  # noqa: BLE001
                pass
            self.gateway = None
        if self.mission is not None:
            if self.mission.poll() is None:
                try:
                    self.mission.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    self.mission.terminate()
                    try:
                        self.mission.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        self.mission.kill()
                        self.mission.wait(timeout=2.0)
            self.mission = None
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except OSError:
                pass
            self._log_handle = None


def zmq_session_summary(assets: ZmqLockstepAssets, handshake: dict[str, Any] | None = None) -> dict[str, Any]:
    data = {
        "mission_exe": str(assets.mission_exe),
        "plugin_dll": str(assets.plugin_dll),
        "scenario": str(assets.scenario),
        "clock_mode": "lockstep_event",
    }
    if handshake:
        data["rep_endpoint"] = handshake.get("rep_endpoint", "")
        data["pub_endpoint"] = handshake.get("pub_endpoint", "")
    return data
