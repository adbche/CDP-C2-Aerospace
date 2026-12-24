"""Launch an AFSIM mission plus its XIO gateway and hand back a client.

The external reproduction scripts started these two processes by hand. Pulling the
lifecycle into the package makes the ReACT evaluation reachable from the checkout:
one context manager starts ``mission.exe`` and ``afsim_gateway.exe``, waits until
the gateway answers with a populated observation, and terminates both on exit.

Paths are resolved from environment variables first, so a machine with a different
AFSIM layout can still run the evaluation:

* ``AFSIM_ROOT``  install root (default ``G:/document/AFSIM_AI_Coder-main/afsim2.9en``)
* ``AFSIM_APP``   directory holding ``config/`` and ``scenario/`` for the runs
* ``AFSIM_PORT``  gateway TCP port (default 18781)
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from command_agent.afsim_gateway import AfsimGateway

DEFAULT_AFSIM_ROOT = Path(r"G:/document/AFSIM_AI_Coder-main/afsim2.9en")
DEFAULT_APP = Path(r"G:/document/zhinengboyi/software/02")
DEFAULT_PORT = 18781
DEFAULT_OBSERVER = "red_uav_1"


def afsim_root() -> Path:
    return Path(os.environ.get("AFSIM_ROOT", DEFAULT_AFSIM_ROOT))


def app_dir() -> Path:
    return Path(os.environ.get("AFSIM_APP", DEFAULT_APP))


def bin_dir() -> Path:
    return afsim_root() / "swdev" / "vs2017x64" / "Release"


def gateway_port() -> int:
    return int(os.environ.get("AFSIM_PORT", DEFAULT_PORT))


@dataclass(frozen=True)
class AfsimAssets:
    """Everything a run needs, plus a readiness verdict per item."""

    gateway_exe: Path
    mission_exe: Path
    scenario: Path
    ini: Path
    weapon_ranges: Path
    airports: Path
    weapon_loadouts: Path

    def missing(self) -> list[str]:
        checks = {
            "gateway_exe": self.gateway_exe,
            "mission_exe": self.mission_exe,
            "scenario": self.scenario,
            "ini": self.ini,
            "weapon_ranges": self.weapon_ranges,
            "airports": self.airports,
            "weapon_loadouts": self.weapon_loadouts,
        }
        return [name for name, path in checks.items() if not path.exists()]


def resolve_assets(scenario: str | Path = "red_uav_1v1.txt") -> AfsimAssets:
    app = app_dir()
    binary = bin_dir()
    return AfsimAssets(
        gateway_exe=binary / "afsim_gateway.exe",
        mission_exe=binary / "mission.exe",
        scenario=Path(scenario) if Path(scenario).is_absolute() else app / "scenario" / scenario,
        ini=app / "config" / "dis_xio_control.ini",
        weapon_ranges=app / "config" / "weapon-ranges.json",
        airports=app / "config" / "airports.json",
        weapon_loadouts=app / "config" / "weapon-loadouts.json",
    )


def afsim_available(scenario: str | Path = "red_uav_1v1.txt") -> tuple[bool, list[str]]:
    """Cheap readiness probe used by ``check`` and by the matrix runner."""
    assets = resolve_assets(scenario)
    return (not assets.missing()), assets.missing()


def _port_is_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.5)
        return probe.connect_ex(("127.0.0.1", port)) != 0


class AfsimSession:
    """Start mission + gateway, yield a connected client, stop both on exit."""

    def __init__(
        self,
        *,
        scenario: str | Path = "red_uav_1v1.txt",
        observer: str = DEFAULT_OBSERVER,
        port: int | None = None,
        log_dir: Path | None = None,
        connect_timeout_s: float = 20.0,
        ready_timeout_s: float = 30.0,
        readiness_tracks: bool = True,
    ):
        self.assets = resolve_assets(scenario)
        missing = self.assets.missing()
        if missing:
            raise FileNotFoundError(f"AFSIM_ASSETS_MISSING:{missing}")
        self.observer = observer
        self.port = port or gateway_port()
        self.log_dir = Path(log_dir) if log_dir else None
        self.connect_timeout_s = connect_timeout_s
        self.ready_timeout_s = ready_timeout_s
        self.readiness_tracks = readiness_tracks
        self.run_id = str(uuid.uuid4())
        self.gateway: AfsimGateway | None = None
        self.mission: subprocess.Popen | None = None
        self.gateway_process: subprocess.Popen | None = None
        self._logs: list = []

    # -- process management -------------------------------------------------
    def _log(self, name: str):
        if self.log_dir is None:
            return subprocess.DEVNULL
        self.log_dir.mkdir(parents=True, exist_ok=True)
        handle = (self.log_dir / name).open("w", encoding="utf-8")
        self._logs.append(handle)
        return handle

    def _gateway_command(self) -> list[str]:
        assets = self.assets
        command = [
            str(assets.gateway_exe),
            "--config", str(assets.ini),
            "--run-id", self.run_id,
            "--side", "red",
            "--observer", self.observer,
            "--port", str(self.port),
            "--weapon-ranges", str(assets.weapon_ranges),
            "--airports", str(assets.airports),
            "--weapon-loadouts", str(assets.weapon_loadouts),
            "--result-timeout", "30",
        ]
        return command

    def __enter__(self) -> AfsimGateway:
        if not _port_is_free(self.port):
            raise RuntimeError(f"AFSIM_PORT_IN_USE:{self.port}")
        cwd = str(afsim_root() / "swdev")
        self.mission = subprocess.Popen(
            [str(self.assets.mission_exe), "-rt", str(self.assets.scenario)],
            cwd=cwd,
            stdout=self._log("mission.log"),
            stderr=subprocess.STDOUT,
        )
        time.sleep(3.0)
        if self.mission.poll() is not None:
            self._terminate()
            raise RuntimeError(
                f"AFSIM_MISSION_EXITED_AT_STARTUP:{self.mission.returncode}"
            )
        self.gateway_process = subprocess.Popen(
            self._gateway_command(),
            cwd=cwd,
            stdout=self._log("gateway.log"),
            stderr=subprocess.STDOUT,
        )
        deadline = time.monotonic() + self.connect_timeout_s
        while time.monotonic() < deadline:
            if self.gateway_process.poll() is not None:
                self._terminate()
                raise RuntimeError(
                    f"AFSIM_GATEWAY_EXITED:{self.gateway_process.returncode}"
                )
            try:
                self.gateway = AfsimGateway("127.0.0.1", self.port, self.run_id)
                break
            except OSError:
                time.sleep(0.25)
        if self.gateway is None:
            self._terminate()
            raise RuntimeError("AFSIM_GATEWAY_UNREACHABLE")
        self._wait_until_ready()
        return self.gateway

    def _wait_until_ready(self) -> None:
        deadline = time.monotonic() + self.ready_timeout_s
        while time.monotonic() < deadline:
            observation = self.gateway.observe()
            if observation.own_platforms:
                if not self.readiness_tracks or observation.tracks:
                    return
            time.sleep(0.5)
        # Not fatal: a scenario without tracks yet is legitimate for a passive
        # start; the caller sees the same observation it would have seen anyway.

    def __exit__(self, exc_type, exc, tb) -> None:
        self._terminate()

    def _terminate(self) -> None:
        if self.gateway is not None:
            try:
                self.gateway.close()
            except OSError:
                pass
            self.gateway = None
        for process in (self.gateway_process, self.mission):
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
        self.gateway_process = None
        self.mission = None
        for handle in self._logs:
            try:
                handle.close()
            except OSError:
                pass
        self._logs = []


def session_summary(assets: AfsimAssets) -> dict:
    return {
        "afsim_root": str(afsim_root()),
        "app_dir": str(app_dir()),
        "gateway_exe": str(assets.gateway_exe),
        "mission_exe": str(assets.mission_exe),
        "scenario": str(assets.scenario),
        "port": gateway_port(),
        "missing": assets.missing(),
    }


def dump_summary(path: Path, assets: AfsimAssets) -> None:
    path.write_text(
        json.dumps(session_summary(assets), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )