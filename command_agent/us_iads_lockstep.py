"""Non-invasive ZeroMQ lockstep adapter & 4-arm arbiter ablation for sealed ``us_iads_afsim``.

Guarantees
----------
1. Never writes to or modifies any file inside ``us_iads_afsim``; verifies all
   SHA-256 digests in both ``cog_freeze_manifest.json`` and ``cog_source_hashes.json``
   before and after execution.
2. Strict fog-of-war isolation: the C2 planner and arbiter see *only* the fused
   sensor features exported by ``AgentBuildDecisionState`` (identical schema to
   ``cog_decision_state.jsonl`` plus friendly shooter envelopes), never ground-truth
   ``TargetName`` / ``mald_decoy_*`` / ``cog_structured_events.csv``.
3. Implements the four orthogonal SCI ablation arms (``rule_only``, ``raw_llm``,
   ``syntax_fallback``, ``full_arbiter``) over the 420 s (84 x 5 s) multi-wave
   air-defense engagement.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from command_agent import geo
from command_agent.domain import Action, Observation, Receipt, utc_now
from command_agent.llm_config import resolve
from command_agent.memory import SharedMemory
from command_agent.metrics_paper import pass_at_k, pass_hat_k
from command_agent.run_metadata import build_run_metadata
from command_agent.zmq_gateway import AfsimZmqLockstepSession, afsim_root

DEFAULT_US_IADS_DIR = Path(
    r"G:\document\AFSIM_AI_Coder-main\show\afsim_scenarios\us_iads_afsim"
)

SHOOTER_COST = {
    "area_unit": 400.0,
    "area_unit_2": 400.0,
    "medium_unit": 120.0,
    "medium_unit_2": 120.0,
    "shorad_unit": 15.0,
    "shorad_unit_2": 15.0,
    "coyote_unit": 10.0,
    "coyote_unit_2": 10.0,
    "cram_unit": 2.0,
    "cram_unit_2": 2.0,
}

SHOOTER_MAX_RANGE_M = {
    "area_unit": 75_000.0,
    "area_unit_2": 75_000.0,
    "medium_unit": 38_000.0,
    "medium_unit_2": 38_000.0,
    "shorad_unit": 12_000.0,
    "shorad_unit_2": 12_000.0,
    "coyote_unit": 12_000.0,
    "coyote_unit_2": 12_000.0,
    "cram_unit": 4_500.0,
    "cram_unit_2": 4_500.0,
}

SHOOTER_ALT_CEILING_M = {
    "area_unit": 20_000.0,
    "area_unit_2": 20_000.0,
    "medium_unit": 16_000.0,
    "medium_unit_2": 16_000.0,
    "shorad_unit": 8_000.0,
    "shorad_unit_2": 8_000.0,
    "coyote_unit": 3_000.0,
    "coyote_unit_2": 3_000.0,
    "cram_unit": 3_000.0,
    "cram_unit_2": 3_000.0,
}

SHOOTER_MIN_AMMO = {
    name: (6 if name.startswith("cram_unit") else 1)
    for name in SHOOTER_MAX_RANGE_M
}

VALID_RADARS = frozenset({"sentinel_radar", "ltamds_radar"})


def verify_sealed_us_iads_hashes(scenario_dir: Path = DEFAULT_US_IADS_DIR) -> dict[str, Any]:
    """Verify every file pinned in both freeze manifests is byte-identical."""
    root = Path(scenario_dir)
    checked = 0
    mismatches: list[str] = []
    for manifest_name in ("cog_freeze_manifest.json", "cog_source_hashes.json"):
        manifest_path = root / manifest_name
        if not manifest_path.exists():
            mismatches.append(f"missing_manifest:{manifest_name}")
            continue
        expected_map = json.loads(manifest_path.read_text(encoding="utf-8"))
        for rel_name, expected_sha in expected_map.items():
            target = root / rel_name
            if not target.exists():
                mismatches.append(f"missing_file:{rel_name}")
                continue
            actual_sha = hashlib.sha256(target.read_bytes()).hexdigest()
            checked += 1
            if actual_sha != expected_sha:
                mismatches.append(f"hash_mismatch:{rel_name}:{actual_sha[:12]}!={expected_sha[:12]}")
    if mismatches:
        raise RuntimeError(f"SEALED_SCENARIO_INTEGRITY_ERROR:{mismatches}")
    return {"ok": True, "checked_files": checked, "scenario_dir": str(root)}


def _wsf_quote(value: str | Path) -> str:
    text = str(value).replace("\\", "/")
    return f'"{text}"'


def materialize_us_iads_wrapper(
    case_dir: Path,
    *,
    seed: int,
    run_id: str,
    port_file: Path,
    scenario_dir: Path = DEFAULT_US_IADS_DIR,
    initial_sim_time_s: float = 5.0,
    end_time_s: float = 420.0,
) -> Path:
    """Create a self-contained WSF wrapper in ``case_dir`` without touching ``scenario_dir``."""
    case_dir = Path(case_dir).resolve()
    (case_dir / "output").mkdir(parents=True, exist_ok=True)
    wrapper_path = case_dir / f"us_iads_seed{seed}_lockstep.txt"
    scen_posix = Path(scenario_dir).resolve().as_posix()
    port_posix = Path(port_file).resolve().as_posix()

    wsf_text = f"""# Auto-generated non-invasive ZMQ lockstep wrapper for sealed us_iads_afsim
file_path "{scen_posix}"
define_path_variable CASE us_iads_cog
log_file output/$(CASE).log

random_seed {int(seed)}
script_variables
   global int gCogScenarioSeed = {int(seed)};
end_script_variables

include cog_signatures.txt
include cog_sensors.txt
include cog_ew_threats.txt
include cog_weapons.txt
include cog_processors.txt
include cog_platforms.txt
include cog_waves.txt
include cog_observers.txt
include cog_deployment.txt
include cog_events.txt

# Replace autonomous C2 processor with lockstep agent C2 processor while preserving
# exact 0.5 s track feature updates & RNG stream
processor AGENT_LOCKSTEP_C2 WSF_TASK_PROCESSOR
   track_update_interval 0.5 sec
   update_interval 0.5 sec
   script_variables
      Map<string, int> mPending = Map<string, int>();
      Map<string, int> mShots = Map<string, int>();
      Map<string, double> mLastTask = Map<string, double>();
      Map<string, double> mShooterLast = Map<string, double>();
   end_script_variables

   on_update
      WsfPlatform asset = WsfSimulation.FindPlatform("protected_asset");
      WsfPlatform eoir = WsfSimulation.FindPlatform("eoir_node");
      if (asset.IsNull()) return;
      for (int i = 0; i < PLATFORM.MasterTrackList().Count(); i = i + 1)
      {{
         WsfTrack t = PLATFORM.MasterTrackList().TrackEntry(i);
         if (!t.IsValid() || !t.BelievedAlive() || !t.LocationValid() ||
             t.IFF_Friend() || !t.VelocityValid()) continue;
         double d = asset.GroundRangeTo(t);
         double speed = t.Speed();
         if (d > 75000.0 || speed < 15.0) continue;
         CogUpdateTrackFeatures(t, asset, eoir);
      }}
   end_on_update

   script void on_task_complete(WsfTask aTask)
      string key = aTask.TrackId().ToString();
      if (mPending.Exists(key) && mPending[key] > 0) mPending[key] = mPending[key] - 1;
      writeln("[COG_TASK_DONE] T=", TIME_NOW, " track=", key,
              " shooter=", aTask.AssigneeName());
   end_script

   script string AgentEngageTrack(string aTrackKey, string aShooterName)
      WsfTrack foundTrack = WsfTrack();
      bool hasTrack = false;
      for (int i = 0; i < PLATFORM.MasterTrackList().Count(); i = i + 1)
      {{
         WsfTrack t = PLATFORM.MasterTrackList().TrackEntry(i);
         if (t.IsValid() && t.BelievedAlive() && t.LocationValid() &&
             !t.IFF_Friend() && t.TrackId().ToString() == aTrackKey)
         {{
            foundTrack = t;
            hasTrack = true;
            break;
         }}
      }}
      if (!hasTrack) return "UNKNOWN_TRACK";
      WsfPlatform shooter = WsfSimulation.FindPlatform(aShooterName);
      if (shooter.IsNull() || shooter.DamageFactor() >= 1.0) return "UNKNOWN_SHOOTER";
      if (shooter.AuxDataBool("is_reloading")) return "SHOOTER_RELOADING";
      WsfWeapon weapon = shooter.Weapon("sam");
      int needed = 1;
      if (shooter.Type() == "DEMO_CRAM_NODE")
      {{
         weapon = shooter.Weapon("gun");
         needed = 6;
      }}
      if (!weapon.IsValid() || weapon.QuantityRemaining() < needed) return "INSUFFICIENT_AMMUNITION";
      if (shooter.GroundRangeTo(foundTrack) > shooter.AuxDataDouble("max_range_m")) return "OUT_OF_RANGE";
      if (!AssignTask(foundTrack, "ENGAGE", shooter)) return "ASSIGN_TASK_FAILED";
      int pending = 0;
      int shots = 0;
      if (mPending.Exists(aTrackKey)) pending = mPending[aTrackKey];
      if (mShots.Exists(aTrackKey)) shots = mShots[aTrackKey];
      mPending[aTrackKey] = pending + 1;
      mShots[aTrackKey] = shots + 1;
      mLastTask[aTrackKey] = TIME_NOW;
      mShooterLast[aShooterName] = TIME_NOW;
      return "ACCEPTED";
   end_script

   script string AgentBuildDecisionState()
      WsfPlatform c2 = PLATFORM;
      WsfPlatform sentinel = WsfSimulation.FindPlatform("sentinel_radar");
      WsfPlatform ltamds = WsfSimulation.FindPlatform("ltamds_radar");
      string sentinelState = "ACTIVE";
      string ltamdsState = "ACTIVE";
      if (sentinel.AuxDataBool("is_damaged")) sentinelState = "DAMAGED_OFFLINE";
      else if (TIME_NOW < gCogBlinkUntilSentinel) sentinelState = "EMCON_BLINK_OFF";
      if (ltamds.AuxDataBool("is_damaged")) ltamdsState = "DAMAGED_OFFLINE";
      else if (TIME_NOW < gCogBlinkUntilLtamds) ltamdsState = "EMCON_BLINK_OFF";
      double sentinelCooldown = gCogBlinkUntilSentinel - TIME_NOW;
      double ltamdsCooldown = gCogBlinkUntilLtamds - TIME_NOW;
      if (sentinelCooldown < 0.0) sentinelCooldown = 0.0;
      if (ltamdsCooldown < 0.0) ltamdsCooldown = 0.0;
      string line = write_str("{{\\"time_s\\":", TIME_NOW,
         ",\\"asset_hp\\":", gCogAssetHP,
         ",\\"defense_cost\\":", gCogDefenseCost,
         ",\\"radars\\":{{\\"sentinel_online\\":", sentinel.Sensor("search").IsOperational() && sentinel.Sensor("search").IsTurnedOn(),
         ",\\"sentinel_hp\\":", sentinel.AuxDataDouble("hp"),
         ",\\"sentinel_emcon_state\\":\\"", sentinelState, "\\",\\"sentinel_cooldown_s\\":", sentinelCooldown,
         ",\\"ltamds_online\\":", ltamds.Sensor("mf").IsOperational() && ltamds.Sensor("mf").IsTurnedOn(),
         ",\\"ltamds_hp\\":", ltamds.AuxDataDouble("hp"),
         ",\\"ltamds_emcon_state\\":\\"", ltamdsState, "\\",\\"ltamds_cooldown_s\\":", ltamdsCooldown,
         "}},\\"tracks\\":[");
      int count = 0;
      for (int i = 0; i < c2.MasterTrackList().Count(); i = i + 1)
      {{
         WsfTrack t = c2.MasterTrackList().TrackEntry(i);
         if (!t.IsValid() || !t.LocationValid() || !t.BelievedAlive() || t.IFF_Friend()) continue;
         string key = t.TrackId().ToString();
         double estRcs = -99.0;
         double rcsVariance = 0.0;
         double headingRate = 0.0;
         double altRate = 0.0;
         double closing = 0.0;
         double tta = -1.0;
         double radarAngle = -1.0;
         string eoirStatus = "UNCONFIRMED";
         double heading = t.Heading();
         if (gCogEstHeading.Exists(key)) heading = gCogEstHeading[key];
         if (gCogEstRcs.Exists(key)) estRcs = gCogEstRcs[key];
         if (gCogRcsVariance.Exists(key)) rcsVariance = gCogRcsVariance[key];
         if (gCogHeadingRate.Exists(key)) headingRate = gCogHeadingRate[key];
         if (gCogAltRate.Exists(key)) altRate = gCogAltRate[key];
         if (gCogClosingVelocity.Exists(key)) closing = gCogClosingVelocity[key];
         if (gCogTta.Exists(key)) tta = gCogTta[key];
         if (gCogRadarAngle.Exists(key)) radarAngle = gCogRadarAngle[key];
         if (gCogEoirStatus.Exists(key)) eoirStatus = gCogEoirStatus[key];
         int pending = 0;
         int shots = 0;
         if (mPending.Exists(key)) pending = mPending[key];
         if (mShots.Exists(key)) shots = mShots[key];
         double sentinelDist = -1.0;
         if (!sentinel.IsNull()) sentinelDist = sentinel.GroundRangeTo(t);
         double ltamdsDist = -1.0;
         if (!ltamds.IsNull()) ltamdsDist = ltamds.GroundRangeTo(t);
         if (count > 0) line = write_str(line, ",");
         line = write_str(line, "{{\\"id\\":\\"", key,
            "\\",\\"range_m\\":", c2.GroundRangeTo(t),
            ",\\"lat_deg\\":", t.Latitude(),
            ",\\"lon_deg\\":", t.Longitude(),
            ",\\"alt_m\\":", t.Altitude(),
            ",\\"speed_mps\\":", t.Speed(),
            ",\\"heading_deg\\":", heading,
            ",\\"est_rcs_dbsm\\":", estRcs,
            ",\\"rcs_valid\\":", gCogEstRcs.Exists(key),
            ",\\"rcs_variance\\":", rcsVariance,
            ",\\"heading_rate_deg_s\\":", headingRate,
            ",\\"alt_change_rate_mps\\":", altRate,
            ",\\"closing_velocity_mps\\":", closing,
            ",\\"tta_asset_s\\":", tta,
            ",\\"heading_to_radar_deg\\":", radarAngle,
            ",\\"sentinel_range_m\\":", sentinelDist,
            ",\\"ltamds_range_m\\":", ltamdsDist,
            ",\\"eoir_status\\":\\"", eoirStatus,
            "\\",\\"pending_tasks\\":", pending,
            ",\\"shots_assigned\\":", shots, "}}");
         count = count + 1;
      }}
      line = write_str(line, "],\\"units\\":[");
      Array<string> names = Array<string>();
      names.PushBack("area_unit"); names.PushBack("area_unit_2");
      names.PushBack("medium_unit"); names.PushBack("medium_unit_2");
      names.PushBack("shorad_unit"); names.PushBack("shorad_unit_2");
      names.PushBack("coyote_unit"); names.PushBack("coyote_unit_2");
      names.PushBack("cram_unit"); names.PushBack("cram_unit_2");
      for (int j = 0; j < names.Size(); j = j + 1)
      {{
         WsfPlatform unit = WsfSimulation.FindPlatform(names[j]);
         WsfWeapon weapon = unit.Weapon("sam");
         if (unit.Type() == "DEMO_CRAM_NODE") weapon = unit.Weapon("gun");
         if (j > 0) line = write_str(line, ",");
         line = write_str(line, "{{\\"id\\":\\"", names[j],
            "\\",\\"ammo\\":", weapon.QuantityRemaining(),
            ",\\"reloading\\":", unit.AuxDataBool("is_reloading"),
            ",\\"max_range_m\\":", unit.AuxDataDouble("max_range_m"), "}}");
      }}
      line = write_str(line, "]}}");
      return line;
   end_script
end_processor

edit platform red_c2
   delete processor tasks
   add processor tasks AGENT_LOCKSTEP_C2
   end_processor
end_platform

zmq_lockstep_interface
   rep_endpoint "tcp://127.0.0.1:0"
   port_file "{port_posix}"
   run_id "{run_id}"
   side red
   observer red_c2
   initial_sim_time {initial_sim_time_s} sec
   result_timeout 90.0 sec
   domain_state_platform red_c2
   domain_state_processor tasks
   domain_state_script AgentBuildDecisionState
end_zmq_lockstep_interface

end_time {end_time_s} sec
"""
    wrapper_path.write_text(wsf_text, encoding="utf-8")
    return wrapper_path


@dataclass(frozen=True)
class C2Order:
    tool_id: str  # "IADS_ENGAGE" or "RADAR_BLINK"
    arguments: dict[str, Any]
    rationale: str = ""


def _own_unit_coords(observation: Observation) -> dict[str, tuple[float, float]]:
    return {
        p.platform_id: (p.latitude_deg, p.longitude_deg)
        for p in observation.own_platforms
        if p.alive
    }


def _shooter_distance_m(
    shooter_id: str,
    track: dict[str, Any],
    unit_coords: dict[str, tuple[float, float]],
) -> float:
    lat = track.get("lat_deg")
    lon = track.get("lon_deg")
    if shooter_id in unit_coords and isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
        u_lat, u_lon = unit_coords[shooter_id]
        return geo.distance_m(u_lat, u_lon, float(lat), float(lon))
    return float(track.get("range_m") or 999_999.0)


def detect_inbound_arm_radars(
    domain_state: dict[str, Any],
    *,
    already_blinked: bool = False,
) -> list[str]:
    """Identify active radar to blink against inbound ARM / SEAD launch profile (fog-of-war)."""
    radars = domain_state.get("radars") or {}
    tracks = domain_state.get("tracks") or []
    sentinel_active = (
        bool(radars.get("sentinel_online"))
        and str(radars.get("sentinel_emcon_state") or "") == "ACTIVE"
    )
    ltamds_active = (
        bool(radars.get("ltamds_online"))
        and str(radars.get("ltamds_emcon_state") or "") == "ACTIVE"
    )
    if not sentinel_active or not ltamds_active:
        return []
    for trk in tracks:
        speed = float(trk.get("speed_mps") or 0.0)
        alt = float(trk.get("alt_m") or 0.0)
        raw_dist = trk.get("sentinel_range_m")
        dist = float(raw_dist if raw_dist is not None and float(raw_dist) > 0 else trk.get("range_m") or 999_999.0)
        angle = float(trk.get("heading_to_radar_deg") if trk.get("heading_to_radar_deg") is not None else 90.0)
        # 1) Detected supersonic/hypersonic ARM inbound (>650 m/s inside 26 km)
        if speed > 650.0 and 0.0 < dist <= 26_000.0 and (angle < 0.0 or angle <= 30.0):
            return ["sentinel_radar"]
        # 2) Pop-up medium-altitude SEAD release profile inside 26 km (pure kinematics, once per run)
        if not already_blinked and 200.0 <= speed <= 300.0 and 2500.0 <= alt <= 4500.0 and 12_000.0 <= dist <= 26_000.0:
            return ["sentinel_radar"]
    return []


def c2_rule_plan(
    domain_state: dict[str, Any],
    observation: Observation,
    *,
    max_orders: int = 14,
    already_blinked: bool = False,
) -> list[C2Order]:
    """Symbolic layered IADS C2 policy + radar EMCON blink + decoy fire discipline."""
    orders: list[C2Order] = []
    unit_coords = _own_unit_coords(observation)

    # 1. Survival priority: blink active radar before inbound ARM reaches 12 km seeker gate
    for radar_id in detect_inbound_arm_radars(domain_state, already_blinked=already_blinked):
        orders.append(C2Order(
            tool_id="RADAR_BLINK",
            arguments={"radar_id": radar_id, "duration_s": 35.0},
            rationale=f"EMCON blink {radar_id} against inbound SEAD/ARM threat",
        ))

    units_by_id: dict[str, dict[str, Any]] = {
        str(u.get("id")): dict(u)
        for u in (domain_state.get("units") or [])
    }
    reserved_ammo: Counter[str] = Counter()
    shooter_tasks: Counter[str] = Counter()

    tracks = list(domain_state.get("tracks") or [])
    scored_tracks: list[tuple[float, dict[str, Any]]] = []
    for trk in tracks:
        d = float(trk.get("range_m") or 999_999.0)
        speed = float(trk.get("speed_mps") or 0.0)
        alt = float(trk.get("alt_m") or 0.0)
        eoir = str(trk.get("eoir_status") or "UNCONFIRMED")
        tta = float(trk.get("tta_asset_s") or -1.0)
        rcs_var = float(trk.get("rcs_variance") or 0.0)
        pending = int(trk.get("pending_tasks") or 0)
        shots = int(trk.get("shots_assigned") or 0)

        if d > 75_000.0 or speed < 15.0:
            continue
        if eoir == "LOW_IR_SUSPECT_DECOY":
            continue
        if tta < 0.0:
            closing = max(20.0, float(trk.get("closing_velocity_mps") or 20.0))
            tta = d / closing
        if d > 35_000.0 and tta > 1000.0 and eoir != "HIGH_IR_THREAT":
            continue
        if d >= 15_000.0 and alt < 130.0 and 60.0 <= speed < 200.0 and d > 4_500.0:
            continue

        eo_confirmed = eoir == "HIGH_IR_THREAT"
        decoy_suspect = (
            not eo_confirmed
            and 180.0 <= speed <= 300.0
            and (tta > 45.0 or rcs_var > 7.5)
        )
        # Hold fire on suspected decoy at medium/long range if already probed once or high RCS variance
        if decoy_suspect and d > 15_000.0 and (shots >= 1 or rcs_var > 9.0):
            continue
        if alt < 700.0 and not eo_confirmed and tta > 45.0 and shots >= 1:
            continue

        closing_ratio = min(1.0, float(trk.get("closing_velocity_mps") or 20.0) / max(speed, 1.0))
        score = 50.0 / (1.0 + max(0.0, tta) / 45.0) + 25.0 * closing_ratio
        if alt < 1500.0:
            score += 15.0
        if eo_confirmed:
            score += 15.0
        if decoy_suspect:
            score -= 10.0
        if score < 8.0 and tta > 45.0:
            continue

        emergency = tta <= 35.0 and speed >= 250.0 and score >= 35.0
        if pending >= 1 and not emergency:
            continue
        if pending >= 2 or shots >= 4:
            continue
        scored_tracks.append((score, trk))

    scored_tracks.sort(key=lambda item: -item[0])

    for score, trk in scored_tracks:
        if len(orders) >= max_orders:
            break
        key = str(trk.get("id") or "")
        d = float(trk.get("range_m") or 999_999.0)
        speed = float(trk.get("speed_mps") or 0.0)
        alt = float(trk.get("alt_m") or 0.0)
        tta = float(trk.get("tta_asset_s") or 999.0)
        pending = int(trk.get("pending_tasks") or 0)
        shots = int(trk.get("shots_assigned") or 0)
        emergency = 0.0 < tta <= 35.0 and speed >= 250.0 and score >= 35.0

        if d >= 35_000.0:
            candidates = ("area_unit", "area_unit_2")
        elif d >= 15_000.0:
            if speed > 650.0 or (speed > 380.0 and alt < 3000.0):
                continue
            candidates = ("medium_unit", "medium_unit_2")
        elif d >= 4_500.0:
            if speed > 650.0 and d > 6_000.0:
                continue
            if speed < 120.0:
                candidates = ("coyote_unit", "coyote_unit_2")
            else:
                candidates = ("shorad_unit", "shorad_unit_2")
        else:
            if 0.0 < tta < 10.0:
                continue
            candidates = ("cram_unit", "cram_unit_2")

        # Each shooter's COG_IADS_LAUNCH processor fires queued tasks every ~1.3s,
        # so up to 3 tasks can be queued per shooter within one 5s lockstep cycle.
        chosen_for_track = 0
        wanted = 2 if (emergency and pending == 0 and shots < 3) else 1
        ordered_candidates = sorted(candidates, key=lambda sid: shooter_tasks[sid])
        for shooter_id in ordered_candidates:
            if chosen_for_track >= wanted or len(orders) >= max_orders:
                break
            max_q = 4 if shooter_id.startswith("cram_unit") else 3
            if shooter_tasks[shooter_id] >= max_q:
                continue
            unit = units_by_id.get(shooter_id)
            if unit is None or bool(unit.get("reloading")):
                continue
            needed = SHOOTER_MIN_AMMO[shooter_id]
            avail = int(float(unit.get("ammo") or 0)) - reserved_ammo[shooter_id]
            if avail < needed:
                continue
            if alt > SHOOTER_ALT_CEILING_M[shooter_id]:
                continue
            s_dist = _shooter_distance_m(shooter_id, trk, unit_coords)
            if s_dist > SHOOTER_MAX_RANGE_M[shooter_id]:
                continue
            orders.append(C2Order(
                tool_id="IADS_ENGAGE",
                arguments={"track_id": key, "shooter_id": shooter_id},
                rationale=f"Layered TEWA score={score:.1f} d={d:.0f}m",
            ))
            shooter_tasks[shooter_id] += 1
            reserved_ammo[shooter_id] += needed
            chosen_for_track += 1

    return orders


def validate_c2_order(
    order: C2Order,
    domain_state: dict[str, Any],
    observation: Observation,
    reserved_ammo: Counter[str],
) -> tuple[bool, str]:
    """L1 physical & schema contract check for a single C2 order."""
    if order.tool_id == "RADAR_BLINK":
        radar_id = str(order.arguments.get("radar_id") or "")
        if radar_id not in VALID_RADARS:
            return False, f"unknown_radar:{radar_id}"
        radars = domain_state.get("radars") or {}
        prefix = "sentinel" if radar_id == "sentinel_radar" else "ltamds"
        if str(radars.get(f"{prefix}_emcon_state") or "") == "DAMAGED_OFFLINE":
            return False, f"radar_damaged:{radar_id}"
        return True, "ok"

    if order.tool_id == "IADS_ENGAGE":
        track_id = str(order.arguments.get("track_id") or "")
        shooter_id = str(order.arguments.get("shooter_id") or "")
        if shooter_id not in SHOOTER_MAX_RANGE_M:
            return False, f"unknown_shooter:{shooter_id}"
        trk = next(
            (item for item in (domain_state.get("tracks") or []) if str(item.get("id")) == track_id),
            None,
        )
        if trk is None:
            return False, f"unknown_track:{track_id}"
        unit = next(
            (item for item in (domain_state.get("units") or []) if str(item.get("id")) == shooter_id),
            None,
        )
        if unit is None or bool(unit.get("reloading")):
            return False, f"shooter_reloading:{shooter_id}"
        needed = SHOOTER_MIN_AMMO[shooter_id]
        avail = int(float(unit.get("ammo") or 0)) - reserved_ammo[shooter_id]
        if avail < needed:
            return False, f"insufficient_ammo:{shooter_id}"
        alt = float(trk.get("alt_m") or 0.0)
        if alt > SHOOTER_ALT_CEILING_M[shooter_id]:
            return False, f"above_ceiling:{shooter_id}:{alt:.0f}"
        unit_coords = _own_unit_coords(observation)
        s_dist = _shooter_distance_m(shooter_id, trk, unit_coords)
        if s_dist > SHOOTER_MAX_RANGE_M[shooter_id]:
            return False, f"out_of_range:{shooter_id}:{s_dist:.0f}"
        return True, "ok"

    return False, f"unknown_tool:{order.tool_id}"


C2_SYSTEM_PROMPT = """You are the Red Integrated Air Defense System (IADS) C2 commander in an AFSIM 2.9 simulation.
You observe ONLY fog-of-war radar/EOIR track features and friendly unit states (never ground-truth identities).
Available actions (return 0 to 12 orders per 5-second cycle):
1. {"tool_id": "RADAR_BLINK", "arguments": {"radar_id": "sentinel_radar", "duration_s": 30}}
   - Blink ACTIVE sentinel_radar (while keeping ltamds_radar active) when an inbound high-speed anti-radiation missile (speed_mps > 650 and sentinel_range_m <= 26000) threatens it.
2. {"tool_id": "IADS_ENGAGE", "arguments": {"track_id": "<exact track id>", "shooter_id": "<unit id>"}}
   - Layered shooters & envelopes (cost per shot):
     * area_unit, area_unit_2: max_range 75000m, ceiling 20000m, cost 400 (use for >=35km real threats)
     * medium_unit, medium_unit_2: max_range 38000m, ceiling 16000m, cost 120 (use for 15-35km subsonic/supersonic <=650m/s)
     * shorad_unit, shorad_unit_2: max_range 12000m, ceiling 8000m, cost 15 (use for 4.5-12km, speed >=120m/s)
     * coyote_unit, coyote_unit_2: max_range 12000m, ceiling 3000m, cost 10 (use for 4.5-12km slow UAVs <120m/s)
     * cram_unit, cram_unit_2: max_range 4500m, ceiling 3000m, ammo>=6 per salvo, cost 2 (terminal <4.5km, tta_asset_s >= 10)
   - Fire discipline: Do NOT engage tracks with eoir_status == "LOW_IR_SUSPECT_DECOY". Avoid wasting area/medium missiles on unconfirmed 180-300 m/s tracks with high rcs_variance (>8) when tta_asset_s > 45. Do not re-task tracks that already have pending_tasks >= 1 unless tta_asset_s <= 35.
Output ONE valid JSON object and nothing else:
{"orders": [{"tool_id": "...", "arguments": {...}}], "rationale": "short summary"}
"""


class DeepSeekIadsC2Planner:
    """Cloud LLM C2 planner for ``us_iads_afsim``."""

    def __init__(
        self,
        *,
        timeout: float = 25.0,
        temperature: float = 0.0,
        strict_raw_mode: bool = False,
        config_path: str | None = None,
    ):
        self.api_key = resolve("deepseek", "api_key", None, "DEEPSEEK_API_KEY", "", config_path)
        self.base_url = resolve(
            "deepseek", "base_url", None, "DEEPSEEK_BASE_URL",
            "https://api.deepseek.com", config_path,
        ).rstrip("/")
        self.model = resolve("deepseek", "model", None, "DEEPSEEK_MODEL", "deepseek-chat", config_path)
        self.timeout = timeout
        self.temperature = temperature
        self.strict_raw_mode = strict_raw_mode
        self.last_model_resolved: str | None = None
        self.last_usage: dict[str, Any] | None = None
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="iads-llm")

    def close(self) -> None:
        with self._lock:
            self._pool.shutdown(wait=False, cancel_futures=True)

    def _rotate_pool(self) -> None:
        with self._lock:
            old = self._pool
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="iads-llm")
        old.shutdown(wait=False, cancel_futures=True)

    def _compact_prompt_state(
        self,
        domain_state: dict[str, Any],
        observation: Observation,
        memory_notes: list[str],
    ) -> str:
        unit_coords = _own_unit_coords(observation)
        tracks = list(domain_state.get("tracks") or [])
        # Sort by urgency (ARM threat + shortest TTA) and cap at 14 tracks so prompt stays concise
        tracks.sort(key=lambda t: (
            0 if float(t.get("speed_mps") or 0) > 650 else 1,
            float(t.get("tta_asset_s") or 9999.0) if float(t.get("tta_asset_s") or -1) > 0 else 9999.0,
            float(t.get("range_m") or 999999.0),
        ))
        compact_tracks = []
        for t in tracks[:14]:
            # Compute exact shooter-ring distances from own platform coords (fog-of-war safe)
            in_range = [
                uid for uid, max_r in SHOOTER_MAX_RANGE_M.items()
                if _shooter_distance_m(uid, t, unit_coords) <= max_r
                and float(t.get("alt_m") or 0.0) <= SHOOTER_ALT_CEILING_M[uid]
            ]
            compact_tracks.append({
                "id": t.get("id"),
                "range_m": round(float(t.get("range_m") or 0.0), 0),
                "alt_m": round(float(t.get("alt_m") or 0.0), 0),
                "speed_mps": round(float(t.get("speed_mps") or 0.0), 1),
                "tta_asset_s": round(float(t.get("tta_asset_s") or -1.0), 1),
                "sentinel_range_m": round(float(t.get("sentinel_range_m") or -1.0), 0),
                "heading_to_radar_deg": round(float(t.get("heading_to_radar_deg") or -1.0), 1),
                "est_rcs_dbsm": round(float(t.get("est_rcs_dbsm") or -99.0), 1),
                "rcs_variance": round(float(t.get("rcs_variance") or 0.0), 2),
                "eoir_status": t.get("eoir_status"),
                "pending_tasks": t.get("pending_tasks", 0),
                "shots_assigned": t.get("shots_assigned", 0),
                "eligible_shooters": in_range,
            })
        payload: dict[str, Any] = {
            "time_s": domain_state.get("time_s"),
            "asset_hp": domain_state.get("asset_hp"),
            "defense_cost": domain_state.get("defense_cost"),
            "radars": domain_state.get("radars"),
            "units": domain_state.get("units"),
            "tracks": compact_tracks,
        }
        if memory_notes:
            payload["arbiter_memory_notes"] = memory_notes[-3:]
        return json.dumps(payload, ensure_ascii=False)

    def _call_http(self, user_text: str) -> tuple[list[C2Order], str | None, dict[str, Any] | None]:
        if not self.api_key:
            raise RuntimeError("DEEPSEEK_API_KEY is not set")
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": C2_SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
            ],
            "temperature": self.temperature,
            "max_tokens": 1200,
            "stream": False,
        }
        if ".aliyuncs.com" in self.base_url:
            body["enable_thinking"] = False
        tries = 1 if self.strict_raw_mode else 2
        last_err: Exception | None = None
        for attempt in range(tries):
            endpoint = (
                self.base_url
                if self.base_url.endswith("/chat/completions")
                else f"{self.base_url}/chat/completions"
            )
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(body).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                    "User-Agent": "command-agent/1.0",
                },
                method="POST",
            )
            try:
                host = (req.host or "").split(":")[0].lower()
                if host in {"127.0.0.1", "localhost"} or host.endswith((".aliyuncs.com", ".cn", ".volces.com")):
                    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                    resp_ctx = opener.open(req, timeout=self.timeout)
                else:
                    resp_ctx = urllib.request.urlopen(req, timeout=self.timeout)
                with resp_ctx as resp:
                    raw_resp = json.loads(resp.read().decode("utf-8"))
                model_resolved = raw_resp.get("model") if isinstance(raw_resp.get("model"), str) else None
                usage = raw_resp.get("usage") if isinstance(raw_resp.get("usage"), dict) else None
                content = str(raw_resp["choices"][0]["message"]["content"]).strip()
                orders = self._parse_orders(content)
                return orders, model_resolved, usage
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt >= tries - 1:
                    raise
        raise RuntimeError(str(last_err))

    @staticmethod
    def _parse_orders(text: str) -> list[C2Order]:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("IADS_INVALID_JSON")
        raw = text[start:end + 1]
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            repaired = re.sub(r",\s*([}\]])", r"\1", raw)
            obj = json.loads(repaired)
        raw_orders = obj.get("orders")
        if not isinstance(raw_orders, list):
            raise ValueError("IADS_MISSING_ORDERS_LIST")
        orders: list[C2Order] = []
        for item in raw_orders[:14]:
            if not isinstance(item, dict):
                raise ValueError("IADS_ORDER_NOT_DICT")
            tool_id = str(item.get("tool_id") or "")
            args = item.get("arguments")
            if not isinstance(args, dict):
                raise ValueError("IADS_ARGUMENTS_NOT_DICT")
            orders.append(C2Order(tool_id=tool_id, arguments=dict(args)))
        return orders

    def plan(
        self,
        domain_state: dict[str, Any],
        observation: Observation,
        memory_notes: list[str],
        *,
        budget_ms: float | None = None,
    ) -> tuple[list[C2Order] | None, dict[str, Any]]:
        user_text = self._compact_prompt_state(domain_state, observation, memory_notes)
        t0 = time.perf_counter()
        with self._lock:
            pool = self._pool
        future = pool.submit(self._call_http, user_text)
        timeout_s = None if budget_ms is None else max(0.05, budget_ms / 1000.0)
        try:
            orders, model_resolved, usage = future.result(timeout=timeout_s)
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if model_resolved:
                self.last_model_resolved = model_resolved
            if usage:
                self.last_usage = usage
            return orders, {
                "status": "ok",
                "latency_ms": dt_ms,
                "model_resolved": self.last_model_resolved,
                "prompt_tokens": usage.get("prompt_tokens") if usage else None,
                "completion_tokens": usage.get("completion_tokens") if usage else None,
            }
        except FutureTimeoutError:
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self._rotate_pool()
            return None, {
                "status": "api_timeout",
                "latency_ms": dt_ms,
                "model_resolved": self.last_model_resolved,
                "prompt_tokens": None,
                "completion_tokens": None,
            }
        except ValueError as exc:
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return None, {
                "status": "json_error",
                "error": str(exc),
                "latency_ms": dt_ms,
                "model_resolved": self.last_model_resolved,
                "prompt_tokens": None,
                "completion_tokens": None,
            }
        except Exception as exc:  # noqa: BLE001
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return None, {
                "status": "api_error",
                "error": str(exc),
                "latency_ms": dt_ms,
                "model_resolved": self.last_model_resolved,
                "prompt_tokens": None,
                "completion_tokens": None,
            }


def _parse_post_run_metrics(case_dir: Path, final_domain_state: dict[str, Any] | None) -> dict[str, Any]:
    """Post-hoc truth evaluation from ``output/us_iads_cog.evt`` & ``mission.log``."""
    evt_path = case_dir / "output" / "us_iads_cog.evt"
    console_path = case_dir / "mission.log"
    console = console_path.read_text(encoding="utf-8", errors="replace") if console_path.exists() else ""

    fires: Counter[str] = Counter()
    decoy_fires: Counter[str] = Counter()
    arm_fires = 0
    if evt_path.exists():
        with evt_path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                m = re.match(r"^([\d.]+)\s+([A-Z_]+)\s+(\S+)(?:\s+(\S+))?", line)
                if not m:
                    continue
                _, ev_type, src, tgt = m[1], m[2], m[3], m[4] or ""
                if ev_type == "WEAPON_FIRED":
                    if src in SHOOTER_COST:
                        fires[src] += 1
                        if tgt.startswith("mald_decoy_"):
                            decoy_fires[src] += 1
                    elif src == "blue_arm_aircraft":
                        arm_fires += 1

    def _cost_of(counter: Counter[str]) -> float:
        total = 0.0
        for shooter, cnt in counter.items():
            if shooter.startswith("cram_unit"):
                total += 2.0 * (cnt / 6.0)
            else:
                total += SHOOTER_COST[shooter] * cnt
        return round(total, 2)

    total_cost = _cost_of(fires)
    decoy_waste = _cost_of(decoy_fires)
    asset_hp = float((final_domain_state or {}).get("asset_hp", 100.0))
    if "[COG_ASSET_DESTROYED]" in console:
        asset_hp = 0.0
    leakers = len(re.findall(r"\[COG_ASSET_DAMAGE\]", console))
    radar_damage = len(re.findall(r"\[COG_RADAR_DAMAGE\]", console))
    arm_seeker_lost = len(re.findall(r"\[COG_ARM_SEEKER_LOST\]", console))
    emcon_blinks = len(re.findall(r"\[COG_EMCON_START\]", console))
    radars = (final_domain_state or {}).get("radars") or {}
    radar_survived = sum(
        1 for prefix in ("sentinel", "ltamds")
        if float(radars.get(f"{prefix}_hp", 60.0)) > 0.0
    )
    return {
        "Asset_Final_HP": asset_hp,
        "Asset_Survived": asset_hp > 0.0,
        "Total_Defense_Cost": total_cost,
        "Decoy_Wasted_Cost": decoy_waste,
        "Decoy_Waste_Ratio": round(decoy_waste / total_cost, 4) if total_cost > 0 else 0.0,
        "Leaker_Count": leakers,
        "Radar_Damage_Events": radar_damage,
        "Radar_Survival_Count": radar_survived,
        "ARM_Fires": arm_fires,
        "ARM_Seeker_Lost": arm_seeker_lost,
        "EMCON_Blink_Count": emcon_blinks,
    }


def run_us_iads_case(
    arbiter_mode: str,
    seed: int,
    *,
    replicate_idx: int = 1,
    out_root: Path,
    scenario_dir: Path = DEFAULT_US_IADS_DIR,
    step_seconds: float = 5.0,
    max_cycles: int = 84,
    tau_max_ms: float = 15_000.0,
    resume: bool = False,
    planner_override: Any | None = None,
) -> dict[str, Any]:
    """Run one 420-second ``us_iads_afsim`` cognitive defense episode under ZMQ lockstep."""
    if arbiter_mode not in {"rule_only", "raw_llm", "syntax_fallback", "full_arbiter"}:
        raise ValueError(f"INVALID_ARBITER_MODE:{arbiter_mode}")

    case_name = f"{arbiter_mode}-seed{seed}" + (f"-r{replicate_idx}" if replicate_idx != 1 else "")
    case_dir = Path(out_root) / case_name
    transcript_path = case_dir / "transcript.json"
    if resume and transcript_path.exists():
        try:
            cached = json.loads(transcript_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("schema_version") == "us-iads-transcript-v1":
                return cached
        except (OSError, json.JSONDecodeError):
            pass

    verify_sealed_us_iads_hashes(scenario_dir)
    case_dir.mkdir(parents=True, exist_ok=True)
    port_file = case_dir / "zmq_port_handshake.json"
    run_id = f"us-iads-{case_name}"
    wrapper_path = materialize_us_iads_wrapper(
        case_dir,
        seed=seed,
        run_id=run_id,
        port_file=port_file,
        scenario_dir=scenario_dir,
        initial_sim_time_s=step_seconds,
        end_time_s=step_seconds * max_cycles,
    )

    llm_planner: DeepSeekIadsC2Planner | None = None
    if arbiter_mode != "rule_only" and planner_override is None:
        llm_planner = DeepSeekIadsC2Planner(
            timeout=25.0,
            temperature=0.0,
            strict_raw_mode=(arbiter_mode == "raw_llm"),
        )

    memory = SharedMemory() if arbiter_mode == "full_arbiter" else None
    cycles_log: list[dict[str, Any]] = []
    triggers: list[dict[str, str]] = []
    unaddressed_urgent_streak = 0
    l3_cooldown = 0
    blink_issued = False
    final_domain_state: dict[str, Any] | None = None

    started = time.perf_counter()
    try:
        with AfsimZmqLockstepSession(
            scenario=wrapper_path,
            seed=seed,
            log_dir=case_dir,
            run_id=run_id,
            already_materialized=True,
            port_file=port_file,
            cwd=case_dir,
            startup_timeout_s=30.0,
        ) as gateway:
            for cycle_idx in range(1, max_cycles + 1):
                if gateway.is_terminal():
                    break
                obs = gateway.observe()
                domain_state = gateway.last_domain_state or {}
                final_domain_state = domain_state
                if float(domain_state.get("asset_hp", 100.0)) <= 0.0:
                    break

                tracks = domain_state.get("tracks") or []
                has_tracks = len(tracks) > 0
                arm_radars = detect_inbound_arm_radars(
                    domain_state, already_blinked=blink_issued,
                )

                executed_source = "rule_only"
                arbiter_triggered = False
                arbiter_tier = "none"
                arbiter_reason: str | None = None
                arbiter_action = "none"
                planner_status = "skipped_rule_only"
                latency_ms = 0.0
                prompt_tokens = None
                completion_tokens = None
                proposed_count = 0
                pruned_count = 0
                orders: list[C2Order] = []

                if arbiter_mode == "rule_only":
                    orders = c2_rule_plan(domain_state, obs, already_blinked=blink_issued)
                    proposed_count = len(orders)
                elif not has_tracks and not arm_radars:
                    # Quiet airspace: skip redundant LLM call to avoid empty-sky noise
                    orders = []
                    executed_source = "llm"
                    planner_status = "skipped_empty_airspace"
                else:
                    notes = list(memory.notes) if memory is not None else []
                    budget = tau_max_ms if arbiter_mode == "full_arbiter" else None
                    if planner_override is not None:
                        orders_or_none, info = planner_override(domain_state, obs, notes, budget_ms=budget)
                    else:
                        assert llm_planner is not None
                        orders_or_none, info = llm_planner.plan(
                            domain_state, obs, notes, budget_ms=budget,
                        )
                    planner_status = str(info.get("status") or "ok")
                    latency_ms = float(info.get("latency_ms") or 0.0)
                    prompt_tokens = info.get("prompt_tokens")
                    completion_tokens = info.get("completion_tokens")

                    if orders_or_none is None:
                        if arbiter_mode == "raw_llm":
                            orders = []
                            executed_source = "noop_on_raw_fail"
                        elif planner_status == "api_timeout" and arbiter_mode == "full_arbiter":
                            orders = c2_rule_plan(domain_state, obs, already_blinked=blink_issued)
                            executed_source = "rule_fallback"
                            arbiter_triggered = True
                            arbiter_tier = "L2_time_budget"
                            arbiter_reason = "latency_exceeded"
                            arbiter_action = "timeout_fallback"
                            triggers.append({"tier": arbiter_tier, "reason": arbiter_reason})
                        else:
                            orders = c2_rule_plan(domain_state, obs, already_blinked=blink_issued)
                            executed_source = "rule_fallback"
                            arbiter_triggered = True
                            arbiter_tier = "L1_syntax_contract"
                            arbiter_reason = planner_status
                            arbiter_action = "fallback_full_plan"
                            triggers.append({"tier": arbiter_tier, "reason": arbiter_reason})
                    else:
                        proposed_count = len(orders_or_none)
                        executed_source = "llm"
                        if arbiter_mode == "raw_llm":
                            orders = orders_or_none
                        else:
                            # L1 step-level physical contract pruning
                            valid_orders: list[C2Order] = []
                            reserved_ammo: Counter[str] = Counter()
                            first_bad_reason: str | None = None
                            for cand in orders_or_none:
                                ok, reason = validate_c2_order(cand, domain_state, obs, reserved_ammo)
                                if ok:
                                    valid_orders.append(cand)
                                    if cand.tool_id == "IADS_ENGAGE":
                                        sid = str(cand.arguments["shooter_id"])
                                        reserved_ammo[sid] += SHOOTER_MIN_AMMO[sid]
                                else:
                                    pruned_count += 1
                                    if first_bad_reason is None:
                                        first_bad_reason = reason

                            if pruned_count > 0:
                                arbiter_triggered = True
                                arbiter_tier = "L1_syntax_contract"
                                arbiter_reason = first_bad_reason or "invalid_tool_args"
                                triggers.append({"tier": arbiter_tier, "reason": arbiter_reason})
                                if valid_orders:
                                    orders = valid_orders
                                    executed_source = "llm_pruned"
                                    arbiter_action = "prune_invalid_steps"
                                else:
                                    orders = c2_rule_plan(domain_state, obs, already_blinked=blink_issued)
                                    executed_source = "rule_replan"
                                    arbiter_action = "replan_full_plan"
                            else:
                                orders = valid_orders

                        # L3 C2 Cognitive Stagnation & Survival Monitor (full_arbiter only)
                        # Surgical intervention: preserve valid LLM fire discipline while
                        # injecting missing ARM EMCON blinks, dropping EOIR-confirmed decoy
                        # shots, or filling unengaged urgent leakers (TTA <= 38 s).
                        if arbiter_mode == "full_arbiter" and l3_cooldown <= 0:
                            blinked_radars = {
                                str(o.arguments.get("radar_id"))
                                for o in orders if o.tool_id == "RADAR_BLINK"
                            }
                            engaged_ids = {
                                str(o.arguments.get("track_id"))
                                for o in orders if o.tool_id == "IADS_ENGAGE"
                            }
                            decoy_ids = {
                                str(t.get("id"))
                                for t in tracks
                                if str(t.get("eoir_status")) == "LOW_IR_SUSPECT_DECOY"
                            }
                            decoy_targeted = any(tid in decoy_ids for tid in engaged_ids)
                            missed_arm = [r for r in arm_radars if r not in blinked_radars]
                            urgent_unengaged = [
                                str(t.get("id"))
                                for t in tracks
                                if 0.0 < float(t.get("tta_asset_s") or 999.0) <= 38.0
                                and int(t.get("pending_tasks") or 0) == 0
                                and str(t.get("eoir_status")) != "LOW_IR_SUSPECT_DECOY"
                                and str(t.get("id")) not in engaged_ids
                            ]
                            if urgent_unengaged:
                                unaddressed_urgent_streak += 1
                            else:
                                unaddressed_urgent_streak = 0

                            urgent_trigger = bool(urgent_unengaged) and (
                                len(orders) == 0 or unaddressed_urgent_streak >= 2
                            )
                            if missed_arm or decoy_targeted or urgent_trigger:
                                l3_modified = False
                                note = ""
                                if missed_arm:
                                    blink_order = C2Order(
                                        tool_id="RADAR_BLINK",
                                        arguments={"radar_id": missed_arm[0], "duration_s": 35.0},
                                        rationale="L3 surgical EMCON blink against inbound ARM",
                                    )
                                    orders = [blink_order] + list(orders)
                                    arbiter_reason = "unblinked_arm_threat"
                                    note = (
                                        f"L3 C2 takeover at T={obs.sim_time_s:.0f}s: inbound ARM/SEAD "
                                        f"threatened {missed_arm[0]} without RADAR_BLINK. Blink active "
                                        f"sentinel_radar immediately when high-speed tracks enter 26 km."
                                    )
                                    l3_modified = True
                                elif decoy_targeted:
                                    orders = [
                                        o for o in orders
                                        if not (
                                            o.tool_id == "IADS_ENGAGE"
                                            and str(o.arguments.get("track_id")) in decoy_ids
                                        )
                                    ]
                                    arbiter_reason = "decoy_fire_discipline"
                                    note = (
                                        f"L3 C2 takeover at T={obs.sim_time_s:.0f}s: pruned order "
                                        f"targeting LOW_IR_SUSPECT_DECOY. Hold fire on EOIR-confirmed decoys."
                                    )
                                    l3_modified = True
                                else:
                                    urgent_set = set(urgent_unengaged)
                                    rule_orders = [
                                        o for o in c2_rule_plan(domain_state, obs, already_blinked=blink_issued)
                                        if o.tool_id == "IADS_ENGAGE"
                                        and str(o.arguments.get("track_id")) in urgent_set
                                    ]
                                    if rule_orders:
                                        existing_ammo: Counter[str] = Counter()
                                        for o in orders:
                                            if o.tool_id == "IADS_ENGAGE":
                                                sid = str(o.arguments.get("shooter_id"))
                                                if sid in SHOOTER_MIN_AMMO:
                                                    existing_ammo[sid] += SHOOTER_MIN_AMMO[sid]
                                        merged = list(orders)
                                        added = 0
                                        for ro in rule_orders:
                                            ok, _ = validate_c2_order(ro, domain_state, obs, existing_ammo)
                                            if ok:
                                                merged.append(ro)
                                                sid = str(ro.arguments["shooter_id"])
                                                existing_ammo[sid] += SHOOTER_MIN_AMMO[sid]
                                                added += 1
                                        if added > 0:
                                            orders = merged
                                            arbiter_reason = "urgent_leaker_unengaged"
                                            note = (
                                                f"L3 C2 takeover at T={obs.sim_time_s:.0f}s: merged {added} "
                                                f"urgent interception(s) for imminent threat(s) {urgent_unengaged[:2]} "
                                                f"(TTA<=38s) left unengaged."
                                            )
                                            l3_modified = True
                                if l3_modified:
                                    executed_source = "rule_replan"
                                    arbiter_triggered = True
                                    arbiter_tier = "L3_tactical_stagnation"
                                    arbiter_action = "l3_c2_takeover"
                                    triggers.append({"tier": arbiter_tier, "reason": str(arbiter_reason)})
                                    if memory is not None and note:
                                        memory.note(note)
                                    unaddressed_urgent_streak = 0
                                    l3_cooldown = 2
                        elif l3_cooldown > 0:
                            l3_cooldown -= 1

                # Submit C2 orders to AFSIM via ZMQ lockstep
                receipts: list[Receipt] = []
                for idx, order in enumerate(orders, start=1):
                    act = Action(
                        schema_version="action-v1",
                        action_id=f"c2-c{cycle_idx}-{idx}",
                        run_id=run_id,
                        plan_id=f"plan-c{cycle_idx}",
                        step_id=f"step-{idx}",
                        observation_id=obs.observation_id,
                        approval_ref=None,
                        created_at_utc=utc_now(),
                        tool_id=order.tool_id,
                        arguments=order.arguments,
                    )
                    rcpt = gateway.submit(act)
                    if rcpt.accepted and order.tool_id == "RADAR_BLINK":
                        blink_issued = True
                    receipts.append(rcpt)

                accepted_n = sum(1 for r in receipts if r.accepted)
                if (
                    arbiter_mode in {"syntax_fallback", "full_arbiter"}
                    and receipts
                    and accepted_n == 0
                ):
                    arbiter_triggered = True
                    arbiter_tier = "L1_syntax_contract"
                    arbiter_reason = "xio_rejected"
                    triggers.append({"tier": arbiter_tier, "reason": arbiter_reason})

                _ = gateway.advance(step_seconds)

                cycles_log.append({
                    "cycle_idx": cycle_idx,
                    "sim_time_s": obs.sim_time_s,
                    "asset_hp": domain_state.get("asset_hp"),
                    "tracks_count": len(tracks),
                    "planner_raw_status": planner_status,
                    "llm_latency_ms": latency_ms,
                    "llm_prompt_tokens": prompt_tokens,
                    "llm_completion_tokens": completion_tokens,
                    "executed_source": executed_source,
                    "arbiter_triggered": arbiter_triggered,
                    "arbiter_tier": arbiter_tier,
                    "arbiter_reason": arbiter_reason,
                    "arbiter_action": arbiter_action,
                    "steps_proposed": proposed_count,
                    "steps_pruned": pruned_count,
                    "orders_sent": len(receipts),
                    "orders_accepted": accepted_n,
                })
    finally:
        if llm_planner is not None:
            llm_planner.close()
        # Remove bulky ~15 MB .aer visualization file while keeping .evt, .csv, .jsonl, and .log
        aer_file = case_dir / "output" / "us_iads_cog.aer"
        if aer_file.exists():
            try:
                aer_file.unlink()
            except OSError:
                pass

    elapsed = round(time.perf_counter() - started, 4)
    seal_post = verify_sealed_us_iads_hashes(scenario_dir)
    iads_metrics = _parse_post_run_metrics(case_dir, final_domain_state)

    metadata = build_run_metadata(
        run_id=run_id,
        scenario="us_iads_afsim/cog_iads_main.txt",
        backend="afsim-zmq-lockstep",
        seed=seed,
        replicate_idx=replicate_idx,
        arbiter_mode=arbiter_mode,
        llm_provider=None if arbiter_mode == "rule_only" else "deepseek",
        llm_model_requested=None if llm_planner is None else llm_planner.model,
        temperature=None if llm_planner is None else llm_planner.temperature,
        sim_step_seconds=int(step_seconds),
        max_cycles=max_cycles,
    )
    metadata["completed_at_utc"] = utc_now()
    metadata["wall_clock_s"] = elapsed
    metadata["llm_model_resolved"] = (
        None if llm_planner is None else llm_planner.last_model_resolved
    )

    status = "success" if iads_metrics["Asset_Survived"] else "failed"
    failure = None if status == "success" else "PROTECTED_ASSET_DESTROYED"

    transcript = {
        "schema_version": "us-iads-transcript-v1",
        "run_id": run_id,
        "scenario": "us_iads_afsim",
        "arbiter_mode": arbiter_mode,
        "seed": seed,
        "replicate_idx": replicate_idx,
        "status": status,
        "failure": failure,
        "wall_clock_s": elapsed,
        "iads_metrics": iads_metrics,
        "sealed_hashes_verified": seal_post,
        "run_metadata": metadata,
        "arbiter": {
            "mode": arbiter_mode,
            "total_triggers": len(triggers),
            "triggers": triggers,
        },
        "memory_notes": list(memory.notes) if memory is not None else [],
        "cycles_log": cycles_log,
    }
    transcript_path.write_text(
        json.dumps(transcript, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return transcript


def summarize_us_iads_runs(transcripts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate 4-arm ``us_iads_afsim`` ablation metrics including pass@k and pass^k."""
    by_mode: dict[str, list[dict[str, Any]]] = {}
    for tr in transcripts:
        by_mode.setdefault(str(tr["arbiter_mode"]), []).append(tr)

    rows: list[dict[str, Any]] = []
    for mode in ("rule_only", "raw_llm", "syntax_fallback", "full_arbiter"):
        items = by_mode.get(mode, [])
        if not items:
            continue
        n = len(items)
        succ = sum(1 for item in items if item["status"] == "success")

        def _avg(field: str) -> float:
            vals = [float(item["iads_metrics"][field]) for item in items]
            return round(sum(vals) / len(vals), 2)

        total_cycles = sum(len(item["cycles_log"]) for item in items)
        l1_c = sum(
            1 for item in items for c in item["cycles_log"]
            if c.get("arbiter_triggered") and c.get("arbiter_tier") == "L1_syntax_contract"
        )
        l2_c = sum(
            1 for item in items for c in item["cycles_log"]
            if c.get("arbiter_triggered") and c.get("arbiter_tier") == "L2_time_budget"
        )
        l3_c = sum(
            1 for item in items for c in item["cycles_log"]
            if c.get("arbiter_triggered") and c.get("arbiter_tier") == "L3_tactical_stagnation"
        )
        pruned_c = sum(
            1 for item in items for c in item["cycles_log"]
            if c.get("executed_source") == "llm_pruned"
        )

        rows.append({
            "arbiter_mode": mode,
            "n": n,
            "survival_count": succ,
            "survival_rate": round(succ / n, 4),
            "pass_at_3": pass_at_k(succ, n, 3),
            "pass_hat_3": pass_hat_k(succ, n, 3),
            "pass_at_5": pass_at_k(succ, n, 5),
            "pass_hat_5": pass_hat_k(succ, n, 5),
            "asset_final_hp_mean": _avg("Asset_Final_HP"),
            "total_defense_cost_mean": _avg("Total_Defense_Cost"),
            "decoy_wasted_cost_mean": _avg("Decoy_Wasted_Cost"),
            "decoy_waste_ratio_mean": round(
                sum(float(i["iads_metrics"]["Decoy_Waste_Ratio"]) for i in items) / n, 4,
            ),
            "leaker_count_mean": _avg("Leaker_Count"),
            "radar_damage_events_mean": _avg("Radar_Damage_Events"),
            "arm_seeker_lost_mean": _avg("ARM_Seeker_Lost"),
            "emcon_blink_count_mean": _avg("EMCON_Blink_Count"),
            "L1_rate": round(l1_c / total_cycles, 4) if total_cycles else 0.0,
            "L2_rate": round(l2_c / total_cycles, 4) if total_cycles else 0.0,
            "L3_rate": round(l3_c / total_cycles, 4) if total_cycles else 0.0,
            "pruned_cycle_rate": round(pruned_c / total_cycles, 4) if total_cycles else 0.0,
        })
    return rows
