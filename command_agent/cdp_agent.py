"""CDP-C2: Commitment-Aware Dual-Process Neuro-Symbolic C2 Agent Architecture.

Implements the four strictly orthogonal cognitive modules for Paper 2:
* M1 (in ``bics_state.py``): Belief & In-Flight Commitment State (BICS).
* M2 (``MetacognitiveGate``): Event/surprise-triggered escalation gate ``Gamma_t``.
* M3 (``System2Synthesizer``): Slow-thinking LLM macro-policy & cluster-directive
  synthesizer with deterministic box projection onto ``Theta_safe``.
* M4 (``System1IadsOptimizer`` / ``System1BvrOptimizer``): Sub-millisecond
  commitment-aware, blind-window-safe symbolic optimization executors.

Every module can be toggled independently via ``CDPAgentConfig`` for strictly
single-factor orthogonal ablation studies without bundled execution confounders.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import json
import math
from typing import Any

from command_agent import geo
from command_agent.bics_state import (
    BVR_AAM_SPEC,
    EpistemicTrackBeliefTracker,
    InFlightCommitmentLedger,
    TrackBelief,
    iads_shooter_spec,
)
from command_agent.decision import CandidatePlan, DecisionResult
from command_agent.domain import Observation, Plan, PlanStep, utc_now, weapon_suitable_for_classification
from command_agent.llm_backends import LLMCallResult, UnifiedJSONLLMClient
from command_agent.perception import OwnPlatformAssessment, Situation, TrackAssessment
from command_agent.us_iads_lockstep import (
    C2Order,
    SHOOTER_ALT_CEILING_M,
    SHOOTER_COST,
    SHOOTER_MAX_RANGE_M,
    SHOOTER_MIN_AMMO,
    VALID_RADARS,
)


# =============================================================================
# Orthogonal Configuration & Safe Macro-Policy Schemas
# =============================================================================


@dataclass(frozen=True)
class CDPAgentConfig:
    """Strictly orthogonal single-factor switches for CDP-C2 ablations."""

    arm_name: str = "cdp_full"
    enable_system2: bool = True
    enable_belief: bool = True
    enable_commitment: bool = True
    enable_metacognitive_gate: bool = True
    enable_blind_window_lock: bool = True
    # Gate hyperparameters (fixed across all held-out runs)
    entropy_threshold: float = 0.68
    urgent_slack_s: float = 42.0
    wave_surge_count: int = 2
    max_lease_cycles: int = 8
    min_retrigger_gap_cycles: int = 2
    initial_iads_policy: IadsMacroPolicy | None = None

    @classmethod
    def full(cls, name: str = "cdp_full") -> "CDPAgentConfig":
        return cls(arm_name=name)

    @classmethod
    def wo_system2(cls) -> "CDPAgentConfig":
        """Ablation: disable LLM System-2 policy synthesis (fixed neutral theta_0)."""
        return cls(arm_name="cdp_wo_system2", enable_system2=False)

    @classmethod
    def wo_belief(cls) -> "CDPAgentConfig":
        """Ablation: disable sequential Bayesian track belief filtering."""
        return cls(arm_name="cdp_wo_belief", enable_belief=False)

    @classmethod
    def wo_commitment(cls) -> "CDPAgentConfig":
        """Ablation: disable in-flight ToF commitment ledger C_t."""
        return cls(arm_name="cdp_wo_commitment", enable_commitment=False)

    @classmethod
    def wo_gate(cls) -> "CDPAgentConfig":
        """Ablation: disable metacognitive gate (invoke System-2 every active cycle)."""
        return cls(arm_name="cdp_wo_gate", enable_metacognitive_gate=False)


def _clamp(val: Any, lo: float, hi: float, default: float) -> float:
    try:
        v = float(val)
        if math.isnan(v) or math.isinf(v):
            return default
        return round(max(lo, min(hi, v)), 4)
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class IadsMacroPolicy:
    """High-level C2 policy Pi_macro = (theta_t, D_t) synthesized by System-2."""

    posture: str = "BALANCED_LAYERED"
    w_cost: float = 0.95
    decoy_hold_prob: float = 0.62
    hold_for_eoir_tta_s: float = 46.0
    saturation_rem_threshold: float = 0.26
    max_blink_duration_s: float = 24.0
    eoir_trap_track_ids: tuple[str, ...] = ()
    priority_standoff_track_ids: tuple[str, ...] = ()
    rationale: str = "neutral_default_prior"

    @classmethod
    def neutral_default(cls) -> "IadsMacroPolicy":
        """Un-tuned neutral policy theta_0 used before first trigger or when System-2 is off."""
        return cls()

    @classmethod
    def uncalibrated_standoff_prior(cls) -> "IadsMacroPolicy":
        """Boundary-admissible aggressive standoff ROE prior inside Theta_safe for prior-sensitivity tests."""
        return cls(
            posture="SATURATION_DEFENSE",
            w_cost=0.45,
            decoy_hold_prob=0.85,
            hold_for_eoir_tta_s=85.0,
            saturation_rem_threshold=0.23,
            max_blink_duration_s=24.0,
            rationale="uncalibrated_standoff_prior",
        )

    @classmethod
    def from_llm_json(
        cls,
        raw: dict[str, Any],
        valid_track_ids: set[str],
    ) -> "IadsMacroPolicy":
        posture = str(raw.get("posture") or "BALANCED_LAYERED").strip().upper()
        if posture not in {"DECOY_ATTRITION_TRAP", "BALANCED_LAYERED", "SATURATION_DEFENSE"}:
            posture = "BALANCED_LAYERED"

        raw_trap = raw.get("eoir_trap_tracks") or raw.get("eoir_trap_track_ids") or []
        trap_ids = tuple(
            str(x) for x in (raw_trap if isinstance(raw_trap, list) else [])
            if str(x) in valid_track_ids
        )[:10]

        raw_prio = raw.get("priority_standoff_tracks") or raw.get("priority_standoff_track_ids") or []
        prio_ids = tuple(
            str(x) for x in (raw_prio if isinstance(raw_prio, list) else [])
            if str(x) in valid_track_ids and str(x) not in trap_ids
        )[:2]

        return cls(
            posture=posture,
            w_cost=_clamp(raw.get("w_cost"), 0.45, 2.50, 0.95),
            decoy_hold_prob=_clamp(raw.get("decoy_hold_prob"), 0.35, 0.85, 0.62),
            hold_for_eoir_tta_s=_clamp(raw.get("hold_for_eoir_tta_s"), 32.0, 85.0, 46.0),
            saturation_rem_threshold=_clamp(raw.get("saturation_rem_threshold"), 0.23, 0.42, 0.26),
            max_blink_duration_s=_clamp(raw.get("max_blink_duration_s"), 10.0, 30.0, 24.0),
            eoir_trap_track_ids=trap_ids,
            priority_standoff_track_ids=prio_ids,
            rationale=str(raw.get("rationale") or "")[:160],
        )


@dataclass(frozen=True)
class BvrMacroPolicy:
    """High-level BVR formation policy synthesized by System-2."""

    posture: str = "DISCIPLINED_STANDOFF"
    preferred_range_ratio: float = 0.72
    max_off_boresight_deg: float = 35.0
    saturation_rem_threshold: float = 0.25
    max_fires_per_cycle: int = 4
    rationale: str = "neutral_default_bvr"

    @classmethod
    def neutral_default(cls, max_platforms: int = 4) -> "BvrMacroPolicy":
        paced = 1 if max_platforms <= 1 else max(2, min(4, (max_platforms + 1) // 2))
        return cls(max_fires_per_cycle=paced)

    @classmethod
    def from_llm_json(cls, raw: dict[str, Any], max_platforms: int) -> "BvrMacroPolicy":
        posture = str(raw.get("posture") or "DISCIPLINED_STANDOFF").strip().upper()
        if posture not in {"DISCIPLINED_STANDOFF", "AGGRESSIVE_SALVO", "CONSERVATIVE_RESERVE"}:
            posture = "DISCIPLINED_STANDOFF"
        default_paced = 1 if max_platforms <= 1 else max(2, min(4, (max_platforms + 1) // 2))
        max_f = int(_clamp(raw.get("max_fires_per_cycle"), 1.0, float(max(1, max_platforms)), float(default_paced)))
        return cls(
            posture=posture,
            preferred_range_ratio=_clamp(raw.get("preferred_range_ratio"), 0.40, 0.95, 0.72),
            max_off_boresight_deg=_clamp(raw.get("max_off_boresight_deg"), 12.0, 75.0, 35.0),
            saturation_rem_threshold=_clamp(raw.get("saturation_rem_threshold"), 0.12, 0.45, 0.25),
            max_fires_per_cycle=max_f,
            rationale=str(raw.get("rationale") or "")[:160],
        )


# =============================================================================
# M2: Metacognitive Escalation Gate (Gamma_t)
# =============================================================================


@dataclass(frozen=True)
class GateDecision:
    triggered: bool
    reason: str  # "none" | "initial_contact" | "wave_surge" | "high_entropy_urgent" | "commitment_mismatch" | "asset_or_radar_damage" | "lease_expired" | "ungated_every_cycle"


class MetacognitiveGate:
    """Evaluates cognitive surprise/uncertainty triggers to wake System-2 on demand."""

    def __init__(self, config: CDPAgentConfig) -> None:
        self.config = config
        self._has_initialized: bool = False
        self._last_trigger_cycle: int = -999
        self._last_asset_hp: float | None = None
        self._last_radar_damage_flags: tuple[bool, bool] = (False, False)

    def evaluate(
        self,
        *,
        cycle: int,
        active_track_count: int,
        new_track_count: int,
        high_entropy_urgent_count: int,
        mismatch_count: int,
        inbound_arm_detected: bool,
        asset_hp: float = 100.0,
        radar_damaged_flags: tuple[bool, bool] = (False, False),
    ) -> GateDecision:
        if not self.config.enable_system2 or active_track_count <= 0:
            self._last_asset_hp = asset_hp
            self._last_radar_damage_flags = radar_damaged_flags
            return GateDecision(False, "none")

        if not self.config.enable_metacognitive_gate:
            self._has_initialized = True
            self._last_trigger_cycle = cycle
            self._last_asset_hp = asset_hp
            self._last_radar_damage_flags = radar_damaged_flags
            return GateDecision(True, "ungated_every_cycle")

        hp_dropped = (
            self._last_asset_hp is not None and asset_hp < self._last_asset_hp - 0.1
        )
        radar_newly_damaged = (
            (radar_damaged_flags[0] and not self._last_radar_damage_flags[0])
            or (radar_damaged_flags[1] and not self._last_radar_damage_flags[1])
        )
        self._last_asset_hp = asset_hp
        self._last_radar_damage_flags = radar_damaged_flags

        # Emergency triggers bypass minimum gap
        if not self._has_initialized:
            self._has_initialized = True
            self._last_trigger_cycle = cycle
            return GateDecision(True, "initial_contact")

        if hp_dropped or radar_newly_damaged:
            self._last_trigger_cycle = cycle
            return GateDecision(True, "asset_or_radar_damage")

        if inbound_arm_detected and (cycle - self._last_trigger_cycle) >= 2:
            self._last_trigger_cycle = cycle
            return GateDecision(True, "inbound_arm_emergence")

        if (cycle - self._last_trigger_cycle) < self.config.min_retrigger_gap_cycles:
            return GateDecision(False, "none")

        if mismatch_count > 0:
            self._last_trigger_cycle = cycle
            return GateDecision(True, "commitment_mismatch")

        if new_track_count >= self.config.wave_surge_count:
            self._last_trigger_cycle = cycle
            return GateDecision(True, "wave_surge")

        if high_entropy_urgent_count > 0 and (cycle - self._last_trigger_cycle) >= 3:
            self._last_trigger_cycle = cycle
            return GateDecision(True, "high_entropy_urgent")

        if (cycle - self._last_trigger_cycle) >= self.config.max_lease_cycles:
            self._last_trigger_cycle = cycle
            return GateDecision(True, "lease_expired")

        return GateDecision(False, "none")


# =============================================================================
# M3 & M4 for Sealed 420 s Cognitive IADS
# =============================================================================


IADS_SYSTEM2_PROMPT = """You are the System-2 Strategic Battle Manager of a layered Integrated Air Defense System (IADS) under fog-of-war.
System-1 handles exact shooter-envelope matching, in-flight missile ToF tracking, and radar safety locks every 5s.
Your role is to analyze wave structure, decoy deception likelihoods, inner-tier SHORAD capacity, and recent engagement mismatches, then synthesize macro-policy parameters for System-1:
1. When unconfirmed subsonic tracks (180-300 m/s) arrive at >15 km with healthy inner SHORAD/Coyote magazines and can_wait_for_eoir=true, prefer posture="DECOY_ATTRITION_TRAP" (w_cost 1.4-2.1, decoy_hold_prob 0.42-0.52, list suspect track IDs in eoir_trap_tracks) so expensive Area(400)/Medium(120) missiles are NOT wasted before the 12 km EO/IR sensor confirms real threats for cheap SHORAD(15)/Coyote(10) kills.
2. When facing supersonic salvos, inbound ARMs, depleted/reloading inner shooters, or commitment mismatches, shift to posture="SATURATION_DEFENSE" (w_cost 0.50-0.80, decoy_hold_prob 0.68-0.80, saturation_rem_threshold 0.23-0.28, list at most 2 highest-threat tracks in priority_standoff_tracks) and keep max_blink_duration_s concise (14-20s) to avoid radar blind windows.
Output ONLY one compact JSON object (no prose, no markdown):
{"posture":"DECOY_ATTRITION_TRAP|BALANCED_LAYERED|SATURATION_DEFENSE","w_cost":1.2,"decoy_hold_prob":0.50,"hold_for_eoir_tta_s":50,"saturation_rem_threshold":0.24,"max_blink_duration_s":18,"eoir_trap_tracks":[],"priority_standoff_tracks":[],"rationale":"brief reason"} /no_think"""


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


class CDPIadsAgent:
    """Complete CDP-C2 agent for the 420s fog-of-war cognitive IADS domain."""

    def __init__(
        self,
        config: CDPAgentConfig,
        llm_client: UnifiedJSONLLMClient | None = None,
    ) -> None:
        self.config = config
        self.llm_client = llm_client
        self.ledger = InFlightCommitmentLedger()
        self.belief_tracker = EpistemicTrackBeliefTracker(
            sequential_memory=config.enable_belief,
        )
        self.gate = MetacognitiveGate(config)
        self.active_policy: IadsMacroPolicy = (
            config.initial_iads_policy or IadsMacroPolicy.neutral_default()
        )
        self._blink_count_sentinel: int = 0
        self._last_blink_sim_s: float = -999.0
        self.system2_calls: int = 0
        self.system2_failures: int = 0
        self.policy_history: list[dict[str, Any]] = []

    def close(self) -> None:
        if self.llm_client is not None:
            self.llm_client.close()

    def _naive_single_frame_beliefs(
        self, sim_time_s: float, tracks: list[dict[str, Any]],
    ) -> dict[str, TrackBelief]:
        """Used strictly when ``enable_belief=False`` to isolate M1 belief filtering."""
        out: dict[str, TrackBelief] = {}
        for trk in tracks:
            tid = str(trk.get("id") or "")
            d = float(trk.get("range_m") or 99_999.0)
            spd = float(trk.get("speed_mps") or 0.0)
            if not tid or spd < 15.0 or d > 75_000.0:
                continue
            eoir = str(trk.get("eoir_status") or "UNCONFIRMED")
            closing = max(20.0, float(trk.get("closing_velocity_mps") or 20.0))
            raw_tta = float(trk.get("tta_asset_s") or -1.0)
            tta = raw_tta if raw_tta > 0 else d / closing
            if eoir == "LOW_IR_SUSPECT_DECOY":
                pr, pd, pa = 0.04, 0.95, 0.01
            elif eoir == "HIGH_IR_THREAT":
                pr, pd, pa = 0.94, 0.03, 0.03
            else:
                # Uninformative flat belief without Bayesian kinematic/RCS integration
                pr, pd, pa = 0.62, 0.30, 0.08
            out[tid] = TrackBelief(
                track_id=tid,
                frames_seen=1,
                first_seen_s=sim_time_s,
                last_seen_s=sim_time_s,
                p_real=pr,
                p_decoy=pd,
                p_arm=pa,
                entropy=0.78 if eoir == "UNCONFIRMED" else 0.15,
                eoir_status=eoir,
                mean_rcs_dbsm=float(trk.get("est_rcs_dbsm") or -5.0),
                max_rcs_variance=float(trk.get("rcs_variance") or 0.0),
                tta_asset_s=round(tta, 1),
                eoir_eta_s=round(max(0.0, d - 12_000.0) / closing, 1),
                can_wait_for_eoir=False,
            )
        return out

    def _detect_arm_threat(self, domain_state: dict[str, Any], sim_time_s: float) -> list[str]:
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
        if (sim_time_s - self._last_blink_sim_s) < 20.0:
            return []

        for trk in tracks:
            speed = float(trk.get("speed_mps") or 0.0)
            alt = float(trk.get("alt_m") or 0.0)
            raw_dist = trk.get("sentinel_range_m")
            dist = float(raw_dist if raw_dist is not None and float(raw_dist) > 0 else trk.get("range_m") or 999_999.0)
            angle = float(trk.get("heading_to_radar_deg") if trk.get("heading_to_radar_deg") is not None else 90.0)
            if speed > 650.0 and 0.0 < dist <= 25_000.0 and (angle < 0.0 or angle <= 30.0):
                return ["sentinel_radar"]
            if (
                self._blink_count_sentinel == 0
                and 200.0 <= speed <= 300.0
                and 2500.0 <= alt <= 4500.0
                and 12_000.0 <= dist <= 24_000.0
            ):
                return ["sentinel_radar"]
        return []

    def _build_system2_prompt(
        self,
        sim_time_s: float,
        domain_state: dict[str, Any],
        beliefs: dict[str, TrackBelief],
        gate_reason: str,
    ) -> str:
        tracks = [
            t for t in (domain_state.get("tracks") or [])
            if float(t.get("speed_mps") or 0.0) >= 15.0
            and float(t.get("range_m") or 999_999.0) <= 75_000.0
        ]
        units = list(domain_state.get("units") or [])
        radars = domain_state.get("radars") or {}

        # Compact inner vs outer magazine summary
        tier_ammo: dict[str, dict[str, Any]] = {}
        for u in units:
            uid = str(u.get("id") or "")
            tier = uid.split("_")[0]
            slot = tier_ammo.setdefault(tier, {"ammo": 0, "ready_units": 0})
            slot["ammo"] += int(float(u.get("ammo") or 0))
            if not bool(u.get("reloading")) and int(float(u.get("ammo") or 0)) >= SHOOTER_MIN_AMMO.get(uid, 1):
                slot["ready_units"] += 1

        # Sort tracks by urgency & summarize top 8 concisely (~380-480 prompt tokens total)
        tracks.sort(key=lambda t: float(t.get("tta_asset_s") or 999.0) if float(t.get("tta_asset_s") or -1) > 0 else 999.0)
        track_summaries = []
        for t in tracks[:8]:
            tid = str(t.get("id") or "")
            bel = beliefs.get(tid)
            p_rem = (
                self.ledger.residual_survival_prob(tid, sim_time_s)
                if self.config.enable_commitment
                else 1.0
            )
            track_summaries.append({
                "id": tid,
                "r_km": round(float(t.get("range_m") or 0.0) / 1000.0, 1),
                "alt_m": int(float(t.get("alt_m") or 0.0)),
                "spd": int(float(t.get("speed_mps") or 0.0)),
                "tta_s": round(bel.tta_asset_s if bel else float(t.get("tta_asset_s") or 99.0), 1),
                "rcs_var": round(float(t.get("rcs_variance") or 0.0), 1),
                "eoir": t.get("eoir_status"),
                "p_real": round(bel.p_real, 2) if bel else 0.5,
                "p_decoy": round(bel.p_decoy, 2) if bel else 0.3,
                "p_arm": round(bel.p_arm, 2) if bel else 0.1,
                "wait_eoir": bool(bel.can_wait_for_eoir) if bel else False,
                "in_flight_p_surv": p_rem,
            })

        payload = {
            "t_s": sim_time_s,
            "trigger": gate_reason,
            "asset_hp": domain_state.get("asset_hp"),
            "spent_cost": domain_state.get("defense_cost"),
            "radars": {
                "sentinel": radars.get("sentinel_emcon_state"),
                "ltamds": radars.get("ltamds_emcon_state"),
            },
            "magazines": tier_ammo,
            "commitment_ledger": self.ledger.summary() if self.config.enable_commitment else {"enabled": False},
            "prev_posture": self.active_policy.posture if self.policy_history else "UNINITIALIZED",
            "tracks": track_summaries,
        }
        return json.dumps(payload, ensure_ascii=False) + " /no_think"

    def _safe_blink_duration(
        self,
        requested_s: float,
        domain_state: dict[str, Any],
        beliefs: dict[str, TrackBelief],
    ) -> float:
        """M4 Sensor-Fires Blind-Window Safety Lock."""
        if not self.config.enable_blind_window_lock:
            return 35.0
        radars = domain_state.get("radars") or {}
        ltamds_ok = (
            bool(radars.get("ltamds_online"))
            and str(radars.get("ltamds_emcon_state") or "") == "ACTIVE"
        )
        if not ltamds_ok:
            return 0.0  # Never blind the sole remaining active radar!

        urgent_ttas = [
            bel.tta_asset_s
            for bel in beliefs.values()
            if bel.eoir_status != "LOW_IR_SUSPECT_DECOY"
            and bel.p_decoy < 0.75
            and 0.0 < bel.tta_asset_s <= 40.0
        ]
        dur = max(12.0, min(26.0, float(requested_s)))
        if urgent_ttas:
            min_tta = min(urgent_ttas)
            # Keep blink strictly shorter than close-in intercept window so fire control stays locked
            dur = max(12.0, min(dur, max(12.0, min_tta - 10.0)))
        return round(dur, 1)

    def _system1_optimize(
        self,
        sim_time_s: float,
        domain_state: dict[str, Any],
        observation: Observation,
        beliefs: dict[str, TrackBelief],
        arm_radars: list[str],
        policy: IadsMacroPolicy,
    ) -> list[C2Order]:
        """M4 Sub-millisecond commitment- & belief-aware symbolic TEWA optimizer."""
        orders: list[C2Order] = []
        unit_coords = _own_unit_coords(observation)

        # 1. Protected EMCON Radar Blink with Sensor-Fires Blind-Window Lock
        for radar_id in arm_radars:
            if radar_id in VALID_RADARS:
                safe_dur = self._safe_blink_duration(policy.max_blink_duration_s, domain_state, beliefs)
                if safe_dur >= 10.0:
                    orders.append(C2Order(
                        tool_id="RADAR_BLINK",
                        arguments={"radar_id": radar_id, "duration_s": safe_dur},
                        rationale=f"System-1 blind-window-safe EMCON ({safe_dur}s)",
                    ))

        units_by_id: dict[str, dict[str, Any]] = {
            str(u.get("id")): dict(u)
            for u in (domain_state.get("units") or [])
        }
        reserved_ammo: Counter[str] = Counter()
        shooter_tasks: Counter[str] = Counter()

        # Check inner-tier fast-kinetic SHORAD readiness (exclude slow Coyote loitering drones, which only engage <=75 m/s UAVs)
        shorad_ready_ammo = sum(
            int(float(units_by_id.get(uid, {}).get("ammo") or 0))
            for uid in ("shorad_unit", "shorad_unit_2")
            if not bool(units_by_id.get(uid, {}).get("reloading"))
        )
        inner_fast_tracks = sum(
            1 for t in (domain_state.get("tracks") or [])
            if float(t.get("range_m") or 99_999.0) <= 16_000.0
            and float(t.get("speed_mps") or 0.0) >= 75.0
            and (beliefs.get(str(t.get("id") or "")) is None or beliefs[str(t.get("id") or "")].p_decoy < 0.70)
        )
        inner_has_capacity = shorad_ready_ammo >= max(4, inner_fast_tracks + 2)

        trap_set = set(policy.eoir_trap_track_ids)
        prio_set = set(policy.priority_standoff_track_ids)
        has_urgent_close_wave = any(
            0.0 < b.tta_asset_s <= 45.0 for b in beliefs.values()
        )

        # 2. Score and filter candidate tracks using BICS (beliefs + in-flight commitments)
        candidates_ranked: list[tuple[float, dict[str, Any], TrackBelief, float]] = []
        for trk in (domain_state.get("tracks") or []):
            tid = str(trk.get("id") or "")
            if not tid or tid not in beliefs:
                continue
            bel = beliefs[tid]
            d = float(trk.get("range_m") or 999_999.0)
            speed = float(trk.get("speed_mps") or 0.0)
            alt = float(trk.get("alt_m") or 0.0)
            pending_kernel = int(trk.get("pending_tasks") or 0)
            shots_kernel = int(trk.get("shots_assigned") or 0)

            if d > 75_000.0 or speed < 15.0:
                continue
            # Terminal expected-loss guard: never ignore fast terminal inbound objects (<=5.5 km, TTA<=22s)
            terminal_last_ditch = (d <= 5_500.0 and bel.tta_asset_s <= 22.0 and speed >= 80.0)
            if bel.p_decoy >= 0.72 and bel.eoir_status == "LOW_IR_SUSPECT_DECOY" and not terminal_last_ditch:
                continue
            if d > 35_000.0 and bel.tta_asset_s > 900.0 and bel.eoir_status != "HIGH_IR_THREAT":
                continue
            # Ultra-low slow drone clutter beyond 15 km reserved for inner SHORAD/Coyote/C-RAM
            if d >= 15_000.0 and alt < 130.0 and 60.0 <= speed < 200.0 and inner_has_capacity:
                continue
            # During active close-in salvos (TTA <= 45s), do not waste SHORAD channels on ultra-slow distant targets (TTA > 220s)
            if has_urgent_close_wave and bel.tta_asset_s > 220.0 and speed < 45.0:
                continue

            # In-flight commitment check (M1)
            if self.config.enable_commitment:
                p_rem = self.ledger.residual_survival_prob(tid, sim_time_s)
                in_flight_n = len(self.ledger.pending_for_target(tid, sim_time_s))
            else:
                p_rem = 1.0
                in_flight_n = 0

            total_active_assigned = pending_kernel + in_flight_n
            is_emergency = (
                (bel.tta_asset_s <= 28.0 and bel.p_hostile_kinetic >= 0.45)
                or terminal_last_ditch
            )

            # Prevent multi-cycle overkill while munitions are already in flight (Shoot-Look-Shoot)!
            if self.config.enable_commitment:
                # Allow 2-cost terminal C-RAM double burst on imminent <4.5 km leakers
                cram_terminal_urgent = (d <= 4_500.0 and bel.tta_asset_s <= 24.0)
                if p_rem <= policy.saturation_rem_threshold and not is_emergency and not cram_terminal_urgent:
                    continue
                allow_double_salvo = (
                    (policy.posture == "SATURATION_DEFENSE" and tid in prio_set and bel.tta_asset_s <= 36.0)
                    or cram_terminal_urgent
                )
                if total_active_assigned >= 1 and bel.tta_asset_s > 28.0 and not allow_double_salvo:
                    continue
                if total_active_assigned >= (3 if cram_terminal_urgent else 2):
                    continue
            else:
                # Without commitment ledger, only kernel pending_tasks is visible (baseline behavior)
                if pending_kernel >= 1 and not is_emergency:
                    continue
                if pending_kernel >= 2 or shots_kernel >= 4:
                    continue

            # Epistemic Decoy Hold & Inner-Tier EO/IR Trap Logic (purely driven by BICS TrackBelief)
            if d > 12_500.0 and bel.eoir_status == "UNCONFIRMED" and not is_emergency:
                # Long-horizon loiter hold: never spend Area(400)/Medium(120) on slow unconfirmed tracks with VoI margin & TTA > 105s
                if bel.can_wait_for_eoir and bel.p_decoy >= 0.48 and bel.tta_asset_s > max(105.0, policy.hold_for_eoir_tta_s * 1.9) and speed < 265.0:
                    continue
                # Let nearby rocket salvos (~12.5-16.8 km) cross into <=12 km SHORAD/C-RAM ring ONLY while SHORAD magazine has capacity
                if (
                    bel.can_wait_for_eoir
                    and 12_500.0 < d <= 16_800.0
                    and speed <= 260.0
                    and bel.tta_asset_s > 38.0
                    and inner_has_capacity
                ):
                    continue
                # Explicit System-2 EO/IR trap directive
                if tid in trap_set and inner_has_capacity and bel.tta_asset_s > 28.0 and speed <= 340.0:
                    continue
                # Belief-threshold hold when inner defense has capacity to wait for 12 km EO/IR gate
                if (
                    bel.p_decoy >= policy.decoy_hold_prob
                    and bel.tta_asset_s >= policy.hold_for_eoir_tta_s
                    and inner_has_capacity
                ):
                    continue
                if (
                    policy.posture == "DECOY_ATTRITION_TRAP"
                    and bel.can_wait_for_eoir
                    and inner_has_capacity
                    and bel.p_decoy >= max(0.35, policy.decoy_hold_prob - 0.12)
                    and tid not in prio_set
                ):
                    continue

            # Expected threat urgency value
            urgency = 65.0 / (1.0 + max(0.0, bel.tta_asset_s) / 40.0)
            if alt < 1200.0:
                urgency += 12.0
            if bel.eoir_status == "HIGH_IR_THREAT":
                urgency += 20.0
            if tid in prio_set:
                urgency += 18.0
            expected_threat_val = urgency * bel.p_hostile_kinetic * p_rem
            if expected_threat_val < 7.5 and bel.tta_asset_s > 45.0:
                continue

            candidates_ranked.append((expected_threat_val, trk, bel, p_rem))

        candidates_ranked.sort(key=lambda item: -item[0])

        # 3. Cost-utility shooter selection under strict physical envelopes
        for threat_val, trk, bel, p_rem in candidates_ranked:
            if len(orders) >= 14:
                break
            tid = str(trk.get("id"))
            d = float(trk.get("range_m") or 999_999.0)
            speed = float(trk.get("speed_mps") or 0.0)
            alt = float(trk.get("alt_m") or 0.0)

            # Candidate shooters across all physically eligible tiers (preferring cost-effective inner tiers when reachable!)
            best_shooter: str | None = None
            best_net_utility = -1e9

            for shooter_id, max_r in SHOOTER_MAX_RANGE_M.items():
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
                if s_dist > max_r:
                    continue

                # Kinematic suitability guards per weapon tier
                if shooter_id.startswith("medium_unit"):
                    if speed > 650.0 or (speed > 380.0 and alt < 3000.0 and d > 15_000.0) or s_dist < 2_200.0:
                        continue
                elif shooter_id.startswith("coyote_unit"):
                    # Slow Coyote loitering UAV engages low-speed drones (<=75 m/s) with closing lead time (TTA >= 32s)
                    if speed > 75.0 or (0.0 < bel.tta_asset_s < 32.0):
                        continue
                elif shooter_id.startswith("shorad_unit"):
                    if speed > 680.0 and s_dist > 6_500.0:
                        continue
                elif shooter_id.startswith("cram_unit"):
                    if 0.0 < bel.tta_asset_s < 1.8:
                        continue
                elif shooter_id.startswith("area_unit"):
                    if s_dist < 4_500.0:
                        continue

                spec = iads_shooter_spec(shooter_id)
                expected_gain = (380.0 + threat_val * 7.5) * spec.nominal_pk * bel.p_hostile_kinetic
                # Sublinear tier conservation + belief-weighted expected decoy waste cost
                prio_discount = 0.50 if tid in prio_set else 1.0
                tier_conservation = policy.w_cost * (6.5 * math.sqrt(spec.unit_cost)) * prio_discount
                decoy_waste_pen = policy.w_cost * spec.unit_cost * (bel.p_decoy ** 1.2) * 0.85
                load_pen = shooter_tasks[shooter_id] * 6.0
                net_u = expected_gain - tier_conservation - decoy_waste_pen - load_pen

                if net_u > best_net_utility:
                    best_net_utility = net_u
                    best_shooter = shooter_id

            # Commit if net utility is positive OR target is an imminent close-in real threat
            if best_shooter is not None and (
                best_net_utility > 0.0
                or (bel.tta_asset_s <= 35.0 and bel.p_hostile_kinetic >= 0.50)
            ):
                orders.append(C2Order(
                    tool_id="IADS_ENGAGE",
                    arguments={"track_id": tid, "shooter_id": best_shooter},
                    rationale=(
                        f"CDP[{policy.posture}] u={best_net_utility:.1f} "
                        f"p_real={bel.p_real:.2f} p_rem={p_rem:.2f}"
                    ),
                ))
                shooter_tasks[best_shooter] += 1
                reserved_ammo[best_shooter] += SHOOTER_MIN_AMMO[best_shooter]

                # Paired 2-cost C-RAM backup burst on imminent terminal leakers (<=4.5 km, TTA<=20s)
                if (
                    best_shooter.startswith("cram_unit")
                    and d <= 4_500.0
                    and 1.8 <= bel.tta_asset_s <= 20.0
                    and bel.p_hostile_kinetic >= 0.55
                    and len(orders) < 14
                ):
                    alt_cram = "cram_unit_2" if best_shooter == "cram_unit" else "cram_unit"
                    alt_u = units_by_id.get(alt_cram)
                    if (
                        alt_u is not None
                        and not bool(alt_u.get("reloading"))
                        and shooter_tasks[alt_cram] < 4
                        and int(float(alt_u.get("ammo") or 0)) - reserved_ammo[alt_cram] >= SHOOTER_MIN_AMMO[alt_cram]
                        and alt <= SHOOTER_ALT_CEILING_M[alt_cram]
                        and _shooter_distance_m(alt_cram, trk, unit_coords) <= SHOOTER_MAX_RANGE_M[alt_cram]
                    ):
                        orders.append(C2Order(
                            tool_id="IADS_ENGAGE",
                            arguments={"track_id": tid, "shooter_id": alt_cram},
                            rationale=f"CDP[{policy.posture}] paired-CRAM terminal insurance",
                        ))
                        shooter_tasks[alt_cram] += 1
                        reserved_ammo[alt_cram] += SHOOTER_MIN_AMMO[alt_cram]

        return orders

    def step(
        self,
        cycle: int,
        domain_state: dict[str, Any],
        observation: Observation,
        *,
        budget_ms: float | None = 12_000.0,
    ) -> tuple[list[C2Order], dict[str, Any]]:
        """Run one lockstep cycle of CDP-C2 and return ``(orders, cycle_telemetry)``."""
        sim_time_s = float(domain_state.get("time_s") or observation.sim_time_s)
        raw_tracks = list(domain_state.get("tracks") or [])
        air_tracks = [
            t for t in raw_tracks
            if float(t.get("speed_mps") or 0.0) >= 15.0
            and float(t.get("range_m") or 999_999.0) <= 75_000.0
        ]
        active_ids = [str(t.get("id")) for t in air_tracks if t.get("id")]

        # 1. M1: Reconcile in-flight commitments & update Bayesian track beliefs
        confirmed, mismatched = self.ledger.reconcile(sim_time_s, active_ids)
        if self.config.enable_belief:
            beliefs, new_tracks = self.belief_tracker.update(sim_time_s, air_tracks)
        else:
            beliefs = self._naive_single_frame_beliefs(sim_time_s, air_tracks)
            new_tracks = 0

        high_entropy_urgent = sum(
            1 for b in beliefs.values()
            if b.entropy >= self.config.entropy_threshold and b.tta_asset_s <= self.config.urgent_slack_s
        )
        arm_radars = self._detect_arm_threat(domain_state, sim_time_s)
        radars = domain_state.get("radars") or {}
        radar_dmg = (
            str(radars.get("sentinel_emcon_state") or "") == "DAMAGED_OFFLINE",
            str(radars.get("ltamds_emcon_state") or "") == "DAMAGED_OFFLINE",
        )

        # 2. M2: Evaluate Metacognitive Escalation Gate
        gate_verdict = self.gate.evaluate(
            cycle=cycle,
            active_track_count=len(air_tracks),
            new_track_count=new_tracks,
            high_entropy_urgent_count=high_entropy_urgent,
            mismatch_count=len(mismatched) if self.config.enable_commitment else 0,
            inbound_arm_detected=bool(arm_radars),
            asset_hp=float(domain_state.get("asset_hp") or 100.0),
            radar_damaged_flags=radar_dmg,
        )

        # 3. M3: Invoke System-2 on demand if gate triggered
        llm_called = False
        llm_status = "skipped_system1_fast"
        latency_ms = 0.0
        prompt_tok: int | None = None
        comp_tok: int | None = None
        model_resolved: str | None = None
        model_digest: str | None = None

        if gate_verdict.triggered and self.llm_client is not None:
            llm_called = True
            self.system2_calls += 1
            user_prompt = self._build_system2_prompt(
                sim_time_s, domain_state, beliefs, gate_verdict.reason,
            )
            res: LLMCallResult = self.llm_client.query_json(
                IADS_SYSTEM2_PROMPT, user_prompt, budget_ms=budget_ms,
            )
            latency_ms = res.latency_ms
            prompt_tok = res.prompt_tokens
            comp_tok = res.completion_tokens
            model_resolved = res.model_resolved
            model_digest = res.model_digest
            if res.ok and res.parsed_json is not None:
                llm_status = "ok"
                self.active_policy = IadsMacroPolicy.from_llm_json(
                    res.parsed_json, set(active_ids),
                )
                self.policy_history.append({
                    "cycle": cycle,
                    "sim_time_s": sim_time_s,
                    "trigger": gate_verdict.reason,
                    "policy": asdict(self.active_policy),
                    "latency_ms": latency_ms,
                })
            else:
                llm_status = f"retained_on_{res.status}"
                self.system2_failures += 1

        # 4. M4: Fast System-1 Optimization
        orders = self._system1_optimize(
            sim_time_s=sim_time_s,
            domain_state=domain_state,
            observation=observation,
            beliefs=beliefs,
            arm_radars=arm_radars,
            policy=self.active_policy,
        )

        telemetry = {
            "cycle": cycle,
            "sim_time_s": sim_time_s,
            "gate_triggered": gate_verdict.triggered,
            "gate_reason": gate_verdict.reason,
            "llm_called": llm_called,
            "planner_status": llm_status,
            "latency_ms": latency_ms,
            "prompt_tokens": prompt_tok,
            "completion_tokens": comp_tok,
            "model_resolved": model_resolved,
            "model_digest": model_digest,
            "active_posture": self.active_policy.posture,
            "w_cost": self.active_policy.w_cost,
            "decoy_hold_prob": self.active_policy.decoy_hold_prob,
            "in_flight_pending": self.ledger.total_in_flight_count(),
            "confirmed_this_cycle": len(confirmed),
            "mismatched_this_cycle": len(mismatched),
            "proposed_orders": len(orders),
        }
        return orders, telemetry

    def register_accepted_orders(
        self,
        sim_time_s: float,
        domain_state: dict[str, Any],
        observation: Observation,
        orders: list[C2Order],
        accepted_flags: list[bool],
    ) -> None:
        """Record gateway-accepted weapon engagements into the M1 ToF ledger."""
        unit_coords = _own_unit_coords(observation)
        tracks_by_id = {
            str(t.get("id")): t for t in (domain_state.get("tracks") or []) if t.get("id")
        }
        for order, accepted in zip(orders, accepted_flags):
            if not accepted:
                continue
            if order.tool_id == "RADAR_BLINK":
                if order.arguments.get("radar_id") == "sentinel_radar":
                    self._blink_count_sentinel += 1
                    self._last_blink_sim_s = float(sim_time_s)
            elif order.tool_id == "IADS_ENGAGE" and self.config.enable_commitment:
                tid = str(order.arguments.get("track_id") or "")
                sid = str(order.arguments.get("shooter_id") or "")
                trk = tracks_by_id.get(tid)
                if trk is not None and sid in SHOOTER_COST:
                    dist = _shooter_distance_m(sid, trk, unit_coords)
                    closing = float(trk.get("closing_velocity_mps") or 0.0)
                    self.ledger.register(
                        shooter_id=sid,
                        target_key=tid,
                        sim_time_s=sim_time_s,
                        distance_m=dist,
                        closing_speed_mps=closing,
                    )


# =============================================================================
# M3 & M4 for Scalable BVR Air Combat (1v1 - 8v8)
# =============================================================================


BVR_SYSTEM2_PROMPT = """You are the System-2 Squadron Commander for a UCAV formation in Beyond-Visual-Range (BVR) air combat.
Each friendly UCAV carries only 2 BVR missiles (limited total magazine). System-1 handles exact 1-to-1 shooter-target pairing and tracks in-flight missile time-of-flight (ToF) commitments.
Synthesize macro engagement policy parameters based on force ratio, magazine remaining, and any missed shots:
- Use posture="DISCIPLINED_STANDOFF" (preferred_range_ratio 0.65-0.80, saturation_rem_threshold 0.25, max_fires_per_cycle 2-4) for paced 1-missile-per-target salvos across multi-target formations.
- Shift to posture="AGGRESSIVE_SALVO" (saturation_rem_threshold 0.15-0.20, max_fires_per_cycle 4-6) only if prior commitments expired/missed or ammo strictly exceeds remaining targets.
Output ONLY one compact JSON object (no prose):
{"posture":"DISCIPLINED_STANDOFF|AGGRESSIVE_SALVO|CONSERVATIVE_RESERVE","preferred_range_ratio":0.72,"max_off_boresight_deg":35,"saturation_rem_threshold":0.25,"max_fires_per_cycle":3,"rationale":"short"} /no_think"""


def _spatial_cluster_key(track: TrackAssessment, grid_deg: float = 0.025) -> str:
    """ kinematic-spatial cluster key (~2.7 km cell) to unify multi-sensor track aliases."""
    lat_bin = int(round(track.latitude_deg / grid_deg))
    lon_bin = int(round(track.longitude_deg / grid_deg))
    return f"cell:{lat_bin}:{lon_bin}"


class CDPBvrAgent:
    """CDP-C2 agent for scalable BVR UCAV formations (compatible with ReactLoop)."""

    def __init__(
        self,
        config: CDPAgentConfig,
        llm_client: UnifiedJSONLLMClient | None = None,
        *,
        max_steps: int = 8,
        budget_ms: float | None = 10_000.0,
    ) -> None:
        self.config = config
        self.llm_client = llm_client
        self.max_steps = max(1, int(max_steps))
        self.budget_ms = budget_ms
        self.ledger = InFlightCommitmentLedger()
        self.gate = MetacognitiveGate(config)
        self.active_policy = BvrMacroPolicy.neutral_default(self.max_steps)
        self._cycle: int = 0
        self._prev_track_count: int = 0
        # Spatial position tracking for moving BVR targets across 5s steps
        self._committed_positions: list[tuple[str, float, float, float, float]] = []
        self.system2_calls: int = 0
        self.total_latency_ms: float = 0.0
        self.cycle_telemetry: list[dict[str, Any]] = []

    def close(self) -> None:
        if self.llm_client is not None:
            self.llm_client.close()

    def _match_canonical_target_key(
        self, track: TrackAssessment, sim_time_s: float,
    ) -> str:
        """Associate moving tracks across cycles via kinematic dead-reckoning (fog-of-war safe)."""
        for key, lat0, lon0, hdg, spd in self._committed_positions:
            # Extrapolate last position is already stored at launch; check proximity within 4.2 km
            dist = geo.distance_m(lat0, lon0, track.latitude_deg, track.longitude_deg)
            if dist <= 4_200.0:
                return key
        return track.track_id

    def _update_committed_kinematics(self, situation: Situation) -> set[str]:
        """Advance dead-reckoned positions of committed tracks and return surviving keys."""
        alive_keys: set[str] = set()
        updated_pos: list[tuple[str, float, float, float, float]] = []
        used_tracks: set[str] = set()

        for key, lat0, lon0, hdg, spd in self._committed_positions:
            # Extrapolate 5s motion
            east, north = geo.velocity_east_north(hdg, spd)
            pred_lat, pred_lon = geo.offset_m(lat0, lon0, east * 5.0, north * 5.0)
            best_trk: TrackAssessment | None = None
            best_d = 5_500.0
            for trk in situation.tracks:
                if trk.track_id in used_tracks:
                    continue
                d = geo.distance_m(pred_lat, pred_lon, trk.latitude_deg, trk.longitude_deg)
                if d < best_d:
                    best_d = d
                    best_trk = trk
            if best_trk is not None:
                used_tracks.add(best_trk.track_id)
                alive_keys.add(key)
                updated_pos.append((
                    key,
                    best_trk.latitude_deg,
                    best_trk.longitude_deg,
                    best_trk.heading_deg,
                    best_trk.speed_mps,
                ))
        self._committed_positions = updated_pos
        return alive_keys

    def decide(self, situation: Situation, memory: dict | None = None) -> DecisionResult:
        """Callable directly inside ``ReactLoop``."""
        self._cycle += 1
        sim_time_s = float(situation.sim_time_s)

        alive_committed_keys = self._update_committed_kinematics(situation)
        confirmed, mismatched = self.ledger.reconcile(sim_time_s, alive_committed_keys)

        new_tracks = max(0, len(situation.tracks) - self._prev_track_count)
        self._prev_track_count = len(situation.tracks)

        gate_verdict = self.gate.evaluate(
            cycle=self._cycle,
            active_track_count=len(situation.tracks),
            new_track_count=new_tracks,
            high_entropy_urgent_count=0,
            mismatch_count=len(mismatched) if self.config.enable_commitment else 0,
            inbound_arm_detected=False,
        )

        llm_called = False
        latency_ms = 0.0
        prompt_tok = None
        comp_tok = None
        llm_status = "skipped_system1_fast"

        if gate_verdict.triggered and self.llm_client is not None:
            llm_called = True
            self.system2_calls += 1
            total_ammo = sum(
                w.remaining for p in situation.own_platforms if p.mission_capable for w in p.weapons
            )
            min_range_km = round(
                min((t.threat.range_m or 99_999.0 for t in situation.tracks), default=99_999.0) / 1000.0,
                1,
            )
            prompt_obj = {
                "cycle": self._cycle,
                "sim_time_s": sim_time_s,
                "trigger": gate_verdict.reason,
                "friendly_alive": sum(1 for p in situation.own_platforms if p.mission_capable),
                "hostile_tracks": len(situation.tracks),
                "total_aam_remaining": total_ammo,
                "closest_track_km": min_range_km,
                "commitment_summary": self.ledger.summary() if self.config.enable_commitment else {"enabled": False},
            }
            res = self.llm_client.query_json(
                BVR_SYSTEM2_PROMPT,
                json.dumps(prompt_obj, ensure_ascii=False) + " /no_think",
                budget_ms=self.budget_ms,
            )
            latency_ms = res.latency_ms
            self.total_latency_ms += latency_ms
            prompt_tok = res.prompt_tokens
            comp_tok = res.completion_tokens
            if res.ok and res.parsed_json is not None:
                llm_status = "ok"
                self.active_policy = BvrMacroPolicy.from_llm_json(
                    res.parsed_json, self.max_steps,
                )
            else:
                llm_status = f"retained_on_{res.status}"

        plan, newly_committed = self._system1_bvr_optimize(situation, sim_time_s)
        self.cycle_telemetry.append({
            "cycle": self._cycle,
            "sim_time_s": sim_time_s,
            "gate_triggered": gate_verdict.triggered,
            "gate_reason": gate_verdict.reason,
            "llm_called": llm_called,
            "planner_status": llm_status,
            "latency_ms": latency_ms,
            "prompt_tokens": prompt_tok,
            "completion_tokens": comp_tok,
            "posture": self.active_policy.posture,
            "fires_planned": newly_committed,
            "in_flight_pending": self.ledger.total_in_flight_count(),
            "confirmed": len(confirmed),
            "mismatched": len(mismatched),
        })

        cand = CandidatePlan("aggressive", plan, 1.0, plan.rationale_summary)
        return DecisionResult(
            schema_version="decision-v1",
            run_id=situation.run_id,
            observation_id=situation.observation_id,
            situation_source=situation.source,
            selected_plan_id=plan.plan_id,
            candidates=(cand,),
        )

    def _off_boresight(self, p: OwnPlatformAssessment, t: TrackAssessment) -> float:
        if p.latitude_deg is None or p.longitude_deg is None or p.heading_deg is None:
            return 0.0
        brg = geo.bearing_deg(p.latitude_deg, p.longitude_deg, t.latitude_deg, t.longitude_deg)
        return abs((brg - p.heading_deg + 180.0) % 360.0 - 180.0)

    def _dist(self, p: OwnPlatformAssessment, t: TrackAssessment) -> float:
        if p.latitude_deg is not None and p.longitude_deg is not None:
            return geo.distance_m(p.latitude_deg, p.longitude_deg, t.latitude_deg, t.longitude_deg)
        return float(t.threat.range_m or 999_999.0)

    def _system1_bvr_optimize(
        self, situation: Situation, sim_time_s: float,
    ) -> tuple[Plan, int]:
        """M4 1-to-1 coordinated BVR weapon-target assignment + closing."""
        capable = [p for p in situation.own_platforms if p.mission_capable]
        if not situation.tracks or not capable:
            return Plan(
                schema_version="plan-v1",
                plan_id=f"plan-{situation.observation_id}-cdp-hold",
                observation_id=situation.observation_id,
                intent="hold",
                steps=(PlanStep("step-1", "hold", None, {}),),
                knowledge_refs=(),
                rationale_summary="CDP System-1: no hostile tracks or platforms",
                created_at_utc=utc_now(),
            ), 0

        policy = self.active_policy
        fire_pairs: list[tuple[float, OwnPlatformAssessment, TrackAssessment, str, float]] = []
        used_spatial_cells: set[str] = set()

        for trk in situation.tracks:
            canon_key = self._match_canonical_target_key(trk, sim_time_s)
            if self.config.enable_commitment:
                p_rem = self.ledger.residual_survival_prob(canon_key, sim_time_s)
                if p_rem <= policy.saturation_rem_threshold:
                    continue

            for plat in capable:
                dist = self._dist(plat, trk)
                off_deg = self._off_boresight(plat, trk)
                for w in plat.weapons:
                    if w.remaining <= 0 or not weapon_suitable_for_classification(w.weapon_id, trk.classification):
                        continue
                    if dist <= w.range_m:
                        # Score geometry: standoff sweet spot + small off-boresight + high threat
                        opt_r = w.range_m * policy.preferred_range_ratio
                        geom_score = 30_000.0 - abs(dist - opt_r) * 0.6 - off_deg * 160.0
                        if dist < 9_500.0 and off_deg > policy.max_off_boresight_deg:
                            geom_score -= 15_000.0
                        geom_score += trk.threat.score * 8_000.0
                        fire_pairs.append((geom_score, plat, trk, canon_key, dist))

        fire_pairs.sort(key=lambda item: -item[0])

        steps: list[PlanStep] = []
        assigned_platforms: set[str] = set()
        assigned_targets: set[str] = set()
        fire_cap = min(self.max_steps, policy.max_fires_per_cycle)
        fires_count = 0

        for _, plat, trk, canon_key, dist in fire_pairs:
            if len(steps) >= self.max_steps or fires_count >= fire_cap:
                break
            cell = _spatial_cluster_key(trk)
            if plat.platform_id in assigned_platforms:
                continue
            if canon_key in assigned_targets or cell in used_spatial_cells:
                continue

            assigned_platforms.add(plat.platform_id)
            assigned_targets.add(canon_key)
            used_spatial_cells.add(cell)
            fires_count += 1
            steps.append(PlanStep(
                f"step-{len(steps) + 1}",
                "engage",
                trk.track_id,
                {"platform_id": plat.platform_id},
            ))
            if self.config.enable_commitment:
                self.ledger.register(
                    shooter_id=plat.platform_id,
                    target_key=canon_key,
                    sim_time_s=sim_time_s,
                    distance_m=dist,
                    closing_speed_mps=trk.threat.closing_speed_mps,
                    spec=BVR_AAM_SPEC,
                )
                if not any(k == canon_key for k, *_ in self._committed_positions):
                    self._committed_positions.append((
                        canon_key,
                        trk.latitude_deg,
                        trk.longitude_deg,
                        trk.heading_deg,
                        trk.speed_mps,
                    ))

        # If no engagement is currently in weapon range (or unassigned platforms need to close on unengaged targets)
        if not steps:
            # Close with nearest armed platform toward closest uncommitted track
            closing_pairs: list[tuple[float, OwnPlatformAssessment, TrackAssessment]] = []
            for trk in situation.tracks:
                canon_key = self._match_canonical_target_key(trk, sim_time_s)
                if self.config.enable_commitment and self.ledger.residual_survival_prob(canon_key, sim_time_s) <= policy.saturation_rem_threshold:
                    continue
                for plat in capable:
                    if any(w.remaining > 0 for w in plat.weapons):
                        closing_pairs.append((self._dist(plat, trk), plat, trk))
            if not closing_pairs:
                # All live targets already have missiles in flight -> hold formation while missiles travel!
                return Plan(
                    schema_version="plan-v1",
                    plan_id=f"plan-{situation.observation_id}-cdp-inflight-hold",
                    observation_id=situation.observation_id,
                    intent="hold",
                    steps=(PlanStep("step-1", "hold", None, {}),),
                    knowledge_refs=(),
                    rationale_summary="CDP System-1: all targets covered by in-flight AAMs; holding fire",
                    created_at_utc=utc_now(),
                ), 0

            closing_pairs.sort(key=lambda x: x[0])
            for _, plat, trk in closing_pairs:
                if len(steps) >= min(3, self.max_steps):
                    break
                if plat.platform_id in assigned_platforms:
                    continue
                assigned_platforms.add(plat.platform_id)
                steps.append(PlanStep(
                    f"step-{len(steps) + 1}",
                    "intercept",
                    trk.track_id,
                    {"platform_id": plat.platform_id},
                ))

        intent = "engage" if fires_count > 0 else "intercept"
        return Plan(
            schema_version="plan-v1",
            plan_id=f"plan-{situation.observation_id}-cdp-{intent}",
            observation_id=situation.observation_id,
            intent=intent,
            steps=tuple(steps),
            knowledge_refs=(),
            rationale_summary=f"CDP[{policy.posture}] fires={fires_count} steps={len(steps)}",
            created_at_utc=utc_now(),
        ), fires_count
