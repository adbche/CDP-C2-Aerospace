"""M1: Belief & In-Flight Commitment State (BICS) for CDP-C2.

Unifies two state representations that stateless per-cycle LLM planners lack:
1. ``InFlightCommitmentLedger``: tracks every accepted weapon/effector launch
   over its physical time-of-flight (ToF) window, computes residual target
   survival probability ``P_rem(i | C_t)``, and performs tri-state outcome
   attribution (``IN_FLIGHT_PENDING`` -> ``CONFIRMED_EFFECT`` or
   ``MISMATCH_EXPIRED``).
2. ``EpistemicTrackBeliefTracker``: maintains sequential Bayesian track beliefs
   ``b_{t,i} = (P_real, P_decoy, P_arm)`` and normalized Shannon entropy
   ``H(b_{t,i})`` strictly from fog-of-war observables (zero ground-truth labels).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Iterable


STATUS_PENDING = "IN_FLIGHT_PENDING"
STATUS_CONFIRMED = "CONFIRMED_EFFECT"
STATUS_MISMATCH = "MISMATCH_EXPIRED"


@dataclass(frozen=True)
class WeaponKinematicsSpec:
    """Own-force weapon manual specifications (speed, design Pk, firing margin, cost)."""

    tier_name: str
    avg_speed_mps: float
    nominal_pk: float
    firing_delay_s: float
    resolution_margin_s: float
    unit_cost: float


IADS_WEAPON_SPECS: dict[str, WeaponKinematicsSpec] = {
    "area": WeaponKinematicsSpec("area", 950.0, 0.65, 1.0, 8.0, 400.0),
    "medium": WeaponKinematicsSpec("medium", 850.0, 0.65, 1.0, 8.0, 120.0),
    "shorad": WeaponKinematicsSpec("shorad", 680.0, 0.78, 0.8, 7.0, 15.0),
    "coyote": WeaponKinematicsSpec("coyote", 130.0, 0.72, 1.0, 10.0, 10.0),
    "cram": WeaponKinematicsSpec("cram", 1000.0, 0.55, 0.5, 2.5, 2.0),
}

BVR_AAM_SPEC = WeaponKinematicsSpec("bvr_aam", 980.0, 0.82, 0.5, 8.0, 1.0)


def iads_shooter_spec(shooter_id: str) -> WeaponKinematicsSpec:
    prefix = shooter_id.split("_")[0].lower()
    if prefix in IADS_WEAPON_SPECS:
        return IADS_WEAPON_SPECS[prefix]
    return IADS_WEAPON_SPECS["medium"]


@dataclass(frozen=True)
class CommitmentRecord:
    """One accepted weapon engagement tracked across its physical ToF lifecycle."""

    commitment_id: str
    shooter_id: str
    target_key: str
    tier_name: str
    launch_time_s: float
    expected_impact_s: float
    expiry_time_s: float
    pk_estimate: float
    cost: float
    status: str = STATUS_PENDING
    resolved_time_s: float | None = None


class InFlightCommitmentLedger:
    """Tracks in-flight munitions and resolves tri-state physical outcomes."""

    def __init__(self) -> None:
        self._records: list[CommitmentRecord] = []
        self._seq: int = 0
        self._new_mismatches: list[CommitmentRecord] = []
        self._new_confirmations: list[CommitmentRecord] = []

    @property
    def records(self) -> tuple[CommitmentRecord, ...]:
        return tuple(self._records)

    def estimate_tof_s(
        self,
        distance_m: float,
        closing_speed_mps: float,
        spec: WeaponKinematicsSpec,
    ) -> float:
        eff_closing = max(80.0, spec.avg_speed_mps + max(0.0, closing_speed_mps * 0.65))
        return spec.firing_delay_s + max(1.0, distance_m / eff_closing)

    def register(
        self,
        *,
        shooter_id: str,
        target_key: str,
        sim_time_s: float,
        distance_m: float,
        closing_speed_mps: float = 0.0,
        spec: WeaponKinematicsSpec | None = None,
        pk_override: float | None = None,
    ) -> CommitmentRecord:
        wspec = spec or iads_shooter_spec(shooter_id)
        self._seq += 1
        tof_s = self.estimate_tof_s(distance_m, closing_speed_mps, wspec)
        impact_s = float(sim_time_s) + tof_s
        expiry_s = impact_s + wspec.resolution_margin_s
        pk = float(pk_override) if pk_override is not None else wspec.nominal_pk
        pk = max(0.05, min(0.98, pk))
        rec = CommitmentRecord(
            commitment_id=f"cmt-{self._seq}",
            shooter_id=str(shooter_id),
            target_key=str(target_key),
            tier_name=wspec.tier_name,
            launch_time_s=round(float(sim_time_s), 2),
            expected_impact_s=round(impact_s, 2),
            expiry_time_s=round(expiry_s, 2),
            pk_estimate=round(pk, 4),
            cost=wspec.unit_cost,
            status=STATUS_PENDING,
        )
        self._records.append(rec)
        return rec

    def reconcile(
        self,
        sim_time_s: float,
        active_target_keys: Iterable[str],
        explicitly_neutralized_keys: Iterable[str] = (),
    ) -> tuple[tuple[CommitmentRecord, ...], tuple[CommitmentRecord, ...]]:
        """Update pending commitments against observed surviving tracks and events.

        Returns ``(newly_confirmed, newly_mismatched)`` for this cycle.
        """
        alive_set = {str(k) for k in active_target_keys if k}
        dead_set = {str(k) for k in explicitly_neutralized_keys if k}
        confirmed: list[CommitmentRecord] = []
        mismatched: list[CommitmentRecord] = []
        updated: list[CommitmentRecord] = []

        for rec in self._records:
            if rec.status != STATUS_PENDING:
                updated.append(rec)
                continue
            # Target vanished after launch or explicit kill/drop event observed
            if rec.target_key in dead_set or (
                sim_time_s > rec.launch_time_s + 0.5 and rec.target_key not in alive_set
            ):
                resolved = replace(
                    rec, status=STATUS_CONFIRMED, resolved_time_s=round(float(sim_time_s), 2),
                )
                updated.append(resolved)
                confirmed.append(resolved)
            elif sim_time_s >= rec.expiry_time_s and rec.target_key in alive_set:
                # Exceeded expected ToF + margin and target is still alive -> Mismatch!
                resolved = replace(
                    rec, status=STATUS_MISMATCH, resolved_time_s=round(float(sim_time_s), 2),
                )
                updated.append(resolved)
                mismatched.append(resolved)
            else:
                updated.append(rec)

        self._records = updated
        self._new_confirmations = confirmed
        self._new_mismatches = mismatched
        return tuple(confirmed), tuple(mismatched)

    def pending_for_target(self, target_key: str, sim_time_s: float | None = None) -> tuple[CommitmentRecord, ...]:
        key = str(target_key)
        return tuple(
            rec for rec in self._records
            if rec.target_key == key
            and rec.status == STATUS_PENDING
            and (sim_time_s is None or sim_time_s < rec.expiry_time_s)
        )

    def residual_survival_prob(self, target_key: str, sim_time_s: float | None = None) -> float:
        """Probability target survives all currently in-flight commitments: prod(1 - Pk)."""
        prod_surv = 1.0
        for rec in self.pending_for_target(target_key, sim_time_s):
            prod_surv *= (1.0 - rec.pk_estimate)
        return round(prod_surv, 4)

    def earliest_impact_s(self, target_key: str, sim_time_s: float | None = None) -> float | None:
        pending = self.pending_for_target(target_key, sim_time_s)
        if not pending:
            return None
        return min(rec.expected_impact_s for rec in pending)

    def total_in_flight_count(self) -> int:
        return sum(1 for rec in self._records if rec.status == STATUS_PENDING)

    def mismatch_count_for_target(self, target_key: str) -> int:
        key = str(target_key)
        return sum(1 for rec in self._records if rec.target_key == key and rec.status == STATUS_MISMATCH)

    def summary(self) -> dict[str, Any]:
        counts = {
            STATUS_PENDING: 0,
            STATUS_CONFIRMED: 0,
            STATUS_MISMATCH: 0,
        }
        for rec in self._records:
            counts[rec.status] = counts.get(rec.status, 0) + 1
        return {
            "total_registered": len(self._records),
            "in_flight_pending": counts[STATUS_PENDING],
            "confirmed_effects": counts[STATUS_CONFIRMED],
            "mismatch_expired": counts[STATUS_MISMATCH],
            "recent_mismatches": [
                {
                    "target_key": r.target_key,
                    "shooter_id": r.shooter_id,
                    "tier": r.tier_name,
                    "resolved_time_s": r.resolved_time_s,
                }
                for r in self._new_mismatches[-4:]
            ],
        }


@dataclass(frozen=True)
class TrackBelief:
    """Sequential fog-of-war Bayesian belief state for one radar/EOIR track."""

    track_id: str
    frames_seen: int
    first_seen_s: float
    last_seen_s: float
    p_real: float
    p_decoy: float
    p_arm: float
    entropy: float  # Normalized in [0, 1]
    eoir_status: str
    mean_rcs_dbsm: float
    max_rcs_variance: float
    tta_asset_s: float
    eoir_eta_s: float  # Estimated seconds until entering <=12 km EO/IR confirmation ring
    can_wait_for_eoir: bool  # True if waiting for EO/IR leaves comfortable SHORAD intercept margin

    @property
    def p_hostile_kinetic(self) -> float:
        """Combined probability of being a real strike weapon or ARM (non-decoy)."""
        return round(min(1.0, self.p_real + self.p_arm), 4)


def _normalize3(a: float, b: float, c: float) -> tuple[float, float, float]:
    a = max(1e-6, a)
    b = max(1e-6, b)
    c = max(1e-6, c)
    s = a + b + c
    return a / s, b / s, c / s


def _shannon_entropy_norm3(p1: float, p2: float, p3: float) -> float:
    h = 0.0
    for p in (p1, p2, p3):
        if p > 1e-12:
            h -= p * math.log(p)
    return round(min(1.0, max(0.0, h / math.log(3.0))), 4)


class EpistemicTrackBeliefTracker:
    """Sequential Bayesian filter over fog-of-war kinematic, RCS, and EO/IR observables."""

    EOIR_RING_M = 12_000.0
    SHORAD_MIN_INTERCEPT_MARGIN_S = 22.0

    def __init__(self, *, sequential_memory: bool = True) -> None:
        self.sequential_memory = bool(sequential_memory)
        self._beliefs: dict[str, TrackBelief] = {}
        self._seen_ids_ever: set[str] = set()

    @property
    def beliefs(self) -> dict[str, TrackBelief]:
        return dict(self._beliefs)

    def update(self, sim_time_s: float, tracks: Iterable[dict[str, Any]]) -> tuple[dict[str, TrackBelief], int]:
        """Update track beliefs for current snapshot; returns ``(active_beliefs, new_track_count)``."""
        if not self.sequential_memory:
            self._beliefs.clear()

        current: dict[str, TrackBelief] = {}
        new_count = 0

        for trk in tracks:
            tid = str(trk.get("id") or "")
            d = float(trk.get("range_m") or 99_999.0)
            speed = float(trk.get("speed_mps") or 0.0)
            # Filter stationary ground clutter (<15 m/s) or out-of-theater contacts (>75 km)
            if not tid or speed < 15.0 or d > 75_000.0:
                continue
            if tid not in self._seen_ids_ever:
                self._seen_ids_ever.add(tid)
                new_count += 1

            prev = self._beliefs.get(tid)
            if prev is None:
                # Weakly informative prior before feature likelihood update
                p_real, p_decoy, p_arm = 0.58, 0.34, 0.08
                frames = 1
                first_s = float(sim_time_s)
                mean_rcs = float(trk.get("est_rcs_dbsm") or -5.0)
                max_var = float(trk.get("rcs_variance") or 0.0)
            else:
                # Slight temporal decay toward prior to prevent numerical lock-in before EOIR
                p_real = 0.92 * prev.p_real + 0.08 * 0.55
                p_decoy = 0.92 * prev.p_decoy + 0.08 * 0.35
                p_arm = 0.92 * prev.p_arm + 0.08 * 0.10
                frames = prev.frames_seen + 1
                first_s = prev.first_seen_s
                rcs_now = float(trk.get("est_rcs_dbsm") or prev.mean_rcs_dbsm)
                mean_rcs = 0.7 * prev.mean_rcs_dbsm + 0.3 * rcs_now
                max_var = max(prev.max_rcs_variance, float(trk.get("rcs_variance") or 0.0))

            d = float(trk.get("range_m") or 99_999.0)
            speed = float(trk.get("speed_mps") or 0.0)
            alt = float(trk.get("alt_m") or 0.0)
            closing = max(20.0, float(trk.get("closing_velocity_mps") or 20.0))
            raw_tta = float(trk.get("tta_asset_s") or -1.0)
            tta = raw_tta if raw_tta > 0.0 else (d / closing)
            rcs_var = float(trk.get("rcs_variance") or 0.0)
            rcs_valid = bool(trk.get("rcs_valid", True))
            est_rcs = float(trk.get("est_rcs_dbsm") or -10.0)
            eoir = str(trk.get("eoir_status") or "UNCONFIRMED")
            sentinel_d = float(trk.get("sentinel_range_m") or d)
            radar_angle = float(trk.get("heading_to_radar_deg") if trk.get("heading_to_radar_deg") is not None else 90.0)
            heading_rate = abs(float(trk.get("heading_rate_deg_s") or 0.0))

            # Likelihood factors strictly from fog-of-war observables
            l_real, l_decoy, l_arm = 1.0, 1.0, 1.0

            # 1. EO/IR sensor cue inside 12 km ring (multi-modal conditioning on vertical dive rate):
            # Unpowered glide AGMs and post-burnout ballistic rockets have cold motors -> low IR plume,
            # whereas MALD decoys cruise horizontally (|alt_change_rate_mps| ~ 0).
            alt_rate = float(trk.get("alt_change_rate_mps") or 0.0)
            if eoir == "LOW_IR_SUSPECT_DECOY":
                if alt_rate <= -10.0 and speed >= 75.0 and tta <= 60.0:
                    # Steeply diving kinetic munition with cold motor: physically expected low IR!
                    l_real *= 4.5
                    l_decoy *= 0.20
                    l_arm *= 0.05
                elif d <= 5_500.0 and speed >= 200.0 and tta <= 22.0:
                    # Terminal high-speed inbound object: retain non-zero cold-body munition risk
                    l_decoy *= 1.8
                    l_real *= 1.15
                    l_arm *= 0.05
                else:
                    l_decoy *= 16.0
                    l_real *= 0.06
                    l_arm *= 0.02
            elif eoir == "HIGH_IR_THREAT":
                if speed > 650.0 and (radar_angle < 0.0 or radar_angle <= 28.0):
                    l_arm *= 10.0
                    l_real *= 3.0
                else:
                    l_real *= 14.0
                l_decoy *= 0.04
            else:
                # 2. Unconfirmed radar-only regime (>12 km): kinematic & RCS likelihoods
                if speed > 650.0:
                    # Supersonic/hypersonic ballistic/ARM regime (MALD decoys are subsonic)
                    l_decoy *= 0.12
                    if sentinel_d <= 35_000.0 and 0.0 <= radar_angle <= 30.0:
                        l_arm *= 4.5
                        l_real *= 1.3
                    else:
                        l_real *= 2.8
                        l_arm *= 1.4
                elif 85.0 <= speed <= 315.0:
                    # Subsonic cruise/loiter band shared by cruise missiles, UAVs, and MALD decoys
                    if d > 20_000.0 and tta > 115.0:
                        # Distant slow-closing loitering profile strongly associated with standoff decoys
                        l_decoy *= 1.75
                        l_real *= 0.72
                    if rcs_valid and rcs_var >= 6.5:
                        l_decoy *= 1.80 + min(1.0, (rcs_var - 6.5) * 0.12)
                        l_real *= 0.72
                    elif rcs_valid and est_rcs > 2.0 and alt >= 450.0:
                        l_decoy *= 1.45
                        l_real *= 0.85
                    elif alt < 400.0 and speed >= 220.0:
                        l_real *= 1.55
                        l_decoy *= 0.75
                    if heading_rate > 2.5 and d > 18_000.0:
                        l_decoy *= 1.30
                    l_arm *= 0.15
                elif speed < 85.0:
                    # Very slow UAV / climbing rocket clutter
                    l_real *= 1.25
                    l_decoy *= 0.70
                    l_arm *= 0.05
                else:
                    # Fast high-subsonic / supersonic strike (315-650 m/s)
                    l_real *= 2.20
                    l_decoy *= 0.30
                    l_arm *= 0.60

            p_real, p_decoy, p_arm = _normalize3(
                p_real * l_real, p_decoy * l_decoy, p_arm * l_arm,
            )
            entropy = _shannon_entropy_norm3(p_real, p_decoy, p_arm)

            # Value-of-Information (VoI) timing: can we wait until the 12 km EO/IR gate?
            if d <= self.EOIR_RING_M:
                eoir_eta_s = 0.0
                can_wait = False
            else:
                eoir_eta_s = round((d - self.EOIR_RING_M) / closing, 1)
                tta_at_eoir = max(0.0, tta - eoir_eta_s)
                can_wait = (
                    eoir == "UNCONFIRMED"
                    and speed <= 340.0
                    and alt <= 7_500.0  # Within SHORAD 8 km ceiling once inside 12 km
                    and tta_at_eoir >= self.SHORAD_MIN_INTERCEPT_MARGIN_S
                )

            current[tid] = TrackBelief(
                track_id=tid,
                frames_seen=frames,
                first_seen_s=first_s,
                last_seen_s=float(sim_time_s),
                p_real=round(p_real, 4),
                p_decoy=round(p_decoy, 4),
                p_arm=round(p_arm, 4),
                entropy=entropy,
                eoir_status=eoir,
                mean_rcs_dbsm=round(mean_rcs, 2),
                max_rcs_variance=round(max_var, 2),
                tta_asset_s=round(tta, 1),
                eoir_eta_s=eoir_eta_s,
                can_wait_for_eoir=can_wait,
            )

        self._beliefs = current
        return current, new_count
