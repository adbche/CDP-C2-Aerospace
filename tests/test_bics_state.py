"""Unit tests for M1 Belief & In-Flight Commitment State (BICS)."""

from __future__ import annotations

from command_agent.bics_state import (
    EpistemicTrackBeliefTracker,
    InFlightCommitmentLedger,
    STATUS_CONFIRMED,
    STATUS_MISMATCH,
    STATUS_PENDING,
)


def test_commitment_ledger_tri_state_lifecycle() -> None:
    ledger = InFlightCommitmentLedger()
    # Launch an Area SAM (avg 950 m/s, Pk=0.65) against track T1 at 19 km -> ToF ~21s, expiry ~29s
    rec = ledger.register(
        shooter_id="area_unit",
        target_key="T1",
        sim_time_s=10.0,
        distance_m=19_000.0,
        closing_speed_mps=250.0,
    )
    assert rec.status == STATUS_PENDING
    assert 20.0 < rec.expected_impact_s < 32.0
    assert ledger.residual_survival_prob("T1", 15.0) == 0.35

    # At t=20s, T1 is still in flight -> remains PENDING
    conf, mis = ledger.reconcile(20.0, active_target_keys=["T1"])
    assert len(conf) == 0
    assert len(mis) == 0
    assert ledger.residual_survival_prob("T1", 20.0) == 0.35

    # If T1 survives past expiry_time_s (e.g., t=45s) -> transitions to MISMATCH_EXPIRED and unlocks!
    conf2, mis2 = ledger.reconcile(45.0, active_target_keys=["T1"])
    assert len(conf2) == 0
    assert len(mis2) == 1
    assert mis2[0].status == STATUS_MISMATCH
    assert ledger.residual_survival_prob("T1", 45.0) == 1.0
    assert ledger.mismatch_count_for_target("T1") == 1


def test_commitment_ledger_confirmed_kill_when_track_vanishes() -> None:
    ledger = InFlightCommitmentLedger()
    ledger.register(
        shooter_id="shorad_unit",
        target_key="T2",
        sim_time_s=50.0,
        distance_m=8_000.0,
        closing_speed_mps=240.0,
    )
    # Next cycle at t=55s, T2 is no longer in active_target_keys -> CONFIRMED_EFFECT
    conf, mis = ledger.reconcile(55.0, active_target_keys=["T99"])
    assert len(conf) == 1
    assert len(mis) == 0
    assert conf[0].status == STATUS_CONFIRMED
    summary = ledger.summary()
    assert summary["confirmed_effects"] == 1
    assert summary["in_flight_pending"] == 0


def test_epistemic_belief_sequential_decoy_and_eoir_updates() -> None:
    tracker = EpistemicTrackBeliefTracker(sequential_memory=True)

    # Frame 1-3: Unconfirmed subsonic track at 28 km with high RCS variance (suspect decoy)
    suspect_trk = {
        "id": "trk-decoy-1",
        "range_m": 28_000.0,
        "alt_m": 2_500.0,
        "speed_mps": 235.0,
        "closing_velocity_mps": 230.0,
        "tta_asset_s": 121.7,
        "est_rcs_dbsm": 3.8,
        "rcs_valid": True,
        "rcs_variance": 9.8,
        "eoir_status": "UNCONFIRMED",
    }
    b1, n1 = tracker.update(10.0, [suspect_trk])
    assert n1 == 1
    p_decoy_1 = b1["trk-decoy-1"].p_decoy

    b2, n2 = tracker.update(15.0, [suspect_trk])
    assert n2 == 0
    assert b2["trk-decoy-1"].p_decoy > p_decoy_1
    assert b2["trk-decoy-1"].can_wait_for_eoir is True

    # Once inside 12 km with LOW_IR_SUSPECT_DECOY, decoy probability approaches certainty
    confirmed_decoy = dict(suspect_trk, range_m=10_500.0, tta_asset_s=45.0, eoir_status="LOW_IR_SUSPECT_DECOY")
    b3, _ = tracker.update(90.0, [confirmed_decoy])
    assert b3["trk-decoy-1"].p_decoy > 0.90
    assert b3["trk-decoy-1"].entropy < 0.35


def test_epistemic_belief_supersonic_arm_detection() -> None:
    tracker = EpistemicTrackBeliefTracker(sequential_memory=True)
    arm_trk = {
        "id": "trk-arm-1",
        "range_m": 22_000.0,
        "sentinel_range_m": 20_000.0,
        "heading_to_radar_deg": 8.0,
        "alt_m": 4_200.0,
        "speed_mps": 880.0,
        "closing_velocity_mps": 870.0,
        "tta_asset_s": 25.0,
        "est_rcs_dbsm": -6.0,
        "rcs_valid": True,
        "rcs_variance": 1.2,
        "eoir_status": "UNCONFIRMED",
    }
    beliefs, _ = tracker.update(40.0, [arm_trk])
    bel = beliefs["trk-arm-1"]
    assert bel.p_hostile_kinetic > 0.90
    assert bel.p_decoy < 0.10


def test_epistemic_belief_unmasks_cold_body_diving_glide_munition() -> None:
    tracker = EpistemicTrackBeliefTracker(sequential_memory=True)
    diving_agm = {
        "id": "trk-glide-agm",
        "range_m": 10_800.0,
        "alt_m": 1_320.0,
        "speed_mps": 280.0,
        "alt_change_rate_mps": -34.0,
        "closing_velocity_mps": 278.0,
        "tta_asset_s": 38.8,
        "est_rcs_dbsm": -12.0,
        "rcs_valid": True,
        "rcs_variance": 1.4,
        "eoir_status": "LOW_IR_SUSPECT_DECOY",
    }
    beliefs, _ = tracker.update(300.0, [diving_agm])
    bel = beliefs["trk-glide-agm"]
    assert bel.p_real > 0.80
    assert bel.p_decoy < 0.20
