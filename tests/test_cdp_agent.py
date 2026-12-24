"""Unit tests for CDP-C2 (M2 Gate, M3 Policy Synthesis, M4 System-1 Optimizer & Orthogonal Ablations)."""

from __future__ import annotations

from command_agent.cdp_agent import (
    BvrMacroPolicy,
    CDPAgentConfig,
    CDPBvrAgent,
    CDPIadsAgent,
    IadsMacroPolicy,
    MetacognitiveGate,
)
from command_agent.domain import Airport, Freshness, Observation, Platform, Track, Weapon
from command_agent.llm_backends import LLMCallResult, extract_json_object
from command_agent.perception import perceive


class StubLLMClient:
    """Deterministic stub client recording System-2 invocations."""

    def __init__(self, response_json: dict | None = None, ok: bool = True) -> None:
        self.response_json = response_json or {
            "posture": "DECOY_ATTRITION_TRAP",
            "w_cost": 1.75,
            "decoy_hold_prob": 0.45,
            "hold_for_eoir_tta_s": 50.0,
            "saturation_rem_threshold": 0.25,
            "max_blink_duration_s": 18.0,
            "eoir_trap_tracks": ["T_suspect"],
            "priority_standoff_tracks": ["T_fast"],
            "rationale": "trap subsonic decoys for EOIR",
        }
        self.ok = ok
        self.calls = 0

    def close(self) -> None:
        pass

    def query_json(self, system_prompt: str, user_prompt: str, *, budget_ms: float | None = None) -> LLMCallResult:
        self.calls += 1
        if not self.ok:
            return LLMCallResult(
                ok=False, status="timeout", parsed_json=None, raw_text="",
                latency_ms=100.0, provider="stub", model_requested="stub",
                model_resolved="stub", model_digest="sha256:stub",
                prompt_tokens=None, completion_tokens=None, error="timeout",
            )
        return LLMCallResult(
            ok=True, status="ok", parsed_json=self.response_json,
            raw_text="{}", latency_ms=12.5, provider="stub",
            model_requested="stub", model_resolved="stub-v1",
            model_digest="sha256:stub", prompt_tokens=150, completion_tokens=45,
        )


def _dummy_iads_obs(sim_time_s: float = 20.0) -> Observation:
    units = [
        Platform("area_unit", "SAM_SITE", 23.0, 114.0, 50.0, 0.0, 0.0, True, "ready", ()),
        Platform("medium_unit", "SAM_SITE", 23.01, 114.01, 50.0, 0.0, 0.0, True, "ready", ()),
        Platform("shorad_unit", "SAM_SITE", 23.005, 114.005, 50.0, 0.0, 0.0, True, "ready", ()),
        Platform("coyote_unit", "SAM_SITE", 23.005, 114.006, 50.0, 0.0, 0.0, True, "ready", ()),
        Platform("cram_unit", "SAM_SITE", 23.0, 114.0, 50.0, 0.0, 0.0, True, "ready", ()),
    ]
    return Observation(
        schema_version="observation-v1",
        run_id="run-test",
        observation_id=f"obs-{int(sim_time_s)}",
        revision=1,
        side="red",
        sim_time_s=sim_time_s,
        captured_at_utc="2026-11-25T00:00:00Z",
        source="zmq",
        simulation_state="running",
        freshness=Freshness(0.0, "fresh"),
        own_platforms=tuple(units),
        tracks=(),
        airports=(),
        events=(),
    )


def _dummy_domain_state(sim_time_s: float = 20.0) -> dict:
    return {
        "time_s": sim_time_s,
        "asset_hp": 100.0,
        "defense_cost": 0.0,
        "radars": {
            "sentinel_online": True,
            "sentinel_emcon_state": "ACTIVE",
            "ltamds_online": True,
            "ltamds_emcon_state": "ACTIVE",
        },
        "units": [
            {"id": "area_unit", "ammo": 6, "reloading": False, "max_range_m": 75_000.0},
            {"id": "area_unit_2", "ammo": 6, "reloading": False, "max_range_m": 75_000.0},
            {"id": "medium_unit", "ammo": 8, "reloading": False, "max_range_m": 38_000.0},
            {"id": "medium_unit_2", "ammo": 8, "reloading": False, "max_range_m": 38_000.0},
            {"id": "shorad_unit", "ammo": 10, "reloading": False, "max_range_m": 12_000.0},
            {"id": "shorad_unit_2", "ammo": 10, "reloading": False, "max_range_m": 12_000.0},
            {"id": "coyote_unit", "ammo": 8, "reloading": False, "max_range_m": 12_000.0},
            {"id": "coyote_unit_2", "ammo": 8, "reloading": False, "max_range_m": 12_000.0},
            {"id": "cram_unit", "ammo": 60, "reloading": False, "max_range_m": 4_500.0},
            {"id": "cram_unit_2", "ammo": 60, "reloading": False, "max_range_m": 4_500.0},
        ],
        "tracks": [
            {
                "id": "T_suspect",
                "range_m": 30_000.0,
                "lat_deg": 23.22,
                "lon_deg": 114.18,
                "alt_m": 2500.0,
                "speed_mps": 230.0,
                "closing_velocity_mps": 225.0,
                "tta_asset_s": 133.0,
                "est_rcs_dbsm": 4.2,
                "rcs_valid": True,
                "rcs_variance": 9.5,
                "eoir_status": "UNCONFIRMED",
                "pending_tasks": 0,
                "shots_assigned": 0,
            },
            {
                "id": "T_fast",
                "range_m": 26_000.0,
                "lat_deg": 23.19,
                "lon_deg": 114.14,
                "alt_m": 1200.0,
                "speed_mps": 480.0,
                "closing_velocity_mps": 475.0,
                "tta_asset_s": 54.7,
                "est_rcs_dbsm": -4.0,
                "rcs_valid": True,
                "rcs_variance": 1.1,
                "eoir_status": "UNCONFIRMED",
                "pending_tasks": 0,
                "shots_assigned": 0,
            },
        ],
    }


def test_extract_json_strips_think_and_fences() -> None:
    raw = "<think>\nsome thoughts\n</think>\n```json\n{\"w_cost\": 1.5, \"posture\": \"BALANCED_LAYERED\",}\n```"
    parsed = extract_json_object(raw)
    assert parsed["w_cost"] == 1.5
    assert parsed["posture"] == "BALANCED_LAYERED"


def test_macro_policy_safe_box_projection() -> None:
    pol = IadsMacroPolicy.from_llm_json(
        {
            "posture": "INVALID_MODE",
            "w_cost": 999.0,
            "decoy_hold_prob": -5.0,
            "max_blink_duration_s": 120.0,
            "eoir_trap_tracks": ["T_suspect", "UNKNOWN_GHOST"],
        },
        valid_track_ids={"T_suspect", "T_fast"},
    )
    assert pol.posture == "BALANCED_LAYERED"
    assert pol.w_cost == 2.50
    assert pol.decoy_hold_prob == 0.35
    assert pol.max_blink_duration_s == 30.0
    assert pol.eoir_trap_track_ids == ("T_suspect",)


def test_cdp_iads_agent_gate_and_commitment_suppression() -> None:
    stub = StubLLMClient()
    agent = CDPIadsAgent(CDPAgentConfig.full(), stub)

    state1 = _dummy_domain_state(20.0)
    obs1 = _dummy_iads_obs(20.0)
    orders1, tel1 = agent.step(1, state1, obs1)

    # Cycle 1 triggers initial_contact -> calls System-2 once -> holds T_suspect, engages T_fast
    assert tel1["llm_called"] is True
    assert tel1["gate_reason"] == "initial_contact"
    assert stub.calls == 1
    engaged_ids_1 = [o.arguments["track_id"] for o in orders1 if o.tool_id == "IADS_ENGAGE"]
    assert "T_fast" in engaged_ids_1
    assert "T_suspect" not in engaged_ids_1  # Deferred to 12 km EO/IR trap!

    # Register accepted engagement -> missile is now in flight
    agent.register_accepted_orders(20.0, state1, obs1, orders1, [True] * len(orders1))

    # Cycle 2 (5s later, t=25s): kernel pending_tasks is 0 (missile already launched),
    # but M1 commitment ledger knows missile is in flight -> NO duplicate shot, NO LLM call!
    state2 = _dummy_domain_state(25.0)
    obs2 = _dummy_iads_obs(25.0)
    orders2, tel2 = agent.step(2, state2, obs2)
    assert tel2["llm_called"] is False
    assert stub.calls == 1
    engaged_ids_2 = [o.arguments["track_id"] for o in orders2 if o.tool_id == "IADS_ENGAGE"]
    assert "T_fast" not in engaged_ids_2


def test_cdp_orthogonal_single_factor_switches() -> None:
    full = CDPAgentConfig.full()
    for variant, changed_field in [
        (CDPAgentConfig.wo_system2(), "enable_system2"),
        (CDPAgentConfig.wo_belief(), "enable_belief"),
        (CDPAgentConfig.wo_commitment(), "enable_commitment"),
        (CDPAgentConfig.wo_gate(), "enable_metacognitive_gate"),
    ]:
        diffs = [
            name for name in ("enable_system2", "enable_belief", "enable_commitment", "enable_metacognitive_gate", "enable_blind_window_lock")
            if getattr(full, name) != getattr(variant, name)
        ]
        assert diffs == [changed_field], f"Expected strictly 1 switch diff, got {diffs}"


def test_cdp_bvr_agent_prevents_overkill_across_cycles() -> None:
    stub = StubLLMClient({
        "posture": "DISCIPLINED_STANDOFF",
        "preferred_range_ratio": 0.72,
        "max_off_boresight_deg": 35.0,
        "saturation_rem_threshold": 0.25,
        "max_fires_per_cycle": 2,
        "rationale": "1 shot per target",
    })
    bvr = CDPBvrAgent(CDPAgentConfig.full(), stub, max_steps=4)

    obs = Observation(
        schema_version="observation-v1",
        run_id="bvr-test",
        observation_id="obs-bvr-1",
        revision=1,
        side="red",
        sim_time_s=5.0,
        captured_at_utc="2026-11-25T00:00:00Z",
        source="zmq",
        simulation_state="running",
        freshness=Freshness(0.0, "fresh"),
        own_platforms=(
            Platform("red_uav_1", "UCAV", 23.25, 114.33, 5000.0, 45.0, 250.0, True, "ready",
                     (Weapon("aam", 2, 30_000.0),)),
            Platform("red_uav_2", "UCAV", 23.26, 114.34, 5000.0, 45.0, 250.0, True, "ready",
                     (Weapon("aam", 2, 30_000.0),)),
        ),
        tracks=(
            Track("trk-1", "air", 23.33, 114.42, 6000.0, 225.0, 220.0, 1.0, 0.5, "radar", "blue_uav_1"),
        ),
        airports=(Airport("base-1", 23.1, 114.1, "open", 4),),
        events=(),
    )
    sit1 = perceive(obs)
    dec1 = bvr.decide(sit1)
    steps1 = dec1.candidates[0].plan.steps
    # Only 1 missile committed to the single target even though 2 shooters are in range!
    assert len([s for s in steps1 if s.skill == "engage"]) == 1

    # Next cycle (t=10s), target moved slightly along heading 225 deg, missile still in flight -> holds fire
    obs2 = Observation(
        schema_version="observation-v1",
        run_id="bvr-test",
        observation_id="obs-bvr-2",
        revision=2,
        side="red",
        sim_time_s=10.0,
        captured_at_utc="2026-11-25T00:00:00Z",
        source="zmq",
        simulation_state="running",
        freshness=Freshness(0.0, "fresh"),
        own_platforms=obs.own_platforms,
        tracks=(
            Track("trk-1", "air", 23.322, 114.412, 6000.0, 225.0, 220.0, 1.0, 0.5, "radar", "blue_uav_1"),
        ),
        airports=obs.airports,
        events=(),
    )
    sit2 = perceive(obs2)
    dec2 = bvr.decide(sit2)
    steps2 = dec2.candidates[0].plan.steps
    assert len([s for s in steps2 if s.skill == "engage"]) == 0


def test_initial_iads_policy_self_correction_with_system2() -> None:
    misprior = IadsMacroPolicy.uncalibrated_standoff_prior()
    fixed_agent = CDPIadsAgent(
        CDPAgentConfig(arm_name="wo_s2_mis", enable_system2=False, initial_iads_policy=misprior),
        llm_client=None,
    )
    assert fixed_agent.active_policy.posture == "SATURATION_DEFENSE"
    assert fixed_agent.active_policy.w_cost == 0.45

    stub = StubLLMClient()
    adaptive_agent = CDPIadsAgent(
        CDPAgentConfig(arm_name="full_mis", enable_system2=True, initial_iads_policy=misprior),
        llm_client=stub,
    )
    first_prompt = adaptive_agent._build_system2_prompt(20.0, _dummy_domain_state(20.0), {}, "initial_contact")
    assert '"prev_posture": "UNINITIALIZED"' in first_prompt
    orders, meta = adaptive_agent.step(1, _dummy_domain_state(20.0), _dummy_iads_obs(20.0))
    assert stub.calls == 1
    assert adaptive_agent.active_policy.posture == "DECOY_ATTRITION_TRAP"
    assert adaptive_agent.active_policy.w_cost == 1.75
    assert meta["gate_triggered"] is True
    second_prompt = adaptive_agent._build_system2_prompt(25.0, _dummy_domain_state(25.0), {}, "wave_surge")
    assert '"prev_posture": "DECOY_ATTRITION_TRAP"' in second_prompt


def test_third_party_deepseek_config_resolution(monkeypatch) -> None:
    from pathlib import Path
    import uuid
    from command_agent.decision_r1 import DeepSeekDecisionAgent
    from command_agent.llm_backends import UnifiedJSONLLMClient

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_BASE_URL", raising=False)
    monkeypatch.delenv("DEEPSEEK_MODEL", raising=False)

    scratch_dir = Path(__file__).resolve().parents[1] / "runs" / "_unit_tmp"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    cfg_file = scratch_dir / f"llm_test_{uuid.uuid4().hex}.json"
    try:
        cfg_file.write_text(
            '{"deepseek":{"api_key":"sk-thirdparty-test","base_url":"https://relay.example.com/v1/chat/completions","model":"deepseek-ai/DeepSeek-V3"}}',
            encoding="utf-8",
        )

        c1 = UnifiedJSONLLMClient(provider="deepseek", model=None, config_path=str(cfg_file))
        try:
            assert c1.api_key == "sk-thirdparty-test"
            assert c1.base_url == "https://relay.example.com/v1"
            assert c1.model == "deepseek-ai/DeepSeek-V3"
        finally:
            c1.close()

        r1 = DeepSeekDecisionAgent(config_path=str(cfg_file))
        assert r1.api_key == "sk-thirdparty-test"
        assert r1.base_url == "https://relay.example.com/v1"
        assert r1.model == "deepseek-ai/DeepSeek-V3"
    finally:
        cfg_file.unlink(missing_ok=True)


