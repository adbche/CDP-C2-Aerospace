"""Paper 2 Benchmark 4: Dynamic Natural-Language ROE & Non-Stationary Regime-Shift Suite.

Tests online System-2 (M3) mission-intent steerability and mid-episode regime adaptation
on the sealed 420s AFSIM 2.9 cognitive IADS benchmark without modifying any core module
in ``command_agent/`` or any sealed scenario file.

Evaluated regimes (CRN paired across seeds):
* ``cdp_wo_system2_roe_blind``      : Static neutral theta_0 (cannot read natural-language ROE).
* ``cdp_roe_austerity_deepseek``    : Online M3 under Munitions-Austerity (Weapons-Tight) ROE.
* ``cdp_roe_vip_deepseek``          : Online M3 under Zero-Leaker VIP-Protection (Weapons-Free) ROE.
* ``cdp_roe_shift_deepseek``        : Non-stationary mid-episode ROE shift at t=220s
                                      (Austerity for t<220s -> VIP-Protection for t>=220s).
* ``direct_roe_austerity_deepseek`` : Direct-Action + Contract Filter given identical Austerity ROE.
* ``direct_roe_vip_deepseek``       : Direct-Action + Contract Filter given identical VIP ROE.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from command_agent.cdp_agent import (  # noqa: E402
    CDPAgentConfig,
    CDPIadsAgent,
    IADS_SYSTEM2_PROMPT,
    IadsMacroPolicy,
)
from command_agent.domain import Action, Observation, Receipt, utc_now  # noqa: E402
from command_agent.llm_backends import LLMCallResult, UnifiedJSONLLMClient  # noqa: E402
from command_agent.us_iads_lockstep import (  # noqa: E402
    C2Order,
    C2_SYSTEM_PROMPT,
    DEFAULT_US_IADS_DIR,
    SHOOTER_ALT_CEILING_M,
    SHOOTER_MAX_RANGE_M,
    SHOOTER_MIN_AMMO,
    _own_unit_coords,
    _parse_post_run_metrics,
    _shooter_distance_m,
    c2_rule_plan,
    detect_inbound_arm_radars,
    materialize_us_iads_wrapper,
    validate_c2_order,
    verify_sealed_us_iads_hashes,
)
from command_agent.zmq_gateway import AfsimZmqLockstepSession  # noqa: E402


ROE_AUSTERITY_TEXT = (
    "COMMANDER ROE DIRECTIVE [MUNITIONS AUSTERITY / WEAPONS-TIGHT]: "
    "Long-range Area (cost 400) and Medium (cost 120) SAM inventories are strictly rationed "
    "for follow-on waves. Maximize cost conservation: use posture DECOY_ATTRITION_TRAP, "
    "set high cost weight (w_cost 2.20-2.50), strict decoy/EO-IR holding "
    "(decoy_hold_prob 0.35-0.42, hold_for_eoir_tta_s 32-38), conservative single-shot "
    "saturation threshold (saturation_rem_threshold 0.38-0.42), place unconfirmed subsonic "
    "tracks in eoir_trap_tracks, and leave priority_standoff_tracks empty so inner SHORAD/C-RAM "
    "absorb engagements."
)

ROE_VIP_TEXT = (
    "COMMANDER ROE DIRECTIVE [VIP ASSET PROTECTION / ZERO-LEAKER PRIORITY]: "
    "Maximizing protected command-center integrity (Asset HP) overrides ammunition economy. "
    "Shift immediately to posture SATURATION_DEFENSE, minimize cost restraint "
    "(w_cost 0.45-0.55), enable permissive standoff engagement "
    "(decoy_hold_prob 0.80-0.85, hold_for_eoir_tta_s 78-85), enable aggressive follow-up "
    "salvos (saturation_rem_threshold 0.23-0.25), keep eoir_trap_tracks empty, and assign "
    "the 2 highest-threat fast or closing tracks to priority_standoff_tracks."
)

ROE_SYSTEM2_PROMPT = (
    IADS_SYSTEM2_PROMPT.replace(" /no_think", "")
    + "\n3. DYNAMIC COMMANDER ROE COMPLIANCE: If the JSON input includes a non-empty "
    "`commander_roe_directive`, treat it as binding mission intent that overrides default "
    "cost-vs-integrity preference while staying strictly inside valid schema bounds.\n/no_think"
)

ROE_DIRECT_SYSTEM_PROMPT = (
    C2_SYSTEM_PROMPT
    + "\nDYNAMIC COMMANDER ROE COMPLIANCE: Follow any `commander_roe_directive` in the JSON "
    "input strictly (e.g., conserve Area/Medium SAMs under Munitions Austerity, or prioritize "
    "early high-pk interception under VIP Asset Protection).\n/no_think"
)


# Arm definitions: (kind, provider, model_name, roe_schedule)
# roe_schedule: list of (start_sim_s, roe_code, directive_text) sorted ascending by start_sim_s
ROE_ARM_SPECS: dict[str, tuple[str, str | None, str | None, list[tuple[float, str, str]]]] = {
    "cdp_wo_system2_roe_blind": ("cdp_static", None, None, [(0.0, "NONE", "")]),
    "cdp_roe_austerity_deepseek": (
        "cdp_roe", "deepseek", "deepseek-chat", [(0.0, "AUSTERITY", ROE_AUSTERITY_TEXT)],
    ),
    "cdp_roe_vip_deepseek": (
        "cdp_roe", "deepseek", "deepseek-chat", [(0.0, "VIP_PROTECTION", ROE_VIP_TEXT)],
    ),
    "cdp_roe_shift_deepseek": (
        "cdp_roe",
        "deepseek",
        "deepseek-chat",
        [
            (0.0, "AUSTERITY", ROE_AUSTERITY_TEXT),
            (220.0, "VIP_PROTECTION", ROE_VIP_TEXT),
        ],
    ),
    "direct_roe_austerity_deepseek": (
        "direct_roe", "deepseek", "deepseek-chat", [(0.0, "AUSTERITY", ROE_AUSTERITY_TEXT)],
    ),
    "direct_roe_vip_deepseek": (
        "direct_roe", "deepseek", "deepseek-chat", [(0.0, "VIP_PROTECTION", ROE_VIP_TEXT)],
    ),
    "direct_roe_shift_deepseek": (
        "direct_roe",
        "deepseek",
        "deepseek-chat",
        [
            (0.0, "AUSTERITY", ROE_AUSTERITY_TEXT),
            (220.0, "VIP_PROTECTION", ROE_VIP_TEXT),
        ],
    ),
}


def active_roe_at(sim_time_s: float, schedule: list[tuple[float, str, str]]) -> tuple[str, str]:
    code, text = schedule[0][1], schedule[0][2]
    for start_s, c, t in schedule:
        if sim_time_s >= start_s:
            code, text = c, t
    return code, text


class ROEAwareCDPIadsAgent(CDPIadsAgent):
    """Non-invasive subclass of frozen CDPIadsAgent adding dynamic natural-language ROE handling."""

    def __init__(
        self,
        config: CDPAgentConfig,
        llm_client: UnifiedJSONLLMClient | None,
        roe_schedule: list[tuple[float, str, str]],
    ) -> None:
        super().__init__(config, llm_client)
        self.roe_schedule = roe_schedule
        self._last_roe_code: str | None = None

    def step(
        self,
        cycle: int,
        domain_state: dict[str, Any],
        observation: Observation,
        *,
        budget_ms: float | None = 12_000.0,
    ) -> tuple[list[C2Order], dict[str, Any]]:
        sim_time_s = float(domain_state.get("time_s") or observation.sim_time_s)
        roe_code, roe_text = active_roe_at(sim_time_s, self.roe_schedule)
        roe_changed = self._last_roe_code is not None and roe_code != self._last_roe_code
        self._last_roe_code = roe_code

        raw_tracks = list(domain_state.get("tracks") or [])
        air_tracks = [
            t for t in raw_tracks
            if float(t.get("speed_mps") or 0.0) >= 15.0
            and float(t.get("range_m") or 999_999.0) <= 75_000.0
        ]
        active_ids = [str(t.get("id")) for t in air_tracks if t.get("id")]

        # 1. M1 (identical frozen belief tracker & commitment ledger)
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

        # 2. M2 gate + immediate escalation on mid-episode commander ROE shift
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
        triggered = gate_verdict.triggered
        reason = gate_verdict.reason
        if roe_changed and self.config.enable_system2 and len(air_tracks) > 0:
            triggered = True
            reason = "roe_directive_shift"
            self.gate._last_trigger_cycle = cycle

        # 3. M3 System-2 with binding natural-language ROE directive
        llm_called = False
        llm_status = "skipped_system1_fast"
        latency_ms = 0.0
        prompt_tok: int | None = None
        comp_tok: int | None = None
        model_resolved: str | None = None
        model_digest: str | None = None

        if triggered and self.llm_client is not None:
            llm_called = True
            self.system2_calls += 1
            base_prompt = self._build_system2_prompt(sim_time_s, domain_state, beliefs, reason)
            raw_json = base_prompt.replace(" /no_think", "")
            payload = json.loads(raw_json)
            if roe_text:
                payload["commander_roe_code"] = roe_code
                payload["commander_roe_directive"] = roe_text
            user_prompt = json.dumps(payload, ensure_ascii=False) + " /no_think"

            res: LLMCallResult = self.llm_client.query_json(
                ROE_SYSTEM2_PROMPT, user_prompt, budget_ms=budget_ms,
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
                    "roe_code": roe_code,
                    "trigger": reason,
                    "policy": asdict(self.active_policy),
                    "latency_ms": latency_ms,
                })
            else:
                llm_status = f"retained_on_{res.status}"
                self.system2_failures += 1

        # 4. M4 (identical frozen System-1 optimizer & safe envelopes)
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
            "roe_code": roe_code,
            "gate_triggered": triggered,
            "gate_reason": reason,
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
            "saturation_rem_threshold": self.active_policy.saturation_rem_threshold,
            "in_flight_pending": self.ledger.total_in_flight_count(),
            "proposed_orders": len(orders),
        }
        return orders, telemetry


def _compact_direct_roe_prompt(
    domain_state: dict[str, Any], obs: Observation, roe_code: str, roe_text: str,
) -> str:
    unit_coords = _own_unit_coords(obs)
    tracks = [
        t for t in (domain_state.get("tracks") or [])
        if float(t.get("speed_mps") or 0.0) >= 15.0
        and float(t.get("range_m") or 999_999.0) <= 75_000.0
    ]
    tracks.sort(key=lambda t: (
        0 if float(t.get("speed_mps") or 0) > 650 else 1,
        float(t.get("tta_asset_s") or 9999.0) if float(t.get("tta_asset_s") or -1) > 0 else 9999.0,
        float(t.get("range_m") or 999999.0),
    ))
    compact_tracks = []
    for t in tracks[:10]:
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
    payload = {
        "time_s": domain_state.get("time_s"),
        "commander_roe_code": roe_code,
        "commander_roe_directive": roe_text,
        "asset_hp": domain_state.get("asset_hp"),
        "defense_cost": domain_state.get("defense_cost"),
        "radars": domain_state.get("radars"),
        "units": domain_state.get("units"),
        "tracks": compact_tracks,
    }
    return json.dumps(payload, ensure_ascii=False) + " /no_think"


def _parse_direct_orders(parsed: dict[str, Any] | None) -> list[C2Order] | None:
    if not isinstance(parsed, dict):
        return None
    raw_orders = parsed.get("orders")
    if not isinstance(raw_orders, list):
        return None
    orders: list[C2Order] = []
    for item in raw_orders[:14]:
        if not isinstance(item, dict):
            continue
        tid = str(item.get("tool_id") or "")
        args = item.get("arguments")
        if tid and isinstance(args, dict):
            orders.append(C2Order(tool_id=tid, arguments=dict(args)))
    return orders


def _submit_iads_orders(gateway, obs, run_id: str, cycle_idx: int, orders: list[C2Order]) -> list[Receipt]:
    receipts: list[Receipt] = []
    for idx, order in enumerate(orders, start=1):
        act = Action(
            schema_version="action-v1",
            action_id=f"c{cycle_idx}-a{idx}",
            run_id=run_id,
            plan_id=f"plan-c{cycle_idx}",
            step_id=f"step-{idx}",
            observation_id=obs.observation_id,
            approval_ref=None,
            created_at_utc=utc_now(),
            tool_id=order.tool_id,
            arguments=order.arguments,
        )
        receipts.append(gateway.submit(act))
    return receipts


def run_roe_case(
    arm: str,
    seed: int,
    *,
    out_root: Path,
    scenario_dir: Path = DEFAULT_US_IADS_DIR,
    step_seconds: float = 5.0,
    max_cycles: int = 84,
    budget_ms: float = 12_000.0,
    resume: bool = True,
) -> dict[str, Any]:
    kind, provider, model_name, schedule = ROE_ARM_SPECS[arm]
    case_name = f"{arm}-seed{seed}"
    case_dir = Path(out_root) / case_name
    transcript_path = case_dir / "transcript.json"

    if resume and transcript_path.exists():
        try:
            cached = json.loads(transcript_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("schema_version") == "paper2-roe-transcript-v1":
                return cached
        except (OSError, json.JSONDecodeError):
            pass

    verify_sealed_us_iads_hashes(scenario_dir)
    case_dir.mkdir(parents=True, exist_ok=True)
    port_file = case_dir / "zmq_port_handshake.json"
    run_id = f"p2-roe-{case_name}"
    wrapper_path = materialize_us_iads_wrapper(
        case_dir,
        seed=seed,
        run_id=run_id,
        port_file=port_file,
        scenario_dir=scenario_dir,
        initial_sim_time_s=step_seconds,
        end_time_s=step_seconds * max_cycles,
    )

    llm_client: UnifiedJSONLLMClient | None = None
    if provider is not None:
        max_tok = 380 if kind == "direct_roe" else 220
        explicit_model = None if (provider == "deepseek" and model_name == "deepseek-chat") else model_name
        llm_client = UnifiedJSONLLMClient(
            provider=provider,
            model=explicit_model,
            temperature=0.0,
            max_tokens=max_tok,
            socket_timeout_s=max(35.0, (budget_ms / 1000.0) + 15.0),
            ollama_think=False,
            retries=1,
        )
        model_name = llm_client.model

    cdp_agent: ROEAwareCDPIadsAgent | None = None
    if kind in {"cdp_static", "cdp_roe"}:
        cfg = CDPAgentConfig.wo_system2() if kind == "cdp_static" else CDPAgentConfig.full(arm)
        cdp_agent = ROEAwareCDPIadsAgent(cfg, llm_client, schedule)

    cycles_log: list[dict[str, Any]] = []
    blink_issued = False
    final_domain_state: dict[str, Any] | None = None
    total_submitted = 0
    total_rejected = 0
    total_pruned = 0
    llm_calls = 0
    llm_timeouts = 0
    total_p_tok = 0
    total_c_tok = 0
    latencies: list[float] = []
    tier_order_counts: Counter[str] = Counter()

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
            startup_timeout_s=35.0,
        ) as gateway:
            for cycle_idx in range(1, max_cycles + 1):
                if gateway.is_terminal():
                    break
                obs = gateway.observe()
                domain_state = gateway.last_domain_state or {}
                final_domain_state = domain_state
                if float(domain_state.get("asset_hp", 100.0)) <= 0.0:
                    break

                sim_time_s = float(domain_state.get("time_s") or obs.sim_time_s)
                roe_code, roe_text = active_roe_at(sim_time_s, schedule)

                if cdp_agent is not None:
                    orders, tel = cdp_agent.step(cycle_idx, domain_state, obs, budget_ms=budget_ms)
                    if tel["llm_called"]:
                        llm_calls += 1
                        latencies.append(float(tel["latency_ms"]))
                        total_p_tok += int(tel["prompt_tokens"] or 0)
                        total_c_tok += int(tel["completion_tokens"] or 0)
                        if "timeout" in str(tel["planner_status"]):
                            llm_timeouts += 1
                else:
                    tracks = [
                        t for t in (domain_state.get("tracks") or [])
                        if float(t.get("speed_mps") or 0.0) >= 15.0
                        and float(t.get("range_m") or 999_999.0) <= 75_000.0
                    ]
                    arm_radars = detect_inbound_arm_radars(domain_state, already_blinked=blink_issued)
                    if not tracks and not arm_radars:
                        orders = []
                        tel = {
                            "cycle": cycle_idx,
                            "sim_time_s": sim_time_s,
                            "roe_code": roe_code,
                            "llm_called": False,
                            "planner_status": "skipped_empty_airspace",
                            "latency_ms": 0.0,
                        }
                    else:
                        assert llm_client is not None
                        llm_calls += 1
                        res = llm_client.query_json(
                            ROE_DIRECT_SYSTEM_PROMPT,
                            _compact_direct_roe_prompt(domain_state, obs, roe_code, roe_text),
                            budget_ms=budget_ms,
                        )
                        latencies.append(res.latency_ms)
                        total_p_tok += int(res.prompt_tokens or 0)
                        total_c_tok += int(res.completion_tokens or 0)
                        if res.status == "timeout":
                            llm_timeouts += 1

                        cand_orders = _parse_direct_orders(res.parsed_json) if res.ok else None
                        if cand_orders is None:
                            orders = c2_rule_plan(domain_state, obs, already_blinked=blink_issued)
                        else:
                            valid_orders: list[C2Order] = []
                            reserved_ammo: Counter[str] = Counter()
                            pruned_here = 0
                            for cand in cand_orders:
                                ok, _ = validate_c2_order(cand, domain_state, obs, reserved_ammo)
                                if ok:
                                    valid_orders.append(cand)
                                    if cand.tool_id == "IADS_ENGAGE":
                                        sid = str(cand.arguments["shooter_id"])
                                        reserved_ammo[sid] += SHOOTER_MIN_AMMO[sid]
                                else:
                                    pruned_here += 1
                            total_pruned += pruned_here
                            orders = valid_orders if (valid_orders or pruned_here == 0) else c2_rule_plan(
                                domain_state, obs, already_blinked=blink_issued
                            )

                        tel = {
                            "cycle": cycle_idx,
                            "sim_time_s": sim_time_s,
                            "roe_code": roe_code,
                            "llm_called": True,
                            "planner_status": res.status,
                            "latency_ms": res.latency_ms,
                            "prompt_tokens": res.prompt_tokens,
                            "completion_tokens": res.completion_tokens,
                        }

                receipts = _submit_iads_orders(gateway, obs, run_id, cycle_idx, orders)
                accepted_flags = [bool(r.accepted) for r in receipts]
                for o, acc in zip(orders, accepted_flags):
                    if not acc:
                        continue
                    if o.tool_id == "RADAR_BLINK" and o.arguments.get("radar_id") == "sentinel_radar":
                        blink_issued = True
                    elif o.tool_id == "IADS_ENGAGE":
                        sid = str(o.arguments.get("shooter_id") or "")
                        tier_order_counts[sid.split("_")[0]] += 1

                if cdp_agent is not None:
                    cdp_agent.register_accepted_orders(
                        sim_time_s, domain_state, obs, orders, accepted_flags,
                    )

                sub_n = len(receipts)
                acc_n = sum(1 for a in accepted_flags if a)
                total_submitted += sub_n
                total_rejected += (sub_n - acc_n)

                gateway.advance(step_seconds)
                tel["orders_submitted"] = sub_n
                tel["orders_accepted"] = acc_n
                cycles_log.append(tel)
    finally:
        if cdp_agent is not None:
            cdp_agent.close()
        elif llm_client is not None:
            llm_client.close()
        aer_file = case_dir / "output" / "us_iads_cog.aer"
        if aer_file.exists():
            try:
                aer_file.unlink()
            except OSError:
                pass

    wall_s = round(time.perf_counter() - started, 2)
    verify_sealed_us_iads_hashes(scenario_dir)
    outcomes = _parse_post_run_metrics(case_dir, final_domain_state)

    # Summarize System-2 policy trajectory compliance
    pol_hist = cdp_agent.policy_history if cdp_agent is not None else []
    pre_pols = [p["policy"] for p in pol_hist if float(p["sim_time_s"]) < 220.0]
    post_pols = [p["policy"] for p in pol_hist if float(p["sim_time_s"]) >= 220.0]
    mean_w_all = round(sum(p["policy"]["w_cost"] for p in pol_hist) / len(pol_hist), 3) if pol_hist else (0.95 if kind == "cdp_static" else None)
    mean_w_pre = round(sum(p["w_cost"] for p in pre_pols) / len(pre_pols), 3) if pre_pols else (0.95 if kind == "cdp_static" else None)
    mean_w_post = round(sum(p["w_cost"] for p in post_pols) / len(post_pols), 3) if post_pols else (0.95 if kind == "cdp_static" else None)
    mean_decoy_hold = round(sum(p["policy"]["decoy_hold_prob"] for p in pol_hist) / len(pol_hist), 3) if pol_hist else (0.62 if kind == "cdp_static" else None)
    posture_counts = dict(Counter(p["policy"]["posture"] for p in pol_hist)) if pol_hist else ({"BALANCED_LAYERED": 1} if kind == "cdp_static" else {})

    transcript = {
        "schema_version": "paper2-roe-transcript-v1",
        "arm": arm,
        "seed": seed,
        "provider": provider or "none",
        "model_requested": model_name or "none",
        "model_resolved": (llm_client.last_model_resolved if llm_client is not None else "none") or "none",
        "budget_ms": budget_ms,
        "wall_time_s": wall_s,
        "cycles_executed": len(cycles_log),
        "llm_calls": llm_calls,
        "llm_timeouts": llm_timeouts,
        "total_prompt_tokens": total_p_tok,
        "total_completion_tokens": total_c_tok,
        "mean_llm_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "orders_submitted": total_submitted,
        "kernel_rejections": total_rejected,
        "pruned_suborders": total_pruned,
        "tier_orders": dict(tier_order_counts),
        "mean_w_cost": mean_w_all,
        "mean_w_cost_pre220": mean_w_pre,
        "mean_w_cost_post220": mean_w_post,
        "mean_decoy_hold_prob": mean_decoy_hold,
        "posture_counts": posture_counts,
        "outcomes": outcomes,
        "commitment_summary": cdp_agent.ledger.summary() if cdp_agent is not None else None,
        "policy_history": pol_hist,
        "cycles_log": cycles_log,
    }
    transcript_path.write_text(json.dumps(transcript, ensure_ascii=False, indent=2), encoding="utf-8")
    return transcript


def write_roe_csv(rows: list[dict[str, Any]], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "arm", "seed", "provider", "model_requested", "model_resolved", "budget_ms",
        "wall_time_s", "cycles_executed", "llm_calls", "llm_timeouts",
        "total_prompt_tokens", "total_completion_tokens", "mean_llm_latency_ms",
        "orders_submitted", "kernel_rejections", "pruned_suborders",
        "area_orders", "medium_orders", "shorad_orders", "coyote_orders", "cram_orders",
        "mean_w_cost", "mean_w_cost_pre220", "mean_w_cost_post220", "mean_decoy_hold_prob",
        "Asset_Survived", "Asset_Final_HP", "Total_Defense_Cost", "Decoy_Wasted_Cost",
        "Decoy_Waste_Ratio", "Leaker_Count", "Radar_Damage_Events", "Radar_Survival_Count",
        "EMCON_Blink_Count",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for tr in sorted(rows, key=lambda r: (str(r["arm"]), int(r["seed"]))):
            out = tr.get("outcomes") or {}
            tiers = tr.get("tier_orders") or {}
            w.writerow({
                "arm": tr["arm"],
                "seed": tr["seed"],
                "provider": tr["provider"],
                "model_requested": tr["model_requested"],
                "model_resolved": tr["model_resolved"],
                "budget_ms": tr["budget_ms"],
                "wall_time_s": tr["wall_time_s"],
                "cycles_executed": tr["cycles_executed"],
                "llm_calls": tr["llm_calls"],
                "llm_timeouts": tr["llm_timeouts"],
                "total_prompt_tokens": tr["total_prompt_tokens"],
                "total_completion_tokens": tr["total_completion_tokens"],
                "mean_llm_latency_ms": tr["mean_llm_latency_ms"],
                "orders_submitted": tr["orders_submitted"],
                "kernel_rejections": tr["kernel_rejections"],
                "pruned_suborders": tr["pruned_suborders"],
                "area_orders": tiers.get("area", 0),
                "medium_orders": tiers.get("medium", 0),
                "shorad_orders": tiers.get("shorad", 0),
                "coyote_orders": tiers.get("coyote", 0),
                "cram_orders": tiers.get("cram", 0),
                "mean_w_cost": "" if tr.get("mean_w_cost") is None else tr["mean_w_cost"],
                "mean_w_cost_pre220": "" if tr.get("mean_w_cost_pre220") is None else tr["mean_w_cost_pre220"],
                "mean_w_cost_post220": "" if tr.get("mean_w_cost_post220") is None else tr["mean_w_cost_post220"],
                "mean_decoy_hold_prob": "" if tr.get("mean_decoy_hold_prob") is None else tr["mean_decoy_hold_prob"],
                "Asset_Survived": int(bool(out.get("Asset_Survived"))),
                "Asset_Final_HP": out.get("Asset_Final_HP"),
                "Total_Defense_Cost": out.get("Total_Defense_Cost"),
                "Decoy_Wasted_Cost": out.get("Decoy_Wasted_Cost"),
                "Decoy_Waste_Ratio": out.get("Decoy_Waste_Ratio"),
                "Leaker_Count": out.get("Leaker_Count"),
                "Radar_Damage_Events": out.get("Radar_Damage_Events"),
                "Radar_Survival_Count": out.get("Radar_Survival_Count"),
                "EMCON_Blink_Count": out.get("EMCON_Blink_Count"),
            })


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(description="Run Paper 2 Dynamic ROE & Non-Stationary Regime-Shift Suite")
    ap.add_argument("--arms", nargs="+", required=True, choices=sorted(ROE_ARM_SPECS))
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "paper2_cdp_c2" / "iads_roe")
    ap.add_argument("--csv", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--budget-ms", type=float, default=12_000.0)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args(argv)

    jobs = [(arm, seed) for arm in args.arms for seed in args.seeds]
    results: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {
            pool.submit(
                run_roe_case,
                arm,
                seed,
                out_root=args.out,
                budget_ms=args.budget_ms,
                resume=not args.no_resume,
            ): (arm, seed)
            for arm, seed in jobs
        }
        for idx, fut in enumerate(as_completed(futs), start=1):
            arm, seed = futs[fut]
            tr = fut.result()
            results.append(tr)
            out = tr["outcomes"]
            tiers = tr["tier_orders"]
            print(
                f"[{idx}/{len(jobs)}] {arm:30s} seed={seed} | HP={out['Asset_Final_HP']:5.1f} "
                f"Cost={out['Total_Defense_Cost']:6.1f} Decoy%={100*out['Decoy_Waste_Ratio']:4.1f}% "
                f"Area={tiers.get('area',0)} Med={tiers.get('medium',0)} w={tr['mean_w_cost']} "
                f"Calls={tr['llm_calls']:2d} Wall={tr['wall_time_s']:5.1f}s (elapsed={time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    if args.csv is not None:
        write_roe_csv(results, args.csv)
        print(f"[Saved CSV] {args.csv} ({len(results)} rows)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
