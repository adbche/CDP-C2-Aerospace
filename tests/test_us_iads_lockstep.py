"""Unit tests for the sealed ``us_iads_afsim`` ZMQ lockstep C2 adapter & arbiter."""

from __future__ import annotations

import unittest
from collections import Counter

from command_agent.domain import Freshness, Observation, Platform
from command_agent.us_iads_lockstep import (
    C2Order,
    DEFAULT_US_IADS_DIR,
    c2_rule_plan,
    detect_inbound_arm_radars,
    validate_c2_order,
    verify_sealed_us_iads_hashes,
)


def _dummy_obs() -> Observation:
    return Observation(
        schema_version="observation-v1",
        run_id="test",
        observation_id="obs-1",
        revision=1,
        side="red",
        controller_id="red_c2",
        sim_time_s=100.0,
        captured_at_utc="2026-11-18T00:00:00Z",
        source="afsim-zmq-lockstep",
        simulation_state="paused",
        freshness=Freshness(0.0, "fresh"),
        own_platforms=(
            Platform("area_unit", "sa-6_launcher", 60.01, 90.185, 0.0, 90.0, 0.0, True, "landed", ()),
            Platform("shorad_unit", "sa-15_launcher", 60.008, 90.07, 0.0, 90.0, 0.0, True, "landed", ()),
        ),
        tracks=(),
        airports=(),
        events=(),
    )


class UsIadsLockstepUnitTests(unittest.TestCase):
    @unittest.skipUnless(DEFAULT_US_IADS_DIR.exists(), "us_iads_afsim not mounted")
    def test_sealed_scenario_hashes_are_intact(self):
        info = verify_sealed_us_iads_hashes(DEFAULT_US_IADS_DIR)
        self.assertTrue(info["ok"])
        self.assertEqual(info["checked_files"], 44)

    def test_c2_rule_plan_blinks_radar_on_arm_and_skips_eo_confirmed_decoy(self):
        domain_state = {
            "time_s": 120.0,
            "asset_hp": 100.0,
            "defense_cost": 400.0,
            "radars": {
                "sentinel_online": True,
                "sentinel_hp": 60.0,
                "sentinel_emcon_state": "ACTIVE",
                "sentinel_cooldown_s": 0.0,
                "ltamds_online": True,
                "ltamds_hp": 60.0,
                "ltamds_emcon_state": "ACTIVE",
                "ltamds_cooldown_s": 0.0,
            },
            "units": [
                {"id": "area_unit", "ammo": 6, "reloading": False, "max_range_m": 75000.0},
                {"id": "shorad_unit", "ammo": 10, "reloading": False, "max_range_m": 12000.0},
            ],
            "tracks": [
                {
                    "id": "red_c2:101",
                    "range_m": 14500.0,
                    "sentinel_range_m": 14200.0,
                    "alt_m": 3500.0,
                    "speed_mps": 980.0,
                    "tta_asset_s": 14.5,
                    "heading_to_radar_deg": 4.0,
                    "eoir_status": "UNCONFIRMED",
                    "rcs_variance": 0.5,
                    "pending_tasks": 0,
                    "shots_assigned": 0,
                },
                {
                    "id": "red_c2:102",
                    "range_m": 9500.0,
                    "lat_deg": 60.008,
                    "lon_deg": 90.15,
                    "alt_m": 600.0,
                    "speed_mps": 240.0,
                    "tta_asset_s": 39.5,
                    "heading_to_radar_deg": 18.0,
                    "eoir_status": "LOW_IR_SUSPECT_DECOY",
                    "rcs_variance": 12.0,
                    "pending_tasks": 0,
                    "shots_assigned": 0,
                },
                {
                    "id": "red_c2:103",
                    "range_m": 9000.0,
                    "lat_deg": 60.008,
                    "lon_deg": 90.15,
                    "alt_m": 500.0,
                    "speed_mps": 250.0,
                    "tta_asset_s": 36.0,
                    "heading_to_radar_deg": 10.0,
                    "eoir_status": "HIGH_IR_THREAT",
                    "rcs_variance": 1.2,
                    "pending_tasks": 0,
                    "shots_assigned": 0,
                },
            ],
        }
        obs = _dummy_obs()
        self.assertEqual(detect_inbound_arm_radars(domain_state), ["sentinel_radar"])
        orders = c2_rule_plan(domain_state, obs)
        tools = [(o.tool_id, o.arguments) for o in orders]
        self.assertIn(("RADAR_BLINK", {"radar_id": "sentinel_radar", "duration_s": 35.0}), tools)
        engaged_tracks = [o.arguments["track_id"] for o in orders if o.tool_id == "IADS_ENGAGE"]
        self.assertIn("red_c2:103", engaged_tracks)
        self.assertNotIn("red_c2:102", engaged_tracks)

        # L1 contract check rejects out-of-range shorad on a 50 km track
        far_state = dict(domain_state, tracks=[{
            "id": "red_c2:201",
            "range_m": 52000.0,
            "lat_deg": 60.01,
            "lon_deg": 90.95,
            "alt_m": 4000.0,
            "speed_mps": 300.0,
        }])
        ok, reason = validate_c2_order(
            C2Order("IADS_ENGAGE", {"track_id": "red_c2:201", "shooter_id": "shorad_unit"}),
            far_state, obs, Counter(),
        )
        self.assertFalse(ok)
        self.assertTrue(reason.startswith("out_of_range:"))


if __name__ == "__main__":
    unittest.main()
