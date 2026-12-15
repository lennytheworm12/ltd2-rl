from pathlib import Path
import json

import numpy as np
import pytest

import ltd2_env_rs
from ltd2_rl.action_codec import ActionType, validate_actions_against_masks

MAP_DIR = Path(__file__).resolve().parents[2] / "ltd2-rl-sim" / "extracted" / "legiontd2_2v2"
HAS_MAP = MAP_DIR.exists()


@pytest.mark.skipif(not HAS_MAP, reason="extracted map directory not present")
def test_bridge_metadata_and_1v1_2v2_parity() -> None:
    bridge = ltd2_env_rs.EnvBridge(str(MAP_DIR))
    info = bridge.vocab_info()
    layout = bridge.obs_layout()

    assert bridge.obs_dim() == layout["total_len"]
    assert len(info["fighters"]) > 100
    assert len(info["mercs"]) >= 20
    assert len(info["variants"]) >= 10
    assert info["grid_cells"] == 126
    assert info["max_towers"] == 64

    v1 = ltd2_env_rs.PyVecEnv(str(MAP_DIR), mode="1v1", num_envs=2, base_seed=10, max_waves=6)
    v2 = ltd2_env_rs.PyVecEnv(str(MAP_DIR), mode="2v2", num_envs=2, base_seed=10, max_waves=6)
    s1 = v1.reset_all()
    s2 = v2.reset_all()

    assert s1["obs"].shape == (2, bridge.obs_dim())
    assert s2["obs"].shape == (2, bridge.obs_dim())
    assert s1["obs"].shape == s2["obs"].shape
    assert np.isfinite(s1["obs"]).all()
    assert np.isfinite(s2["obs"]).all()

    # In 1v1, ally and enemy_2 slices are strictly zeroed.
    ao, al = layout["ally_offset"], layout["ally_len"]
    e2o, e2l = layout["enemy_2_offset"], layout["enemy_len"]
    assert np.all(s1["obs"][:, ao : ao + al] == 0.0)
    assert np.all(s1["obs"][:, e2o : e2o + e2l] == 0.0)

    # Heuristic actions are always legal and yield zero-sum rewards.
    for _ in range(40):
        at, a0, a1 = v1.heuristic_actions()
        validate_actions_against_masks(np.asarray(at), np.asarray(a0), np.asarray(a1), s1)
        s1 = v1.step_all(at, a0, a1)
        sums = s1["rewards_by_slot"].sum(axis=1)
        assert np.allclose(sums, 0.0, atol=1e-6)
        assert bool(s1["action_types"][:, ActionType.PASS].all())


@pytest.mark.skipif(not HAS_MAP, reason="extracted map directory not present")
def test_encode_public_view_json_matches_expected_dim() -> None:
    bridge = ltd2_env_rs.EnvBridge(str(MAP_DIR))
    info = bridge.vocab_info()
    sample_view = {
        "viewer_slot": 1,
        "now_ms": 0,
        "wave": 1,
        "phase": "build",
        "wave_end_ms": 30000,
        "remaining_ms": 30000,
        "west_king": {"hp": 1000.0, "max_hp": 1000.0, "level": 1, "attack_stacks": 0, "spell_stacks": 0, "regen_stacks": 0, "dead": False},
        "east_king": {"hp": 1000.0, "max_hp": 1000.0, "level": 1, "attack_stacks": 0, "spell_stacks": 0, "regen_stacks": 0, "dead": False},
        "self_view": {
            "slot": 1,
            "gold": 250,
            "mythium": 0,
            "total_mythium": 0,
            "workers": 2.0,
            "income": 10,
            "value": 0,
            "food_used": 0,
            "food_cap": 100,
            "variant": info["variants"][0],
            "rolls": info["fighters"][:6],
            "offered_spells": [],
            "spell_id": None,
            "champion_ready": False,
            "lent": False,
            "can_reroll": False,
            "can_redraw": False,
            "towers": [],
            "queued_mercs": [],
            "researched": {},
            "stock": {},
            "training_queue_len": 0,
        },
        "ally_view": None,
        "enemy_views": [
            {"slot": 5, "variant": None, "spell_id": None, "revealed_fighter_value": 0, "revealed_towers": []}
        ],
        "current_wave_lane_status": {},
        "current_wave_mercs_sent_to": {},
        "wave_history": [],
        "winner_west": None,
    }
    vec = bridge.encode_public_view_json(json.dumps(sample_view))
    assert vec.shape == (bridge.obs_dim(),)
    assert vec.dtype == np.float32
    assert np.isfinite(vec).all()
