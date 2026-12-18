import json
from pathlib import Path

import numpy as np
import pytest

import ltd2_env_rs
from ltd2_rl.action_codec import validate_actions_against_masks
from ltd2_rl.league import HEURISTIC_OPPONENT, PLATINUM_OPPONENT, OpponentPool
from ltd2_rl.model import Ltd2ActorCritic, PolicyConfig
from ltd2_rl.ppo import PPOConfig, evaluate_vs_platinum, train_ppo

MAP_DIR = Path(__file__).resolve().parents[2] / "ltd2-rl-sim" / "extracted" / "legiontd2_2v2"
HAS_MAP = MAP_DIR.exists()


def test_opponent_pool_backward_compat_adds_platinum(tmp_path: Path) -> None:
    legacy = {
        "learner_elo": 1250.0,
        "max_snapshots": 4,
        "snapshot_order": ["snap_1"],
        "entries": {
            HEURISTIC_OPPONENT: {
                "name": HEURISTIC_OPPONENT,
                "ckpt_path": None,
                "elo": 1000.0,
                "games": 10,
                "learner_wins": 8,
                "learner_losses": 2,
                "learner_draws": 0,
            },
            "snap_1": {
                "name": "snap_1",
                "ckpt_path": str(tmp_path / "snap_1.pt"),
                "elo": 1150.0,
                "games": 5,
                "learner_wins": 3,
                "learner_losses": 2,
                "learner_draws": 0,
            },
        },
    }
    p = tmp_path / "league.json"
    p.write_text(json.dumps(legacy), encoding="utf-8")

    loaded = OpponentPool.load(p)
    assert PLATINUM_OPPONENT in loaded.entries
    assert loaded.entries[PLATINUM_OPPONENT].elo == 1400.0
    assert [s.name for s in loaded.snapshots()] == ["snap_1"]

    loaded.record_match(PLATINUM_OPPONENT, 0.0, k_factor=24.0)
    assert loaded.entries[PLATINUM_OPPONENT].games == 1
    assert loaded.entries[PLATINUM_OPPONENT].learner_losses == 1
    assert loaded.entries[HEURISTIC_OPPONENT].elo == 1000.0


@pytest.mark.skipif(not HAS_MAP, reason="extracted map directory not present")
def test_platinum_actions_legal_and_eval_and_ppo_smoke(tmp_path: Path) -> None:
    vec = ltd2_env_rs.PyVecEnv(str(MAP_DIR), mode="2v2", num_envs=4, base_seed=42, max_waves=6, num_threads=2)
    st = vec.reset_all()
    for _ in range(12):
        pat, pa0, pa1 = vec.platinum_actions()
        validate_actions_against_masks(pat, pa0, pa1, st)
        st = vec.step_all(pat.astype(np.uint8), pa0, pa1)

    bridge = ltd2_env_rs.EnvBridge(str(MAP_DIR))
    cfg_m = PolicyConfig.from_bridge(bridge, hidden_dim=64, num_blocks=1, use_spatial=False)
    model = Ltd2ActorCritic(cfg_m)
    ev = evaluate_vs_platinum(model, str(MAP_DIR), mode="2v2", games=2, device="cpu", max_waves=4, num_threads=2)
    assert ev["games"] == 2
    assert ev["wins"] + ev["losses"] + ev["draws"] == 2

    run_dir = tmp_path / "ppo_plat_smoke"
    cfg = PPOConfig(
        map_dir=str(MAP_DIR),
        mode="2v2",
        num_envs=4,
        rollout_steps=64,
        total_updates=2,
        minibatch_size=64,
        ppo_epochs=1,
        max_waves=5,
        hidden_dim=64,
        num_blocks=1,
        use_spatial=False,
        self_play_prob=0.3,
        league_prob=0.2,
        heuristic_prob=0.0,
        platinum_prob=0.5,
        eval_every=2,
        eval_games=2,
        eval_vs_platinum=True,
        snapshot_every=2,
        run_dir=str(run_dir),
        log_every=1,
        device="cpu",
        num_threads=2,
    )
    _, hist = train_ppo(cfg)
    assert len(hist) == 2
    assert hist[-1]["eval_plat_wr"] is not None
    assert (run_dir / "checkpoints" / "best_vs_platinum.pt").exists()
