from pathlib import Path

import numpy as np
import pytest

import ltd2_env_rs
from ltd2_rl.bc import convert_api_games_to_bc, train_bc
from ltd2_rl.ppo import PPOConfig, evaluate_vs_heuristic, train_ppo

MAP_DIR = Path(__file__).resolve().parents[2] / "ltd2-rl-sim" / "extracted" / "legiontd2_2v2"
SCRATCH_GAMES = Path(
    r"C:\Users\bphan\.gemini\antigravity\brain\d5411b39-319b-4ecf-875e-75599e2d1f41\scratch\api_games_50.json"
)
HAS_MAP = MAP_DIR.exists()
HAS_GAMES = SCRATCH_GAMES.exists()


@pytest.mark.skipif(not (HAS_MAP and HAS_GAMES), reason="map dir or scratch api games missing")
def test_bc_conversion_training_and_1v1_to_2v2_ppo_smoke(tmp_path: Path) -> None:
    bridge = ltd2_env_rs.EnvBridge(str(MAP_DIR))
    npz_path = tmp_path / "bc.npz"
    bc_stats = convert_api_games_to_bc(SCRATCH_GAMES, bridge, npz_path, max_games=12)
    assert bc_stats["num_samples"] > 500
    assert bc_stats["obs_dim"] == bridge.obs_dim()

    data = np.load(npz_path)
    assert np.isfinite(data["obs"]).all()

    bc_ckpt = tmp_path / "bc.pt"
    train_stats = train_bc(npz_path, bridge, bc_ckpt, epochs=3, batch_size=256, hidden_dim=128)
    assert train_stats["final_loss"] < train_stats["initial_loss"]

    ppo1_ckpt = tmp_path / "ppo1.pt"
    cfg1 = PPOConfig(
        map_dir=str(MAP_DIR),
        mode="1v1",
        num_envs=4,
        rollout_steps=192,
        total_updates=2,
        minibatch_size=128,
        ppo_epochs=2,
        max_waves=8,
        hidden_dim=128,
        bc_kl_coef=0.02,
        init_ckpt=str(bc_ckpt),
        out_ckpt=str(ppo1_ckpt),
    )
    model1, hist1 = train_ppo(cfg1)
    assert len(hist1) == 2
    assert all(np.isfinite(h["pg_loss"]) and np.isfinite(h["vf_loss"]) for h in hist1)

    eval_res = evaluate_vs_heuristic(model1, str(MAP_DIR), mode="1v1", games=2, max_waves=8)
    assert eval_res["games"] == 2
    assert eval_res["wins"] + eval_res["losses"] + eval_res["draws"] == 2

    # Transfer 1v1 checkpoint directly to 2v2 PPO.
    cfg2 = PPOConfig(
        map_dir=str(MAP_DIR),
        mode="2v2",
        num_envs=4,
        rollout_steps=192,
        total_updates=1,
        minibatch_size=128,
        ppo_epochs=2,
        max_waves=6,
        hidden_dim=128,
        init_ckpt=str(ppo1_ckpt),
    )
    _model2, hist2 = train_ppo(cfg2)
    assert len(hist2) == 1
    assert np.isfinite(hist2[0]["pg_loss"])
