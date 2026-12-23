from pathlib import Path

import numpy as np
import pytest

import ltd2_env_rs
from ltd2_rl.action_codec import validate_actions_against_masks
from ltd2_rl.ppo import PPOConfig, train_ppo

MAP_DIR = Path(__file__).resolve().parents[2] / "ltd2-rl-sim" / "extracted" / "legiontd2_2v2"
HAS_MAP = MAP_DIR.exists()


@pytest.mark.skipif(not HAS_MAP, reason="extracted map directory not present")
def test_async_vec_env_ready_batch_and_drain() -> None:
    vec = ltd2_env_rs.PyAsyncVecEnv(
        str(MAP_DIR),
        mode="2v2",
        num_envs=8,
        base_seed=1234,
        max_waves=5,
        auto_reset=True,
        num_threads=4,
    )
    vec.reset_all()
    seen_env_ids: set[int] = set()
    steps = 0
    for _ in range(16):
        batch = vec.recv_ready(min_batch=3, max_batch=5)
        eids = batch["env_ids"]
        assert 1 <= len(eids) <= 5
        seen_env_ids.update(int(x) for x in eids)
        pat, pa0, pa1 = vec.platinum_actions_for(eids)
        validate_actions_against_masks(pat, pa0, pa1, batch)
        vec.submit_actions(eids, pat.astype(np.uint8), pa0, pa1)
        steps += len(eids)

    assert steps >= 48
    assert seen_env_ids == set(range(8))

    drained = vec.drain_ready()
    assert len(drained["env_ids"]) == 8
    assert set(int(x) for x in drained["env_ids"]) == set(range(8))
    vec.requeue_ready(drained["env_ids"])
    again = vec.recv_ready(min_batch=4, max_batch=4)
    assert len(again["env_ids"]) == 4
    assert not bool(again["has_step"].any())


@pytest.mark.skipif(not HAS_MAP, reason="extracted map directory not present")
def test_ppo_async_rollout_and_cpu_minibatch_smoke(tmp_path: Path) -> None:
    run_dir = tmp_path / "ppo_async_smoke"
    cfg = PPOConfig(
        map_dir=str(MAP_DIR),
        mode="2v2",
        num_envs=6,
        rollout_steps=64,
        total_updates=2,
        minibatch_size=32,
        ppo_epochs=1,
        max_waves=5,
        hidden_dim=64,
        num_blocks=1,
        use_spatial=False,
        self_play_prob=0.5,
        league_prob=0.0,
        heuristic_prob=0.0,
        platinum_prob=0.5,
        drop_truncated=False,
        async_rollout=True,
        async_min_batch=2,
        async_max_batch=3,
        eval_every=0,
        snapshot_every=0,
        run_dir=str(run_dir),
        log_every=1,
        device="cpu",
        num_threads=2,
    )
    _, hist = train_ppo(cfg)
    assert len(hist) == 2
    assert hist[0]["samples"] > 0
    assert hist[1]["samples"] > 0
    assert np.isfinite(hist[-1]["pg_loss"])
    assert np.isfinite(hist[-1]["vf_loss"])
