"""Unit & integration tests for Rust snapshot-reset hook, Drill Bank Miner, and Phase 1 PPO arms."""

from __future__ import annotations

from pathlib import Path

import ltd2_env_rs
import numpy as np
import pytest
import torch

from ltd2_rl.deliberate_practice import (
    DrillBank,
    DrillSnapshotMeta,
    evaluate_on_drill_bank,
    mine_drill_banks,
)
from ltd2_rl.model import Ltd2ActorCritic, PolicyConfig
from ltd2_rl.ppo import PPOConfig, train_ppo

MAP_DIR = Path(r"c:\Users\bphan\PersonalProjects\ltd2-rl-sim\extracted\legiontd2_2v2")


def _make_tiny_model(bridge: ltd2_env_rs.EnvBridge) -> Ltd2ActorCritic:
    cfg = PolicyConfig.from_bridge(
        bridge,
        hidden_dim=48,
        num_blocks=1,
        use_spatial=False,
        arch_version="v1",
        value_bins=1,
    )
    return Ltd2ActorCritic(cfg).eval()


@pytest.mark.skipif(not MAP_DIR.exists(), reason="extracted map dir not available")
def test_rust_snapshot_reset_pool_and_per_env_income() -> None:
    # 1. Advance a 2v2 Diamond env (+10 East income) past Wave 1 and capture a snapshot.
    src = ltd2_env_rs.PyVecEnv(
        str(MAP_DIR),
        mode="2v2",
        num_envs=2,
        base_seed=42,
        max_waves=4,
        auto_reset=False,
        num_threads=1,
        starting_income_east=10,
    )
    st = src.reset_all()
    for _ in range(120):
        at, a0, a1 = src.platinum_actions()
        st = src.step_all(at, a0, a1)
        if int(st["waves"][0]) >= 2:
            break
    snap = src.snapshot_env(0)
    assert snap.wave() >= 2
    assert snap.starting_income_west() == 0
    assert snap.starting_income_east() == 10

    # 2. Verify PyVecEnv set_reset_snapshots(reset_prob=1.0) + set_env_starting_income + reset_all().
    vec = ltd2_env_rs.PyVecEnv(
        str(MAP_DIR),
        mode="2v2",
        num_envs=4,
        base_seed=99,
        max_waves=4,
        auto_reset=True,
        num_threads=2,
    )
    vec.set_env_starting_income(2, 0, 10)
    vec.set_env_starting_income(3, 10, 0)
    vec.set_reset_snapshots([snap], 1.0)
    st0 = vec.reset_all()
    assert np.all(st0["env_snapshot_idx"] == 0)
    assert np.all(vec.env_snapshot_indices() == 0)
    assert np.all(st0["waves"] >= 2)

    # Clear pool -> reset_all returns to Wave 1 with env_snapshot_idx == -1.
    vec.set_reset_snapshots([], 0.0)
    st1 = vec.reset_all()
    assert np.all(st1["env_snapshot_idx"] == -1)
    assert np.all(st1["waves"] == 1)

    # 3. Verify PyAsyncVecEnv set_reset_snapshots(reset_prob=1.0).
    avec = ltd2_env_rs.PyAsyncVecEnv(
        str(MAP_DIR),
        mode="2v2",
        num_envs=4,
        base_seed=199,
        max_waves=4,
        auto_reset=True,
        num_threads=2,
    )
    avec.set_reset_snapshots([snap], 1.0)
    avec.reset_all()
    assert np.all(avec.env_snapshot_indices() == 0)
    batch = avec.recv_ready(min_batch=4, max_batch=4)
    assert np.all(batch["env_snapshot_idx"] == 0)
    assert np.all(batch["waves"] >= 2)


@pytest.mark.skipif(not MAP_DIR.exists(), reason="extracted map dir not available")
def test_drill_bank_verify_catches_income_mismatch() -> None:
    vec = ltd2_env_rs.PyVecEnv(
        str(MAP_DIR),
        mode="2v2",
        num_envs=1,
        base_seed=7,
        auto_reset=False,
        num_threads=1,
        starting_income_east=0,
    )
    vec.reset_all()
    snap = vec.snapshot_env(0)
    bad_meta = DrillSnapshotMeta(
        idx=0,
        opponent_kind="diamond",
        policy_is_west=True,
        wave=1,
        slot=1,
        workers=2.0,
        mythium=20.0,
        value_ratio=1.0,
        critic_v=0.0,
        terminal_outcome=0.0,
        critic_surprise=1.0,
        categories=("econ_ceiling",),
    )
    bank = DrillBank("bad", [snap], [bad_meta], mining_env_steps=10, mining_secs=0.1)
    with pytest.raises(AssertionError, match="snapshot income"):
        bank.verify()


@pytest.mark.skipif(not MAP_DIR.exists(), reason="extracted map dir not available")
def test_mine_eval_and_ppo_with_snapshot_resets_smoke(tmp_path: Path) -> None:
    bridge = ltd2_env_rs.EnvBridge(str(MAP_DIR))
    model = _make_tiny_model(bridge)

    random_bank, weakness_bank, held_out = mine_drill_banks(
        model,
        map_dir=MAP_DIR,
        train_games_per_opp={"selfplay": 2, "platinum": 2, "diamond": 2},
        eval_games_per_opp={"selfplay": 1, "platinum": 1, "diamond": 2},
        train_bank_quotas={"selfplay": 4, "platinum": 2, "diamond": 2},
        eval_bank_quotas={"selfplay": 2, "platinum": 2, "diamond": 2},
        device="cpu",
        num_threads=2,
    )
    assert len(random_bank.snapshots) >= 4
    random_bank.verify()
    weakness_bank.verify()
    held_out.verify()

    ev = evaluate_on_drill_bank(
        model, model, held_out, map_dir=MAP_DIR, device="cpu", num_threads=2
    )
    assert ev["n"] == len(held_out.snapshots)
    assert 0.0 <= ev["score_rate"] <= 1.0

    # Exercise Arm E (mixed 50/50) with diamond_prob=0.25 + async_rollout + carry_truncated + wave_gae!
    cfg = PPOConfig(
        map_dir=str(MAP_DIR),
        mode="2v2",
        num_envs=4,
        rollout_steps=48,
        total_updates=2,
        minibatch_size=32,
        ppo_epochs=1,
        gamma=1.0,
        gae_lambda=0.95,
        wave_based_gae=True,
        drop_truncated=True,
        carry_truncated=True,
        max_carry_updates=2,
        pin_memory=False,
        diamond_prob=0.25,
        platinum_prob=0.33,
        self_play_prob=0.67,
        league_prob=0.0,
        heuristic_prob=0.0,
        hidden_dim=48,
        num_blocks=1,
        use_spatial=False,
        max_waves=5,
        device="cpu",
        num_threads=2,
        async_rollout=True,
        async_min_batch=2,
        async_max_batch=4,
        eval_every=0,
        snapshot_every=0,
        run_dir=str(tmp_path / "dp_run"),
        reset_snapshots=random_bank.snapshots,
        reset_snapshot_meta=random_bank.env_match_list(),
        snapshot_reset_prob=0.5,
    )
    _m, hist = train_ppo(cfg)
    assert len(hist) == 2
    assert all("drill_episodes" in r and "diamond_ema_wr" in r for r in hist)
