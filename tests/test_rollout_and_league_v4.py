"""Unit & integration tests for Wave-GAE, episode carry-over, pinned prefetch, league diversity, and Wilson CIs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from ltd2_rl.eval_suite import wilson_ci
from ltd2_rl.league import OpponentPool
from ltd2_rl.ppo import PPOConfig, _compute_gae_segment, train_ppo
from ltd2_rl.rollout_utils import (
    MinibatchPrefetcher,
    compact_carried_traces,
    wave_band_name,
)

MAP_DIR = Path(r"c:\Users\bphan\PersonalProjects\ltd2-rl-sim\extracted\legiontd2_2v2")


def test_wave_based_gae_decays_only_across_wave_boundaries() -> None:
    # 10 clicks on Wave 5, then 10 clicks on Wave 6 ending in +1.0 terminal reward, values=0.
    steps_per_action = [
        {"wave": 5 if i < 10 else 6, "reward": 1.0 if i == 19 else 0.0, "value": 0.0}
        for i in range(20)
    ]
    steps_wave = [dict(s) for s in steps_per_action]
    steps_mc = [dict(s) for s in steps_per_action]

    _compute_gae_segment(
        steps_per_action, 0.0, True, gamma=1.0, gae_lambda=0.9, wave_step_weighting=False, wave_based_gae=False
    )
    _compute_gae_segment(
        steps_wave, 0.0, True, gamma=1.0, gae_lambda=0.9, wave_step_weighting=False, wave_based_gae=True
    )
    _compute_gae_segment(
        steps_mc, 0.0, True, gamma=1.0, gae_lambda=1.0, wave_step_weighting=False, wave_based_gae=True
    )

    # Per-action GAE decays 19 clicks -> 0.9^19 ~= 0.1351
    assert abs(steps_per_action[0]["advantage"] - (0.9 ** 19)) < 1e-6
    # Wave-based GAE decays only across the 1 wave boundary (Wave 5 -> Wave 6) -> 0.9^1 = 0.9
    for i in range(10):
        assert abs(steps_wave[i]["advantage"] - 0.9) < 1e-6
    for i in range(10, 20):
        assert abs(steps_wave[i]["advantage"] - 1.0) < 1e-6
    # Lambda=1.0 exact Monte Carlo advantage == return - value
    for s in steps_mc:
        assert abs(s["advantage"] - 1.0) < 1e-6
        assert abs(s["return"] - 1.0) < 1e-6


def test_compact_carried_traces_remaps_and_enforces_staleness_cap() -> None:
    mask_keys = ("action_types",)
    s0 = {"obs": np.arange(12, dtype=np.float32).reshape(3, 4), "action_types": np.ones((3, 2), dtype=bool)}
    s1 = {"obs": (np.arange(8, dtype=np.float32) + 100.0).reshape(2, 4), "action_types": np.zeros((2, 2), dtype=bool)}
    rollout_states = [s0, s1]

    # Env 0 slot 1: fresh trace (carry_age 0 -> 1 <= 2) survives
    # Env 1 slot 1: stale trace (carry_age 2 -> 3 > 2) gets dropped
    active_traces = {
        (0, 1): [{"step_idx": 0, "env_idx": 2, "wave": 4, "carry_age": 0}],
        (1, 1): [{"step_idx": 0, "env_idx": 0, "wave": 9, "carry_age": 2}],
    }
    pending = [
        {1: {"step_idx": 1, "env_idx": 1, "wave": 5, "carry_age": 0}},
        {1: {"step_idx": 1, "env_idx": 0, "wave": 10, "carry_age": 1}},
    ]

    carried, n_car, n_drop, drop_bands, drop_envs = compact_carried_traces(
        pending, active_traces, rollout_states, mask_keys, max_carry_updates=2
    )
    assert carried is not None
    assert n_car == 2
    assert n_drop == 2
    assert drop_envs == {1}
    assert drop_bands[wave_band_name(9)] == 2
    assert (1, 1) not in active_traces
    assert 1 not in pending[1]

    r0 = active_traces[(0, 1)][0]
    r1 = pending[0][1]
    assert r0["step_idx"] == 0 and r1["step_idx"] == 0
    assert r0["carry_age"] == 1 and r1["carry_age"] == 1
    assert np.allclose(carried["obs"][r0["env_idx"]], s0["obs"][2])
    assert np.allclose(carried["obs"][r1["env_idx"]], s1["obs"][1])


def test_minibatch_prefetcher_matches_direct_slice_on_cpu() -> None:
    n = 17
    batch_np = {
        "obs": np.random.RandomState(0).randn(n, 8).astype(np.float32),
        "unit_id_grid": np.random.RandomState(1).randint(0, 10, size=(n, 4, 2, 2), dtype=np.uint16),
        "action_types": np.random.RandomState(2).rand(n, 14) > 0.5,
    }
    pf = MinibatchPrefetcher(
        batch_np,
        present_extras=("unit_id_grid",),
        mask_keys=("action_types",),
        device=torch.device("cpu"),
        max_batch_size=6,
        pin_memory=True,
    )
    perm = torch.tensor([3, 1, 16, 0, 7, 5, 12, 9, 2, 14, 10, 4, 8, 6, 11, 13, 15], dtype=torch.long)
    seen = []
    for mb_idx, idx_dev, obs_t, ex_t, mk_t in pf.iter_minibatches(perm, mb_size=6):
        np_idx = idx_dev.numpy()
        assert np.allclose(obs_t.numpy(), batch_np["obs"][np_idx])
        assert np.array_equal(ex_t["unit_id_grid"].numpy(), batch_np["unit_id_grid"][np_idx].astype(np.int64))
        assert np.array_equal(mk_t["action_types"].numpy(), batch_np["action_types"][np_idx])
        seen.extend(np_idx.tolist())
    assert seen == perm.tolist()


def test_league_diversity_pruning_and_cross_play_roundtrip(tmp_path: Path) -> None:
    pool = OpponentPool(max_snapshots=3)
    # Two near-identical defensive snapshots (both easy for learner) + one unique greedy snapshot (also easy).
    pool.add_snapshot(
        "def_a",
        "a.pt",
        fingerprint={"w10_workers": 9.0, "overbuild_w10": 1.35, "avg_wave": 13.0},
    )
    pool.add_snapshot(
        "def_b",
        "b.pt",
        fingerprint={"w10_workers": 9.1, "overbuild_w10": 1.36, "avg_wave": 13.1},
    )
    pool.add_snapshot(
        "greedy_eco",
        "g.pt",
        fingerprint={"w10_workers": 17.5, "overbuild_w10": 0.92, "avg_wave": 17.0},
    )
    # Make greedy_eco slightly easier by raw win rate, yet dramatically more unique.
    for _ in range(10):
        pool.record_match("def_a", 1.0)
        pool.record_match("def_b", 1.0)
    for _ in range(12):
        pool.record_match("greedy_eco", 1.0)

    # Adding a 4th snapshot with diversity_weight=0.5 should protect greedy_eco and prune def_a/def_b!
    pool.add_snapshot(
        "new_snap",
        "n.pt",
        fingerprint={"w10_workers": 10.0, "overbuild_w10": 1.25, "avg_wave": 14.0},
        diversity_weight=0.5,
    )
    remaining = {e.name for e in pool.snapshots()}
    assert "greedy_eco" in remaining
    assert "new_snap" in remaining
    assert len(remaining) == 3

    pool.record_cross_play("new_snap", "greedy_eco", 0.625, 32)
    out_p = tmp_path / "league.json"
    pool.save(out_p)
    reloaded = OpponentPool.load(out_p)
    assert reloaded.entries["greedy_eco"].fingerprint == {
        "w10_workers": 17.5,
        "overbuild_w10": 0.92,
        "avg_wave": 17.0,
    }
    assert reloaded.cross_play["new_snap"]["greedy_eco"]["win_rate"] == pytest.approx(0.625)


def test_wilson_ci_bounds() -> None:
    lo, hi = wilson_ci(32.0, 64)
    assert 0.37 < lo < 0.50 < hi < 0.63
    lo0, hi0 = wilson_ci(0.0, 20)
    assert lo0 == 0.0 and 0.0 < hi0 < 0.20


@pytest.mark.skipif(not MAP_DIR.exists(), reason="extracted map dir not available")
def test_ppo_carry_truncated_and_wave_gae_smoke(tmp_path: Path) -> None:
    cfg = PPOConfig(
        map_dir=str(MAP_DIR),
        mode="1v1",
        num_envs=4,
        rollout_steps=64,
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
        league_diversity_weight=0.35,
        hidden_dim=64,
        num_blocks=1,
        use_spatial=False,
        max_waves=3,
        device="cpu",
        num_threads=2,
        eval_every=0,
        snapshot_every=2,
        run_dir=str(tmp_path / "run"),
    )
    _model, hist = train_ppo(cfg)
    assert len(hist) == 2
    for row in hist:
        assert "collected_samples" in row
        assert "retention_rate" in row
        assert "complete_ep_frac" in row
        assert "wave_band_collected" in row
        assert "wave_band_used" in row
        assert "rollout_secs" in row and row["rollout_secs"] > 0.0
        assert "train_secs" in row and row["train_secs"] > 0.0
        assert "fingerprint" in row
    assert (tmp_path / "run" / "league.json").exists()
    pool = OpponentPool.load(tmp_path / "run" / "league.json")
    assert len(pool.snapshots()) == 1
    assert pool.snapshots()[0].fingerprint is not None


@pytest.mark.skipif(not MAP_DIR.exists(), reason="extracted map dir not available")
def test_ppo_async_carry_truncated_smoke(tmp_path: Path) -> None:
    cfg = PPOConfig(
        map_dir=str(MAP_DIR),
        mode="1v1",
        num_envs=4,
        rollout_steps=64,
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
        hidden_dim=64,
        num_blocks=1,
        use_spatial=False,
        max_waves=3,
        device="cpu",
        num_threads=2,
        async_rollout=True,
        async_min_batch=2,
        async_max_batch=4,
        eval_every=0,
        snapshot_every=0,
        run_dir=str(tmp_path / "async_run"),
    )
    _model, hist = train_ppo(cfg)
    assert len(hist) == 2
    assert all(r["samples"] > 0 for r in hist)

