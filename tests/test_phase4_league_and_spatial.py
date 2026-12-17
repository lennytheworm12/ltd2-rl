import json
from pathlib import Path

import numpy as np
import pytest
import torch

import ltd2_env_rs
from ltd2_rl.action_codec import validate_actions_against_masks
from ltd2_rl.league import HEURISTIC_OPPONENT, OpponentPool
from ltd2_rl.model import Ltd2ActorCritic, PolicyConfig, load_checkpoint, masks_np_to_torch, save_checkpoint
from ltd2_rl.ppo import PPOConfig, _bootstrap_value_for_slot, train_ppo

MAP_DIR = Path(__file__).resolve().parents[2] / "ltd2-rl-sim" / "extracted" / "legiontd2_2v2"
HAS_MAP = MAP_DIR.exists()


def test_opponent_pool_pfsp_elo_and_persistence(tmp_path: Path) -> None:
    pool = OpponentPool(max_snapshots=3)
    pool.add_snapshot("snap_a", tmp_path / "a.pt")
    pool.add_snapshot("snap_b", tmp_path / "b.pt")

    # Record easy wins against snap_a, losses against snap_b -> PFSP prefers snap_b.
    for _ in range(8):
        pool.record_match("snap_a", 1.0)
        pool.record_match("snap_b", 0.0)
    pool.record_match(HEURISTIC_OPPONENT, 1.0)

    assert pool.entries["snap_a"].learner_win_rate() > pool.entries["snap_b"].learner_win_rate()
    assert pool.entries[HEURISTIC_OPPONENT].elo == 1000.0

    rng = np.random.default_rng(7)
    picks = [pool.sample_league_opponent(rng).name for _ in range(200)]
    assert picks.count("snap_b") > picks.count("snap_a")

    # Verify JSON roundtrip and pruning above max_snapshots.
    pool.add_snapshot("snap_c", tmp_path / "c.pt")
    pool.add_snapshot("snap_d", tmp_path / "d.pt")
    assert len(pool.snapshots()) == 3
    assert "snap_a" not in pool.entries

    json_path = tmp_path / "league.json"
    pool.save(json_path)
    loaded = OpponentPool.load(json_path)
    assert loaded.learner_elo == pytest.approx(pool.learner_elo)
    assert [s.name for s in loaded.snapshots()] == [s.name for s in pool.snapshots()]


@pytest.mark.skipif(not HAS_MAP, reason="extracted map directory not present")
def test_spatial_actor_critic_parity_and_transfer(tmp_path: Path) -> None:
    bridge = ltd2_env_rs.EnvBridge(str(MAP_DIR))
    cfg = PolicyConfig.from_bridge(bridge, hidden_dim=128, num_blocks=2, use_spatial=True, spatial_channels=32)
    assert cfg.self_grid_offset > 0
    assert cfg.ally_grid_offset > cfg.self_grid_offset
    assert cfg.enemy1_grid_offset > cfg.ally_grid_offset
    assert cfg.enemy2_grid_offset > cfg.enemy1_grid_offset

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Ltd2ActorCritic(cfg).to(dev)
    vec = ltd2_env_rs.PyVecEnv(str(MAP_DIR), mode="1v1", num_envs=4, base_seed=31, max_waves=6)
    st = vec.reset_all()
    for _ in range(4):
        obs_t = torch.as_tensor(st["obs"], device=dev, dtype=torch.float32)
        m_t = masks_np_to_torch(st, dev)
        at, a0, a1, lp, ent, val = model.act(obs_t, m_t, deterministic=False)
        validate_actions_against_masks(at.cpu().numpy(), a0.cpu().numpy(), a1.cpu().numpy(), st)
        lp_e, ent_e, val_e = model.evaluate_actions(obs_t, m_t, at, a0, a1)
        assert torch.allclose(lp, lp_e, atol=1e-4)
        assert torch.allclose(ent, ent_e, atol=1e-4)
        assert torch.allclose(val, val_e, atol=1e-4)
        st = vec.step_all(at.cpu().numpy().astype(np.uint8), a0.cpu().numpy(), a1.cpu().numpy())

    ckpt = tmp_path / "spatial.pt"
    save_checkpoint(ckpt, model)
    loaded, _ = load_checkpoint(ckpt, device=dev)
    assert loaded.cfg.use_spatial is True
    vec2 = ltd2_env_rs.PyVecEnv(str(MAP_DIR), mode="2v2", num_envs=2, base_seed=77, max_waves=6)
    st2 = vec2.reset_all()
    at2, a0_2, a1_2, _, _, _ = loaded.act(
        torch.as_tensor(st2["obs"], device=dev, dtype=torch.float32),
        masks_np_to_torch(st2, dev),
        deterministic=True,
    )
    validate_actions_against_masks(at2.cpu().numpy(), a0_2.cpu().numpy(), a1_2.cpu().numpy(), st2)


@pytest.mark.skipif(not HAS_MAP, reason="extracted map directory not present")
def test_resumable_ppo_run_dir_snapshots_and_league(tmp_path: Path) -> None:
    run_dir = tmp_path / "ppo_run"
    cfg1 = PPOConfig(
        map_dir=str(MAP_DIR),
        mode="1v1",
        num_envs=4,
        rollout_steps=96,
        total_updates=2,
        minibatch_size=64,
        ppo_epochs=2,
        max_waves=6,
        hidden_dim=96,
        use_spatial=True,
        spatial_channels=24,
        run_dir=str(run_dir),
        snapshot_every=1,
        eval_every=2,
        eval_games=2,
        log_every=1,
        lr_end=1e-4,
    )
    _, hist1 = train_ppo(cfg1)
    assert len(hist1) == 2
    assert (run_dir / "checkpoints" / "latest.pt").exists()
    assert (run_dir / "checkpoints" / "best.pt").exists()
    assert (run_dir / "league.json").exists()

    # Resume from update 2 -> 4 using league opponents created in updates 1-2.
    cfg2 = PPOConfig(
        map_dir=str(MAP_DIR),
        mode="1v1",
        num_envs=4,
        rollout_steps=96,
        total_updates=4,
        minibatch_size=64,
        ppo_epochs=2,
        max_waves=6,
        hidden_dim=96,
        use_spatial=True,
        spatial_channels=24,
        run_dir=str(run_dir),
        resume=True,
        snapshot_every=1,
        eval_every=2,
        eval_games=2,
        log_every=1,
        self_play_prob=0.3,
        league_prob=0.5,
        heuristic_prob=0.2,
    )
    _, hist2 = train_ppo(cfg2)
    assert len(hist2) == 4
    lines = [l for l in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 4
    last = json.loads(lines[-1])
    assert last["update"] == 4
    assert "action_dist" in last


@pytest.mark.skipif(not HAS_MAP, reason="extracted map directory not present")
def test_opponent_pool_caches_all_snapshots_and_samples_active_subset(tmp_path: Path) -> None:
    bridge = ltd2_env_rs.EnvBridge(str(MAP_DIR))
    pol_cfg = PolicyConfig.from_bridge(bridge, hidden_dim=32, num_blocks=1, use_spatial=False)
    pool = OpponentPool(max_snapshots=6)
    names = [f"snap_{i}" for i in range(6)]
    for name in names:
        ckpt = tmp_path / f"{name}.pt"
        save_checkpoint(ckpt, Ltd2ActorCritic(pol_cfg))
        pool.add_snapshot(name, ckpt)

    first_objs = [pool.get_model(name, torch.device("cpu")) for name in names]
    second_objs = [pool.get_model(name, torch.device("cpu")) for name in names]
    assert all(m1 is m2 for m1, m2 in zip(first_objs, second_objs))

    rng = np.random.default_rng(123)
    active = pool.sample_active_opponents(rng, k=3)
    assert len(active) == 3
    assert len({e.name for e in active}) == 3


def test_bootstrap_value_sign_matches_team_perspective() -> None:
    v = 0.42
    for cur_s, tgt_s, expected in [
        (1, 1, v),
        (1, 2, v),
        (5, 6, v),
        (1, 5, -v),
        (2, 6, -v),
        (5, 1, -v),
        (6, 2, -v),
    ]:
        assert _bootstrap_value_for_slot(v, cur_s, tgt_s) == pytest.approx(expected)


@pytest.mark.skipif(not HAS_MAP, reason="extracted map directory not present")
def test_league_pruning_protects_inflight_and_never_keyerrors(tmp_path: Path) -> None:
    pool = OpponentPool(max_snapshots=2)
    pool.add_snapshot("s1", tmp_path / "s1.pt")
    pool.add_snapshot("s2", tmp_path / "s2.pt")
    pool.record_match("s1", 1.0)
    # s1 has higher learner win rate so it would be pruned first unless protected.
    pool.add_snapshot("s3", tmp_path / "s3.pt", protected={"s1"})
    assert "s1" in pool.entries
    assert "s3" in pool.entries
    assert "s2" not in pool.entries

    run_dir = tmp_path / "pruning_ppo"
    cfg = PPOConfig(
        map_dir=str(MAP_DIR),
        mode="1v1",
        num_envs=6,
        rollout_steps=32,
        total_updates=4,
        minibatch_size=64,
        ppo_epochs=1,
        max_waves=6,
        hidden_dim=64,
        num_blocks=1,
        use_spatial=False,
        self_play_prob=0.2,
        league_prob=0.6,
        heuristic_prob=0.2,
        run_dir=str(run_dir),
        snapshot_every=1,
        max_snapshots=2,
        eval_every=0,
        log_every=0,
        num_threads=2,
    )
    _, hist = train_ppo(cfg)
    assert len(hist) == 4
