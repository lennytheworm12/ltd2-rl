import json
from pathlib import Path

import numpy as np
import pytest
import torch

import ltd2_env_rs
from ltd2_rl.model import Ltd2ActorCritic, PolicyConfig, masks_np_to_torch, save_checkpoint
from ltd2_rl.ppo import PPOConfig, train_ppo
from ltd2_rl.search_distill import SearchDistillConfig, run_search_distillation

MAP_DIR = Path(__file__).resolve().parents[2] / "ltd2-rl-sim" / "extracted" / "legiontd2_2v2"
HAS_MAP = MAP_DIR.exists()


@pytest.mark.skipif(not HAS_MAP, reason="extracted map directory not present")
def test_temperature_scaling_and_exact_on_policy_ratio() -> None:
    bridge = ltd2_env_rs.EnvBridge(str(MAP_DIR))
    cfg = PolicyConfig.from_bridge(bridge, hidden_dim=96, num_blocks=1, use_spatial=True, spatial_channels=16)
    model = Ltd2ActorCritic(cfg).eval()

    vec = ltd2_env_rs.PyVecEnv(str(MAP_DIR), mode="1v1", num_envs=4, base_seed=123, max_waves=4, num_threads=2)
    st = vec.reset_all()
    for _ in range(4):
        ha, h0, h1 = vec.heuristic_actions()
        st = vec.step_all(ha, h0, h1)

    obs_t = torch.as_tensor(st["obs"], dtype=torch.float32)
    masks_t = masks_np_to_torch(st, torch.device("cpu"))

    with torch.no_grad():
        at, a0, a1, lp_act, ent_act, val_act = model.act(
            obs_t, masks_t, deterministic=False, need_entropy=True, temperature=1.4
        )
        lp_eval, ent_eval, val_eval = model.evaluate_actions(
            obs_t, masks_t, at, a0, a1, temperature=1.4
        )
        _, ent_t1, _ = model.evaluate_actions(obs_t, masks_t, at, a0, a1, temperature=1.0)

    assert torch.allclose(lp_act, lp_eval, atol=1e-5)
    assert torch.allclose(ent_act, ent_eval, atol=1e-5)
    assert torch.allclose(val_act, val_eval, atol=1e-5)
    # Higher temperature should increase (or never reduce) valid action entropy.
    assert bool((ent_eval >= ent_t1 - 1e-6).all())


@pytest.mark.skipif(not HAS_MAP, reason="extracted map directory not present")
def test_detachable_kl_peer_value_loss_and_eval_vs_init(tmp_path: Path) -> None:
    bridge = ltd2_env_rs.EnvBridge(str(MAP_DIR))
    init_ckpt = tmp_path / "init_bc.pt"
    pol_cfg = PolicyConfig.from_bridge(bridge, hidden_dim=96, num_blocks=1, use_spatial=True, spatial_channels=16)
    save_checkpoint(init_ckpt, Ltd2ActorCritic(pol_cfg))

    run_dir = tmp_path / "ppo_detach"
    cfg = PPOConfig(
        map_dir=str(MAP_DIR),
        mode="1v1",
        num_envs=4,
        rollout_steps=64,
        total_updates=3,
        minibatch_size=64,
        ppo_epochs=1,
        max_waves=6,
        hidden_dim=96,
        num_blocks=1,
        use_spatial=True,
        spatial_channels=16,
        ent_coef=0.02,
        ent_coef_end=0.005,
        bc_kl_coef=0.02,
        bc_kl_end=0.0,
        bc_kl_decay_updates=2,
        temp_start=1.25,
        temp_end=1.0,
        peer_only_value_loss=True,
        eval_vs_init=True,
        init_ckpt=str(init_ckpt),
        run_dir=str(run_dir),
        eval_every=3,
        eval_games=2,
        snapshot_every=3,
        log_every=1,
        num_threads=2,
    )
    _, hist = train_ppo(cfg)
    assert len(hist) == 3

    # KL schedule starts at 0.02, hits 0.0 by update 2, and stays 0.0 at update 3.
    assert hist[0]["cur_bc_kl"] == pytest.approx(0.02)
    assert hist[1]["cur_bc_kl"] == pytest.approx(0.0)
    assert hist[2]["cur_bc_kl"] == pytest.approx(0.0)
    assert hist[0]["cur_temp"] == pytest.approx(1.25)
    assert hist[2]["cur_temp"] == pytest.approx(1.0)
    assert hist[0]["cur_ent_coef"] == pytest.approx(0.02)
    assert hist[2]["cur_ent_coef"] == pytest.approx(0.005)

    # Read-only bc_kl is still logged after KL detaches, and eval_bc_wr runs against frozen init_ckpt.
    assert np.isfinite(hist[2]["bc_kl"])
    assert hist[2]["eval_bc_wr"] is not None
    assert (run_dir / "checkpoints" / "best_vs_init.pt").exists()

    lines = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 3


@pytest.mark.skipif(not HAS_MAP, reason="extracted map directory not present")
def test_snapshot_branching_and_search_distillation_smoke(tmp_path: Path) -> None:
    bridge = ltd2_env_rs.EnvBridge(str(MAP_DIR))
    init_ckpt = tmp_path / "init.pt"
    out_ckpt = tmp_path / "distilled.pt"
    pol_cfg = PolicyConfig.from_bridge(bridge, hidden_dim=96, num_blocks=1, use_spatial=True, spatial_channels=16)
    save_checkpoint(init_ckpt, Ltd2ActorCritic(pol_cfg))

    # Direct PyEnvSnapshot -> from_snapshots deterministic branching test.
    vec = ltd2_env_rs.PyVecEnv(str(MAP_DIR), mode="1v1", num_envs=2, base_seed=55, max_waves=4, num_threads=2)
    vec.reset_all()
    snaps = [vec.snapshot_env(0).clone_snapshot(), vec.snapshot_env(1)]
    bvec = ltd2_env_rs.PyVecEnv.from_snapshots(snaps, auto_reset=False, num_threads=2)
    bstate = bvec.observe_all()
    assert bstate["obs"].shape == (2, bridge.obs_dim())

    # End-to-end Search Distillation smoke test.
    cfg = SearchDistillConfig(
        map_dir=str(MAP_DIR),
        init_ckpt=str(init_ckpt),
        out_ckpt=str(out_ckpt),
        mode="1v1",
        num_roots=4,
        roots_per_batch=2,
        num_branches=4,
        lookahead_waves=1,
        min_wave=1,
        max_wave=6,
        max_waves=8,
        min_margin=0.0,
        distill_epochs=2,
        batch_size=32,
        eval_games=2,
        collection_envs=4,
        num_threads=2,
    )
    _, summary = run_search_distillation(cfg)
    assert out_ckpt.exists()
    assert summary["evaluated_roots"] >= 1
    assert summary["improved_roots"] >= 1
    assert summary["num_targets"] >= 1
    assert len(summary["epoch_losses"]) == 2
    assert np.isfinite(summary["epoch_losses"][-1])
    assert summary["eval_vs_init"] is not None
