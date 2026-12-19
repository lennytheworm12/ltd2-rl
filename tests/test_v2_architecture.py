from pathlib import Path

import numpy as np
import pytest
import torch

import ltd2_env_rs
from ltd2_rl.action_codec import validate_actions_against_masks
from ltd2_rl.model import (
    Ltd2ActorCritic,
    PolicyConfig,
    grid_np_to_torch,
    load_checkpoint,
    masks_np_to_torch,
    save_checkpoint,
)
from ltd2_rl.ppo import PPOConfig, evaluate_vs_model, evaluate_vs_platinum, train_ppo
from ltd2_rl.search_distill import (
    SearchDistillConfig,
    SoftDistillConfig,
    generate_search_shards,
    run_soft_distillation,
    train_from_shards,
)

MAP_DIR = Path(__file__).resolve().parents[2] / "ltd2-rl-sim" / "extracted" / "legiontd2_2v2"
HAS_MAP = MAP_DIR.exists()
V1_CHAMP_CKPT = Path(__file__).resolve().parents[1] / "runs" / "ppo_2v2_v1" / "checkpoints" / "best.pt"


@pytest.mark.skipif(not HAS_MAP, reason="extracted map directory not present")
def test_unit_id_grid_rust_matches_obs_fallback_and_has_leak_metadata() -> None:
    bridge = ltd2_env_rs.EnvBridge(str(MAP_DIR))
    cfg = PolicyConfig.v2_from_bridge(bridge, hidden_dim=128, num_blocks=1, spatial_channels=32, spatial_blocks=2)
    model = Ltd2ActorCritic(cfg).eval()

    vec = ltd2_env_rs.PyVecEnv(str(MAP_DIR), mode="2v2", num_envs=4, base_seed=42, max_waves=6, num_threads=2)
    st = vec.reset_all()
    assert st["unit_id_grid"].shape == (4, 4, 14, 9)
    assert st["unit_id_grid"].dtype == np.int32
    assert st["last_completed_waves"].shape == (4,)
    assert st["last_wave_leaks"].shape == (4, 9)

    saw_nonzero_unit = False
    for _ in range(30):
        pat, pa0, pa1 = vec.platinum_actions()
        st = vec.step_all(pat.astype(np.uint8), pa0, pa1)
        obs_t = torch.as_tensor(st["obs"], dtype=torch.float32)
        grid_rust = grid_np_to_torch(st, torch.device("cpu"))
        assert grid_rust is not None
        _, uid_fallback = model.spatial_encoder._build_lane_inputs(obs_t, unit_id_grid=None)
        assert torch.equal(grid_rust, uid_fallback)
        if int(grid_rust.max().item()) > 0:
            saw_nonzero_unit = True
    assert saw_nonzero_unit, "expected PlatinumBot to place at least one unit in 30 steps"


@pytest.mark.skipif(not HAS_MAP, reason="extracted map directory not present")
def test_v2_architecture_param_count_isolation_hl_gauss_and_roundtrip(tmp_path: Path) -> None:
    bridge = ltd2_env_rs.EnvBridge(str(MAP_DIR))
    full_cfg = PolicyConfig.v2_from_bridge(bridge)
    full_model = Ltd2ActorCritic(full_cfg)
    n_params = sum(p.numel() for p in full_model.parameters())
    assert 8_000_000 <= n_params <= 12_000_000, f"expected 8-12M params, got {n_params:,}"

    # Verify HL-Gauss target distribution properties at endpoints and midpoint.
    y = torch.tensor([-1.0, 0.0, 1.0, 0.37], dtype=torch.float32)
    probs = full_model.hl_gauss_target_probs(y)
    assert probs.shape == (4, 51)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(4), atol=1e-5)
    # Midpoint expectation should be 0.0 exact by symmetry.
    exp_mid = (probs[1] * full_model.value_bin_centers).sum().item()
    assert abs(exp_mid) < 1e-5

    # Compact v2 model for fast unit verification on live states.
    cfg = PolicyConfig.v2_from_bridge(
        bridge,
        hidden_dim=128,
        num_blocks=2,
        spatial_channels=32,
        spatial_blocks=4,
        unit_emb_dim=16,
        value_bins=31,
        aux_leak_head=True,
    )
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Ltd2ActorCritic(cfg).to(dev).eval()

    vec = ltd2_env_rs.PyVecEnv(str(MAP_DIR), mode="2v2", num_envs=4, base_seed=77, max_waves=6, num_threads=2)
    st = vec.reset_all()
    for _ in range(8):
        pat, pa0, pa1 = vec.platinum_actions()
        st = vec.step_all(pat.astype(np.uint8), pa0, pa1)

    obs_t = torch.as_tensor(st["obs"], device=dev, dtype=torch.float32)
    grid_t = grid_np_to_torch(st, dev)
    masks_t = masks_np_to_torch(st, dev)

    # Zero cross-lane contamination check: mutating ally/enemy lanes must not change self cell_feats.
    obs_pert = obs_t.clone()
    grid_pert = grid_t.clone()
    obs_pert[:, cfg.ally_grid_offset : cfg.ally_grid_offset + 126 * 4] = 0.7
    obs_pert[:, cfg.enemy1_grid_offset : cfg.enemy1_grid_offset + 126 * 3] = 0.5
    grid_pert[:, 1:] = 5
    with torch.no_grad():
        _, cf_orig = model.spatial_encoder(obs_t, unit_id_grid=grid_t)
        _, cf_pert = model.spatial_encoder(obs_pert, unit_id_grid=grid_pert)
    assert torch.allclose(cf_orig, cf_pert, atol=1e-5)

    # Exact act <-> evaluate_actions parity.
    with torch.no_grad():
        at, a0, a1, lp, ent, val = model.act(obs_t, masks_t, deterministic=False, unit_id_grid=grid_t)
        validate_actions_against_masks(at.cpu().numpy(), a0.cpu().numpy(), a1.cpu().numpy(), st)
        lp_e, ent_e, val_e, v_raw, aux_leak, _ = model.evaluate_actions_rich(
            obs_t, masks_t, at, a0, a1, unit_id_grid=grid_t
        )
    assert torch.allclose(lp, lp_e, atol=1e-4)
    assert torch.allclose(ent, ent_e, atol=1e-4)
    assert torch.allclose(val, val_e, atol=1e-4)
    assert v_raw.shape == (4, 31)
    assert aux_leak is not None and aux_leak.shape == (4, 2)

    # Checkpoint save & load roundtrip.
    ckpt = tmp_path / "v2.pt"
    save_checkpoint(ckpt, model)
    loaded, _ = load_checkpoint(ckpt, device=dev)
    assert loaded.cfg.arch_version == "v2"
    assert loaded.cfg.value_bins == 31
    assert loaded.cfg.aux_leak_head is True
    with torch.no_grad():
        val2 = loaded.value(obs_t, unit_id_grid=grid_t)
    assert torch.allclose(val, val2, atol=1e-5)


@pytest.mark.skipif(not HAS_MAP, reason="extracted map directory not present")
def test_v2_vs_v1_compat_and_backward_compat_champ_checkpoint() -> None:
    bridge = ltd2_env_rs.EnvBridge(str(MAP_DIR))
    v1_model = Ltd2ActorCritic(
        PolicyConfig.from_bridge(bridge, hidden_dim=64, num_blocks=1, use_spatial=True, spatial_channels=16)
    ).eval()
    v2_model = Ltd2ActorCritic(
        PolicyConfig.v2_from_bridge(bridge, hidden_dim=96, num_blocks=1, spatial_channels=24, spatial_blocks=2, value_bins=21)
    ).eval()

    ev = evaluate_vs_model(
        model=v2_model,
        opponent_model=v1_model,
        map_dir=str(MAP_DIR),
        mode="2v2",
        games=2,
        device="cpu",
        max_waves=3,
        num_threads=2,
    )
    assert ev["games"] == 2
    assert ev["wins"] + ev["losses"] + ev["draws"] == 2

    if V1_CHAMP_CKPT.exists():
        champ, _ = load_checkpoint(V1_CHAMP_CKPT, device="cpu")
        assert champ.cfg.arch_version == "v1"
        assert champ.cfg.value_bins == 1
        ev_pl = evaluate_vs_platinum(
            model=champ,
            map_dir=str(MAP_DIR),
            mode="2v2",
            games=2,
            device="cpu",
            max_waves=3,
            num_threads=2,
        )
        assert ev_pl["games"] == 2


@pytest.mark.skipif(not HAS_MAP, reason="extracted map directory not present")
def test_v2_ppo_soft_distill_and_sharded_search_distill_smoke(tmp_path: Path) -> None:
    bridge = ltd2_env_rs.EnvBridge(str(MAP_DIR))
    teacher_ckpt = tmp_path / "v1_teacher.pt"
    v1_cfg = PolicyConfig.from_bridge(bridge, hidden_dim=64, num_blocks=1, use_spatial=True, spatial_channels=16)
    save_checkpoint(teacher_ckpt, Ltd2ActorCritic(v1_cfg))

    # 1. Step C Option 1: Soft temperature warm-start from v1 teacher -> v2 student.
    warm_ckpt = tmp_path / "v2_warm.pt"
    soft_cfg = SoftDistillConfig(
        map_dir=str(MAP_DIR),
        teacher_ckpt=str(teacher_ckpt),
        out_ckpt=str(warm_ckpt),
        mode="2v2",
        num_envs=4,
        rollout_steps=32,
        rounds=2,
        platinum_prob=0.5,
        teacher_temp=1.75,
        min_entropy=0.1,
        epochs_per_round=1,
        batch_size=32,
        hidden_dim=96,
        num_blocks=1,
        spatial_channels=24,
        spatial_blocks=2,
        unit_emb_dim=16,
        value_bins=21,
        aux_leak_head=True,
        max_waves=4,
        device="cpu",
        num_threads=2,
    )
    warm_model, soft_sum = run_soft_distillation(soft_cfg)
    assert warm_ckpt.exists()
    assert warm_model.cfg.arch_version == "v2"
    assert soft_sum["total_samples"] > 0

    # 2. Step B/C: v2 online PPO with HL-Gauss critic + aux leak head + v1 teacher as frozen sparring partner.
    ppo_dir = tmp_path / "ppo_v2_smoke"
    ppo_cfg = PPOConfig(
        map_dir=str(MAP_DIR),
        mode="2v2",
        num_envs=4,
        rollout_steps=64,
        total_updates=2,
        minibatch_size=64,
        ppo_epochs=1,
        max_waves=4,
        init_ckpt=str(warm_ckpt),
        league_ckpts=(str(teacher_ckpt),),
        aux_leak_coef=0.1,
        self_play_prob=0.25,
        league_prob=0.5,
        platinum_prob=0.25,
        heuristic_prob=0.0,
        eval_every=2,
        eval_games=2,
        eval_vs_init=True,
        eval_vs_platinum=True,
        snapshot_every=2,
        run_dir=str(ppo_dir),
        log_every=1,
        device="cpu",
        num_threads=2,
    )
    _, hist = train_ppo(ppo_cfg)
    assert len(hist) == 2
    assert np.isfinite(hist[-1]["vf_loss"])

    # 3. Step D: Two-stage sharded search distillation (generate on CPU -> train v2 student from shards).
    shard_dir = tmp_path / "shards"
    search_cfg = SearchDistillConfig(
        map_dir=str(MAP_DIR),
        init_ckpt=str(teacher_ckpt),
        out_ckpt=str(tmp_path / "v2_from_shards.pt"),
        mode="1v1",
        opponent_platinum=True,
        student_arch="v2",
        student_hidden_dim=96,
        student_num_blocks=1,
        student_spatial_channels=24,
        student_spatial_blocks=2,
        student_unit_emb_dim=16,
        student_value_bins=21,
        num_roots=4,
        roots_per_batch=2,
        num_branches=4,
        lookahead_waves=1,
        min_wave=1,
        max_wave=5,
        max_waves=6,
        min_margin=0.0,
        distill_epochs=2,
        batch_size=32,
        eval_games=2,
        eval_vs_platinum=True,
        collection_envs=4,
        device="cpu",
        num_threads=2,
    )
    manifest = generate_search_shards(search_cfg, shard_dir, roots_per_shard=2)
    assert manifest["total_targets"] >= 1
    assert len(list(shard_dir.glob("shard_*.npz"))) >= 1

    student_sh, sh_sum = train_from_shards(search_cfg, shard_dir)
    assert student_sh.cfg.arch_version == "v2"
    assert (tmp_path / "v2_from_shards.pt").exists()
    assert len(sh_sum["epoch_losses"]) == 2
    assert np.isfinite(sh_sum["epoch_losses"][-1])
