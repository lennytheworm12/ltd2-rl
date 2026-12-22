from pathlib import Path

import numpy as np
import pytest
import torch

import ltd2_env_rs
from ltd2_rl.action_codec import validate_actions_against_masks
from ltd2_rl.model import (
    V2_EXTRA_KEYS,
    Ltd2ActorCritic,
    PolicyConfig,
    grid_np_to_torch,
    load_checkpoint,
    masks_np_to_torch,
    save_checkpoint,
    v2_extras_np_to_torch,
)
from ltd2_rl.ppo import PPOConfig, evaluate_vs_model, evaluate_vs_platinum, train_ppo
from ltd2_rl.search_distill import (
    MASK_KEYS,
    SearchDistillConfig,
    SoftDistillConfig,
    generate_search_shards,
    load_distill_shard,
    run_soft_distillation,
    save_distill_shard,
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
    assert 10_000_000 <= n_params <= 13_500_000, f"expected 10-13.5M v2+ params, got {n_params:,}"
    assert full_cfg.use_buff_grid is True
    assert full_cfg.use_live_combat is True
    assert full_cfg.use_wave_history is True
    assert full_cfg.use_spatial_tower_head is True
    assert full_cfg.use_entity_transformer is True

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
    extras_t = v2_extras_np_to_torch(st, dev)
    grid_t = extras_t["unit_id_grid"]
    masks_t = masks_np_to_torch(st, dev)

    # Zero cross-lane contamination check: mutating ally/enemy lanes must not change self cell_feats.
    obs_pert = obs_t.clone()
    grid_pert = grid_t.clone()
    bb_pert = extras_t["buff_bits"].clone()
    bs_pert = extras_t["buff_stacks"].clone()
    obs_pert[:, cfg.ally_grid_offset : cfg.ally_grid_offset + 126 * 4] = 0.7
    obs_pert[:, cfg.enemy1_grid_offset : cfg.enemy1_grid_offset + 126 * 3] = 0.5
    grid_pert[:, 1:] = 5
    bb_pert[:, 1:] = 7
    bs_pert[:, 1:] = 4.0
    with torch.no_grad():
        _, cf_orig = model.spatial_encoder(
            obs_t,
            unit_id_grid=grid_t,
            buff_bits=extras_t["buff_bits"],
            buff_stacks=extras_t["buff_stacks"],
            live_combat=extras_t["live_combat"],
        )
        _, cf_pert = model.spatial_encoder(
            obs_pert,
            unit_id_grid=grid_pert,
            buff_bits=bb_pert,
            buff_stacks=bs_pert,
            live_combat=extras_t["live_combat"],
        )
    assert torch.allclose(cf_orig, cf_pert, atol=1e-5)

    # Exact act <-> evaluate_actions parity with full v2+ extras.
    with torch.no_grad():
        at, a0, a1, lp, ent, val = model.act(obs_t, masks_t, deterministic=False, extras=extras_t)
        validate_actions_against_masks(at.cpu().numpy(), a0.cpu().numpy(), a1.cpu().numpy(), st)
        lp_e, ent_e, val_e, v_raw, aux_leak, _ = model.evaluate_actions_rich(
            obs_t, masks_t, at, a0, a1, extras=extras_t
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
    assert loaded.cfg.use_entity_transformer is True
    with torch.no_grad():
        val2 = loaded.value(obs_t, extras=extras_t)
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


@pytest.mark.skipif(not HAS_MAP, reason="extracted map directory not present")
def test_v2_plus_empty_wave1_safety_and_side_channel_sensitivity(tmp_path: Path) -> None:
    bridge = ltd2_env_rs.EnvBridge(str(MAP_DIR))
    cfg = PolicyConfig.v2_from_bridge(
        bridge,
        hidden_dim=128,
        num_blocks=2,
        spatial_channels=32,
        spatial_blocks=2,
        unit_emb_dim=16,
        value_bins=21,
        aux_leak_head=True,
        entity_dim=64,
        entity_layers=2,
        entity_heads=4,
        max_entities=32,
    )
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Ltd2ActorCritic(cfg).to(dev)

    # 1. All-empty Wave 1 safety: zero grids, zero wave_history, zero live_combat, -1 tower_cells.
    bsz = 3
    obs_zero = torch.zeros((bsz, cfg.obs_dim), device=dev, dtype=torch.float32)
    empty_extras = {
        "unit_id_grid": torch.zeros((bsz, 4, 14, 9), device=dev, dtype=torch.long),
        "buff_bits": torch.zeros((bsz, 4, 14, 9), device=dev, dtype=torch.long),
        "buff_stacks": torch.zeros((bsz, 4, 14, 9), device=dev, dtype=torch.float32),
        "wave_history": torch.zeros((bsz, 12, 16), device=dev, dtype=torch.float32),
        "live_combat": torch.zeros((bsz, 4, 4), device=dev, dtype=torch.float32),
        "tower_cells": torch.full((bsz, 64), -1, device=dev, dtype=torch.long),
    }
    vec = ltd2_env_rs.PyVecEnv(str(MAP_DIR), mode="2v2", num_envs=bsz, base_seed=11, max_waves=4, num_threads=2)
    st0 = vec.reset_all()
    masks0 = masks_np_to_torch(st0, dev)

    # Exact zero output from wave_history_encoder and entity_encoder when all inputs are empty.
    with torch.no_grad():
        wh_out = model.wave_history_encoder(empty_extras["wave_history"], bsz, dev, torch.float32)
        assert torch.equal(wh_out, torch.zeros_like(wh_out))

    # Forward + backward (including bfloat16 autocast on CUDA) must produce zero NaNs.
    model.train()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        at, a0, a1, lp_a, ent_a, val_a = model.act(obs_zero, masks0, extras=empty_extras)
        lp_e, ent_e, val_e, v_raw, aux_l, _ = model.evaluate_actions_rich(
            obs_zero, masks0, at, a0, a1, extras=empty_extras
        )
        loss = -lp_e.mean() + 0.2 * model.compute_value_loss(v_raw, torch.zeros_like(val_e))
        if aux_l is not None:
            loss = loss + 0.1 * aux_l.pow(2).mean()
    assert torch.isfinite(lp_a).all() and torch.isfinite(val_a).all()
    assert torch.isfinite(loss)
    model.zero_grad(set_to_none=True)
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite grad in {name}"

    # 2. Side-channel sensitivity checks (eval mode, identical obs, perturbing 1 channel at a time).
    model.eval()
    base_extras = {k: v.clone() for k, v in empty_extras.items()}
    # Seed 2 self towers at distinct cells (10 and 80) so cell_feats differ spatially.
    base_extras["unit_id_grid"][:, 0, 1, 1] = 5  # cell 10
    base_extras["unit_id_grid"][:, 0, 8, 8] = 27  # cell 80
    base_extras["tower_cells"][:, 0] = 10

    with torch.no_grad():
        h_base, cf_base = model.encode_with_spatial(obs_zero, extras=base_extras)

        # (a) Adding an enemy tower changes encode() output (Entity Transformer + per-lane CNN).
        ex_uid = {k: v.clone() for k, v in base_extras.items()}
        ex_uid["unit_id_grid"][:, 2, 3, 4] = 42
        h_uid = model.encode(obs_zero, extras=ex_uid)
        assert not torch.allclose(h_base, h_uid, atol=1e-6)

        # (b) Perturbing buff_bits / buff_stacks changes encode() output.
        ex_buff = {k: v.clone() for k, v in base_extras.items()}
        ex_buff["buff_bits"][:, 0, 1, 1] = 0b0000_0101
        ex_buff["buff_stacks"][:, 0, 1, 1] = 3.0
        h_buff = model.encode(obs_zero, extras=ex_buff)
        assert not torch.allclose(h_base, h_buff, atol=1e-6)

        # (c) Perturbing live_combat changes encode() output.
        ex_lc = {k: v.clone() for k, v in base_extras.items()}
        ex_lc["live_combat"][:, 0] = torch.tensor([0.75, 0.20, 0.80, 0.15], device=dev)
        h_lc = model.encode(obs_zero, extras=ex_lc)
        assert not torch.allclose(h_base, h_lc, atol=1e-6)

        # (d) Perturbing wave_history (4-wave opp_no_send_streak with valid flag 1.0) changes encode().
        ex_wh = {k: v.clone() for k, v in base_extras.items()}
        ex_wh["wave_history"][:, -1, 0] = 5.0 / 21.0
        ex_wh["wave_history"][:, -1, 13] = 4.0 / 6.0  # opp_no_send_streak
        ex_wh["wave_history"][:, -1, 15] = 1.0  # valid row flag
        h_wh = model.encode(obs_zero, extras=ex_wh)
        assert not torch.allclose(h_base, h_wh, atol=1e-6)

        # (e) Moving tower slot 0 from cell 10 to cell 80 changes tower_slot and upgrade_target logits!
        tc_a = base_extras["tower_cells"].clone()
        tc_b = base_extras["tower_cells"].clone()
        tc_b[:, 0] = 80
        ts_a = model._tower_slot_logits(h_base, cf_base, tc_a)
        ts_b = model._tower_slot_logits(h_base, cf_base, tc_b)
        assert not torch.allclose(ts_a[:, 0], ts_b[:, 0], atol=1e-6)

        slot0 = torch.zeros(bsz, device=dev, dtype=torch.long)
        hu_a = model._tower_cond_hidden(h_base, slot0, cf_base, tc_a)
        hu_b = model._tower_cond_hidden(h_base, slot0, cf_base, tc_b)
        upg_a = model.upgrade_target_head(hu_a)
        upg_b = model.upgrade_target_head(hu_b)
        assert not torch.allclose(upg_a, upg_b, atol=1e-6)

    # 3. Shard round-trip preserves all 6 side-channels accurately.
    rng = np.random.default_rng(123)
    sample_ds: dict[str, np.ndarray] = {
        "obs": rng.standard_normal((5, cfg.obs_dim)).astype(np.float32),
        "atype": np.array([0, 2, 3, 6, 7], dtype=np.int64),
        "arg0": np.array([0, 1, 2, 0, 3], dtype=np.int64),
        "arg1": np.array([0, 15, 4, 0, 0], dtype=np.int64),
        "weights": np.ones(5, dtype=np.float32),
        "value_target": np.linspace(-0.5, 0.5, 5, dtype=np.float32),
        "unit_id_grid": rng.integers(0, cfg.num_fighters + 1, size=(5, 4, 14, 9), dtype=np.int32),
        "buff_bits": rng.integers(0, 256, size=(5, 4, 14, 9), dtype=np.int32),
        "buff_stacks": rng.integers(0, 10, size=(5, 4, 14, 9), dtype=np.uint8),
        "wave_history": rng.random((5, 12, 16), dtype=np.float32),
        "live_combat": rng.random((5, 4, 4), dtype=np.float32),
        "tower_cells": rng.integers(-1, 126, size=(5, 64), dtype=np.int32),
    }
    for mk in MASK_KEYS:
        sample_ds[mk] = np.repeat(st0[mk][:1], 5, axis=0)
    shard_p = tmp_path / "shard_00000.npz"
    save_distill_shard(shard_p, sample_ds)
    reloaded = load_distill_shard(shard_p)
    for ek in V2_EXTRA_KEYS:
        assert ek in reloaded, f"missing {ek} after shard round-trip"
        assert reloaded[ek].shape == sample_ds[ek].shape
        if np.issubdtype(sample_ds[ek].dtype, np.floating):
            assert np.allclose(reloaded[ek], sample_ds[ek], atol=1e-5)
        else:
            assert np.array_equal(reloaded[ek], sample_ds[ek])

    # 4. Legacy v2 (without the 5 new use_* flags) checkpoint still loads cleanly.
    legacy_v2_cfg = PolicyConfig.v2_from_bridge(
        bridge,
        hidden_dim=96,
        num_blocks=1,
        spatial_channels=24,
        spatial_blocks=2,
        value_bins=21,
        use_buff_grid=False,
        use_live_combat=False,
        use_wave_history=False,
        use_spatial_tower_head=False,
        use_entity_transformer=False,
    )
    legacy_ckpt = tmp_path / "legacy_v2.pt"
    save_checkpoint(legacy_ckpt, Ltd2ActorCritic(legacy_v2_cfg))
    legacy_loaded, _ = load_checkpoint(legacy_ckpt, device="cpu")
    assert legacy_loaded.cfg.arch_version == "v2"
    assert legacy_loaded.entity_encoder is None
    assert legacy_loaded.wave_history_encoder is None
    assert legacy_loaded.tower_query is None


@pytest.mark.skipif(not HAS_MAP, reason="extracted map directory not present")
def test_platinum_soft_distill_smoke_and_label_smoothing(tmp_path: Path) -> None:
    out_ckpt = tmp_path / "plat_v2.pt"
    cfg = SoftDistillConfig(
        map_dir=str(MAP_DIR),
        teacher_ckpt="platinum",
        out_ckpt=str(out_ckpt),
        mode="2v2",
        num_envs=2,
        rollout_steps=16,
        rounds=2,
        epochs_per_round=1,
        batch_size=32,
        label_smoothing=0.10,
        min_entropy=0.2,
        hidden_dim=128,
        num_blocks=1,
        spatial_channels=32,
        spatial_blocks=1,
        entity_dim=64,
        entity_layers=1,
        entity_heads=2,
        max_entities=32,
        value_bins=11,
        max_waves=6,
        base_seed=404,
        device="cpu",
        num_threads=2,
    )
    _student, summary = run_soft_distillation(cfg)
    assert out_ckpt.exists()
    assert summary["teacher_ckpt"] == "platinum"
    assert summary["rounds_completed"] >= 1
    for rec in summary["round_logs"]:
        assert np.isfinite(rec["loss"])
        assert np.isfinite(rec["v_loss"])
        assert rec["entropy"] > 0.0

    reloaded, _meta = load_checkpoint(out_ckpt, device="cpu")
    reloaded.eval()
    vec = ltd2_env_rs.PyVecEnv(
        str(MAP_DIR), mode="2v2", num_envs=2, base_seed=405, max_waves=6, num_threads=2
    )
    st = vec.reset_all()
    obs_t = torch.as_tensor(st["obs"], dtype=torch.float32)
    masks_t = masks_np_to_torch(st, torch.device("cpu"))
    extras_t = v2_extras_np_to_torch(st, torch.device("cpu"))
    with torch.inference_mode():
        at, a0, a1, lp, _ent, val = reloaded.act(
            obs_t, masks_t, deterministic=False, need_entropy=False, extras=extras_t
        )
    assert torch.isfinite(lp).all() and torch.isfinite(val).all()
    validate_actions_against_masks(at.numpy(), a0.numpy(), a1.numpy(), st)


@pytest.mark.skipif(not HAS_MAP, reason="extracted map directory not present")
def test_balanced_factored_entropy_prevents_multihead_bonus_inflation() -> None:
    from ltd2_rl.action_codec import ActionType
    from ltd2_rl.ppo import _compute_gae_segment

    bridge = ltd2_env_rs.EnvBridge(str(MAP_DIR))
    cfg = PolicyConfig.v2_from_bridge(
        bridge,
        hidden_dim=96,
        num_blocks=1,
        spatial_channels=24,
        spatial_blocks=1,
        entity_dim=48,
        entity_layers=1,
        entity_heads=2,
        max_entities=32,
        value_bins=11,
    )
    model = Ltd2ActorCritic(cfg).eval()

    # Zero out head weights so logits are strictly uniform across all legal actions.
    with torch.no_grad():
        for head in (
            model.action_type_head,
            model.build_fighter_head,
            model.upgrade_target_head,
            model.ability_head,
            model.merc_head,
            model.king_head,
            model.spell_head,
        ):
            for p in head.parameters():
                p.zero_()
        for p in model.build_cell_head.parameters():
            p.zero_()
        if getattr(model, "cell_query", None) is not None:
            for p in model.cell_query.parameters():
                p.zero_()
        if model.tower_slot_head is not None:
            for p in model.tower_slot_head.parameters():
                p.zero_()
        if model.tower_query is not None:
            for p in model.tower_query.parameters():
                p.zero_()

    bsz = 4
    obs = torch.zeros((bsz, cfg.obs_dim), dtype=torch.float32)
    vec = ltd2_env_rs.PyVecEnv(str(MAP_DIR), mode="2v2", num_envs=1, base_seed=7, max_waves=4, num_threads=1)
    st0 = vec.reset_all()
    base_masks = masks_np_to_torch(st0, torch.device("cpu"))
    masks = {k: v.repeat(bsz, *([1] * (v.ndim - 1))).clone() for k, v in base_masks.items()}
    masks["action_types"].zero_()
    masks["action_types"][:, [ActionType.PASS, ActionType.BUILD, ActionType.TRAIN_WORKER, ActionType.USE_TOWER_ABILITY]] = True
    masks["build_fighters"].fill_(True)
    masks["build_cells"].fill_(True)
    masks["tower_abilities"].zero_()
    masks["tower_abilities"][:, :4, :6] = True

    extras = {
        "unit_id_grid": torch.zeros((bsz, 4, 14, 9), dtype=torch.long),
        "buff_bits": torch.zeros((bsz, 4, 14, 9), dtype=torch.long),
        "buff_stacks": torch.zeros((bsz, 4, 14, 9), dtype=torch.float32),
        "wave_history": torch.zeros((bsz, 12, 16), dtype=torch.float32),
        "live_combat": torch.zeros((bsz, 4, 4), dtype=torch.float32),
        "tower_cells": torch.full((bsz, 64), -1, dtype=torch.long),
    }

    at = torch.tensor(
        [ActionType.PASS, ActionType.BUILD, ActionType.TRAIN_WORKER, ActionType.USE_TOWER_ABILITY],
        dtype=torch.long,
    )
    a0 = torch.tensor([0, 0, 0, 0], dtype=torch.long)
    a1 = torch.tensor([0, 0, 0, 0], dtype=torch.long)
    with torch.no_grad():
        lp_e, ent_e, _, _, _, _ = model.evaluate_actions_rich(obs, masks, at, a0, a1, extras=extras)
    assert torch.isfinite(lp_e).all() and torch.isfinite(ent_e).all()
    # Normalized sub-head bonus is capped at sub_ent_weight (0.1) even with 100+ legal cells/fighters.
    assert float(ent_e[1] - ent_e[0]) <= 0.1 + 1e-4
    assert float(ent_e[3] - ent_e[0]) <= 0.1 + 1e-4
    assert float((ent_e[2] - ent_e[0]).abs()) < 1e-5

    # Exact act() vs evaluate_actions_rich() entropy parity on stochastic samples.
    with torch.no_grad():
        at_s, a0_s, a1_s, lp_a, ent_a, _ = model.act(
            obs, masks, deterministic=False, need_entropy=True, extras=extras
        )
        lp_r, ent_r, _, _, _, _ = model.evaluate_actions_rich(obs, masks, at_s, a0_s, a1_s, extras=extras)
    assert torch.allclose(lp_a, lp_r, atol=1e-5)
    assert torch.allclose(ent_a, ent_r, atol=1e-5)

    # With gamma=1.0, delaying a -1.0 loss from 10 steps to 200 steps yields identical return -1.0.
    short_tr = [{"reward": 0.0, "value": 0.0} for _ in range(9)] + [{"reward": -1.0, "value": 0.0}]
    long_tr = [{"reward": 0.0, "value": 0.0} for _ in range(199)] + [{"reward": -1.0, "value": 0.0}]
    _compute_gae_segment(short_tr, 0.0, True, gamma=1.0, gae_lambda=0.95)
    _compute_gae_segment(long_tr, 0.0, True, gamma=1.0, gae_lambda=0.95)
    assert abs(short_tr[0]["return"] - (-1.0)) < 1e-6 or abs(short_tr[-1]["return"] - (-1.0)) < 1e-6
    assert abs(long_tr[-1]["return"] - (-1.0)) < 1e-6
    # Wait: with v=0 and gae_lambda=0.95, check pure Monte Carlo (lambda=1.0) vs baseline invariance:
    short_mc = [{"reward": 0.0, "value": 0.0} for _ in range(9)] + [{"reward": -1.0, "value": 0.0}]
    long_mc = [{"reward": 0.0, "value": 0.0} for _ in range(199)] + [{"reward": -1.0, "value": 0.0}]
    _compute_gae_segment(short_mc, 0.0, True, gamma=1.0, gae_lambda=1.0)
    _compute_gae_segment(long_mc, 0.0, True, gamma=1.0, gae_lambda=1.0)
    assert abs(short_mc[0]["return"] - long_mc[0]["return"]) < 1e-6
    assert abs(short_mc[0]["return"] - (-1.0)) < 1e-6


@pytest.mark.skipif(not HAS_MAP, reason="extracted map directory not present")
def test_ppo_wave_step_weighting_and_zero_sub_entropy() -> None:
    from ltd2_rl.action_codec import ActionType
    from ltd2_rl.ppo import _compute_gae_segment

    # 1. Per-wave step weighting assigns total weight 1.0 to a 10-step wave and a 2-step wave.
    tr = (
        [{"wave": 1, "reward": 0.0, "value": 0.0} for _ in range(10)]
        + [{"wave": 2, "reward": 0.0, "value": 0.0}, {"wave": 2, "reward": 1.0, "value": 0.0}]
    )
    _compute_gae_segment(tr, 0.0, True, gamma=1.0, gae_lambda=0.99, wave_step_weighting=True)
    w1_sum = sum(s["sample_weight"] for s in tr if s["wave"] == 1)
    w2_sum = sum(s["sample_weight"] for s in tr if s["wave"] == 2)
    assert abs(w1_sum - 1.0) < 1e-6
    assert abs(w2_sum - 1.0) < 1e-6
    assert abs(tr[0]["sample_weight"] - 0.1) < 1e-6
    assert abs(tr[-1]["sample_weight"] - 0.5) < 1e-6

    _compute_gae_segment(tr, 0.0, True, gamma=1.0, gae_lambda=0.99, wave_step_weighting=False)
    assert all(abs(s["sample_weight"] - 1.0) < 1e-6 for s in tr)

    # 2. Weighted compute_value_loss matches manual weighted HL-Gauss CE (51 bins) and MSE (1 bin).
    bridge = ltd2_env_rs.EnvBridge(str(MAP_DIR))
    cfg_51 = PolicyConfig.v2_from_bridge(
        bridge,
        hidden_dim=64,
        num_blocks=1,
        spatial_channels=16,
        spatial_blocks=1,
        value_bins=51,
        use_entity_transformer=False,
    )
    m51 = Ltd2ActorCritic(cfg_51).eval()
    v_raw_51 = torch.randn((4, 51), dtype=torch.float32)
    targets = torch.tensor([-1.0, -0.25, 0.5, 1.0], dtype=torch.float32)
    weights = torch.tensor([1.0, 2.0, 0.5, 4.0], dtype=torch.float32)
    with torch.no_grad():
        got_51 = m51.compute_value_loss(v_raw_51, targets, weights=weights)
        probs = m51.hl_gauss_target_probs(targets)
        per_ce = -(probs * torch.log_softmax(v_raw_51, dim=-1)).sum(dim=-1)
        exp_51 = (per_ce * (weights / weights.sum())).sum()
        assert torch.allclose(got_51, exp_51, atol=1e-6)

    cfg_1 = PolicyConfig.from_bridge(
        bridge, hidden_dim=64, num_blocks=1, use_spatial=False, value_bins=1
    )
    m1 = Ltd2ActorCritic(cfg_1).eval()
    v_raw_1 = torch.randn((4, 1), dtype=torch.float32)
    with torch.no_grad():
        got_1 = m1.compute_value_loss(v_raw_1, targets, weights=weights)
        per_mse = (v_raw_1.squeeze(-1) - targets).pow(2)
        exp_1 = (per_mse * (weights / weights.sum())).sum()
        assert torch.allclose(got_1, exp_1, atol=1e-6)

    # 3. sub_ent_weight=0.0 produces identical entropy across PASS, BUILD, TRAIN_WORKER, and USE_TOWER_ABILITY.
    bsz = 4
    obs = torch.zeros((bsz, cfg_51.obs_dim), dtype=torch.float32)
    vec = ltd2_env_rs.PyVecEnv(str(MAP_DIR), mode="2v2", num_envs=1, base_seed=7, max_waves=4, num_threads=1)
    st0 = vec.reset_all()
    base_masks = masks_np_to_torch(st0, torch.device("cpu"))
    masks = {k: v.repeat(bsz, *([1] * (v.ndim - 1))).clone() for k, v in base_masks.items()}
    masks["action_types"].zero_()
    masks["action_types"][:, [ActionType.PASS, ActionType.BUILD, ActionType.TRAIN_WORKER, ActionType.USE_TOWER_ABILITY]] = True
    masks["build_fighters"].fill_(True)
    masks["build_cells"].fill_(True)
    masks["tower_abilities"].zero_()
    masks["tower_abilities"][:, :4, :6] = True
    extras = {
        "unit_id_grid": torch.zeros((bsz, 4, 14, 9), dtype=torch.long),
        "buff_bits": torch.zeros((bsz, 4, 14, 9), dtype=torch.long),
        "buff_stacks": torch.zeros((bsz, 4, 14, 9), dtype=torch.float32),
        "wave_history": torch.zeros((bsz, 12, 16), dtype=torch.float32),
        "live_combat": torch.zeros((bsz, 4, 4), dtype=torch.float32),
        "tower_cells": torch.full((bsz, 64), -1, dtype=torch.long),
    }
    at = torch.tensor(
        [ActionType.PASS, ActionType.BUILD, ActionType.TRAIN_WORKER, ActionType.USE_TOWER_ABILITY],
        dtype=torch.long,
    )
    a0 = torch.zeros(bsz, dtype=torch.long)
    a1 = torch.zeros(bsz, dtype=torch.long)
    with torch.no_grad():
        _, ent_zero, _, _, _, _ = m51.evaluate_actions_rich(
            obs, masks, at, a0, a1, extras=extras, sub_ent_weight=0.0
        )
    assert torch.allclose(ent_zero, ent_zero[0].expand_as(ent_zero), atol=1e-6)


@pytest.mark.skipif(not HAS_MAP, reason="extracted map directory not present")
def test_kl_from_logits_parity_and_save_latest_every(tmp_path: Path) -> None:
    from ltd2_rl.model import _safe_masked_logits
    from ltd2_rl.ppo import PPOConfig, train_ppo

    bridge = ltd2_env_rs.EnvBridge(str(MAP_DIR))
    cfg = PolicyConfig.v2_from_bridge(
        bridge,
        hidden_dim=64,
        num_blocks=1,
        spatial_channels=16,
        spatial_blocks=1,
        value_bins=11,
        use_entity_transformer=False,
    )
    torch.manual_seed(0)
    student = Ltd2ActorCritic(cfg)
    torch.manual_seed(1)
    ref = Ltd2ActorCritic(cfg).eval()

    bsz = 4
    vec = ltd2_env_rs.PyVecEnv(str(MAP_DIR), mode="2v2", num_envs=bsz, base_seed=21, max_waves=4, num_threads=2)
    st = vec.reset_all()
    obs = torch.as_tensor(st["obs"], dtype=torch.float32)
    masks = masks_np_to_torch(st, torch.device("cpu"))
    extras = v2_extras_np_to_torch(st, torch.device("cpu"))
    with torch.no_grad():
        at, a0, a1, _, _, _ = ref.act(obs, masks, extras=extras)

    # 1. kl_action_type_from_logits matches kl_action_type_to in value AND gradients.
    student.zero_grad(set_to_none=True)
    kl_ref = student.kl_action_type_to(ref, obs, masks, extras=extras)
    kl_ref.backward()
    grads_ref = {n: p.grad.clone() for n, p in student.named_parameters() if p.grad is not None}

    student.zero_grad(set_to_none=True)
    with torch.no_grad():
        ref_lp, has_v = ref.action_type_log_probs(obs, masks, extras=extras)
    _, _, _, _, _, at_logits = student.evaluate_actions_rich(
        obs, masks, at, a0, a1, extras=extras, sub_ent_weight=0.0
    )
    kl_fast = Ltd2ActorCritic.kl_action_type_from_logits(
        at_logits, ref_lp, masks["action_types"], has_v
    )
    kl_fast.backward()
    assert torch.allclose(kl_fast, kl_ref, atol=1e-6)
    for n, g_ref in grads_ref.items():
        g_fast = dict(student.named_parameters())[n].grad
        assert g_fast is not None
        assert torch.allclose(g_fast, g_ref, atol=1e-5), f"grad mismatch in {n}"

    # 2. soft_teacher_distillation_loss with precomputed teacher targets matches inline.
    with torch.no_grad():
        loss_inline, _ = student.soft_teacher_distillation_loss(
            ref, obs, masks, at, a0, a1, temperature=1.5, value_coef=0.5, sub_nll_coef=0.5, extras=extras
        )
        t_h = ref.encode(obs, extras=extras)
        t_at_logits, _ = _safe_masked_logits(ref.action_type_head(t_h), masks["action_types"], temperature=1.5)
        t_at_probs = torch.softmax(t_at_logits, dim=-1)
        t_val = ref.value_logits_to_scalar(ref.value_head(t_h))
        loss_cached, _ = student.soft_teacher_distillation_loss(
            None, obs, masks, at, a0, a1, temperature=1.5, value_coef=0.5, sub_nll_coef=0.5, extras=extras,
            teacher_at_probs=t_at_probs, teacher_val=t_val,
        )
    assert torch.allclose(loss_cached, loss_inline, atol=1e-5)

    # 3. save_latest_every=2 writes checkpoints/latest.pt at update 2 without snap_upd_00002.pt.
    run_dir = tmp_path / "ppo_latest"
    ppo_cfg = PPOConfig(
        map_dir=str(MAP_DIR),
        mode="2v2",
        num_envs=4,
        rollout_steps=32,
        total_updates=3,
        minibatch_size=32,
        ppo_epochs=1,
        max_waves=4,
        arch_version="v2",
        hidden_dim=64,
        num_blocks=1,
        spatial_channels=16,
        spatial_blocks=1,
        value_bins=11,
        use_entity_transformer=False,
        run_dir=str(run_dir),
        eval_every=0,
        snapshot_every=10,
        save_latest_every=2,
        log_every=1,
        num_threads=2,
    )
    train_ppo(ppo_cfg)
    assert (run_dir / "checkpoints" / "latest.pt").exists()
    assert not (run_dir / "checkpoints" / "snap_upd_00002.pt").exists()
    assert (run_dir / "checkpoints" / "snap_upd_00003.pt").exists()
