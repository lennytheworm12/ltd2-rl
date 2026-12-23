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


def test_dynamic_opponent_mix_adapts_to_ema_win_rates(tmp_path: Path) -> None:
    from ltd2_rl.league import GOLD_OPPONENT

    pool = OpponentPool(max_snapshots=4)
    pool.add_snapshot("snap_1", tmp_path / "snap_1.pt")

    # Regime 1: losing heavily to Gold, crushing snap_1 -> Gold should surge, Platinum stays 0, league shrinks.
    pool.entries[GOLD_OPPONENT].ema_win_rate = 0.15
    pool.entries[PLATINUM_OPPONENT].ema_win_rate = 0.10
    pool.entries["snap_1"].ema_win_rate = 0.85
    m1 = pool.compute_dynamic_mix(heuristic_prob=0.0)
    assert abs(sum(m1.values()) - 1.0) < 1e-9
    assert m1["gold"] > 0.65
    assert m1["platinum"] == 0.0
    assert m1["self_play"] >= 0.20 - 1e-9
    assert m1["league"] < 0.08

    # Regime 2: beating Gold (0.75) -> Platinum unlocks and exceeds Gold.
    pool.entries[GOLD_OPPONENT].ema_win_rate = 0.75
    pool.entries[PLATINUM_OPPONENT].ema_win_rate = 0.30
    pool.entries["snap_1"].ema_win_rate = 0.50
    m2 = pool.compute_dynamic_mix(heuristic_prob=0.0)
    assert abs(sum(m2.values()) - 1.0) < 1e-9
    assert m2["platinum"] > 0.25
    assert m2["platinum"] > m2["gold"]
    assert m2["self_play"] >= 0.20 - 1e-9

    # Regime 3: include_gold=False retires GoldBot (0%) and leaves PlatinumBot ungated.
    pool.entries[GOLD_OPPONENT].ema_win_rate = 0.20
    pool.entries[PLATINUM_OPPONENT].ema_win_rate = 0.50
    pool.entries["snap_1"].ema_win_rate = 0.50
    m3 = pool.compute_dynamic_mix(heuristic_prob=0.0, include_gold=False)
    assert abs(sum(m3.values()) - 1.0) < 1e-9
    assert m3["gold"] == 0.0
    assert m3["platinum"] > 0.40
    assert m3["self_play"] >= 0.20 - 1e-9

    # Regime 4: record_match updates ema_win_rate directionally.
    before = pool.entries[GOLD_OPPONENT].ema_win_rate
    pool.record_match(GOLD_OPPONENT, 0.0)
    assert pool.entries[GOLD_OPPONENT].ema_win_rate < before


@pytest.mark.skipif(not HAS_MAP, reason="extracted map directory not present")
def test_critic_warmup_freezes_actor_and_trunk(tmp_path: Path) -> None:
    import torch
    from ltd2_rl.model import save_checkpoint

    bridge = ltd2_env_rs.EnvBridge(str(MAP_DIR))
    cfg_m = PolicyConfig.from_bridge(bridge, hidden_dim=64, num_blocks=1, use_spatial=False)
    init_m = Ltd2ActorCritic(cfg_m)
    init_path = tmp_path / "init.pt"
    save_checkpoint(init_path, init_m)
    before_params = {k: v.detach().clone() for k, v in init_m.named_parameters()}

    cfg = PPOConfig(
        map_dir=str(MAP_DIR),
        mode="2v2",
        num_envs=4,
        rollout_steps=32,
        total_updates=1,
        minibatch_size=32,
        ppo_epochs=2,
        max_waves=5,
        hidden_dim=64,
        num_blocks=1,
        use_spatial=False,
        init_ckpt=str(init_path),
        critic_warmup_updates=1,
        critic_warmup_lr=1e-3,
        self_play_prob=1.0,
        league_prob=0.0,
        heuristic_prob=0.0,
        eval_every=0,
        snapshot_every=0,
        log_every=1,
        device="cpu",
        num_threads=2,
    )
    trained, _ = train_ppo(cfg)
    val_drift = 0.0
    for k, p in trained.named_parameters():
        d = (p.detach() - before_params[k]).abs().max().item()
        if k.startswith(("value_head.", "aux_leak_head.")):
            val_drift = max(val_drift, d)
        else:
            assert d == 0.0, f"actor/trunk param {k} drifted by {d} during critic warmup"
    assert val_drift > 0.0, "value_head did not update during critic warmup"


@pytest.mark.skipif(not HAS_MAP, reason="extracted map directory not present")
def test_full_action_kl_regularizes_subheads_and_drop_truncated(tmp_path: Path) -> None:
    import copy
    import torch
    from ltd2_rl.model import masks_np_to_torch, save_checkpoint, v2_extras_np_to_torch

    vec = ltd2_env_rs.PyVecEnv(str(MAP_DIR), mode="2v2", num_envs=4, base_seed=77, max_waves=5, num_threads=2)
    st = vec.reset_all()
    # Step a couple times until we have Build actions available.
    pat, pa0, pa1 = vec.platinum_actions()
    for _ in range(6):
        pat, pa0, pa1 = vec.platinum_actions()
        if (pat == 1).any():
            break
        st = vec.step_all(pat.astype(np.uint8), pa0, pa1)

    bridge = ltd2_env_rs.EnvBridge(str(MAP_DIR))
    cfg_m = PolicyConfig.from_bridge(bridge, hidden_dim=64, num_blocks=1, use_spatial=False)
    ref_m = Ltd2ActorCritic(cfg_m)
    cur_m = copy.deepcopy(ref_m)
    dev = torch.device("cpu")
    obs_t = torch.as_tensor(st["obs"], dtype=torch.float32)
    masks_t = masks_np_to_torch(st, dev)
    extras_t = v2_extras_np_to_torch(st, dev)
    at_t = torch.as_tensor(pat, dtype=torch.long)
    a0_t = torch.as_tensor(pa0, dtype=torch.long)
    a1_t = torch.as_tensor(pa1, dtype=torch.long)

    with torch.no_grad():
        ref_at_lp, ref_hv, ref_sub_lp = ref_m.ref_action_log_probs(
            obs_t, masks_t, at_t, a0_t, a1_t, temperature=0.85, extras=extras_t
        )

    # Identical models -> exact 0 KL.
    joint_lp0, _, _, _, _, at_raw0 = cur_m.evaluate_actions_rich(
        obs_t, masks_t, at_t, a0_t, a1_t, temperature=0.85, extras=extras_t
    )
    kl0 = Ltd2ActorCritic.kl_full_action_from_eval(
        at_raw0, joint_lp0, at_t, ref_at_lp, ref_sub_lp, masks_t["action_types"], ref_hv, temperature=0.85
    )
    assert float(kl0.item()) < 1e-6

    # Perturb ONLY sub-heads (leave action_type_head identical) -> KL > 0 and sub-head grads flow.
    torch.manual_seed(123)
    with torch.no_grad():
        for p in cur_m.build_fighter_head.parameters():
            p.add_(torch.randn_like(p) * 0.5)
        for p in cur_m.variant_head.parameters():
            p.add_(torch.randn_like(p) * 0.5)
        for p in cur_m.merc_head.parameters():
            p.add_(torch.randn_like(p) * 0.5)
    cur_m.zero_grad()
    joint_lp1, _, _, _, _, at_raw1 = cur_m.evaluate_actions_rich(
        obs_t, masks_t, at_t, a0_t, a1_t, temperature=0.85, extras=extras_t
    )
    kl1 = Ltd2ActorCritic.kl_full_action_from_eval(
        at_raw1, joint_lp1, at_t, ref_at_lp, ref_sub_lp, masks_t["action_types"], ref_hv, temperature=0.85
    )
    assert float(kl1.item()) > 1e-4
    kl1.backward()
    sub_grad = sum(
        p.grad.abs().sum().item()
        for mod in (cur_m.build_fighter_head, cur_m.variant_head, cur_m.merc_head)
        for p in mod.parameters()
        if p.grad is not None
    )
    assert sub_grad > 0.0

    # Smoke test drop_truncated=True in PPO.
    init_path = tmp_path / "init_dt.pt"
    save_checkpoint(init_path, ref_m)
    cfg = PPOConfig(
        map_dir=str(MAP_DIR),
        mode="2v2",
        num_envs=4,
        rollout_steps=64,
        total_updates=1,
        minibatch_size=32,
        ppo_epochs=1,
        max_waves=3,
        hidden_dim=64,
        num_blocks=1,
        use_spatial=False,
        init_ckpt=str(init_path),
        bc_kl_coef=0.02,
        bc_kl_sub_weight=1.0,
        drop_truncated=True,
        self_play_prob=1.0,
        league_prob=0.0,
        heuristic_prob=0.0,
        eval_every=0,
        snapshot_every=0,
        log_every=1,
        device="cpu",
        num_threads=2,
    )
    _, hist = train_ppo(cfg)
    assert len(hist) == 1
    assert hist[0]["samples"] > 0


@pytest.mark.skipif(not HAS_MAP, reason="extracted map directory not present")
def test_ppo_seeds_elo_from_init_and_league_ckpts(tmp_path: Path) -> None:
    from ltd2_rl.model import save_checkpoint

    bridge = ltd2_env_rs.EnvBridge(str(MAP_DIR))
    cfg_m = PolicyConfig.from_bridge(bridge, hidden_dim=64, num_blocks=1, use_spatial=False)
    m = Ltd2ActorCritic(cfg_m)
    init_path = tmp_path / "champ.pt"
    spar_path = tmp_path / "spar.pt"
    save_checkpoint(init_path, m, extra={"learner_elo": 1525.0})
    save_checkpoint(spar_path, m, extra={"learner_elo": 1460.0})

    run_dir = tmp_path / "seeded_elo_run"
    cfg = PPOConfig(
        map_dir=str(MAP_DIR),
        mode="2v2",
        num_envs=2,
        rollout_steps=16,
        total_updates=1,
        minibatch_size=16,
        ppo_epochs=1,
        max_waves=3,
        hidden_dim=64,
        num_blocks=1,
        use_spatial=False,
        init_ckpt=str(init_path),
        league_ckpts=(str(spar_path),),
        self_play_prob=1.0,
        league_prob=0.0,
        heuristic_prob=0.0,
        eval_every=0,
        snapshot_every=0,
        run_dir=str(run_dir),
        log_every=1,
        device="cpu",
        num_threads=2,
    )
    _, hist = train_ppo(cfg)
    assert hist[0]["learner_elo"] == pytest.approx(1525.0)
    loaded = OpponentPool.load(run_dir / "league.json")
    assert loaded.learner_elo == pytest.approx(1525.0)
    assert loaded.entries["init_anchor"].elo == pytest.approx(1525.0)
    assert loaded.entries["sparring_0_spar"].elo == pytest.approx(1460.0)


@pytest.mark.skipif(not HAS_MAP, reason="extracted map directory not present")
def test_lazy_mask_provider_exact_act_parity() -> None:
    import torch
    from ltd2_rl.model import LazyMaskProvider, masks_np_to_torch, v2_extras_np_to_torch

    vec = ltd2_env_rs.PyVecEnv(str(MAP_DIR), mode="2v2", num_envs=8, base_seed=555, max_waves=6, num_threads=2)
    st = vec.reset_all()
    bridge = ltd2_env_rs.EnvBridge(str(MAP_DIR))
    cfg_m = PolicyConfig.v2_from_bridge(
        bridge,
        hidden_dim=64,
        num_blocks=1,
        spatial_channels=16,
        spatial_blocks=1,
        entity_dim=32,
        entity_layers=1,
        entity_heads=2,
        value_bins=11,
    )
    m = Ltd2ActorCritic(cfg_m)
    m.eval()
    dev = torch.device("cpu")
    sub_idx = np.array([1, 3, 4, 6, 7], dtype=np.int64)

    for _ in range(15):
        obs_t = torch.from_numpy(np.ascontiguousarray(st["obs"][sub_idx])).to(dev, dtype=torch.float32)
        ex_t = v2_extras_np_to_torch({k: st[k][sub_idx] for k in ("unit_id_grid", "buff_bits", "buff_stacks", "wave_history", "live_combat", "tower_cells") if k in st}, dev)
        full_m = masks_np_to_torch({k: st[k][sub_idx] for k in st if k in ("action_types", "variants", "build_fighters", "build_cells", "upgrade_targets", "sell_towers", "downgrade_towers", "mercs", "king_researches", "tower_abilities", "spells", "champion_towers", "reroll_modes")}, dev)
        lazy_m = LazyMaskProvider(st, sub_idx, dev)
        with torch.inference_mode():
            r_full = m.act(obs_t, full_m, deterministic=True, need_entropy=True, extras=ex_t)
            r_lazy = m.act(obs_t, lazy_m, deterministic=True, need_entropy=True, extras=ex_t)
        for tf, tl in zip(r_full, r_lazy):
            assert torch.equal(tf, tl)
        pa, p0, p1 = vec.platinum_actions()
        st = vec.step_all(pa.astype(np.uint8), p0, p1)
