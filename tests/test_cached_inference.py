"""Tests verifying exact numerical equivalence and hit rates of `CachedEncoderRunner`."""

from __future__ import annotations

import numpy as np
import torch

from ltd2_rl.cached_inference import CachedEncoderRunner
from ltd2_rl.model import Ltd2ActorCritic, PolicyConfig


def _make_v2_model(seed: int = 0) -> Ltd2ActorCritic:
    torch.manual_seed(seed)
    cells = 14 * 9
    s_off = 60
    a_off = s_off + cells * 5 + 10
    e1_off = a_off + cells * 4 + 10
    e2_off = e1_off + cells * 3 + 10
    obs_dim = e2_off + cells * 3 + 10
    cfg = PolicyConfig(
        obs_dim=obs_dim,
        num_fighters=12,
        num_mercs=6,
        num_variants=4,
        num_spells=4,
        num_king_researches=3,
        num_abilities=4,
        hidden_dim=64,
        num_blocks=2,
        use_spatial=True,
        spatial_channels=16,
        self_grid_offset=s_off,
        ally_grid_offset=a_off,
        enemy1_grid_offset=e1_off,
        enemy2_grid_offset=e2_off,
        arch_version="v2",
        unit_emb_dim=8,
        spatial_blocks=1,
        value_bins=11,
        use_buff_grid=True,
        use_live_combat=True,
        use_wave_history=True,
        use_entity_transformer=True,
        entity_dim=32,
        entity_layers=1,
        entity_heads=4,
        max_entities=16,
    )
    return Ltd2ActorCritic(cfg).eval()


def test_cached_encoder_exact_equivalence_and_invalidation() -> None:
    model = _make_v2_model(seed=5)
    runner = CachedEncoderRunner(model)
    rng = np.random.RandomState(42)

    bsz = 4
    obs_np = rng.randn(bsz, model.cfg.obs_dim).astype(np.float32)
    extras_np = {
        "unit_id_grid": rng.randint(0, 13, size=(bsz, 4, 14, 9)).astype(np.int64),
        "buff_bits": rng.randint(0, 256, size=(bsz, 4, 14, 9)).astype(np.int64),
        "buff_stacks": rng.rand(bsz, 4, 14, 9).astype(np.float32),
        "live_combat": rng.rand(bsz, 4, 4).astype(np.float32),
        "wave_history": rng.randn(bsz, 12, 16).astype(np.float32),
    }
    extras_np["wave_history"][:, :2, -1] = 1.0
    extras_np["wave_history"][:, 2:, -1] = 0.0
    env_ids = np.array([0, 1, 2, 3], dtype=np.int64)
    slots = np.array([1, 1, 5, 6], dtype=np.int64)

    def _check(o_np: np.ndarray, e_np: dict[str, np.ndarray]) -> None:
        o_t = torch.from_numpy(o_np)
        e_t = {k: torch.from_numpy(v) for k, v in e_np.items()}
        h_ref, cf_ref = model.encode_with_spatial(o_t, extras=e_t)
        h_got, cf_got = runner.encode_with_spatial(o_np, o_t, e_np, e_t, env_ids, slots)
        assert float((h_got - h_ref).abs().max().item()) < 1e-5
        assert cf_ref is not None and cf_got is not None
        assert float((cf_got - cf_ref).abs().max().item()) < 1e-5

    # Step 1: cold cache -> 0 hits
    _check(obs_np, extras_np)
    assert runner.stats.history_hits == 0
    assert runner.stats.spatial_hits == 0

    # Step 2: only scalar gold/workers change (e.g. TrainWorker click) -> 100% spatial & history hits!
    obs2 = obs_np.copy()
    obs2[:, 0:10] += 0.25
    _check(obs2, extras_np)
    assert runner.stats.history_hits == 4
    assert runner.stats.spatial_hits == 4

    # Step 3: env 0 places a tower (unit_id_grid changes), env 1-3 unchanged -> 3 spatial hits, 4 history hits!
    extras3 = {k: v.copy() for k, v in extras_np.items()}
    extras3["unit_id_grid"][0, 0, 5, 4] = 7
    _check(obs2, extras3)
    assert runner.stats.history_hits == 8
    assert runner.stats.spatial_hits == 7

    # Step 4: explicit cache clear resets everything cleanly
    runner.clear()
    runner.reset_stats()
    _check(obs2, extras3)
    assert runner.stats.history_hits == 0
    assert runner.stats.spatial_hits == 0
