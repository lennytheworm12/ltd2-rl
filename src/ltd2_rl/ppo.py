"""Multi-agent masked factored PPO trainer with PFSP opponent league, Elo tracking, and resume."""

from __future__ import annotations

import contextlib
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any

import ltd2_env_rs
import numpy as np
import torch
import torch.nn.functional as F

from ltd2_rl.action_codec import ActionType
from ltd2_rl.gm_merc import GMMercPrior, compute_gm_merc_kl
from ltd2_rl.gm_placement import GMPlacementPrior, compute_gm_placement_kl
from ltd2_rl.league import (
    DIAMOND_OPPONENT,
    GOLD_OPPONENT,
    HEURISTIC_OPPONENT,
    PLATINUM_OPPONENT,
    OpponentPool,
)
from ltd2_rl.model import (
    V2_EXTRA_KEYS,
    LazyMaskProvider,
    Ltd2ActorCritic,
    PolicyConfig,
    load_checkpoint,
    masks_np_to_torch,
    save_checkpoint,
    slice_v2_extras,
    v2_extras_np_to_torch,
)
from ltd2_rl.rollout_utils import (
    MinibatchPrefetcher,
    compact_carried_traces,
    compute_rollout_fingerprint,
    empty_wave_band_counts,
    wave_band_name,
)


_ENEMY_TARGET_2V2 = {1: 5, 2: 6, 5: 2, 6: 1}
_ENEMY_TARGET_1V1 = {1: 5, 5: 1}


@dataclass
class PPOConfig:
    map_dir: str
    mode: str = "1v1"
    num_envs: int = 8
    rollout_steps: int = 512
    total_updates: int = 10
    minibatch_size: int = 256
    ppo_epochs: int = 4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    wave_based_gae: bool = False
    clip_eps: float = 0.2
    ent_coef: float = 0.01
    ent_coef_end: float | None = None
    sub_ent_weight: float = 0.0
    wave_step_weighting: bool = True
    vf_coef: float = 0.5
    critic_warmup_updates: int = 0
    critic_warmup_lr: float = 3e-4
    bc_kl_coef: float = 0.0
    bc_kl_end: float = 0.0
    bc_kl_decay_updates: int | None = None
    bc_kl_sub_weight: float = 1.0
    drop_truncated: bool = False
    carry_truncated: bool = False
    max_carry_updates: int = 2
    pin_memory: bool = True
    league_diversity_weight: float = 0.0
    temp_start: float = 1.0
    temp_end: float = 1.0
    peer_only_value_loss: bool = True
    eval_vs_init: bool = True
    eval_vs_platinum: bool = True
    lr: float = 3e-4
    lr_end: float | None = None
    max_grad_norm: float = 0.5
    self_play_prob: float = 0.50
    league_prob: float = 0.30
    heuristic_prob: float = 0.20
    gold_prob: float = 0.0
    platinum_prob: float = 0.0
    diamond_prob: float = 0.0
    dynamic_opponents: bool = False
    dynamic_include_gold: bool = True
    heuristic_opponent_prob: float | None = None
    reset_snapshots: list[Any] | None = None
    reset_snapshot_meta: list[tuple[str, int, str]] | None = None
    snapshot_reset_prob: float = 0.0
    max_waves: int = 21
    king_hp_shaping_weight: float = 0.0
    hidden_dim: int = 256
    num_blocks: int = 2
    use_spatial: bool = True
    spatial_channels: int = 48
    arch_version: str = "v1"
    unit_emb_dim: int = 32
    spatial_blocks: int = 4
    value_bins: int = 1
    aux_leak_head: bool = False
    aux_leak_coef: float = 0.0
    use_buff_grid: bool | None = None
    use_live_combat: bool | None = None
    use_wave_history: bool | None = None
    use_spatial_tower_head: bool | None = None
    use_entity_transformer: bool | None = None
    entity_dim: int = 192
    entity_layers: int = 2
    entity_heads: int = 4
    max_entities: int = 96
    league_ckpts: tuple[str, ...] = ()
    base_seed: int = 1000
    device: str = "auto"
    init_ckpt: str | None = None
    out_ckpt: str | None = None
    run_dir: str | None = None
    resume: bool = False
    eval_every: int = 25
    eval_games: int = 16
    snapshot_every: int = 25
    save_latest_every: int = 5
    max_snapshots: int = 12
    active_league_k: int = 1
    log_every: int = 5
    use_amp: bool = False
    num_threads: int | None = None
    async_rollout: bool = False
    async_min_batch: int = 0
    async_max_batch: int = 0
    half_tile: bool = False
    exploiter_target_ckpt: str | None = None
    exploiter_self_play_prob: float = 0.15
    gm_placement_prior: str | None = None
    gm_placement_kl: float = 0.0
    gm_placement_kl_end: float = 0.0
    gm_placement_kl_decay_updates: int | None = None
    gm_merc_prior: str | None = None
    gm_merc_kl: float = 0.0
    gm_merc_kl_end: float = 0.0
    gm_merc_kl_decay_updates: int | None = None
    pre_income_ms: int = 0
    pool_combat_mercs: bool = False
    reset_merc_head: bool = False


def _select_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _bootstrap_value_for_slot(cur_val: float, cur_slot: int, target_slot: int) -> float:
    """Flips zero-sum `V(s)` sign when `target_slot` is on the opposing team from `cur_slot`."""
    return cur_val if (target_slot <= 4) == (cur_slot <= 4) else -cur_val


def _compute_gae_segment(
    steps: list[dict[str, Any]],
    last_value: float,
    last_done: bool,
    gamma: float,
    gae_lambda: float,
    wave_step_weighting: bool = True,
    wave_based_gae: bool = False,
) -> None:
    gae = 0.0
    ret_mc = 0.0
    next_val = 0.0 if last_done else last_value
    use_mc_return = last_done and gamma >= 0.9999
    n_steps = len(steps)
    for t in reversed(range(n_steps)):
        r = steps[t]["reward"]
        v = steps[t]["value"]
        is_last = t == n_steps - 1
        nonterminal = 0.0 if (is_last and last_done) else 1.0
        if wave_based_gae:
            wave_changed = (
                True
                if is_last
                else (int(steps[t].get("wave", 0)) != int(steps[t + 1].get("wave", 0)))
            )
            step_gamma = gamma if wave_changed else 1.0
            step_lambda = gae_lambda if wave_changed else 1.0
        else:
            step_gamma = gamma
            step_lambda = gae_lambda
        delta = r + step_gamma * next_val * nonterminal - v
        gae = delta + step_gamma * step_lambda * nonterminal * gae
        ret_mc = r + step_gamma * ret_mc * nonterminal
        steps[t]["advantage"] = gae
        # Use exact terminal MC returns on completed gamma=1.0 episodes so early-wave critic
        # targets do not decay via lambda^T (e.g. 0.95^150 ~= 0.0005).
        steps[t]["return"] = ret_mc if use_mc_return else (gae + v)
        next_val = v
    if wave_step_weighting:
        wave_counts: dict[int, int] = {}
        for s in steps:
            w = int(s.get("wave", 0))
            wave_counts[w] = wave_counts.get(w, 0) + 1
        for s in steps:
            w = int(s.get("wave", 0))
            s["sample_weight"] = 1.0 / wave_counts[w]
    else:
        for s in steps:
            s["sample_weight"] = 1.0


def _stack_batch(
    samples: list[dict[str, Any]],
    rollout_states: list[dict[str, np.ndarray]],
    mask_keys: tuple[str, ...],
) -> dict[str, np.ndarray]:
    n = len(samples)
    step_idx = np.asarray([s["step_idx"] for s in samples], dtype=np.int64)
    env_idx = np.asarray([s["env_idx"] for s in samples], dtype=np.int64)
    obs_dim = rollout_states[0]["obs"].shape[1]
    obs_out = np.empty((n, obs_dim), dtype=np.float32)
    present_extras = tuple(k for k in V2_EXTRA_KEYS if k in rollout_states[0])
    extra_outs: dict[str, np.ndarray] = {
        k: np.empty((n, *rollout_states[0][k].shape[1:]), dtype=rollout_states[0][k].dtype)
        for k in present_extras
    }
    aux_leak_target = np.zeros((n, 2), dtype=np.float32)
    aux_leak_valid = np.zeros(n, dtype=bool)
    for idx_s, s in enumerate(samples):
        al = s.get("aux_leak")
        if al is not None:
            aux_leak_target[idx_s, 0] = al[0]
            aux_leak_target[idx_s, 1] = al[1]
            aux_leak_valid[idx_s] = True

    out: dict[str, Any] = {
        "obs": obs_out,
        "wave": np.asarray([s["wave"] for s in samples], dtype=np.int64),
        "atype": np.asarray([s["atype"] for s in samples], dtype=np.int64),
        "arg0": np.asarray([s["arg0"] for s in samples], dtype=np.int64),
        "arg1": np.asarray([s["arg1"] for s in samples], dtype=np.int64),
        "log_prob": np.asarray([s["log_prob"] for s in samples], dtype=np.float32),
        "advantage": np.asarray([s["advantage"] for s in samples], dtype=np.float32),
        "return": np.asarray([s["return"] for s in samples], dtype=np.float32),
        "sample_weight": np.asarray([s.get("sample_weight", 1.0) for s in samples], dtype=np.float32),
        "is_peer": np.asarray([s.get("is_peer", True) for s in samples], dtype=bool),
        "aux_leak_target": aux_leak_target,
        "aux_leak_valid": aux_leak_valid,
    }
    for k, arr in extra_outs.items():
        out[k] = arr
    for k in mask_keys:
        sample0 = rollout_states[0][k]
        out[k] = np.empty((n, *sample0.shape[1:]), dtype=sample0.dtype)

    if n > 0:
        # Gather per-step slices once in step order rather than copying obs + 13 masks per transition.
        order = np.argsort(step_idx, kind="stable")
        s_sorted = step_idx[order]
        e_sorted = env_idx[order]
        counts = np.bincount(s_sorted, minlength=len(rollout_states))
        pos = 0
        for t, cnt in enumerate(counts):
            c = int(cnt)
            if c == 0:
                continue
            dst = order[pos : pos + c]
            e = e_sorted[pos : pos + c]
            st = rollout_states[t]
            obs_out[dst] = st["obs"][e]
            for k, arr in extra_outs.items():
                arr[dst] = st[k][e]
            for k in mask_keys:
                out[k][dst] = st[k][e]
            pos += c
    return out


def _sample_env_opponent(
    rng: np.random.Generator,
    pool: OpponentPool,
    p_self: float,
    p_league: float,
    p_heur: float,
    env_idx: int,
    upd: int,
    active_snaps: list[Any] | None = None,
    p_plat: float = 0.0,
    p_gold: float = 0.0,
) -> tuple[str, int, str]:
    """Selects `(match_kind, opp_side, opp_name)` for an env (`opp_side`: +1 East, -1 West)."""
    total = p_self + p_league + p_heur + p_gold + p_plat
    if total <= 0.0:
        return "self_play", 0, "self_play"
    r = rng.random() * total
    opp_side = 1 if ((env_idx + upd) % 2 == 0) else -1
    if r < p_self:
        return "self_play", 0, "self_play"
    if r < p_self + p_league:
        snap = (
            active_snaps[int(rng.integers(len(active_snaps)))]
            if active_snaps
            else pool.sample_league_opponent(rng)
        )
        if snap is not None:
            return "league", opp_side, snap.name
        return "self_play", 0, "self_play"
    if r < p_self + p_league + p_heur:
        return "heuristic", opp_side, HEURISTIC_OPPONENT
    if r < p_self + p_league + p_heur + p_gold:
        return "gold", opp_side, GOLD_OPPONENT
    return "platinum", opp_side, PLATINUM_OPPONENT


def train_ppo(cfg: PPOConfig) -> tuple[Ltd2ActorCritic, list[dict[str, Any]]]:
    """Runs multi-agent self-play PPO with PFSP league snapshots, evals, and resume support."""
    dev = _select_device(cfg.device)
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (cfg.use_amp and dev.type == "cuda")
        else contextlib.nullcontext()
    )
    torch.manual_seed(cfg.base_seed)
    rng = np.random.default_rng(cfg.base_seed)

    run_p = Path(cfg.run_dir) if cfg.run_dir else None
    ckpt_dir = run_p / "checkpoints" if run_p else None
    latest_path = ckpt_dir / "latest.pt" if ckpt_dir else None
    league_path = run_p / "league.json" if run_p else None
    metrics_path = run_p / "metrics.jsonl" if run_p else None

    if run_p:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    start_update = 0
    total_env_steps = 0
    best_eval_wr = -1.0
    best_eval_bc_wr = -1.0
    best_eval_plat_wr = -1.0
    best_eval_target_wr = -1.0
    resumed_opt_state: dict[str, Any] | None = None
    init_extra: dict[str, Any] = {}

    if cfg.resume and latest_path is not None and latest_path.exists():
        model, extra = load_checkpoint(latest_path, device=dev)
        start_update = int(extra.get("update", 0))
        total_env_steps = int(extra.get("total_env_steps", 0))
        best_eval_wr = float(extra.get("best_eval_wr", -1.0))
        best_eval_bc_wr = float(extra.get("best_eval_bc_wr", -1.0))
        best_eval_plat_wr = float(extra.get("best_eval_plat_wr", -1.0))
        best_eval_target_wr = float(extra.get("best_eval_target_wr", -1.0))
        resumed_opt_state = extra.get("optimizer_state")
    elif cfg.init_ckpt:
        model, init_extra = load_checkpoint(cfg.init_ckpt, device=dev)
    else:
        bridge_kwargs = {"half_tile": True} if cfg.half_tile else {}
        bridge = ltd2_env_rs.EnvBridge(cfg.map_dir, **bridge_kwargs)
        is_v2 = cfg.arch_version == "v2"
        pol_cfg = PolicyConfig.from_bridge(
            bridge,
            hidden_dim=cfg.hidden_dim,
            num_blocks=cfg.num_blocks,
            use_spatial=cfg.use_spatial,
            spatial_channels=cfg.spatial_channels,
            arch_version=cfg.arch_version,
            unit_emb_dim=cfg.unit_emb_dim,
            spatial_blocks=cfg.spatial_blocks,
            value_bins=cfg.value_bins,
            aux_leak_head=cfg.aux_leak_head,
            use_buff_grid=is_v2 if cfg.use_buff_grid is None else cfg.use_buff_grid,
            use_live_combat=is_v2 if cfg.use_live_combat is None else cfg.use_live_combat,
            use_wave_history=is_v2 if cfg.use_wave_history is None else cfg.use_wave_history,
            use_spatial_tower_head=(
                is_v2 if cfg.use_spatial_tower_head is None else cfg.use_spatial_tower_head
            ),
            use_entity_transformer=(
                is_v2 if cfg.use_entity_transformer is None else cfg.use_entity_transformer
            ),
            entity_dim=cfg.entity_dim,
            entity_layers=cfg.entity_layers,
            entity_heads=cfg.entity_heads,
            max_entities=cfg.max_entities,
        )
        model = Ltd2ActorCritic(pol_cfg).to(dev)

    if cfg.half_tile and not model.cfg.half_tile:
        raise ValueError(
            "Loaded checkpoint uses 14x9 full-tile grid while --half-tile (27x17) was requested; "
            "run scripts/warmstart_v3.py first to convert the v2+ checkpoint to v3."
        )
    if cfg.reset_merc_head and start_update == 0:
        torch.nn.init.orthogonal_(model.merc_head.weight, gain=0.01)
        torch.nn.init.zeros_(model.merc_head.bias)

    use_half_tile = bool(cfg.half_tile or model.cfg.half_tile)
    env_feature_kwargs: dict[str, Any] = {}
    if use_half_tile:
        env_feature_kwargs["half_tile"] = True
    if cfg.pre_income_ms > 0:
        env_feature_kwargs["pre_income_ms"] = int(cfg.pre_income_ms)
    if cfg.pool_combat_mercs:
        env_feature_kwargs["pool_combat_mercs"] = True

    def _make_adam(lr_val: float) -> torch.optim.Optimizer:
        try:
            return torch.optim.Adam(model.parameters(), lr=lr_val, eps=1e-5, fused=(dev.type == "cuda"))
        except TypeError:
            return torch.optim.Adam(model.parameters(), lr=lr_val, eps=1e-5)

    opt = _make_adam(cfg.lr)
    if resumed_opt_state is not None:
        opt.load_state_dict(resumed_opt_state)

    critic_head_prefixes = ("value_head.", "aux_leak_head.")
    critic_only_params = [
        p for n, p in model.named_parameters() if n.startswith(critic_head_prefixes)
    ]
    actor_trunk_params = [
        p for n, p in model.named_parameters() if not n.startswith(critic_head_prefixes)
    ]
    was_critic_warmup = False

    def _read_ckpt_elo(ckpt_path: str | Path) -> float | None:
        try:
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if isinstance(payload, dict):
                raw_extra = payload.get("extra")
                if isinstance(raw_extra, dict) and raw_extra.get("learner_elo") is not None:
                    return float(raw_extra["learner_elo"])
        except Exception:
            pass
        return None

    permanent_protected: set[str] = set()
    if cfg.resume and league_path is not None and league_path.exists():
        pool = OpponentPool.load(league_path, max_snapshots=cfg.max_snapshots)
    else:
        pool = OpponentPool(max_snapshots=cfg.max_snapshots)
        if init_extra.get("learner_elo") is not None:
            pool.learner_elo = float(init_extra["learner_elo"])
        if cfg.init_ckpt:
            pool.add_snapshot("init_anchor", cfg.init_ckpt, elo=pool.learner_elo)
    for idx_lc, lc_path in enumerate(cfg.league_ckpts):
        sparring_name = f"sparring_{idx_lc}_{Path(lc_path).stem}"
        permanent_protected.add(sparring_name)
        if sparring_name not in pool.entries:
            lc_elo = _read_ckpt_elo(lc_path)
            pool.add_snapshot(sparring_name, lc_path, protected=permanent_protected, elo=lc_elo)

    EXPLOITER_TARGET_NAME = "exploiter_target"
    exploiter_target_model: Ltd2ActorCritic | None = None
    if cfg.exploiter_target_ckpt:
        permanent_protected.add(EXPLOITER_TARGET_NAME)
        if EXPLOITER_TARGET_NAME not in pool.entries:
            tgt_elo = _read_ckpt_elo(cfg.exploiter_target_ckpt)
            pool.add_snapshot(
                EXPLOITER_TARGET_NAME,
                cfg.exploiter_target_ckpt,
                protected=permanent_protected,
                elo=tgt_elo,
            )
        exploiter_target_model = pool.get_model(EXPLOITER_TARGET_NAME, dev)
        if exploiter_target_model.cfg.grid_cells != model.cfg.grid_cells:
            raise ValueError(
                f"Exploiter target grid_cells ({exploiter_target_model.cfg.grid_cells}) != "
                f"learner grid_cells ({model.cfg.grid_cells}); warm-start target to matching grid first."
            )

    gm_prior_table: torch.Tensor | None = None
    if cfg.gm_placement_prior and (cfg.gm_placement_kl > 0.0 or cfg.gm_placement_kl_end > 0.0):
        gm_prior = GMPlacementPrior.load(cfg.gm_placement_prior)
        if gm_prior.grid_cells != model.cfg.grid_cells:
            raise ValueError(
                f"GMPlacementPrior grid_cells ({gm_prior.grid_cells}) != "
                f"model grid_cells ({model.cfg.grid_cells})"
            )
        gm_prior_table = gm_prior.to_torch_table(dev)

    gm_merc_prior_table: torch.Tensor | None = None
    if cfg.gm_merc_prior and (cfg.gm_merc_kl > 0.0 or cfg.gm_merc_kl_end > 0.0):
        gm_merc = GMMercPrior.load(cfg.gm_merc_prior)
        if gm_merc.num_mercs != model.cfg.num_mercs:
            raise ValueError(
                f"GMMercPrior num_mercs ({gm_merc.num_mercs}) != "
                f"model num_mercs ({model.cfg.num_mercs})"
            )
        gm_merc_prior_table = gm_merc.to_torch_table(dev)

    ref_model: Ltd2ActorCritic | None = None
    if cfg.init_ckpt and (cfg.bc_kl_coef > 0.0 or cfg.eval_vs_init):
        ref_model, _ = load_checkpoint(cfg.init_ckpt, device=dev)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    if exploiter_target_model is not None:
        p_self = float(np.clip(cfg.exploiter_self_play_prob, 0.0, 1.0))
        p_league = max(0.0, 1.0 - p_self)
        p_heur = 0.0
        p_gold = 0.0
        p_plat = 0.0
    elif cfg.heuristic_opponent_prob is not None:
        p_heur = float(cfg.heuristic_opponent_prob)
        p_self = max(0.0, 1.0 - p_heur)
        p_league = 0.0
        p_gold = 0.0
        p_plat = 0.0
    elif cfg.dynamic_opponents:
        mix = pool.compute_dynamic_mix(
            heuristic_prob=cfg.heuristic_prob,
            include_gold=cfg.dynamic_include_gold,
        )
        p_self = mix["self_play"]
        p_league = mix["league"]
        p_heur = mix["heuristic"]
        p_gold = mix["gold"]
        p_plat = mix["platinum"]
    else:
        p_self = cfg.self_play_prob
        p_league = cfg.league_prob
        p_heur = cfg.heuristic_prob
        p_gold = cfg.gold_prob
        p_plat = cfg.platinum_prob

    vec: Any = None
    async_vec: Any = None
    state: dict[str, np.ndarray] | None = None
    n_envs = cfg.num_envs

    # Pre-assign fixed symmetric DiamondBot (+10 starting income) slots so Wave-1 resets have
    # zero starting-income lag or mismatch against `env_match[ei]`.
    diamond_env_sides: dict[int, int] = {}
    if (
        cfg.diamond_prob > 0.0
        and exploiter_target_model is None
        and cfg.heuristic_opponent_prob is None
    ):
        n_diam = max(1, min(n_envs, int(round(n_envs * float(cfg.diamond_prob)))))
        start_d = n_envs - n_diam
        for k_d, ei_d in enumerate(range(start_d, n_envs)):
            # opp_side == 1 -> opponent is East (+10 east); opp_side == -1 -> opponent is West (+10 west)
            diamond_env_sides[ei_d] = 1 if (k_d % 2 == 0) else -1

    use_snap_pool = bool(
        cfg.reset_snapshots
        and cfg.reset_snapshot_meta
        and float(cfg.snapshot_reset_prob) > 0.0
    )
    if use_snap_pool:
        assert cfg.reset_snapshots is not None and cfg.reset_snapshot_meta is not None
        if len(cfg.reset_snapshots) != len(cfg.reset_snapshot_meta):
            raise ValueError(
                f"reset_snapshots len ({len(cfg.reset_snapshots)}) != "
                f"reset_snapshot_meta len ({len(cfg.reset_snapshot_meta)})"
            )

    if cfg.async_rollout:
        async_vec = ltd2_env_rs.PyAsyncVecEnv(
            cfg.map_dir,
            mode=cfg.mode,
            num_envs=n_envs,
            base_seed=cfg.base_seed + start_update * n_envs,
            max_waves=cfg.max_waves,
            king_hp_shaping_weight=cfg.king_hp_shaping_weight,
            auto_reset=True,
            num_threads=cfg.num_threads,
            **env_feature_kwargs,
        )
        for ei_d, opp_s in diamond_env_sides.items():
            async_vec.set_env_starting_income(ei_d, 10 if opp_s == -1 else 0, 10 if opp_s == 1 else 0)
        if use_snap_pool:
            async_vec.set_reset_snapshots(cfg.reset_snapshots, float(cfg.snapshot_reset_prob))
        async_vec.reset_all()
        init_snap_idxs = async_vec.env_snapshot_indices()
    else:
        vec = ltd2_env_rs.PyVecEnv(
            cfg.map_dir,
            mode=cfg.mode,
            num_envs=n_envs,
            base_seed=cfg.base_seed + start_update * n_envs,
            max_waves=cfg.max_waves,
            king_hp_shaping_weight=cfg.king_hp_shaping_weight,
            auto_reset=True,
            num_threads=cfg.num_threads,
            **env_feature_kwargs,
        )
        for ei_d, opp_s in diamond_env_sides.items():
            vec.set_env_starting_income(ei_d, 10 if opp_s == -1 else 0, 10 if opp_s == 1 else 0)
        if use_snap_pool:
            vec.set_reset_snapshots(cfg.reset_snapshots, float(cfg.snapshot_reset_prob))
        state = vec.reset_all()
        init_snap_idxs = vec.env_snapshot_indices()
    mask_keys = (
        "action_types",
        "variants",
        "build_fighters",
        "build_cells",
        "upgrade_targets",
        "sell_towers",
        "downgrade_towers",
        "mercs",
        "king_researches",
        "tower_abilities",
        "spells",
        "champion_towers",
        "reroll_modes",
    )

    active_snaps = (
        [pool.entries[EXPLOITER_TARGET_NAME]]
        if exploiter_target_model is not None
        else pool.sample_active_opponents(rng, k=max(1, cfg.active_league_k))
    )

    def _assign_env_match_for(
        ei_idx: int,
        snap_idx_val: int,
        upd_num: int,
        cur_active_snaps: list[Any],
        cur_p_self: float,
        cur_p_league: float,
        cur_p_heur: float,
        cur_p_plat: float,
        cur_p_gold: float,
    ) -> tuple[str, int, str]:
        if use_snap_pool and snap_idx_val >= 0:
            assert cfg.reset_snapshot_meta is not None
            return cfg.reset_snapshot_meta[snap_idx_val]
        if ei_idx in diamond_env_sides:
            return ("diamond", diamond_env_sides[ei_idx], DIAMOND_OPPONENT)
        return _sample_env_opponent(
            rng,
            pool,
            cur_p_self,
            cur_p_league,
            cur_p_heur,
            ei_idx,
            upd_num,
            active_snaps=cur_active_snaps,
            p_plat=cur_p_plat,
            p_gold=cur_p_gold,
        )

    env_match = [
        _assign_env_match_for(
            i,
            int(init_snap_idxs[i]),
            start_update + 1,
            active_snaps,
            p_self,
            p_league,
            p_heur,
            p_plat,
            p_gold,
        )
        for i in range(n_envs)
    ]
    env_is_drill: list[bool] = [int(init_snap_idxs[i]) >= 0 for i in range(n_envs)]

    history: list[dict[str, Any]] = []
    if cfg.resume and metrics_path is not None and metrics_path.exists():
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                history.append(json.loads(line))

    run_start_t = time.perf_counter()
    obs_global_len = int(
        ltd2_env_rs.EnvBridge(cfg.map_dir, half_tile=model.cfg.half_tile).obs_layout()["global_len"]
    )
    carried_pending: list[dict[int, dict[str, Any]]] = [{} for _ in range(n_envs)]
    carried_traces: dict[tuple[int, int], list[dict[str, Any]]] = {}
    carried_state: dict[str, np.ndarray] | None = None
    env_started_wave1: list[bool] = [int(init_snap_idxs[i]) < 0 for i in range(n_envs)]
    if state is not None and "last_completed_waves" in state:
        last_seen_wave = [int(state["last_completed_waves"][i]) for i in range(n_envs)]
    else:
        last_seen_wave = [0 for _ in range(n_envs)]

    for upd in range(start_update + 1, cfg.total_updates + 1):
        upd_t0 = time.perf_counter()
        in_critic_warmup = cfg.critic_warmup_updates > 0 and upd <= cfg.critic_warmup_updates
        if in_critic_warmup and not was_critic_warmup:
            for p in actor_trunk_params:
                p.requires_grad_(False)
            for p in critic_only_params:
                p.requires_grad_(True)
            for pg in opt.param_groups:
                pg["lr"] = cfg.critic_warmup_lr
            was_critic_warmup = True
        elif not in_critic_warmup and was_critic_warmup:
            for p in actor_trunk_params:
                p.requires_grad_(True)
            for p in critic_only_params:
                p.requires_grad_(True)
            # Reset Adam moments so high-LR warmup statistics do not perturb fine-tuning.
            opt = _make_adam(cfg.lr)
            was_critic_warmup = False

        if exploiter_target_model is not None:
            p_self = float(np.clip(cfg.exploiter_self_play_prob, 0.0, 1.0))
            p_league = max(0.0, 1.0 - p_self)
            p_heur = 0.0
            p_gold = 0.0
            p_plat = 0.0
            active_snaps = [pool.entries[EXPLOITER_TARGET_NAME]]
        else:
            if cfg.dynamic_opponents and cfg.heuristic_opponent_prob is None:
                mix = pool.compute_dynamic_mix(
                    heuristic_prob=cfg.heuristic_prob,
                    include_gold=cfg.dynamic_include_gold,
                )
                p_self = mix["self_play"]
                p_league = mix["league"]
                p_heur = mix["heuristic"]
                p_gold = mix["gold"]
                p_plat = mix["platinum"]
            active_snaps = pool.sample_active_opponents(rng, k=max(1, cfg.active_league_k))
        eff_total = max(1, cfg.total_updates - cfg.critic_warmup_updates)
        eff_upd = max(1, upd - cfg.critic_warmup_updates)
        upd_frac = min(1.0, (eff_upd - 1) / max(1, eff_total - 1)) if eff_total > 1 else 0.0
        if in_critic_warmup:
            cur_lr = cfg.critic_warmup_lr
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
        elif cfg.lr_end is not None and eff_total > 1:
            cur_lr = cfg.lr + (cfg.lr_end - cfg.lr) * upd_frac
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
        else:
            cur_lr = float(opt.param_groups[0]["lr"])

        cur_ent_coef = (
            cfg.ent_coef
            if cfg.ent_coef_end is None
            else cfg.ent_coef + (cfg.ent_coef_end - cfg.ent_coef) * upd_frac
        )
        cur_temp = cfg.temp_start + (cfg.temp_end - cfg.temp_start) * upd_frac
        if cfg.bc_kl_decay_updates is not None and cfg.bc_kl_decay_updates > 0:
            if cfg.bc_kl_decay_updates <= 1:
                kl_frac = 1.0
            else:
                kl_frac = min(1.0, (eff_upd - 1) / float(cfg.bc_kl_decay_updates - 1))
            cur_bc_kl = cfg.bc_kl_coef + (cfg.bc_kl_end - cfg.bc_kl_coef) * kl_frac
        else:
            cur_bc_kl = cfg.bc_kl_coef
        if cfg.gm_placement_kl_decay_updates is not None and cfg.gm_placement_kl_decay_updates > 0:
            if cfg.gm_placement_kl_decay_updates <= 1:
                gm_frac = 1.0
            else:
                gm_frac = min(1.0, (eff_upd - 1) / float(cfg.gm_placement_kl_decay_updates - 1))
            cur_gm_kl = cfg.gm_placement_kl + (cfg.gm_placement_kl_end - cfg.gm_placement_kl) * gm_frac
        else:
            cur_gm_kl = cfg.gm_placement_kl
        if cfg.gm_merc_kl_decay_updates is not None and cfg.gm_merc_kl_decay_updates > 0:
            if cfg.gm_merc_kl_decay_updates <= 1:
                gmm_frac = 1.0
            else:
                gmm_frac = min(1.0, (eff_upd - 1) / float(cfg.gm_merc_kl_decay_updates - 1))
            cur_gm_merc_kl = cfg.gm_merc_kl + (cfg.gm_merc_kl_end - cfg.gm_merc_kl) * gmm_frac
        else:
            cur_gm_merc_kl = cfg.gm_merc_kl

        pending: list[dict[int, dict[str, Any]]] = carried_pending
        active_traces: dict[tuple[int, int], list[dict[str, Any]]] = carried_traces
        rollout_states: list[dict[str, np.ndarray]] = (
            [carried_state] if carried_state is not None else []
        )
        carried_pending = [{} for _ in range(n_envs)]
        carried_traces = {}
        carried_state = None

        finished_samples: list[dict[str, Any]] = []
        ep_finished = 0
        ep_complete = 0
        ep_drill = 0
        ep_waves_sum = 0
        collected_samples = 0
        wave_band_collected = empty_wave_band_counts()
        rollout_workers_by_wave: dict[int, list[float]] = {5: [], 10: [], 15: []}
        rollout_overbuild_w10: list[float] = []
        action_counts = np.zeros(len(ActionType), dtype=np.int64)
        enemy_target_map = _ENEMY_TARGET_2V2 if cfg.mode == "2v2" else _ENEMY_TARGET_1V1
        rollout_obs_dtype = torch.bfloat16 if (cfg.use_amp and dev.type == "cuda") else torch.float32

        def _credit_batch_outcomes(
            b_state: dict[str, np.ndarray],
            b_env_ids: np.ndarray,
            b_has_step: np.ndarray | None = None,
        ) -> None:
            nonlocal ep_finished, ep_complete, ep_drill, ep_waves_sum
            rewards_by_slot = b_state["rewards_by_slot"]
            dones = b_state["dones"]
            winners = b_state["winners"]
            term_waves = b_state["terminal_waves"]
            completed_waves = b_state.get("last_completed_waves")
            wave_leaks = b_state.get("last_wave_leaks")

            for pos in range(len(b_env_ids)):
                if b_has_step is not None and not bool(b_has_step[pos]):
                    if completed_waves is not None:
                        last_seen_wave[int(b_env_ids[pos])] = int(completed_waves[pos])
                    continue
                ei = int(b_env_ids[pos])
                for slot, rec in pending[ei].items():
                    rec["reward"] += float(rewards_by_slot[pos, slot])

                if completed_waves is not None and wave_leaks is not None:
                    cw = int(completed_waves[pos])
                    if cw > last_seen_wave[ei]:
                        last_seen_wave[ei] = cw
                        leaks_i = wave_leaks[pos]

                        def _label_rec(r: dict[str, Any]) -> None:
                            if r["aux_leak"] is None and r["wave"] == cw:
                                sl = int(r["slot"])
                                esl = enemy_target_map.get(sl)
                                if esl is not None and leaks_i[sl] >= 0.0 and leaks_i[esl] >= 0.0:
                                    r["aux_leak"] = (float(leaks_i[sl]), float(leaks_i[esl]))

                        for rec in pending[ei].values():
                            _label_rec(rec)
                        for (t_ei, _sl), tr in active_traces.items():
                            if t_ei == ei:
                                for rec in tr:
                                    _label_rec(rec)

                if bool(dones[pos]):
                    last_seen_wave[ei] = 0
                    ep_finished += 1
                    if env_is_drill[ei]:
                        ep_drill += 1
                    elif env_started_wave1[ei]:
                        ep_complete += 1
                    ep_waves_sum += int(term_waves[pos])
                    mkind, opp_side, opp_name = env_match[ei]
                    if mkind in ("heuristic", "gold", "platinum", "diamond", "league"):
                        w = int(winners[pos])
                        learner_west = opp_side == 1
                        if w == 0:
                            score = 0.5
                        elif (w == 1 and learner_west) or (w == -1 and not learner_west):
                            score = 1.0
                        else:
                            score = 0.0
                        pool.record_match(opp_name, score)

                    for slot, rec in pending[ei].items():
                        tr = active_traces.pop((ei, slot), [])
                        tr.append(rec)
                        _compute_gae_segment(
                            tr, 0.0, True, cfg.gamma, cfg.gae_lambda,
                            wave_step_weighting=cfg.wave_step_weighting,
                            wave_based_gae=cfg.wave_based_gae,
                        )
                        finished_samples.extend(tr)
                    pending[ei].clear()
                    for (t_ei, sl) in [k for k in active_traces if k[0] == ei]:
                        tr = active_traces.pop((t_ei, sl))
                        _compute_gae_segment(
                            tr, 0.0, True, cfg.gamma, cfg.gae_lambda,
                            wave_step_weighting=cfg.wave_step_weighting,
                            wave_based_gae=cfg.wave_based_gae,
                        )
                        finished_samples.extend(tr)
                    snap_idx_arr = b_state.get("env_snapshot_idx")
                    new_snap_idx = int(snap_idx_arr[pos]) if snap_idx_arr is not None else -1
                    env_is_drill[ei] = new_snap_idx >= 0
                    env_started_wave1[ei] = new_snap_idx < 0
                    env_match[ei] = _assign_env_match_for(
                        ei,
                        new_snap_idx,
                        upd,
                        active_snaps,
                        p_self,
                        p_league,
                        p_heur,
                        p_plat,
                        p_gold,
                    )

        def _select_batch_actions(
            b_state: dict[str, np.ndarray],
            b_env_ids: np.ndarray,
            is_async: bool,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            nonlocal collected_samples
            obs_np = b_state["obs"]
            slots_np = b_state["current_slots"]
            waves_np = b_state["waves"]
            phases_np = b_state.get("phases")
            b = len(b_env_ids)

            use_heur = np.zeros(b, dtype=bool)
            use_gold = np.zeros(b, dtype=bool)
            use_plat = np.zeros(b, dtype=bool)
            league_indices: dict[str, list[int]] = {}
            is_opp_turn = np.zeros(b, dtype=bool)

            for pos in range(b):
                ei = int(b_env_ids[pos])
                mkind, opp_side, opp_name = env_match[ei]
                if mkind == "self_play":
                    continue
                is_west = int(slots_np[pos]) <= 4
                if (opp_side == 1 and not is_west) or (opp_side == -1 and is_west):
                    is_opp_turn[pos] = True
                    if mkind == "heuristic":
                        use_heur[pos] = True
                    elif mkind == "gold":
                        use_gold[pos] = True
                    elif mkind in ("platinum", "diamond"):
                        use_plat[pos] = True
                    else:
                        league_indices.setdefault(opp_name, []).append(pos)

            at_np = np.zeros(b, dtype=np.uint8)
            a0_np = np.zeros(b, dtype=np.int32)
            a1_np = np.zeros(b, dtype=np.int32)
            lp_np = np.zeros(b, dtype=np.float32)
            val_np = np.zeros(b, dtype=np.float32)

            # Only transfer and run learner inference on learner-controlled turns.
            learner_pos = np.flatnonzero(~is_opp_turn)
            if len(learner_pos) > 0:
                l_obs_t = torch.from_numpy(np.ascontiguousarray(obs_np[learner_pos])).to(
                    device=dev, dtype=rollout_obs_dtype, non_blocking=True
                )
                l_extras_np = {k: b_state[k][learner_pos] for k in V2_EXTRA_KEYS if k in b_state}
                l_extras_t = v2_extras_np_to_torch(l_extras_np, dev)
                l_masks_t = LazyMaskProvider(b_state, learner_pos, dev)
                with torch.inference_mode(), amp_ctx:
                    at_t, a0_t, a1_t, lp_t, _ent_t, val_t = model.act(
                        l_obs_t,
                        l_masks_t,
                        deterministic=False,
                        need_entropy=False,
                        temperature=cur_temp,
                        extras=l_extras_t,
                    )
                act_cpu = torch.stack([at_t, a0_t, a1_t], dim=-1).cpu().numpy()
                meta_cpu = torch.stack([lp_t, val_t], dim=-1).cpu().numpy()
                at_np[learner_pos] = act_cpu[:, 0].astype(np.uint8)
                a0_np[learner_pos] = act_cpu[:, 1].astype(np.int32)
                a1_np[learner_pos] = act_cpu[:, 2].astype(np.int32)
                lp_np[learner_pos] = meta_cpu[:, 0]
                val_np[learner_pos] = meta_cpu[:, 1]

            if use_heur.any():
                if is_async:
                    h_pos = np.flatnonzero(use_heur)
                    h_at, h_a0, h_a1 = async_vec.heuristic_actions_for(b_env_ids[h_pos])
                    at_np[h_pos] = h_at
                    a0_np[h_pos] = h_a0
                    a1_np[h_pos] = h_a1
                else:
                    h_at, h_a0, h_a1 = vec.heuristic_actions()
                    at_np[use_heur] = h_at[use_heur]
                    a0_np[use_heur] = h_a0[use_heur]
                    a1_np[use_heur] = h_a1[use_heur]

            if use_gold.any():
                if is_async:
                    g_pos = np.flatnonzero(use_gold)
                    g_at, g_a0, g_a1 = async_vec.gold_actions_for(b_env_ids[g_pos])
                    at_np[g_pos] = g_at
                    a0_np[g_pos] = g_a0
                    a1_np[g_pos] = g_a1
                else:
                    g_at, g_a0, g_a1 = vec.gold_actions()
                    at_np[use_gold] = g_at[use_gold]
                    a0_np[use_gold] = g_a0[use_gold]
                    a1_np[use_gold] = g_a1[use_gold]

            if use_plat.any():
                if is_async:
                    p_pos = np.flatnonzero(use_plat)
                    p_at, p_a0, p_a1 = async_vec.platinum_actions_for(b_env_ids[p_pos])
                    at_np[p_pos] = p_at
                    a0_np[p_pos] = p_a0
                    a1_np[p_pos] = p_a1
                else:
                    p_at, p_a0, p_a1 = vec.platinum_actions()
                    at_np[use_plat] = p_at[use_plat]
                    a0_np[use_plat] = p_a0[use_plat]
                    a1_np[use_plat] = p_a1[use_plat]

            if league_indices:
                with torch.inference_mode(), amp_ctx:
                    for opp_name, idxs in league_indices.items():
                        opp_model = pool.get_model(opp_name, dev)
                        o_pos_np = np.asarray(idxs, dtype=np.int64)
                        o_obs_t = torch.from_numpy(np.ascontiguousarray(obs_np[o_pos_np])).to(
                            device=dev, dtype=rollout_obs_dtype, non_blocking=True
                        )
                        o_extras_np = {k: b_state[k][o_pos_np] for k in V2_EXTRA_KEYS if k in b_state}
                        o_extras_t = v2_extras_np_to_torch(o_extras_np, dev)
                        o_masks_t = LazyMaskProvider(b_state, o_pos_np, dev)
                        oat, oa0, oa1, _, _, _ = opp_model.act(
                            o_obs_t,
                            o_masks_t,
                            deterministic=False,
                            need_entropy=False,
                            extras=o_extras_t,
                        )
                        oact_cpu = torch.stack([oat, oa0, oa1], dim=-1).cpu().numpy()
                        at_np[o_pos_np] = oact_cpu[:, 0].astype(np.uint8)
                        a0_np[o_pos_np] = oact_cpu[:, 1].astype(np.int32)
                        a1_np[o_pos_np] = oact_cpu[:, 2].astype(np.int32)

            if len(learner_pos) > 0:
                step_idx = len(rollout_states)
                # Store only learner-controlled rows and only tensors needed by _stack_batch (~45% less RAM).
                stored_step: dict[str, np.ndarray] = {"obs": obs_np[learner_pos]}
                for k in V2_EXTRA_KEYS:
                    if k in b_state:
                        stored_step[k] = b_state[k][learner_pos]
                for k in mask_keys:
                    stored_step[k] = b_state[k][learner_pos]
                rollout_states.append(stored_step)
                for l_row, pos_val in enumerate(learner_pos):
                    pos = int(pos_val)
                    ei = int(b_env_ids[pos])
                    chosen_at = int(at_np[pos])
                    action_counts[chosen_at] += 1
                    w_cur = int(waves_np[pos])
                    collected_samples += 1
                    wave_band_collected[wave_band_name(w_cur)] += 1
                    if (
                        phases_np is not None
                        and int(phases_np[pos]) == 0
                        and chosen_at == int(ActionType.PASS)
                        and w_cur in rollout_workers_by_wave
                    ):
                        rollout_workers_by_wave[w_cur].append(
                            float(obs_np[pos, obs_global_len + 3]) * 50.0
                        )
                        if w_cur == 10:
                            rollout_overbuild_w10.append(
                                (float(obs_np[pos, obs_global_len + 5]) * 5000.0) / 1075.0
                            )
                    slot = int(slots_np[pos])
                    prev = pending[ei].pop(slot, None)
                    if prev is not None:
                        tr = active_traces.setdefault((ei, slot), [])
                        tr.append(prev)
                    pending[ei][slot] = {
                        "step_idx": step_idx,
                        "env_idx": l_row,
                        "slot": slot,
                        "wave": w_cur,
                        "atype": chosen_at,
                        "arg0": int(a0_np[pos]),
                        "arg1": int(a1_np[pos]),
                        "log_prob": float(lp_np[pos]),
                        "value": float(val_np[pos]),
                        "reward": 0.0,
                        "is_peer": env_match[ei][0] in ("self_play", "league"),
                        "aux_leak": None,
                        "carry_age": 0,
                    }
            return at_np, a0_np, a1_np

        model.eval()
        rollout_steps_collected = 0
        dropped_samples = 0
        carried_samples = 0
        should_defer_truncated = (cfg.drop_truncated or cfg.carry_truncated)

        def _bootstrap_unfinished(
            val_by_env_map: dict[int, tuple[float, int]],
        ) -> None:
            for ei in range(n_envs):
                c_val, c_slot = val_by_env_map[ei]
                had_any = False
                for slot, rec in pending[ei].items():
                    had_any = True
                    tr = active_traces.pop((ei, slot), [])
                    tr.append(rec)
                    boot_val = _bootstrap_value_for_slot(c_val, c_slot, int(slot))
                    _compute_gae_segment(
                        tr, boot_val, False, cfg.gamma, cfg.gae_lambda,
                        wave_step_weighting=cfg.wave_step_weighting,
                        wave_based_gae=cfg.wave_based_gae,
                    )
                    finished_samples.extend(tr)
                pending[ei].clear()
                for (t_ei, sl) in [k for k in active_traces if k[0] == ei]:
                    had_any = True
                    tr = active_traces.pop((t_ei, sl))
                    boot_val = _bootstrap_value_for_slot(c_val, c_slot, int(sl))
                    _compute_gae_segment(
                        tr, boot_val, False, cfg.gamma, cfg.gae_lambda,
                        wave_step_weighting=cfg.wave_step_weighting,
                        wave_based_gae=cfg.wave_based_gae,
                    )
                    finished_samples.extend(tr)
                if had_any:
                    env_started_wave1[ei] = False

        if cfg.async_rollout:
            target_steps = cfg.rollout_steps * n_envs
            min_b = (
                cfg.async_min_batch
                if cfg.async_min_batch > 0
                else max(1, min(128, max(1, n_envs // 2)))
            )
            max_b = (
                cfg.async_max_batch
                if cfg.async_max_batch > 0
                else max(min_b, min(160, max(1, (n_envs * 5) // 8)))
            )
            while rollout_steps_collected < target_steps:
                batch = async_vec.recv_ready(min_batch=min_b, max_batch=max_b)
                b_ids = batch["env_ids"]
                _credit_batch_outcomes(batch, b_ids, batch["has_step"])
                at_np, a0_np, a1_np = _select_batch_actions(batch, b_ids, is_async=True)
                async_vec.submit_actions(b_ids, at_np, a0_np, a1_np)
                b_len = len(b_ids)
                rollout_steps_collected += b_len
                total_env_steps += b_len

            drained = async_vec.drain_ready()
            d_ids = drained["env_ids"]
            assert len(d_ids) == n_envs, f"async drain expected {n_envs} envs, got {len(d_ids)}"
            _credit_batch_outcomes(drained, d_ids, drained["has_step"])

            if not (should_defer_truncated and len(finished_samples) > 0):
                with torch.inference_mode(), amp_ctx:
                    cur_vals = (
                        model.value(
                            torch.as_tensor(drained["obs"], device=dev, dtype=torch.float32),
                            extras=v2_extras_np_to_torch(drained, dev),
                        )
                        .float()
                        .cpu()
                        .numpy()
                    )
                cur_slots = drained["current_slots"]
                val_by_env = {
                    int(d_ids[pos]): (float(cur_vals[pos]), int(cur_slots[pos]))
                    for pos in range(len(d_ids))
                }
                _bootstrap_unfinished(val_by_env)
            async_vec.requeue_ready(d_ids)
        else:
            all_env_ids = np.arange(n_envs, dtype=np.int64)
            assert state is not None
            for _step in range(cfg.rollout_steps):
                at_np, a0_np, a1_np = _select_batch_actions(state, all_env_ids, is_async=False)
                next_state = vec.step_all(at_np, a0_np, a1_np)
                rollout_steps_collected += n_envs
                total_env_steps += n_envs
                _credit_batch_outcomes(next_state, all_env_ids, None)
                state = next_state

            if not (should_defer_truncated and len(finished_samples) > 0):
                with torch.inference_mode(), amp_ctx:
                    cur_vals = (
                        model.value(
                            torch.as_tensor(state["obs"], device=dev, dtype=torch.float32),
                            extras=v2_extras_np_to_torch(state, dev),
                        )
                        .float()
                        .cpu()
                        .numpy()
                    )
                cur_slots = state["current_slots"]
                val_by_env = {i: (float(cur_vals[i]), int(cur_slots[i])) for i in range(n_envs)}
                _bootstrap_unfinished(val_by_env)

        batch_np = _stack_batch(finished_samples, rollout_states, mask_keys)
        if should_defer_truncated and len(finished_samples) > 0:
            if cfg.carry_truncated:
                (
                    carried_state,
                    carried_samples,
                    dropped_samples,
                    _drop_bands,
                    dropped_envs,
                ) = compact_carried_traces(
                    pending,
                    active_traces,
                    rollout_states,
                    mask_keys,
                    max_carry_updates=cfg.max_carry_updates,
                )
                carried_pending = pending
                carried_traces = active_traces
                for ei in dropped_envs:
                    env_started_wave1[ei] = False
            else:
                for ei in range(n_envs):
                    had_dropped = False
                    if pending[ei]:
                        dropped_samples += len(pending[ei])
                        had_dropped = True
                    for (t_ei, _sl), tr in active_traces.items():
                        if t_ei == ei and tr:
                            dropped_samples += len(tr)
                            had_dropped = True
                    if had_dropped:
                        env_started_wave1[ei] = False
        rollout_states.clear()
        rollout_secs = max(1e-6, time.perf_counter() - upd_t0)

        wave_band_used = empty_wave_band_counts()
        for w_val in batch_np["wave"].tolist():
            wave_band_used[wave_band_name(int(w_val))] += 1
        n_samples = len(finished_samples)
        sw = batch_np["sample_weight"]
        if n_samples > 0:
            sw = sw / max(1e-8, float(sw.mean()))
        adv = batch_np["advantage"]
        if n_samples > 1:
            if cfg.wave_step_weighting:
                w_sum = max(1e-8, float(sw.sum()))
                adv_mean = float((adv * sw).sum() / w_sum)
                adv_std = float(np.sqrt(((adv - adv_mean) ** 2 * sw).sum() / w_sum))
                adv = (adv - adv_mean) / (adv_std + 1e-8)
            else:
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # Keep heavy rollout tensors (obs, v2 extras, 13 masks) in CPU RAM and stream only each
        # minibatch to GPU so VRAM stays <1 GB instead of spilling 6+ GB into WDDM shared memory.
        present_extras = tuple(k for k in V2_EXTRA_KEYS if k in batch_np)

        def _slice_heavy_to_dev(
            rows_idx: Any,
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
            mb_obs = torch.from_numpy(np.ascontiguousarray(batch_np["obs"][rows_idx])).to(
                device=dev, non_blocking=True
            )
            mb_ex = v2_extras_np_to_torch({k: batch_np[k][rows_idx] for k in present_extras}, dev)
            mb_mk = {
                k: torch.from_numpy(np.ascontiguousarray(batch_np[k][rows_idx])).to(
                    device=dev, dtype=torch.bool, non_blocking=True
                )
                for k in mask_keys
            }
            return mb_obs, mb_ex, mb_mk

        wave_b = torch.from_numpy(batch_np["wave"]).to(dev)
        at_b = torch.from_numpy(batch_np["atype"]).to(dev)
        a0_b = torch.from_numpy(batch_np["arg0"]).to(dev)
        a1_b = torch.from_numpy(batch_np["arg1"]).to(dev)
        old_lp_b = torch.from_numpy(batch_np["log_prob"]).to(dev)
        adv_b = torch.from_numpy(adv).to(dev)
        ret_b = torch.from_numpy(batch_np["return"]).to(dev)
        w_b = torch.from_numpy(sw).to(dev)
        peer_b = torch.from_numpy(batch_np["is_peer"]).to(dev)
        aux_tgt_b = torch.from_numpy(batch_np["aux_leak_target"]).to(dev)
        aux_val_b = torch.from_numpy(batch_np["aux_leak_valid"]).to(dev)

        # Precompute frozen ref_model action-type + sub-action log-probs once per update.
        ref_lp_b: torch.Tensor | None = None
        ref_has_v_b: torch.Tensor | None = None
        ref_sub_lp_b: torch.Tensor | None = None
        if ref_model is not None and cur_bc_kl > 0.0 and n_samples > 0 and not in_critic_warmup:
            ref_lp_chunks: list[torch.Tensor] = []
            ref_hv_chunks: list[torch.Tensor] = []
            ref_sub_chunks: list[torch.Tensor] = []
            ref_chunk = 512
            with torch.no_grad(), amp_ctx:
                for rs in range(0, n_samples, ref_chunk):
                    re = min(n_samples, rs + ref_chunk)
                    r_obs, r_extras, r_masks = _slice_heavy_to_dev(slice(rs, re))
                    r_lp, r_hv, r_sub = ref_model.ref_action_log_probs(
                        r_obs,
                        r_masks,
                        at_b[rs:re],
                        a0_b[rs:re],
                        a1_b[rs:re],
                        temperature=cur_temp,
                        extras=r_extras,
                    )
                    ref_lp_chunks.append(r_lp)
                    ref_hv_chunks.append(r_hv)
                    ref_sub_chunks.append(r_sub)
            ref_lp_b = torch.cat(ref_lp_chunks, dim=0)
            ref_has_v_b = torch.cat(ref_hv_chunks, dim=0)
            ref_sub_lp_b = torch.cat(ref_sub_chunks, dim=0)

        train_t0 = time.perf_counter()
        model.train()
        pg_sum = 0.0
        vf_sum = 0.0
        aux_sum = 0.0
        n_aux = 0
        ent_sum = 0.0
        kl_sum = 0.0
        n_kl = 0
        gm_kl_sum = 0.0
        n_gm_kl = 0
        gm_merc_kl_sum = 0.0
        n_gm_merc_kl = 0
        n_mb = 0
        mb_size = min(cfg.minibatch_size, n_samples)

        prefetcher = MinibatchPrefetcher(
            batch_np,
            present_extras,
            mask_keys,
            dev,
            max_batch_size=max(1, mb_size),
            pin_memory=cfg.pin_memory,
        )

        for ep_idx in range(cfg.ppo_epochs):
            perm_cpu = torch.randperm(n_samples)
            for mb_idx, idx, mb_obs, mb_extras, mb_masks in prefetcher.iter_minibatches(
                perm_cpu, mb_size
            ):
                with amp_ctx:
                    new_lp, ent, _val, v_raw, aux_leak, at_logits = model.evaluate_actions_rich(
                        mb_obs,
                        mb_masks,
                        at_b[idx],
                        a0_b[idx],
                        a1_b[idx],
                        temperature=cur_temp,
                        extras=mb_extras,
                        sub_ent_weight=cfg.sub_ent_weight,
                    )
                    w_mb = w_b[idx]
                    w_norm = w_mb / w_mb.sum().clamp_min(1e-8)
                    ratio = (new_lp - old_lp_b[idx]).exp()
                    surr1 = ratio * adv_b[idx]
                    surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_b[idx]
                    pg_loss = -(torch.min(surr1, surr2) * w_norm).sum()
                    if cfg.peer_only_value_loss:
                        peer_m = peer_b[idx]
                        if bool(peer_m.any()):
                            vf_loss = model.compute_value_loss(
                                v_raw[peer_m], ret_b[idx][peer_m], weights=w_mb[peer_m]
                            )
                        else:
                            vf_loss = model.compute_value_loss(v_raw, ret_b[idx], weights=w_mb)
                    else:
                        vf_loss = model.compute_value_loss(v_raw, ret_b[idx], weights=w_mb)
                    ent_loss = (ent * w_norm).sum()

                    if in_critic_warmup:
                        loss = vf_loss
                    else:
                        loss = pg_loss + cfg.vf_coef * vf_loss - cur_ent_coef * ent_loss
                    if cfg.aux_leak_coef > 0.0 and aux_leak is not None:
                        am = aux_val_b[idx]
                        if bool(am.any()):
                            aux_loss = F.binary_cross_entropy_with_logits(
                                aux_leak[am], aux_tgt_b[idx][am].clamp(0.0, 1.0)
                            )
                            loss = loss + cfg.aux_leak_coef * aux_loss
                            aux_sum += float(aux_loss.item())
                            n_aux += 1
                    if (
                        not in_critic_warmup
                        and ref_lp_b is not None
                        and ref_has_v_b is not None
                        and ref_sub_lp_b is not None
                        and cur_bc_kl > 0.0
                    ):
                        kl = Ltd2ActorCritic.kl_full_action_from_eval(
                            at_logits,
                            new_lp,
                            at_b[idx],
                            ref_lp_b[idx],
                            ref_sub_lp_b[idx],
                            mb_masks["action_types"],
                            ref_has_v_b[idx],
                            temperature=cur_temp,
                            sub_kl_weight=cfg.bc_kl_sub_weight,
                        )
                        loss = loss + cur_bc_kl * kl
                        kl_sum += float(kl.item())
                        n_kl += 1
                    elif not in_critic_warmup and ref_model is not None and ep_idx == 0 and mb_idx == 0:
                        with torch.no_grad():
                            ref_lp_mb, ref_hv_mb = ref_model.action_type_log_probs(
                                mb_obs, mb_masks, extras=mb_extras
                            )
                            kl_sum += float(
                                Ltd2ActorCritic.kl_action_type_from_logits(
                                    at_logits.detach(), ref_lp_mb, mb_masks["action_types"], ref_hv_mb
                                ).item()
                            )
                            n_kl += 1
                    if not in_critic_warmup and gm_prior_table is not None and cur_gm_kl > 0.0:
                        m_bld = at_b[idx] == int(ActionType.BUILD)
                        if bool(m_bld.any()):
                            bld_extras = (
                                {k: v[m_bld] for k, v in mb_extras.items()}
                                if mb_extras is not None
                                else None
                            )
                            h_bld, cf_bld = model.encode_with_spatial(
                                mb_obs[m_bld], extras=bld_extras
                            )
                            f_bld = a0_b[idx][m_bld].clamp(0, model.cfg.num_fighters - 1)
                            h_cell = h_bld + model.fighter_emb(f_bld)
                            cell_logits = model._build_cell_logits(h_cell, cf_bld)
                            gm_kl = compute_gm_placement_kl(
                                cell_logits,
                                mb_masks["build_cells"][m_bld],
                                f_bld,
                                wave_b[idx][m_bld],
                                gm_prior_table,
                                temperature=cur_temp,
                            )
                            loss = loss + cur_gm_kl * gm_kl
                            gm_kl_sum += float(gm_kl.item())
                            n_gm_kl += 1
                    if not in_critic_warmup and gm_merc_prior_table is not None and cur_gm_merc_kl > 0.0:
                        m_merc = at_b[idx] == int(ActionType.HIRE_MERC)
                        if bool(m_merc.any()):
                            merc_extras = (
                                {k: v[m_merc] for k, v in mb_extras.items()}
                                if mb_extras is not None
                                else None
                            )
                            h_merc = model.encode(mb_obs[m_merc], extras=merc_extras)
                            merc_logits = model.merc_head(h_merc)
                            gm_mkl = compute_gm_merc_kl(
                                merc_logits,
                                mb_masks["mercs"][m_merc],
                                wave_b[idx][m_merc],
                                gm_merc_prior_table,
                                temperature=cur_temp,
                            )
                            loss = loss + cur_gm_merc_kl * gm_mkl
                            gm_merc_kl_sum += float(gm_mkl.item())
                            n_gm_merc_kl += 1

                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite PPO loss at update {upd}: {loss.item()}")

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                opt.step()

                pg_sum += float(pg_loss.item())
                vf_sum += float(vf_loss.item())
                ent_sum += float(ent_loss.item())
                n_mb += 1

        del prefetcher
        del batch_np
        train_secs = max(1e-6, time.perf_counter() - train_t0)

        upd_elapsed = max(1e-6, time.perf_counter() - upd_t0)
        mean_wave_val = float(ep_waves_sum / max(1, ep_finished))
        rollout_fp = compute_rollout_fingerprint(
            action_counts,
            mean_wave=mean_wave_val,
            workers_by_wave=rollout_workers_by_wave,
            overbuild_w10=rollout_overbuild_w10,
        )
        tot_act = max(1, int(action_counts.sum()))
        act_dist = {
            "pass": float(action_counts[ActionType.PASS] / tot_act),
            "build": float(action_counts[ActionType.BUILD] / tot_act),
            "upgrade": float(action_counts[ActionType.UPGRADE] / tot_act),
            "worker": float(action_counts[ActionType.TRAIN_WORKER] / tot_act),
            "merc": float(action_counts[ActionType.HIRE_MERC] / tot_act),
            "king": float(action_counts[ActionType.RESEARCH_KING] / tot_act),
        }

        eval_wr: float | None = None
        eval_bc_wr: float | None = None
        eval_plat_wr: float | None = None
        eval_target_wr: float | None = None
        if cfg.eval_every > 0 and (upd % cfg.eval_every == 0 or upd == cfg.total_updates):
            ev_res = evaluate_vs_heuristic(
                model=model,
                map_dir=cfg.map_dir,
                mode=cfg.mode,
                games=cfg.eval_games,
                device=str(dev),
                max_waves=cfg.max_waves,
                use_amp=cfg.use_amp,
                num_threads=cfg.num_threads,
                pre_income_ms=cfg.pre_income_ms,
                pool_combat_mercs=cfg.pool_combat_mercs,
            )
            eval_wr = float(ev_res["win_rate"])
            pool.record_match(HEURISTIC_OPPONENT, eval_wr, k_factor=24.0)
            if ckpt_dir is not None and eval_wr >= best_eval_wr:
                best_eval_wr = eval_wr
                save_checkpoint(
                    ckpt_dir / "best.pt",
                    model,
                    extra={
                        "mode": cfg.mode,
                        "update": upd,
                        "total_env_steps": total_env_steps,
                        "best_eval_wr": best_eval_wr,
                        "best_eval_bc_wr": best_eval_bc_wr,
                        "best_eval_plat_wr": best_eval_plat_wr,
                        "learner_elo": pool.learner_elo,
                    },
                )
            if cfg.eval_vs_platinum:
                pl_res = evaluate_vs_platinum(
                    model=model,
                    map_dir=cfg.map_dir,
                    mode=cfg.mode,
                    games=cfg.eval_games,
                    device=str(dev),
                    max_waves=cfg.max_waves,
                    use_amp=cfg.use_amp,
                    num_threads=cfg.num_threads,
                    pre_income_ms=cfg.pre_income_ms,
                    pool_combat_mercs=cfg.pool_combat_mercs,
                )
                eval_plat_wr = float(pl_res["win_rate"])
                pool.record_match(PLATINUM_OPPONENT, eval_plat_wr, k_factor=24.0)
                if ckpt_dir is not None and eval_plat_wr >= best_eval_plat_wr:
                    best_eval_plat_wr = eval_plat_wr
                    save_checkpoint(
                        ckpt_dir / "best_vs_platinum.pt",
                        model,
                        extra={
                            "mode": cfg.mode,
                            "update": upd,
                            "total_env_steps": total_env_steps,
                            "best_eval_wr": best_eval_wr,
                            "best_eval_bc_wr": best_eval_bc_wr,
                            "best_eval_plat_wr": best_eval_plat_wr,
                            "learner_elo": pool.learner_elo,
                        },
                    )
            if cfg.eval_vs_init and ref_model is not None:
                bc_res = evaluate_vs_model(
                    model=model,
                    opponent_model=ref_model,
                    map_dir=cfg.map_dir,
                    mode=cfg.mode,
                    games=cfg.eval_games,
                    device=str(dev),
                    max_waves=cfg.max_waves,
                    use_amp=cfg.use_amp,
                    num_threads=cfg.num_threads,
                    pre_income_ms=cfg.pre_income_ms,
                    pool_combat_mercs=cfg.pool_combat_mercs,
                )
                eval_bc_wr = float(bc_res["win_rate"])
                if ckpt_dir is not None and eval_bc_wr >= best_eval_bc_wr:
                    best_eval_bc_wr = eval_bc_wr
                    save_checkpoint(
                        ckpt_dir / "best_vs_init.pt",
                        model,
                        extra={
                            "mode": cfg.mode,
                            "update": upd,
                            "total_env_steps": total_env_steps,
                            "best_eval_wr": best_eval_wr,
                            "best_eval_bc_wr": best_eval_bc_wr,
                            "best_eval_plat_wr": best_eval_plat_wr,
                            "best_eval_target_wr": best_eval_target_wr,
                            "learner_elo": pool.learner_elo,
                        },
                    )
            if exploiter_target_model is not None:
                tgt_res = evaluate_vs_model(
                    model=model,
                    opponent_model=exploiter_target_model,
                    map_dir=cfg.map_dir,
                    mode=cfg.mode,
                    games=cfg.eval_games,
                    device=str(dev),
                    max_waves=cfg.max_waves,
                    base_seed=6500,
                    use_amp=cfg.use_amp,
                    num_threads=cfg.num_threads,
                    pre_income_ms=cfg.pre_income_ms,
                    pool_combat_mercs=cfg.pool_combat_mercs,
                )
                eval_target_wr = float(tgt_res["win_rate"])
                if ckpt_dir is not None and eval_target_wr >= best_eval_target_wr:
                    best_eval_target_wr = eval_target_wr
                    save_checkpoint(
                        ckpt_dir / "best_vs_target.pt",
                        model,
                        extra={
                            "mode": cfg.mode,
                            "update": upd,
                            "total_env_steps": total_env_steps,
                            "best_eval_wr": best_eval_wr,
                            "best_eval_bc_wr": best_eval_bc_wr,
                            "best_eval_plat_wr": best_eval_plat_wr,
                            "best_eval_target_wr": best_eval_target_wr,
                            "learner_elo": pool.learner_elo,
                            "exploiter_target_ckpt": cfg.exploiter_target_ckpt,
                        },
                    )
            model.train()

        did_snapshot = (
            ckpt_dir is not None
            and cfg.snapshot_every > 0
            and (upd % cfg.snapshot_every == 0 or upd == cfg.total_updates)
        )
        if did_snapshot:
            snap_name = f"snap_upd_{upd:05d}"
            snap_path = ckpt_dir / f"{snap_name}.pt"
            save_checkpoint(
                snap_path,
                model,
                extra={"mode": cfg.mode, "update": upd, "learner_elo": pool.learner_elo},
            )
            inflight = {m[2] for m in env_match if m[0] == "league"} | permanent_protected
            pool.add_snapshot(
                snap_name,
                snap_path,
                protected=inflight,
                fingerprint=rollout_fp,
                diversity_weight=cfg.league_diversity_weight,
            )
            for i in range(n_envs):
                mkind, _oside, oname = env_match[i]
                if mkind == "league" and oname not in pool.entries:
                    env_match[i] = _sample_env_opponent(
                        rng,
                        pool,
                        p_self,
                        p_league,
                        p_heur,
                        i,
                        upd,
                        active_snaps=active_snaps,
                        p_plat=p_plat,
                        p_gold=p_gold,
                    )

        if ckpt_dir is not None and (
            did_snapshot
            or (cfg.save_latest_every > 0 and upd % cfg.save_latest_every == 0)
            or upd == cfg.total_updates
        ):
            save_checkpoint(
                latest_path,
                model,
                extra={
                    "mode": cfg.mode,
                    "update": upd,
                    "total_env_steps": total_env_steps,
                    "best_eval_wr": best_eval_wr,
                    "best_eval_bc_wr": best_eval_bc_wr,
                    "best_eval_plat_wr": best_eval_plat_wr,
                    "best_eval_target_wr": best_eval_target_wr,
                    "learner_elo": pool.learner_elo,
                    "optimizer_state": opt.state_dict(),
                },
            )
            if league_path is not None:
                pool.save(league_path)

        rec: dict[str, Any] = {
            "update": upd,
            "total_env_steps": total_env_steps,
            "samples": n_samples,
            "collected_samples": collected_samples,
            "dropped_samples": dropped_samples,
            "carried_samples": carried_samples,
            "retention_rate": float(n_samples / max(1, collected_samples)),
            "episodes": ep_finished,
            "complete_episodes": ep_complete,
            "drill_episodes": ep_drill,
            "complete_ep_frac": float(ep_complete / max(1, ep_finished)),
            "wave_band_collected": wave_band_collected,
            "wave_band_used": wave_band_used,
            "rollout_secs": float(rollout_secs),
            "train_secs": float(train_secs),
            "fingerprint": rollout_fp,
            "mean_wave": mean_wave_val,
            "pg_loss": pg_sum / max(1, n_mb),
            "vf_loss": vf_sum / max(1, n_mb),
            "aux_leak_loss": aux_sum / max(1, n_aux) if n_aux > 0 else 0.0,
            "entropy": ent_sum / max(1, n_mb),
            "bc_kl": kl_sum / max(1, n_kl),
            "cur_bc_kl": float(cur_bc_kl),
            "gm_kl": gm_kl_sum / max(1, n_gm_kl) if n_gm_kl > 0 else 0.0,
            "cur_gm_kl": float(cur_gm_kl),
            "gm_merc_kl": gm_merc_kl_sum / max(1, n_gm_merc_kl) if n_gm_merc_kl > 0 else 0.0,
            "cur_gm_merc_kl": float(cur_gm_merc_kl),
            "cur_ent_coef": float(cur_ent_coef),
            "cur_temp": float(cur_temp),
            "lr": cur_lr,
            "learner_elo": float(pool.learner_elo),
            "gold_ema_wr": float(pool.entries[GOLD_OPPONENT].ema_win_rate),
            "plat_ema_wr": float(pool.entries[PLATINUM_OPPONENT].ema_win_rate),
            "diamond_ema_wr": float(pool.entries[DIAMOND_OPPONENT].ema_win_rate),
            "target_ema_wr": (
                float(pool.entries[EXPLOITER_TARGET_NAME].ema_win_rate)
                if EXPLOITER_TARGET_NAME in pool.entries
                else None
            ),
            "opp_mix": {
                "self_play": float(p_self),
                "gold": float(p_gold),
                "platinum": float(p_plat),
                "league": float(p_league),
                "heuristic": float(p_heur),
            },
            "eval_wr": eval_wr,
            "eval_plat_wr": eval_plat_wr,
            "eval_bc_wr": eval_bc_wr,
            "eval_target_wr": eval_target_wr,
            "best_eval_wr": float(best_eval_wr),
            "best_eval_plat_wr": float(best_eval_plat_wr),
            "best_eval_bc_wr": float(best_eval_bc_wr),
            "best_eval_target_wr": float(best_eval_target_wr),
            "steps_per_sec": float(rollout_steps_collected / upd_elapsed),
            "elapsed_total_secs": float(time.perf_counter() - run_start_t),
            "action_dist": act_dist,
        }
        history.append(rec)
        if metrics_path is not None:
            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

        if (cfg.log_every > 0 and upd % cfg.log_every == 0) or eval_wr is not None or upd == cfg.total_updates:
            eval_s = f" eval_wr={eval_wr:.3f}" if eval_wr is not None else ""
            eval_pl_s = f" eval_plat={eval_plat_wr:.3f}" if eval_plat_wr is not None else ""
            eval_bc_s = f" eval_bc={eval_bc_wr:.3f}" if eval_bc_wr is not None else ""
            eval_tgt_s = f" eval_tgt={eval_target_wr:.3f}" if eval_target_wr is not None else ""
            gm_s = f" gm_kl={rec['gm_kl']:.3f}" if n_gm_kl > 0 else ""
            gmm_s = f" gmm_kl={rec['gm_merc_kl']:.3f}" if n_gm_merc_kl > 0 else ""
            if exploiter_target_model is not None:
                dyn_s = f" tgt={rec['target_ema_wr']:.2f}(sp={p_self:.2f})"
            elif cfg.dynamic_opponents:
                if cfg.dynamic_include_gold:
                    dyn_s = f" gold={rec['gold_ema_wr']:.2f}(p={p_gold:.2f}) plat_p={p_plat:.2f}"
                else:
                    dyn_s = f" plat={rec['plat_ema_wr']:.2f}(p={p_plat:.2f}) sp={p_self:.2f}"
            else:
                dyn_s = ""
            warm_s = " [critic-warmup]" if in_critic_warmup else ""
            print(
                f"[ppo {cfg.mode}] upd={upd}/{cfg.total_updates} steps={total_env_steps} "
                f"wave={rec['mean_wave']:.2f} vf={rec['vf_loss']:.4f} ent={rec['entropy']:.3f} "
                f"kl={rec['bc_kl']:.3f}{gm_s}{gmm_s} elo={rec['learner_elo']:.1f} "
                f"sps={rec['steps_per_sec']:.0f}{dyn_s}{warm_s}{eval_s}{eval_pl_s}{eval_bc_s}{eval_tgt_s}",
                flush=True,
            )

    if cfg.out_ckpt:
        save_checkpoint(
            cfg.out_ckpt,
            model,
            extra={
                "mode": cfg.mode,
                "update": cfg.total_updates,
                "total_env_steps": total_env_steps,
                "best_eval_wr": best_eval_wr,
                "learner_elo": pool.learner_elo,
                "config_ppo": asdict(cfg),
            },
        )
    return model, history


@torch.no_grad()
def evaluate_vs_heuristic(
    model: Ltd2ActorCritic,
    map_dir: str,
    mode: str = "1v1",
    games: int = 8,
    device: str = "auto",
    max_waves: int = 21,
    base_seed: int = 5000,
    deterministic: bool = True,
    use_amp: bool = False,
    num_threads: int | None = None,
    pre_income_ms: int = 0,
    pool_combat_mercs: bool = False,
) -> dict[str, Any]:
    """Evaluates `model` against Rust `HeuristicBot` equally from West and East sides."""
    dev = _select_device(device)
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (use_amp and dev.type == "cuda")
        else contextlib.nullcontext()
    )
    model = model.to(dev).eval()
    ht_kw: dict[str, Any] = {}
    if model.cfg.half_tile:
        ht_kw["half_tile"] = True
    if pre_income_ms > 0:
        ht_kw["pre_income_ms"] = int(pre_income_ms)
    if pool_combat_mercs:
        ht_kw["pool_combat_mercs"] = True
    vec = ltd2_env_rs.PyVecEnv(
        map_dir,
        mode=mode,
        num_envs=games,
        base_seed=base_seed,
        max_waves=max_waves,
        auto_reset=False,
        num_threads=num_threads,
        **ht_kw,
    )
    state = vec.reset_all(
        seeds=[int(base_seed + i) for i in range((games + 1) // 2)]
        + [int(base_seed + i) for i in range(games - (games + 1) // 2)]
    )
    done_flags = np.zeros(games, dtype=bool)
    winners = np.zeros(games, dtype=np.int8)
    term_waves = np.zeros(games, dtype=np.int32)
    policy_west = np.array([i < (games + 1) // 2 for i in range(games)], dtype=bool)

    guard = 0
    obs_dt = torch.bfloat16 if (use_amp and dev.type == "cuda") else torch.float32
    all_idx = np.arange(games, dtype=np.int64)
    while not bool(done_flags.all()) and guard < 15_000:
        obs_t = torch.from_numpy(np.ascontiguousarray(state["obs"])).to(
            device=dev, dtype=obs_dt, non_blocking=True
        )
        extras_t = v2_extras_np_to_torch(state, dev)
        masks_t = LazyMaskProvider(state, all_idx, dev)
        with torch.inference_mode(), amp_ctx:
            at_t, a0_t, a1_t, _, _, _ = model.act(
                obs_t, masks_t, deterministic=deterministic, need_entropy=False, extras=extras_t
            )

        act_cpu = torch.stack([at_t, a0_t, a1_t], dim=-1).cpu().numpy()
        at_np = act_cpu[:, 0].astype(np.uint8)
        a0_np = act_cpu[:, 1].astype(np.int32)
        a1_np = act_cpu[:, 2].astype(np.int32)
        h_at, h_a0, h_a1 = vec.heuristic_actions()

        slots = state["current_slots"]
        for i in range(games):
            if done_flags[i]:
                at_np[i] = 0
                a0_np[i] = 0
                a1_np[i] = 0
                continue
            slot_west = int(slots[i]) <= 4
            if slot_west != bool(policy_west[i]):
                at_np[i] = h_at[i]
                a0_np[i] = h_a0[i]
                a1_np[i] = h_a1[i]

        state = vec.step_all(at_np, a0_np, a1_np)
        newly_done = state["dones"] & (~done_flags)
        if newly_done.any():
            winners = np.where(newly_done, state["winners"], winners)
            tw = state.get("terminal_waves", state["waves"])
            term_waves = np.where(newly_done, tw, term_waves)
            done_flags |= newly_done
        guard += 1

    policy_wins = 0
    policy_losses = 0
    draws = 0
    west_wins = 0
    east_wins = 0
    n_west = int(policy_west.sum())
    n_east = games - n_west
    for i in range(games):
        w = int(winners[i])
        if w == 0:
            draws += 1
        elif (w == 1 and policy_west[i]) or (w == -1 and not policy_west[i]):
            policy_wins += 1
            if policy_west[i]:
                west_wins += 1
            else:
                east_wins += 1
        else:
            policy_losses += 1

    return {
        "games": games,
        "mode": mode,
        "wins": policy_wins,
        "losses": policy_losses,
        "draws": draws,
        "win_rate": policy_wins / max(1, games),
        "west_wins": west_wins,
        "west_games": n_west,
        "east_wins": east_wins,
        "east_games": n_east,
        "avg_wave": float(np.mean(term_waves)) if games > 0 else 0.0,
    }


@torch.no_grad()
def evaluate_vs_platinum(
    model: Ltd2ActorCritic,
    map_dir: str,
    mode: str = "2v2",
    games: int = 16,
    device: str = "auto",
    max_waves: int = 21,
    base_seed: int = 5500,
    deterministic: bool = True,
    use_amp: bool = False,
    num_threads: int | None = None,
    opponent_bonus_income: int = 0,
    pre_income_ms: int = 0,
    pool_combat_mercs: bool = False,
) -> dict[str, Any]:
    """Evaluates `model` against Rust `PlatinumBot` equally from West and East sides.

    Setting `opponent_bonus_income` reproduces official Legion TD 2 higher bot tiers
    (`SetupBots.cs`: Diamond=+10, Expert=+20, Master=+30, Senior Master=+40, Grandmaster=+50).
    """
    dev = _select_device(device)
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (use_amp and dev.type == "cuda")
        else contextlib.nullcontext()
    )
    model = model.to(dev).eval()
    obs_dt = torch.bfloat16 if (use_amp and dev.type == "cuda") else torch.float32

    def _run_side(n_games: int, policy_is_west: bool, seed_start: int) -> tuple[int, int, int, list[int]]:
        if n_games <= 0:
            return 0, 0, 0, []
        extra_kw: dict[str, Any] = {}
        if model.cfg.half_tile:
            extra_kw["half_tile"] = True
        if pre_income_ms > 0:
            extra_kw["pre_income_ms"] = int(pre_income_ms)
        if pool_combat_mercs:
            extra_kw["pool_combat_mercs"] = True
        if opponent_bonus_income != 0:
            if policy_is_west:
                extra_kw["starting_income_east"] = int(opponent_bonus_income)
            else:
                extra_kw["starting_income_west"] = int(opponent_bonus_income)
        vec = ltd2_env_rs.PyVecEnv(
            map_dir,
            mode=mode,
            num_envs=n_games,
            base_seed=seed_start,
            max_waves=max_waves,
            auto_reset=False,
            num_threads=num_threads,
            **extra_kw,
        )
        state = vec.reset_all()
        done_flags = np.zeros(n_games, dtype=bool)
        winners = np.zeros(n_games, dtype=np.int8)
        term_waves = np.zeros(n_games, dtype=np.int32)
        all_idx = np.arange(n_games, dtype=np.int64)
        guard = 0
        while not bool(done_flags.all()) and guard < 15_000:
            obs_t = torch.from_numpy(np.ascontiguousarray(state["obs"])).to(
                device=dev, dtype=obs_dt, non_blocking=True
            )
            extras_t = v2_extras_np_to_torch(state, dev)
            masks_t = LazyMaskProvider(state, all_idx, dev)
            with torch.inference_mode(), amp_ctx:
                at_t, a0_t, a1_t, _, _, _ = model.act(
                    obs_t, masks_t, deterministic=deterministic, need_entropy=False, extras=extras_t
                )

            act_cpu = torch.stack([at_t, a0_t, a1_t], dim=-1).cpu().numpy()
            at_np = act_cpu[:, 0].astype(np.uint8)
            a0_np = act_cpu[:, 1].astype(np.int32)
            a1_np = act_cpu[:, 2].astype(np.int32)
            p_at, p_a0, p_a1 = vec.platinum_actions()

            slots = state["current_slots"]
            for i in range(n_games):
                if done_flags[i]:
                    at_np[i] = 0
                    a0_np[i] = 0
                    a1_np[i] = 0
                    continue
                slot_west = int(slots[i]) <= 4
                if slot_west != policy_is_west:
                    at_np[i] = p_at[i]
                    a0_np[i] = p_a0[i]
                    a1_np[i] = p_a1[i]

            state = vec.step_all(at_np, a0_np, a1_np)
            newly_done = state["dones"] & (~done_flags)
            if newly_done.any():
                winners = np.where(newly_done, state["winners"], winners)
                tw = state.get("terminal_waves", state["waves"])
                term_waves = np.where(newly_done, tw, term_waves)
                done_flags |= newly_done
            guard += 1

        wins = losses = draws = 0
        for i in range(n_games):
            w = int(winners[i])
            if w == 0:
                draws += 1
            elif (w == 1 and policy_is_west) or (w == -1 and not policy_is_west):
                wins += 1
            else:
                losses += 1
        return wins, losses, draws, [int(x) for x in term_waves.tolist()]

    n_west = (games + 1) // 2
    n_east = games - n_west
    w_w, l_w, d_w, tw_w = _run_side(n_west, True, base_seed)
    w_e, l_e, d_e, tw_e = _run_side(n_east, False, base_seed + n_west)
    policy_wins = w_w + w_e
    policy_losses = l_w + l_e
    draws = d_w + d_e
    all_waves = tw_w + tw_e

    return {
        "games": games,
        "mode": mode,
        "opponent_bonus_income": int(opponent_bonus_income),
        "wins": policy_wins,
        "losses": policy_losses,
        "draws": draws,
        "win_rate": policy_wins / max(1, games),
        "west_wins": w_w,
        "west_games": n_west,
        "east_wins": w_e,
        "east_games": n_east,
        "avg_wave": float(np.mean(all_waves)) if all_waves else 0.0,
    }


@torch.no_grad()
def evaluate_vs_model(
    model: Ltd2ActorCritic,
    opponent_model: Ltd2ActorCritic,
    map_dir: str,
    mode: str = "1v1",
    games: int = 16,
    device: str = "auto",
    max_waves: int = 21,
    base_seed: int = 6000,
    deterministic: bool = True,
    use_amp: bool = False,
    num_threads: int | None = None,
    pre_income_ms: int = 0,
    pool_combat_mercs: bool = False,
) -> dict[str, Any]:
    """Evaluates `model` against `opponent_model` equally from West and East sides."""
    dev = _select_device(device)
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (use_amp and dev.type == "cuda")
        else contextlib.nullcontext()
    )
    model = model.to(dev).eval()
    opponent_model = opponent_model.to(dev).eval()
    ht_kw: dict[str, Any] = {}
    if model.cfg.half_tile:
        ht_kw["half_tile"] = True
    if pre_income_ms > 0:
        ht_kw["pre_income_ms"] = int(pre_income_ms)
    if pool_combat_mercs:
        ht_kw["pool_combat_mercs"] = True
    vec = ltd2_env_rs.PyVecEnv(
        map_dir,
        mode=mode,
        num_envs=games,
        base_seed=base_seed,
        max_waves=max_waves,
        auto_reset=False,
        num_threads=num_threads,
        **ht_kw,
    )
    state = vec.reset_all(
        seeds=[int(base_seed + i) for i in range((games + 1) // 2)]
        + [int(base_seed + i) for i in range(games - (games + 1) // 2)]
    )
    done_flags = np.zeros(games, dtype=bool)
    winners = np.zeros(games, dtype=np.int8)
    term_waves = np.zeros(games, dtype=np.int32)
    policy_west = np.array([i < (games + 1) // 2 for i in range(games)], dtype=bool)

    guard = 0
    obs_dt = torch.bfloat16 if (use_amp and dev.type == "cuda") else torch.float32
    while not bool(done_flags.all()) and guard < 15_000:
        slots = state["current_slots"]
        is_west = slots <= 4
        pol_turn = (~done_flags) & (is_west == policy_west)
        opp_turn = (~done_flags) & (is_west != policy_west)

        at_np = np.zeros(games, dtype=np.uint8)
        a0_np = np.zeros(games, dtype=np.int32)
        a1_np = np.zeros(games, dtype=np.int32)

        if pol_turn.any():
            pos_p = np.flatnonzero(pol_turn)
            obs_p = torch.from_numpy(np.ascontiguousarray(state["obs"][pos_p])).to(
                device=dev, dtype=obs_dt, non_blocking=True
            )
            sub_extras = v2_extras_np_to_torch(
                {k: state[k][pos_p] for k in V2_EXTRA_KEYS if k in state}, dev
            )
            sub_masks = LazyMaskProvider(state, pos_p, dev)
            with torch.inference_mode(), amp_ctx:
                at_p, a0_p, a1_p, _, _, _ = model.act(
                    obs_p,
                    sub_masks,
                    deterministic=deterministic,
                    need_entropy=False,
                    extras=sub_extras,
                )
            act_cpu = torch.stack([at_p, a0_p, a1_p], dim=-1).cpu().numpy()
            at_np[pos_p] = act_cpu[:, 0].astype(np.uint8)
            a0_np[pos_p] = act_cpu[:, 1].astype(np.int32)
            a1_np[pos_p] = act_cpu[:, 2].astype(np.int32)

        if opp_turn.any():
            pos_o = np.flatnonzero(opp_turn)
            obs_o = torch.from_numpy(np.ascontiguousarray(state["obs"][pos_o])).to(
                device=dev, dtype=obs_dt, non_blocking=True
            )
            sub_extras = v2_extras_np_to_torch(
                {k: state[k][pos_o] for k in V2_EXTRA_KEYS if k in state}, dev
            )
            sub_masks = LazyMaskProvider(state, pos_o, dev)
            with torch.inference_mode(), amp_ctx:
                at_o, a0_o, a1_o, _, _, _ = opponent_model.act(
                    obs_o,
                    sub_masks,
                    deterministic=deterministic,
                    need_entropy=False,
                    extras=sub_extras,
                )
            act_cpu = torch.stack([at_o, a0_o, a1_o], dim=-1).cpu().numpy()
            at_np[pos_o] = act_cpu[:, 0].astype(np.uint8)
            a0_np[pos_o] = act_cpu[:, 1].astype(np.int32)
            a1_np[pos_o] = act_cpu[:, 2].astype(np.int32)

        state = vec.step_all(at_np, a0_np, a1_np)
        newly_done = state["dones"] & (~done_flags)
        if newly_done.any():
            winners = np.where(newly_done, state["winners"], winners)
            tw = state.get("terminal_waves", state["waves"])
            term_waves = np.where(newly_done, tw, term_waves)
            done_flags |= newly_done
        guard += 1

    policy_wins = 0
    policy_losses = 0
    draws = 0
    west_wins = 0
    east_wins = 0
    n_west = int(policy_west.sum())
    n_east = games - n_west
    for i in range(games):
        w = int(winners[i])
        if w == 0:
            draws += 1
        elif (w == 1 and policy_west[i]) or (w == -1 and not policy_west[i]):
            policy_wins += 1
            if policy_west[i]:
                west_wins += 1
            else:
                east_wins += 1
        else:
            policy_losses += 1

    return {
        "games": games,
        "mode": mode,
        "wins": policy_wins,
        "losses": policy_losses,
        "draws": draws,
        "win_rate": policy_wins / max(1, games),
        "west_wins": west_wins,
        "west_games": n_west,
        "east_wins": east_wins,
        "east_games": n_east,
        "avg_wave": float(np.mean(term_waves)) if games > 0 else 0.0,
    }
