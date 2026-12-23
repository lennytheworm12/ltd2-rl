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
from ltd2_rl.league import GOLD_OPPONENT, HEURISTIC_OPPONENT, PLATINUM_OPPONENT, OpponentPool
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
    dynamic_opponents: bool = False
    dynamic_include_gold: bool = True
    heuristic_opponent_prob: float | None = None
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
) -> None:
    gae = 0.0
    ret_mc = 0.0
    next_val = 0.0 if last_done else last_value
    use_mc_return = last_done and gamma >= 0.9999
    for t in reversed(range(len(steps))):
        r = steps[t]["reward"]
        v = steps[t]["value"]
        nonterminal = 0.0 if (t == len(steps) - 1 and last_done) else 1.0
        delta = r + gamma * next_val * nonterminal - v
        gae = delta + gamma * gae_lambda * nonterminal * gae
        ret_mc = r + gamma * ret_mc * nonterminal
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

    bridge = ltd2_env_rs.EnvBridge(cfg.map_dir)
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
    resumed_opt_state: dict[str, Any] | None = None
    init_extra: dict[str, Any] = {}

    if cfg.resume and latest_path is not None and latest_path.exists():
        model, extra = load_checkpoint(latest_path, device=dev)
        start_update = int(extra.get("update", 0))
        total_env_steps = int(extra.get("total_env_steps", 0))
        best_eval_wr = float(extra.get("best_eval_wr", -1.0))
        best_eval_bc_wr = float(extra.get("best_eval_bc_wr", -1.0))
        best_eval_plat_wr = float(extra.get("best_eval_plat_wr", -1.0))
        resumed_opt_state = extra.get("optimizer_state")
    elif cfg.init_ckpt:
        model, init_extra = load_checkpoint(cfg.init_ckpt, device=dev)
    else:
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

    ref_model: Ltd2ActorCritic | None = None
    if cfg.init_ckpt and (cfg.bc_kl_coef > 0.0 or cfg.eval_vs_init):
        ref_model, _ = load_checkpoint(cfg.init_ckpt, device=dev)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    if cfg.heuristic_opponent_prob is not None:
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

    vec = ltd2_env_rs.PyVecEnv(
        cfg.map_dir,
        mode=cfg.mode,
        num_envs=cfg.num_envs,
        base_seed=cfg.base_seed + start_update * cfg.num_envs,
        max_waves=cfg.max_waves,
        king_hp_shaping_weight=cfg.king_hp_shaping_weight,
        auto_reset=True,
        num_threads=cfg.num_threads,
    )

    state = vec.reset_all()
    n_envs = cfg.num_envs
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

    active_snaps = pool.sample_active_opponents(rng, k=max(1, cfg.active_league_k))
    env_match = [
        _sample_env_opponent(
            rng,
            pool,
            p_self,
            p_league,
            p_heur,
            i,
            start_update + 1,
            active_snaps=active_snaps,
            p_plat=p_plat,
            p_gold=p_gold,
        )
        for i in range(n_envs)
    ]

    history: list[dict[str, Any]] = []
    if cfg.resume and metrics_path is not None and metrics_path.exists():
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                history.append(json.loads(line))

    run_start_t = time.perf_counter()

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

        pending: list[dict[int, dict[str, Any]]] = [{} for _ in range(n_envs)]
        active_traces: dict[tuple[int, int], list[dict[str, Any]]] = {}
        finished_samples: list[dict[str, Any]] = []
        rollout_states: list[dict[str, np.ndarray]] = []
        ep_finished = 0
        ep_waves_sum = 0
        action_counts = np.zeros(len(ActionType), dtype=np.int64)
        enemy_target_map = _ENEMY_TARGET_2V2 if cfg.mode == "2v2" else _ENEMY_TARGET_1V1
        last_seen_wave = [
            int(state["last_completed_waves"][i]) if "last_completed_waves" in state else 0
            for i in range(n_envs)
        ]

        model.eval()
        for _step in range(cfg.rollout_steps):
            step_idx = len(rollout_states)
            rollout_states.append(state)
            obs_np = state["obs"]
            slots_np = state["current_slots"]
            waves_np = state["waves"]

            use_heur = np.zeros(n_envs, dtype=bool)
            use_gold = np.zeros(n_envs, dtype=bool)
            use_plat = np.zeros(n_envs, dtype=bool)
            league_indices: dict[str, list[int]] = {}
            is_opp_turn = np.zeros(n_envs, dtype=bool)

            for i in range(n_envs):
                mkind, opp_side, opp_name = env_match[i]
                if mkind == "self_play":
                    continue
                is_west = int(slots_np[i]) <= 4
                if (opp_side == 1 and not is_west) or (opp_side == -1 and is_west):
                    is_opp_turn[i] = True
                    if mkind == "heuristic":
                        use_heur[i] = True
                    elif mkind == "gold":
                        use_gold[i] = True
                    elif mkind == "platinum":
                        use_plat[i] = True
                    else:
                        league_indices.setdefault(opp_name, []).append(i)

            at_np = np.zeros(n_envs, dtype=np.uint8)
            a0_np = np.zeros(n_envs, dtype=np.int32)
            a1_np = np.zeros(n_envs, dtype=np.int32)
            lp_np = np.zeros(n_envs, dtype=np.float32)
            val_np = np.zeros(n_envs, dtype=np.float32)

            # Only transfer and run learner inference on learner-controlled turns.
            rollout_obs_dtype = torch.bfloat16 if (cfg.use_amp and dev.type == "cuda") else torch.float32
            learner_idx = np.flatnonzero(~is_opp_turn)
            if len(learner_idx) > 0:
                l_obs_t = torch.from_numpy(np.ascontiguousarray(obs_np[learner_idx])).to(
                    device=dev, dtype=rollout_obs_dtype, non_blocking=True
                )
                l_extras_np = {k: state[k][learner_idx] for k in V2_EXTRA_KEYS if k in state}
                l_extras_t = v2_extras_np_to_torch(l_extras_np, dev)
                l_masks_t = LazyMaskProvider(state, learner_idx, dev)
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
                at_np[learner_idx] = act_cpu[:, 0].astype(np.uint8)
                a0_np[learner_idx] = act_cpu[:, 1].astype(np.int32)
                a1_np[learner_idx] = act_cpu[:, 2].astype(np.int32)
                lp_np[learner_idx] = meta_cpu[:, 0]
                val_np[learner_idx] = meta_cpu[:, 1]

            if use_heur.any():
                h_at, h_a0, h_a1 = vec.heuristic_actions()
                for i in range(n_envs):
                    if use_heur[i]:
                        at_np[i] = h_at[i]
                        a0_np[i] = h_a0[i]
                        a1_np[i] = h_a1[i]

            if use_gold.any():
                g_at, g_a0, g_a1 = vec.gold_actions()
                for i in range(n_envs):
                    if use_gold[i]:
                        at_np[i] = g_at[i]
                        a0_np[i] = g_a0[i]
                        a1_np[i] = g_a1[i]

            if use_plat.any():
                p_at, p_a0, p_a1 = vec.platinum_actions()
                for i in range(n_envs):
                    if use_plat[i]:
                        at_np[i] = p_at[i]
                        a0_np[i] = p_a0[i]
                        a1_np[i] = p_a1[i]

            if league_indices:
                with torch.inference_mode(), amp_ctx:
                    for opp_name, idxs in league_indices.items():
                        opp_model = pool.get_model(opp_name, dev)
                        o_idx_np = np.asarray(idxs, dtype=np.int64)
                        o_obs_t = torch.from_numpy(np.ascontiguousarray(obs_np[o_idx_np])).to(
                            device=dev, dtype=rollout_obs_dtype, non_blocking=True
                        )
                        o_extras_np = {k: state[k][o_idx_np] for k in V2_EXTRA_KEYS if k in state}
                        o_extras_t = v2_extras_np_to_torch(o_extras_np, dev)
                        o_masks_t = LazyMaskProvider(state, o_idx_np, dev)
                        oat, oa0, oa1, _, _, _ = opp_model.act(
                            o_obs_t,
                            o_masks_t,
                            deterministic=False,
                            need_entropy=False,
                            extras=o_extras_t,
                        )
                        oact_cpu = torch.stack([oat, oa0, oa1], dim=-1).cpu().numpy()
                        for pos, ei in enumerate(idxs):
                            at_np[ei] = oact_cpu[pos, 0]
                            a0_np[ei] = oact_cpu[pos, 1]
                            a1_np[ei] = oact_cpu[pos, 2]

            for i in range(n_envs):
                if is_opp_turn[i]:
                    continue
                action_counts[int(at_np[i])] += 1
                slot = int(slots_np[i])
                prev = pending[i].pop(slot, None)
                if prev is not None:
                    tr = active_traces.setdefault((i, slot), [])
                    tr.append(prev)
                pending[i][slot] = {
                    "step_idx": step_idx,
                    "env_idx": i,
                    "slot": slot,
                    "wave": int(waves_np[i]),
                    "atype": int(at_np[i]),
                    "arg0": int(a0_np[i]),
                    "arg1": int(a1_np[i]),
                    "log_prob": float(lp_np[i]),
                    "value": float(val_np[i]),
                    "reward": 0.0,
                    "is_peer": env_match[i][0] in ("self_play", "league"),
                    "aux_leak": None,
                }

            next_state = vec.step_all(at_np, a0_np, a1_np)
            total_env_steps += n_envs
            rewards_by_slot = next_state["rewards_by_slot"]
            dones = next_state["dones"]
            winners = next_state["winners"]
            term_waves = next_state["terminal_waves"]
            completed_waves = next_state.get("last_completed_waves")
            wave_leaks = next_state.get("last_wave_leaks")

            for i in range(n_envs):
                for slot, rec in pending[i].items():
                    rec["reward"] += float(rewards_by_slot[i, slot])

                if completed_waves is not None and wave_leaks is not None:
                    cw = int(completed_waves[i])
                    if cw > last_seen_wave[i]:
                        last_seen_wave[i] = cw
                        leaks_i = wave_leaks[i]

                        def _label_rec(r: dict[str, Any]) -> None:
                            if r["aux_leak"] is None and r["wave"] == cw:
                                sl = int(r["slot"])
                                esl = enemy_target_map.get(sl)
                                if esl is not None and leaks_i[sl] >= 0.0 and leaks_i[esl] >= 0.0:
                                    r["aux_leak"] = (float(leaks_i[sl]), float(leaks_i[esl]))

                        for rec in pending[i].values():
                            _label_rec(rec)
                        for (ei, _sl), tr in active_traces.items():
                            if ei == i:
                                for rec in tr:
                                    _label_rec(rec)

                if bool(dones[i]):
                    last_seen_wave[i] = 0
                    ep_finished += 1
                    ep_waves_sum += int(term_waves[i])
                    mkind, opp_side, opp_name = env_match[i]
                    if mkind in ("heuristic", "gold", "platinum", "league"):
                        w = int(winners[i])
                        learner_west = opp_side == 1
                        if w == 0:
                            score = 0.5
                        elif (w == 1 and learner_west) or (w == -1 and not learner_west):
                            score = 1.0
                        else:
                            score = 0.0
                        pool.record_match(opp_name, score)

                    for slot, rec in pending[i].items():
                        tr = active_traces.pop((i, slot), [])
                        tr.append(rec)
                        _compute_gae_segment(
                            tr, 0.0, True, cfg.gamma, cfg.gae_lambda,
                            wave_step_weighting=cfg.wave_step_weighting,
                        )
                        finished_samples.extend(tr)
                    pending[i].clear()
                    for (ei, sl) in [k for k in active_traces if k[0] == i]:
                        tr = active_traces.pop((ei, sl))
                        _compute_gae_segment(
                            tr, 0.0, True, cfg.gamma, cfg.gae_lambda,
                            wave_step_weighting=cfg.wave_step_weighting,
                        )
                        finished_samples.extend(tr)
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

            state = next_state

        if not (cfg.drop_truncated and len(finished_samples) > 0):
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
            for i in range(n_envs):
                c_val = float(cur_vals[i])
                c_slot = int(cur_slots[i])
                for slot, rec in pending[i].items():
                    tr = active_traces.pop((i, slot), [])
                    tr.append(rec)
                    boot_val = _bootstrap_value_for_slot(c_val, c_slot, int(slot))
                    _compute_gae_segment(
                        tr, boot_val, False, cfg.gamma, cfg.gae_lambda,
                        wave_step_weighting=cfg.wave_step_weighting,
                    )
                    finished_samples.extend(tr)
            for (ei, sl), tr in active_traces.items():
                if tr:
                    boot_val = _bootstrap_value_for_slot(
                        float(cur_vals[ei]), int(cur_slots[ei]), int(sl)
                    )
                    _compute_gae_segment(
                        tr, boot_val, False, cfg.gamma, cfg.gae_lambda,
                        wave_step_weighting=cfg.wave_step_weighting,
                    )
                    finished_samples.extend(tr)

        batch_np = _stack_batch(finished_samples, rollout_states, mask_keys)
        rollout_states.clear()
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

        obs_b = torch.from_numpy(batch_np["obs"]).to(dev)
        extras_b = v2_extras_np_to_torch(batch_np, dev)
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
        masks_b = {k: torch.from_numpy(batch_np[k]).to(dev) for k in mask_keys}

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
                    sl_idx = torch.arange(rs, re, device=dev)
                    r_masks = {k: v[rs:re] for k, v in masks_b.items()}
                    r_extras = slice_v2_extras(extras_b, sl_idx)
                    r_lp, r_hv, r_sub = ref_model.ref_action_log_probs(
                        obs_b[rs:re],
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

        model.train()
        pg_sum = 0.0
        vf_sum = 0.0
        aux_sum = 0.0
        n_aux = 0
        ent_sum = 0.0
        kl_sum = 0.0
        n_kl = 0
        n_mb = 0
        mb_size = min(cfg.minibatch_size, n_samples)

        for ep_idx in range(cfg.ppo_epochs):
            perm = torch.randperm(n_samples, device=dev)
            for mb_idx, start in enumerate(range(0, n_samples, mb_size)):
                idx = perm[start : start + mb_size]
                mb_masks = {k: v[idx] for k, v in masks_b.items()}
                mb_extras = slice_v2_extras(extras_b, idx)
                with amp_ctx:
                    new_lp, ent, _val, v_raw, aux_leak, at_logits = model.evaluate_actions_rich(
                        obs_b[idx],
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
                                obs_b[idx], mb_masks, extras=mb_extras
                            )
                            kl_sum += float(
                                Ltd2ActorCritic.kl_action_type_from_logits(
                                    at_logits.detach(), ref_lp_mb, mb_masks["action_types"], ref_hv_mb
                                ).item()
                            )
                            n_kl += 1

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

        upd_elapsed = max(1e-6, time.perf_counter() - upd_t0)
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
                            "learner_elo": pool.learner_elo,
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
            pool.add_snapshot(snap_name, snap_path, protected=inflight)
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
            "episodes": ep_finished,
            "mean_wave": float(ep_waves_sum / max(1, ep_finished)),
            "pg_loss": pg_sum / max(1, n_mb),
            "vf_loss": vf_sum / max(1, n_mb),
            "aux_leak_loss": aux_sum / max(1, n_aux) if n_aux > 0 else 0.0,
            "entropy": ent_sum / max(1, n_mb),
            "bc_kl": kl_sum / max(1, n_kl),
            "cur_bc_kl": float(cur_bc_kl),
            "cur_ent_coef": float(cur_ent_coef),
            "cur_temp": float(cur_temp),
            "lr": cur_lr,
            "learner_elo": float(pool.learner_elo),
            "gold_ema_wr": float(pool.entries[GOLD_OPPONENT].ema_win_rate),
            "plat_ema_wr": float(pool.entries[PLATINUM_OPPONENT].ema_win_rate),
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
            "best_eval_wr": float(best_eval_wr),
            "best_eval_plat_wr": float(best_eval_plat_wr),
            "best_eval_bc_wr": float(best_eval_bc_wr),
            "steps_per_sec": float((cfg.rollout_steps * n_envs) / upd_elapsed),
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
            if cfg.dynamic_opponents:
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
                f"kl={rec['bc_kl']:.3f} elo={rec['learner_elo']:.1f} "
                f"sps={rec['steps_per_sec']:.0f}{dyn_s}{warm_s}{eval_s}{eval_pl_s}{eval_bc_s}",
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
    vec = ltd2_env_rs.PyVecEnv(
        map_dir,
        mode=mode,
        num_envs=games,
        base_seed=base_seed,
        max_waves=max_waves,
        auto_reset=False,
        num_threads=num_threads,
    )
    state = vec.reset_all()
    done_flags = np.zeros(games, dtype=bool)
    winners = np.zeros(games, dtype=np.int8)
    policy_west = np.array([i < (games + 1) // 2 for i in range(games)], dtype=bool)

    guard = 0
    while not bool(done_flags.all()) and guard < 15_000:
        obs_t = torch.as_tensor(state["obs"], device=dev, dtype=torch.float32)
        extras_t = v2_extras_np_to_torch(state, dev)
        masks_t = masks_np_to_torch(state, dev)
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
            done_flags |= newly_done
        guard += 1

    policy_wins = 0
    policy_losses = 0
    draws = 0
    for i in range(games):
        w = int(winners[i])
        if w == 0:
            draws += 1
        elif (w == 1 and policy_west[i]) or (w == -1 and not policy_west[i]):
            policy_wins += 1
        else:
            policy_losses += 1

    return {
        "games": games,
        "mode": mode,
        "wins": policy_wins,
        "losses": policy_losses,
        "draws": draws,
        "win_rate": policy_wins / max(1, games),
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
) -> dict[str, Any]:
    """Evaluates `model` against Rust `PlatinumBot` equally from West and East sides."""
    dev = _select_device(device)
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (use_amp and dev.type == "cuda")
        else contextlib.nullcontext()
    )
    model = model.to(dev).eval()
    vec = ltd2_env_rs.PyVecEnv(
        map_dir,
        mode=mode,
        num_envs=games,
        base_seed=base_seed,
        max_waves=max_waves,
        auto_reset=False,
        num_threads=num_threads,
    )
    state = vec.reset_all()
    done_flags = np.zeros(games, dtype=bool)
    winners = np.zeros(games, dtype=np.int8)
    policy_west = np.array([i < (games + 1) // 2 for i in range(games)], dtype=bool)

    guard = 0
    while not bool(done_flags.all()) and guard < 15_000:
        obs_t = torch.as_tensor(state["obs"], device=dev, dtype=torch.float32)
        extras_t = v2_extras_np_to_torch(state, dev)
        masks_t = masks_np_to_torch(state, dev)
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
        for i in range(games):
            if done_flags[i]:
                at_np[i] = 0
                a0_np[i] = 0
                a1_np[i] = 0
                continue
            slot_west = int(slots[i]) <= 4
            if slot_west != bool(policy_west[i]):
                at_np[i] = p_at[i]
                a0_np[i] = p_a0[i]
                a1_np[i] = p_a1[i]

        state = vec.step_all(at_np, a0_np, a1_np)
        newly_done = state["dones"] & (~done_flags)
        if newly_done.any():
            winners = np.where(newly_done, state["winners"], winners)
            done_flags |= newly_done
        guard += 1

    policy_wins = 0
    policy_losses = 0
    draws = 0
    for i in range(games):
        w = int(winners[i])
        if w == 0:
            draws += 1
        elif (w == 1 and policy_west[i]) or (w == -1 and not policy_west[i]):
            policy_wins += 1
        else:
            policy_losses += 1

    return {
        "games": games,
        "mode": mode,
        "wins": policy_wins,
        "losses": policy_losses,
        "draws": draws,
        "win_rate": policy_wins / max(1, games),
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
    vec = ltd2_env_rs.PyVecEnv(
        map_dir,
        mode=mode,
        num_envs=games,
        base_seed=base_seed,
        max_waves=max_waves,
        auto_reset=False,
        num_threads=num_threads,
    )
    state = vec.reset_all()
    done_flags = np.zeros(games, dtype=bool)
    winners = np.zeros(games, dtype=np.int8)
    policy_west = np.array([i < (games + 1) // 2 for i in range(games)], dtype=bool)

    guard = 0
    while not bool(done_flags.all()) and guard < 15_000:
        slots = state["current_slots"]
        is_west = slots <= 4
        pol_turn = (~done_flags) & (is_west == policy_west)
        opp_turn = (~done_flags) & (is_west != policy_west)

        at_np = np.zeros(games, dtype=np.uint8)
        a0_np = np.zeros(games, dtype=np.int32)
        a1_np = np.zeros(games, dtype=np.int32)

        obs_t = torch.as_tensor(state["obs"], device=dev, dtype=torch.float32)
        extras_t = v2_extras_np_to_torch(state, dev)
        masks_t = masks_np_to_torch(state, dev)

        if pol_turn.any():
            idx_p = torch.as_tensor(np.flatnonzero(pol_turn), device=dev, dtype=torch.long)
            sub_masks = {k: v[idx_p] for k, v in masks_t.items()}
            sub_extras = slice_v2_extras(extras_t, idx_p)
            with torch.inference_mode(), amp_ctx:
                at_p, a0_p, a1_p, _, _, _ = model.act(
                    obs_t[idx_p],
                    sub_masks,
                    deterministic=deterministic,
                    need_entropy=False,
                    extras=sub_extras,
                )
            act_cpu = torch.stack([at_p, a0_p, a1_p], dim=-1).cpu().numpy()
            pos_p = np.flatnonzero(pol_turn)
            at_np[pos_p] = act_cpu[:, 0].astype(np.uint8)
            a0_np[pos_p] = act_cpu[:, 1].astype(np.int32)
            a1_np[pos_p] = act_cpu[:, 2].astype(np.int32)

        if opp_turn.any():
            idx_o = torch.as_tensor(np.flatnonzero(opp_turn), device=dev, dtype=torch.long)
            sub_masks = {k: v[idx_o] for k, v in masks_t.items()}
            sub_extras = slice_v2_extras(extras_t, idx_o)
            with torch.inference_mode(), amp_ctx:
                at_o, a0_o, a1_o, _, _, _ = opponent_model.act(
                    obs_t[idx_o],
                    sub_masks,
                    deterministic=deterministic,
                    need_entropy=False,
                    extras=sub_extras,
                )
            act_cpu = torch.stack([at_o, a0_o, a1_o], dim=-1).cpu().numpy()
            pos_o = np.flatnonzero(opp_turn)
            at_np[pos_o] = act_cpu[:, 0].astype(np.uint8)
            a0_np[pos_o] = act_cpu[:, 1].astype(np.int32)
            a1_np[pos_o] = act_cpu[:, 2].astype(np.int32)

        state = vec.step_all(at_np, a0_np, a1_np)
        newly_done = state["dones"] & (~done_flags)
        if newly_done.any():
            winners = np.where(newly_done, state["winners"], winners)
            done_flags |= newly_done
        guard += 1

    policy_wins = 0
    policy_losses = 0
    draws = 0
    for i in range(games):
        w = int(winners[i])
        if w == 0:
            draws += 1
        elif (w == 1 and policy_west[i]) or (w == -1 and not policy_west[i]):
            policy_wins += 1
        else:
            policy_losses += 1

    return {
        "games": games,
        "mode": mode,
        "wins": policy_wins,
        "losses": policy_losses,
        "draws": draws,
        "win_rate": policy_wins / max(1, games),
    }
