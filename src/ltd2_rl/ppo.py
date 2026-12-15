"""Multi-agent masked factored PPO trainer and heuristic evaluation arena."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import ltd2_env_rs
import numpy as np
import torch
import torch.nn.functional as F

from ltd2_rl.model import (
    Ltd2ActorCritic,
    PolicyConfig,
    load_checkpoint,
    masks_np_to_torch,
    save_checkpoint,
)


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
    vf_coef: float = 0.5
    bc_kl_coef: float = 0.0
    lr: float = 3e-4
    max_grad_norm: float = 0.5
    heuristic_opponent_prob: float = 0.25
    max_waves: int = 21
    king_hp_shaping_weight: float = 0.0
    hidden_dim: int = 256
    base_seed: int = 1000
    device: str = "auto"
    init_ckpt: str | None = None
    out_ckpt: str | None = None


def _select_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _compute_gae_segment(
    steps: list[dict[str, Any]],
    last_value: float,
    last_done: bool,
    gamma: float,
    gae_lambda: float,
) -> None:
    gae = 0.0
    next_val = 0.0 if last_done else last_value
    for t in reversed(range(len(steps))):
        r = steps[t]["reward"]
        v = steps[t]["value"]
        nonterminal = 0.0 if (t == len(steps) - 1 and last_done) else 1.0
        delta = r + gamma * next_val * nonterminal - v
        gae = delta + gamma * gae_lambda * nonterminal * gae
        steps[t]["advantage"] = gae
        steps[t]["return"] = gae + v
        next_val = v


def _stack_batch(samples: list[dict[str, Any]], mask_keys: tuple[str, ...]) -> dict[str, np.ndarray]:
    out: dict[str, Any] = {
        "obs": np.stack([s["obs"] for s in samples], axis=0).astype(np.float32),
        "atype": np.asarray([s["atype"] for s in samples], dtype=np.int64),
        "arg0": np.asarray([s["arg0"] for s in samples], dtype=np.int64),
        "arg1": np.asarray([s["arg1"] for s in samples], dtype=np.int64),
        "log_prob": np.asarray([s["log_prob"] for s in samples], dtype=np.float32),
        "advantage": np.asarray([s["advantage"] for s in samples], dtype=np.float32),
        "return": np.asarray([s["return"] for s in samples], dtype=np.float32),
    }
    for k in mask_keys:
        out[k] = np.stack([s["masks"][k] for s in samples], axis=0)
    return out


def train_ppo(cfg: PPOConfig) -> tuple[Ltd2ActorCritic, list[dict[str, float]]]:
    """Runs multi-agent self-play PPO with mixed HeuristicBot opponents."""
    dev = _select_device(cfg.device)
    torch.manual_seed(cfg.base_seed)
    rng = np.random.default_rng(cfg.base_seed)

    bridge = ltd2_env_rs.EnvBridge(cfg.map_dir)
    if cfg.init_ckpt:
        model, _ = load_checkpoint(cfg.init_ckpt, device=dev)
    else:
        model = Ltd2ActorCritic(PolicyConfig.from_bridge(bridge, hidden_dim=cfg.hidden_dim)).to(dev)

    ref_model: Ltd2ActorCritic | None = None
    if cfg.bc_kl_coef > 0.0 and cfg.init_ckpt:
        ref_model, _ = load_checkpoint(cfg.init_ckpt, device=dev)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    vec = ltd2_env_rs.PyVecEnv(
        cfg.map_dir,
        mode=cfg.mode,
        num_envs=cfg.num_envs,
        base_seed=cfg.base_seed,
        max_waves=cfg.max_waves,
        king_hp_shaping_weight=cfg.king_hp_shaping_weight,
        auto_reset=True,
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

    # Assign whether East or West is heuristic per env (resampled on episode reset).
    heuristic_side = np.array(
        [
            0
            if rng.random() >= cfg.heuristic_opponent_prob
            else (1 if i % 2 == 0 else -1)  # 1 = East heuristic, -1 = West heuristic
            for i in range(n_envs)
        ],
        dtype=np.int8,
    )

    history: list[dict[str, float]] = []

    for upd in range(1, cfg.total_updates + 1):
        pending: list[dict[int, dict[str, Any]]] = [{} for _ in range(n_envs)]
        active_traces: dict[tuple[int, int], list[dict[str, Any]]] = {}
        finished_samples: list[dict[str, Any]] = []
        ep_finished = 0
        ep_waves_sum = 0

        model.eval()
        for _step in range(cfg.rollout_steps):
            obs_np = state["obs"]
            slots_np = state["current_slots"]
            obs_t = torch.as_tensor(obs_np, device=dev, dtype=torch.float32)
            masks_t = masks_np_to_torch(state, dev)

            with torch.no_grad():
                at_t, a0_t, a1_t, lp_t, _ent_t, val_t = model.act(obs_t, masks_t, deterministic=False)

            at_np = at_t.cpu().numpy().astype(np.uint8)
            a0_np = a0_t.cpu().numpy().astype(np.int32)
            a1_np = a1_t.cpu().numpy().astype(np.int32)
            lp_np = lp_t.cpu().numpy().astype(np.float32)
            val_np = val_t.cpu().numpy().astype(np.float32)

            use_heur = np.zeros(n_envs, dtype=bool)
            for i in range(n_envs):
                hs = heuristic_side[i]
                slot = int(slots_np[i])
                is_west = slot <= 4
                if (hs == 1 and not is_west) or (hs == -1 and is_west):
                    use_heur[i] = True

            if use_heur.any():
                h_at, h_a0, h_a1 = vec.heuristic_actions()
                for i in range(n_envs):
                    if use_heur[i]:
                        at_np[i] = h_at[i]
                        a0_np[i] = h_a0[i]
                        a1_np[i] = h_a1[i]

            for i in range(n_envs):
                if use_heur[i]:
                    continue
                slot = int(slots_np[i])
                prev = pending[i].pop(slot, None)
                if prev is not None:
                    tr = active_traces.setdefault((i, slot), [])
                    tr.append(prev)
                pending[i][slot] = {
                    "obs": obs_np[i].copy(),
                    "masks": {k: state[k][i].copy() for k in mask_keys},
                    "atype": int(at_np[i]),
                    "arg0": int(a0_np[i]),
                    "arg1": int(a1_np[i]),
                    "log_prob": float(lp_np[i]),
                    "value": float(val_np[i]),
                    "reward": 0.0,
                }

            next_state = vec.step_all(at_np.tolist(), a0_np.tolist(), a1_np.tolist())
            rewards_by_slot = next_state["rewards_by_slot"]
            dones = next_state["dones"]
            term_waves = next_state["terminal_waves"]

            for i in range(n_envs):
                for slot, rec in pending[i].items():
                    rec["reward"] += float(rewards_by_slot[i, slot])
                if bool(dones[i]):
                    ep_finished += 1
                    ep_waves_sum += int(term_waves[i])
                    for slot, rec in pending[i].items():
                        tr = active_traces.pop((i, slot), [])
                        tr.append(rec)
                        _compute_gae_segment(tr, 0.0, True, cfg.gamma, cfg.gae_lambda)
                        finished_samples.extend(tr)
                    pending[i].clear()
                    # Also finalize any orphan trace for slots that didn't have a pending item.
                    for (ei, sl) in [k for k in active_traces if k[0] == i]:
                        tr = active_traces.pop((ei, sl))
                        _compute_gae_segment(tr, 0.0, True, cfg.gamma, cfg.gae_lambda)
                        finished_samples.extend(tr)
                    heuristic_side[i] = (
                        0
                        if rng.random() >= cfg.heuristic_opponent_prob
                        else (1 if (upd + i) % 2 == 0 else -1)
                    )

            state = next_state

        # Bootstrap remaining open per-seat traces at rollout boundary.
        with torch.no_grad():
            cur_vals = model.value(torch.as_tensor(state["obs"], device=dev, dtype=torch.float32)).cpu().numpy()
        for i in range(n_envs):
            for slot, rec in pending[i].items():
                tr = active_traces.pop((i, slot), [])
                tr.append(rec)
                _compute_gae_segment(tr, float(cur_vals[i]), False, cfg.gamma, cfg.gae_lambda)
                finished_samples.extend(tr)
        for (_ei, _sl), tr in active_traces.items():
            if tr:
                _compute_gae_segment(tr, 0.0, False, cfg.gamma, cfg.gae_lambda)
                finished_samples.extend(tr)

        batch_np = _stack_batch(finished_samples, mask_keys)
        n_samples = len(finished_samples)
        adv = batch_np["advantage"]
        if n_samples > 1:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        obs_b = torch.from_numpy(batch_np["obs"]).to(dev)
        at_b = torch.from_numpy(batch_np["atype"]).to(dev)
        a0_b = torch.from_numpy(batch_np["arg0"]).to(dev)
        a1_b = torch.from_numpy(batch_np["arg1"]).to(dev)
        old_lp_b = torch.from_numpy(batch_np["log_prob"]).to(dev)
        adv_b = torch.from_numpy(adv).to(dev)
        ret_b = torch.from_numpy(batch_np["return"]).to(dev)
        masks_b = {k: torch.from_numpy(batch_np[k]).to(dev) for k in mask_keys}

        model.train()
        pg_sum = 0.0
        vf_sum = 0.0
        ent_sum = 0.0
        kl_sum = 0.0
        n_mb = 0
        mb_size = min(cfg.minibatch_size, n_samples)

        for _ep in range(cfg.ppo_epochs):
            perm = torch.randperm(n_samples, device=dev)
            for start in range(0, n_samples, mb_size):
                idx = perm[start : start + mb_size]
                mb_masks = {k: v[idx] for k, v in masks_b.items()}
                new_lp, ent, val = model.evaluate_actions(
                    obs_b[idx], mb_masks, at_b[idx], a0_b[idx], a1_b[idx]
                )
                ratio = (new_lp - old_lp_b[idx]).exp()
                surr1 = ratio * adv_b[idx]
                surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_b[idx]
                pg_loss = -torch.min(surr1, surr2).mean()
                vf_loss = F.mse_loss(val, ret_b[idx])
                ent_loss = ent.mean()

                loss = pg_loss + cfg.vf_coef * vf_loss - cfg.ent_coef * ent_loss
                kl_val = 0.0
                if ref_model is not None and cfg.bc_kl_coef > 0.0:
                    kl = model.kl_action_type_to(ref_model, obs_b[idx], mb_masks)
                    loss = loss + cfg.bc_kl_coef * kl
                    kl_val = float(kl.item())

                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite PPO loss at update {upd}: {loss.item()}")

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                opt.step()

                pg_sum += float(pg_loss.item())
                vf_sum += float(vf_loss.item())
                ent_sum += float(ent_loss.item())
                kl_sum += kl_val
                n_mb += 1

        history.append(
            {
                "update": float(upd),
                "samples": float(n_samples),
                "episodes": float(ep_finished),
                "mean_wave": float(ep_waves_sum / max(1, ep_finished)),
                "pg_loss": pg_sum / max(1, n_mb),
                "vf_loss": vf_sum / max(1, n_mb),
                "entropy": ent_sum / max(1, n_mb),
                "bc_kl": kl_sum / max(1, n_mb),
            }
        )

    if cfg.out_ckpt:
        save_checkpoint(
            cfg.out_ckpt,
            model,
            extra={"mode": cfg.mode, "updates": cfg.total_updates, "history": history[-1:]},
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
) -> dict[str, Any]:
    """Evaluates `model` against Rust `HeuristicBot` equally from West and East sides."""
    dev = _select_device(device)
    model = model.to(dev).eval()
    vec = ltd2_env_rs.PyVecEnv(
        map_dir,
        mode=mode,
        num_envs=games,
        base_seed=base_seed,
        max_waves=max_waves,
        auto_reset=False,
    )
    state = vec.reset_all()
    done_flags = np.zeros(games, dtype=bool)
    winners = np.zeros(games, dtype=np.int8)
    # Half games policy plays West (side=+1), half plays East (side=-1).
    policy_west = np.array([i < (games + 1) // 2 for i in range(games)], dtype=bool)

    guard = 0
    while not bool(done_flags.all()) and guard < 15_000:
        obs_t = torch.as_tensor(state["obs"], device=dev, dtype=torch.float32)
        masks_t = masks_np_to_torch(state, dev)
        at_t, a0_t, a1_t, _, _, _ = model.act(obs_t, masks_t, deterministic=deterministic)

        at_np = at_t.cpu().numpy().astype(np.uint8)
        a0_np = a0_t.cpu().numpy().astype(np.int32)
        a1_np = a1_t.cpu().numpy().astype(np.int32)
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

        state = vec.step_all(at_np.tolist(), a0_np.tolist(), a1_np.tolist())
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
