"""Parallel multi-wave lookahead search distillation (DAgger + forward-KL over PyEnvSnapshot)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import time
from typing import Any

import ltd2_env_rs
import numpy as np
import torch

from ltd2_rl.action_codec import ActionType
from ltd2_rl.model import (
    Ltd2ActorCritic,
    load_checkpoint,
    masks_np_to_torch,
    save_checkpoint,
)
from ltd2_rl.ppo import _select_device, evaluate_vs_model


MASK_KEYS: tuple[str, ...] = (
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


@dataclass
class SearchDistillConfig:
    map_dir: str
    init_ckpt: str
    out_ckpt: str | None = None
    mode: str = "1v1"
    opponent_ckpt: str | None = None
    num_roots: int = 64
    roots_per_batch: int = 16
    num_branches: int = 8
    lookahead_waves: int = 2
    min_wave: int = 1
    max_wave: int = 18
    max_waves: int = 21
    search_temp: float = 1.35
    opp_temp: float = 1.0
    min_margin: float = 0.02
    distill_epochs: int = 4
    batch_size: int = 256
    lr: float = 1e-4
    value_coef: float = 0.25
    anchor_kl_coef: float = 0.02
    max_grad_norm: float = 0.5
    eval_games: int = 16
    base_seed: int = 2000
    device: str = "auto"
    num_threads: int | None = None
    collection_envs: int = 16
    max_collect_steps: int = 2500
    max_rollout_steps: int = 500


def collect_root_snapshots(
    cfg: SearchDistillConfig,
    model: Ltd2ActorCritic,
    opp_model: Ltd2ActorCritic | None,
    dev: torch.device,
) -> list[tuple[int, int, ltd2_env_rs.PyEnvSnapshot]]:
    """Collects `(root_slot, root_wave, PyEnvSnapshot)` tuples at clean Build-phase decision points."""
    n_envs = max(1, cfg.collection_envs)
    vec = ltd2_env_rs.PyVecEnv(
        cfg.map_dir,
        mode=cfg.mode,
        num_envs=n_envs,
        base_seed=cfg.base_seed,
        max_waves=cfg.max_waves,
        auto_reset=True,
        num_threads=cfg.num_threads,
    )
    state = vec.reset_all()
    rng = np.random.default_rng(cfg.base_seed)
    roots: list[tuple[int, int, ltd2_env_rs.PyEnvSnapshot]] = []
    seen_env_wave: list[int] = [-1] * n_envs

    model.eval()
    if opp_model is not None:
        opp_model.eval()

    for _step in range(cfg.max_collect_steps):
        if len(roots) >= cfg.num_roots:
            break

        slots = state["current_slots"]
        waves = state["waves"]
        phases = state["phases"]
        at_mask = state["action_types"]

        order = rng.permutation(n_envs)
        for ei in order:
            ei_i = int(ei)
            w = int(waves[ei_i])
            s = int(slots[ei_i])
            if (
                int(phases[ei_i]) == 0
                and s == 1
                and cfg.min_wave <= w <= cfg.max_wave
                and not bool(at_mask[ei_i, int(ActionType.CHOOSE_VARIANT)])
                and seen_env_wave[ei_i] != w
            ):
                seen_env_wave[ei_i] = w
                roots.append((s, w, vec.snapshot_env(ei_i)))
                if len(roots) >= cfg.num_roots:
                    break

        if len(roots) >= cfg.num_roots:
            break

        obs_t = torch.as_tensor(state["obs"], device=dev, dtype=torch.float32)
        masks_t = masks_np_to_torch(state, dev)
        is_opp = (slots > 4) & (opp_model is not None)

        at_np = np.zeros(n_envs, dtype=np.uint8)
        a0_np = np.zeros(n_envs, dtype=np.int32)
        a1_np = np.zeros(n_envs, dtype=np.int32)

        pol_idx = np.flatnonzero(~is_opp)
        if len(pol_idx) > 0:
            idx_t = torch.as_tensor(pol_idx, device=dev, dtype=torch.long)
            sub_masks = {k: v[idx_t] for k, v in masks_t.items()}
            with torch.inference_mode():
                at_t, a0_t, a1_t, _, _, _ = model.act(
                    obs_t[idx_t], sub_masks, deterministic=False, need_entropy=False
                )
            act_cpu = torch.stack([at_t, a0_t, a1_t], dim=-1).cpu().numpy()
            at_np[pol_idx] = act_cpu[:, 0].astype(np.uint8)
            a0_np[pol_idx] = act_cpu[:, 1].astype(np.int32)
            a1_np[pol_idx] = act_cpu[:, 2].astype(np.int32)

        if opp_model is not None and is_opp.any():
            opp_idx = np.flatnonzero(is_opp)
            idx_t = torch.as_tensor(opp_idx, device=dev, dtype=torch.long)
            sub_masks = {k: v[idx_t] for k, v in masks_t.items()}
            with torch.inference_mode():
                at_t, a0_t, a1_t, _, _, _ = opp_model.act(
                    obs_t[idx_t], sub_masks, deterministic=False, need_entropy=False
                )
            act_cpu = torch.stack([at_t, a0_t, a1_t], dim=-1).cpu().numpy()
            at_np[opp_idx] = act_cpu[:, 0].astype(np.uint8)
            a0_np[opp_idx] = act_cpu[:, 1].astype(np.int32)
            a1_np[opp_idx] = act_cpu[:, 2].astype(np.int32)

        state = vec.step_all(at_np, a0_np, a1_np)
        dones = state["dones"]
        for ei_i in range(n_envs):
            if bool(dones[ei_i]):
                seen_env_wave[ei_i] = -1

    return roots


def search_and_extract_targets(
    cfg: SearchDistillConfig,
    roots: list[tuple[int, int, ltd2_env_rs.PyEnvSnapshot]],
    model: Ltd2ActorCritic,
    opp_model: Ltd2ActorCritic | None,
    dev: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Runs parallel lookahead branches from each root and extracts winning root-wave targets."""
    k_branches = max(2, cfg.num_branches)
    chunk_roots = max(1, cfg.roots_per_batch)

    obs_chunks: list[np.ndarray] = []
    mask_chunks: dict[str, list[np.ndarray]] = {k: [] for k in MASK_KEYS}
    atype_list: list[int] = []
    arg0_list: list[int] = []
    arg1_list: list[int] = []
    weight_list: list[float] = []
    vtarget_list: list[float] = []

    improved_roots = 0
    margin_sum = 0.0
    evaluated_roots = 0

    model.eval()
    if opp_model is not None:
        opp_model.eval()

    for r_start in range(0, len(roots), chunk_roots):
        chunk = roots[r_start : r_start + chunk_roots]
        n_roots_chunk = len(chunk)
        total_b = n_roots_chunk * k_branches

        snaps: list[ltd2_env_rs.PyEnvSnapshot] = []
        root_slots = np.empty(total_b, dtype=np.int32)
        root_waves = np.empty(total_b, dtype=np.int32)
        is_baseline = np.zeros(total_b, dtype=bool)
        for ri, (rs, rw, snap) in enumerate(chunk):
            for bi in range(k_branches):
                idx_b = ri * k_branches + bi
                snaps.append(snap.clone_snapshot())
                root_slots[idx_b] = rs
                root_waves[idx_b] = rw
                is_baseline[idx_b] = bi == 0

        vec = ltd2_env_rs.PyVecEnv.from_snapshots(
            snaps, auto_reset=False, num_threads=cfg.num_threads
        )
        state = vec.observe_all()

        done_b = np.zeros(total_b, dtype=bool)
        winner_b = np.zeros(total_b, dtype=np.int8)
        settled_b = np.zeros(total_b, dtype=bool)
        first_action_done = np.zeros(total_b, dtype=bool)

        saved_states: list[dict[str, np.ndarray]] = []
        branch_traces: list[list[tuple[int, int, int, int]]] = [[] for _ in range(total_b)]

        for _step in range(cfg.max_rollout_steps):
            slots = state["current_slots"]
            waves = state["waves"]
            horizon_reached = (~done_b) & (waves >= root_waves + cfg.lookahead_waves) & (
                slots == root_slots
            )
            settled_b |= done_b | horizon_reached
            if bool(settled_b.all()):
                break

            step_idx = len(saved_states)
            saved_states.append(state)

            obs_t = torch.as_tensor(state["obs"], device=dev, dtype=torch.float32)
            masks_t = masks_np_to_torch(state, dev)

            at_np = np.zeros(total_b, dtype=np.uint8)
            a0_np = np.zeros(total_b, dtype=np.int32)
            a1_np = np.zeros(total_b, dtype=np.int32)

            active = ~settled_b
            root_team_west = root_slots <= 4
            cur_west = slots <= 4
            is_opp = active & (cur_west != root_team_west) & (opp_model is not None)
            is_root_turn = active & (slots == root_slots) & (waves == root_waves)

            # Group 1: baseline greedy root-wave turn (or deterministic if opp not separate)
            greedy_mask = active & is_root_turn & is_baseline
            # Group 2: diversified exploratory root-wave turn
            explore_mask = active & is_root_turn & (~is_baseline)
            # Group 3: opponent turn when separate opponent_ckpt provided
            # Group 4: remaining learner-model turns (later waves / teammate / self-play opponent)
            other_pol_mask = active & (~greedy_mask) & (~explore_mask) & (~is_opp)

            if greedy_mask.any():
                g_idx = np.flatnonzero(greedy_mask)
                idx_t = torch.as_tensor(g_idx, device=dev, dtype=torch.long)
                sub_m = {k: v[idx_t] for k, v in masks_t.items()}
                with torch.inference_mode():
                    at_t, a0_t, a1_t, _, _, _ = model.act(
                        obs_t[idx_t], sub_m, deterministic=True, need_entropy=False
                    )
                act_cpu = torch.stack([at_t, a0_t, a1_t], dim=-1).cpu().numpy()
                at_np[g_idx] = act_cpu[:, 0].astype(np.uint8)
                a0_np[g_idx] = act_cpu[:, 1].astype(np.int32)
                a1_np[g_idx] = act_cpu[:, 2].astype(np.int32)

            if explore_mask.any():
                e_idx = np.flatnonzero(explore_mask)
                idx_t = torch.as_tensor(e_idx, device=dev, dtype=torch.long)
                sub_m = {k: v[idx_t] for k, v in masks_t.items()}

                # Force distinct legal initial action types across branches 1..K-1 on their first move
                # so Build/Upgrade/Worker/Merc lines are always explored even under peaked BC priors.
                first_diversify = [pos for pos, bi in enumerate(e_idx) if not first_action_done[bi]]
                if first_diversify:
                    at_override = sub_m["action_types"].clone()
                    at_cpu_mask = state["action_types"]
                    for pos in first_diversify:
                        bi = int(e_idx[pos])
                        branch_k = bi % k_branches
                        legal_types = np.flatnonzero(at_cpu_mask[bi])
                        if len(legal_types) > 1:
                            chosen_at = int(legal_types[(branch_k - 1) % len(legal_types)])
                            at_override[pos].zero_()
                            at_override[pos, chosen_at] = True
                    sub_m = dict(sub_m)
                    sub_m["action_types"] = at_override

                with torch.inference_mode():
                    at_t, a0_t, a1_t, _, _, _ = model.act(
                        obs_t[idx_t],
                        sub_m,
                        deterministic=False,
                        need_entropy=False,
                        temperature=cfg.search_temp,
                    )
                act_cpu = torch.stack([at_t, a0_t, a1_t], dim=-1).cpu().numpy()
                at_np[e_idx] = act_cpu[:, 0].astype(np.uint8)
                a0_np[e_idx] = act_cpu[:, 1].astype(np.int32)
                a1_np[e_idx] = act_cpu[:, 2].astype(np.int32)

            if other_pol_mask.any():
                o_idx = np.flatnonzero(other_pol_mask)
                idx_t = torch.as_tensor(o_idx, device=dev, dtype=torch.long)
                sub_m = {k: v[idx_t] for k, v in masks_t.items()}
                with torch.inference_mode():
                    at_t, a0_t, a1_t, _, _, _ = model.act(
                        obs_t[idx_t],
                        sub_m,
                        deterministic=False,
                        need_entropy=False,
                        temperature=cfg.opp_temp,
                    )
                act_cpu = torch.stack([at_t, a0_t, a1_t], dim=-1).cpu().numpy()
                at_np[o_idx] = act_cpu[:, 0].astype(np.uint8)
                a0_np[o_idx] = act_cpu[:, 1].astype(np.int32)
                a1_np[o_idx] = act_cpu[:, 2].astype(np.int32)

            if opp_model is not None and is_opp.any():
                op_idx = np.flatnonzero(is_opp)
                idx_t = torch.as_tensor(op_idx, device=dev, dtype=torch.long)
                sub_m = {k: v[idx_t] for k, v in masks_t.items()}
                with torch.inference_mode():
                    at_t, a0_t, a1_t, _, _, _ = opp_model.act(
                        obs_t[idx_t],
                        sub_m,
                        deterministic=False,
                        need_entropy=False,
                        temperature=cfg.opp_temp,
                    )
                act_cpu = torch.stack([at_t, a0_t, a1_t], dim=-1).cpu().numpy()
                at_np[op_idx] = act_cpu[:, 0].astype(np.uint8)
                a0_np[op_idx] = act_cpu[:, 1].astype(np.int32)
                a1_np[op_idx] = act_cpu[:, 2].astype(np.int32)

            for bi in np.flatnonzero(is_root_turn):
                bi_i = int(bi)
                first_action_done[bi_i] = True
                branch_traces[bi_i].append(
                    (step_idx, int(at_np[bi_i]), int(a0_np[bi_i]), int(a1_np[bi_i]))
                )

            state = vec.step_all(at_np, a0_np, a1_np)
            newly_done = state["dones"] & (~done_b)
            if newly_done.any():
                winner_b = np.where(newly_done, state["winners"], winner_b)
                done_b |= newly_done

        # Score leaf states: exact +/-1/0 on terminal games, else clipped critic V(s).
        with torch.inference_mode():
            leaf_vals = (
                model.value(torch.as_tensor(state["obs"], device=dev, dtype=torch.float32))
                .float()
                .cpu()
                .numpy()
            )
        scores = np.empty(total_b, dtype=np.float32)
        for bi_i in range(total_b):
            if done_b[bi_i]:
                w = int(winner_b[bi_i])
                if w == 0:
                    scores[bi_i] = 0.0
                elif (w == 1 and int(root_slots[bi_i]) <= 4) or (
                    w == -1 and int(root_slots[bi_i]) > 4
                ):
                    scores[bi_i] = 1.0
                else:
                    scores[bi_i] = -1.0
            else:
                scores[bi_i] = float(np.clip(leaf_vals[bi_i], -1.0, 1.0))

        for ri in range(n_roots_chunk):
            evaluated_roots += 1
            base_idx = ri * k_branches
            base_score = float(scores[base_idx])
            sub_scores = scores[base_idx : base_idx + k_branches]
            best_rel = int(np.argmax(sub_scores))
            best_idx = base_idx + best_rel
            best_score = float(sub_scores[best_rel])
            margin = best_score - base_score

            tr = branch_traces[best_idx]
            if not tr or margin < cfg.min_margin:
                continue

            improved_roots += 1
            margin_sum += margin
            weight = 1.0 + max(0.0, margin)

            step_ids = np.asarray([item[0] for item in tr], dtype=np.int64)
            # Extract per-step slices for this winning branch.
            b_obs = np.stack([saved_states[sid]["obs"][best_idx] for sid in step_ids], axis=0)
            obs_chunks.append(b_obs.astype(np.float32))
            for k in MASK_KEYS:
                b_m = np.stack([saved_states[sid][k][best_idx] for sid in step_ids], axis=0)
                mask_chunks[k].append(b_m)
            for _sid, at_v, a0_v, a1_v in tr:
                atype_list.append(at_v)
                arg0_list.append(a0_v)
                arg1_list.append(a1_v)
                weight_list.append(weight)
                vtarget_list.append(best_score)

    if not obs_chunks:
        return {}, {
            "evaluated_roots": evaluated_roots,
            "improved_roots": 0,
            "mean_margin": 0.0,
            "num_targets": 0,
        }

    dataset: dict[str, Any] = {
        "obs": np.concatenate(obs_chunks, axis=0),
        "atype": np.asarray(atype_list, dtype=np.int64),
        "arg0": np.asarray(arg0_list, dtype=np.int64),
        "arg1": np.asarray(arg1_list, dtype=np.int64),
        "weights": np.asarray(weight_list, dtype=np.float32),
        "value_target": np.asarray(vtarget_list, dtype=np.float32),
    }
    for k in MASK_KEYS:
        dataset[k] = np.concatenate(mask_chunks[k], axis=0)

    return dataset, {
        "evaluated_roots": evaluated_roots,
        "improved_roots": improved_roots,
        "mean_margin": float(margin_sum / max(1, improved_roots)),
        "num_targets": int(dataset["obs"].shape[0]),
    }


def run_search_distillation(cfg: SearchDistillConfig) -> tuple[Ltd2ActorCritic, dict[str, Any]]:
    """Collects live states, searches lookahead branches in Rust, and distills winning lines."""
    t0 = time.perf_counter()
    dev = _select_device(cfg.device)
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(cfg.base_seed)

    model, init_extra = load_checkpoint(cfg.init_ckpt, device=dev)
    anchor_model, _ = load_checkpoint(cfg.init_ckpt, device=dev)
    anchor_model.eval()
    for p in anchor_model.parameters():
        p.requires_grad_(False)

    opp_model: Ltd2ActorCritic | None = None
    if cfg.opponent_ckpt:
        opp_model, _ = load_checkpoint(cfg.opponent_ckpt, device=dev)
        opp_model.eval()
        for p in opp_model.parameters():
            p.requires_grad_(False)

    roots = collect_root_snapshots(cfg, model, opp_model, dev)
    dataset, search_stats = search_and_extract_targets(cfg, roots, model, opp_model, dev)

    n = int(search_stats["num_targets"])
    epoch_losses: list[float] = []
    if n > 0:
        obs_t = torch.from_numpy(dataset["obs"]).to(dev)
        atype_t = torch.from_numpy(dataset["atype"]).to(dev)
        arg0_t = torch.from_numpy(dataset["arg0"]).to(dev)
        arg1_t = torch.from_numpy(dataset["arg1"]).to(dev)
        weight_t = torch.from_numpy(dataset["weights"]).to(dev)
        vt_t = torch.from_numpy(dataset["value_target"]).to(dev)
        masks_t = {k: torch.from_numpy(dataset[k]).to(dev) for k in MASK_KEYS}

        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
        mb = min(cfg.batch_size, n)

        model.train()
        for _ep in range(1, cfg.distill_epochs + 1):
            perm = torch.randperm(n, device=dev)
            loss_sum = 0.0
            batches = 0
            for start in range(0, n, mb):
                idx = perm[start : start + mb]
                mb_masks = {k: v[idx] for k, v in masks_t.items()}
                loss, _ = model.masked_distillation_loss(
                    obs_t[idx],
                    mb_masks,
                    atype_t[idx],
                    arg0_t[idx],
                    arg1_t[idx],
                    weights=weight_t[idx],
                    value_target=vt_t[idx],
                    value_coef=cfg.value_coef,
                )
                if cfg.anchor_kl_coef > 0.0:
                    kl = model.kl_action_type_to(anchor_model, obs_t[idx], mb_masks)
                    loss = loss + cfg.anchor_kl_coef * kl

                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite search distillation loss: {loss.item()}")

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                opt.step()
                loss_sum += float(loss.item())
                batches += 1
            epoch_losses.append(loss_sum / max(1, batches))

    eval_vs_init: dict[str, Any] | None = None
    if cfg.eval_games > 0:
        eval_vs_init = evaluate_vs_model(
            model=model,
            opponent_model=anchor_model,
            map_dir=cfg.map_dir,
            mode=cfg.mode,
            games=cfg.eval_games,
            device=str(dev),
            max_waves=cfg.max_waves,
            num_threads=cfg.num_threads,
        )

    if cfg.out_ckpt:
        save_checkpoint(
            cfg.out_ckpt,
            model,
            extra={
                **init_extra,
                "distill_search": {
                    **search_stats,
                    "epoch_losses": epoch_losses,
                    "eval_vs_init": eval_vs_init,
                    "config": asdict(cfg),
                },
            },
        )

    summary = {
        **search_stats,
        "roots_collected": len(roots),
        "epoch_losses": epoch_losses,
        "eval_vs_init": eval_vs_init,
        "elapsed_secs": float(time.perf_counter() - t0),
    }
    return model, summary
