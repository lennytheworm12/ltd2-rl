"""Parallel multi-wave lookahead search distillation, sharded offline dataset pipeline, and soft teacher warm-start."""

from __future__ import annotations

import contextlib
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import ltd2_env_rs
import numpy as np
import torch
import torch.nn.functional as F

from ltd2_rl.action_codec import ActionType
from ltd2_rl.model import (
    V2_EXTRA_KEYS,
    Ltd2ActorCritic,
    PolicyConfig,
    _safe_masked_logits,
    load_checkpoint,
    masks_np_to_torch,
    save_checkpoint,
    slice_v2_extras,
    v2_extras_np_to_torch,
)
from ltd2_rl.ppo import (
    _bootstrap_value_for_slot,
    _select_device,
    evaluate_vs_model,
    evaluate_vs_platinum,
)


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
    opponent_platinum: bool = False
    student_ckpt: str | None = None
    student_arch: str | None = None  # None = fine-tune init_ckpt; "v2" = fresh v2 student from teacher search
    student_hidden_dim: int = 640
    student_num_blocks: int = 5
    student_spatial_channels: int = 112
    student_spatial_blocks: int = 4
    student_unit_emb_dim: int = 32
    student_value_bins: int = 51
    student_aux_leak_head: bool = False
    student_use_entity_transformer: bool = True
    student_entity_dim: int = 192
    student_entity_layers: int = 2
    student_entity_heads: int = 4
    student_max_entities: int = 96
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
    eval_vs_platinum: bool = False
    base_seed: int = 2000
    device: str = "auto"
    use_amp: bool = False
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

    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (cfg.use_amp and dev.type == "cuda")
        else contextlib.nullcontext()
    )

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
        extras_t = v2_extras_np_to_torch(state, dev)
        masks_t = masks_np_to_torch(state, dev)
        use_plat_opp = cfg.opponent_platinum and opp_model is None
        is_opp = (slots > 4) & ((opp_model is not None) | use_plat_opp)

        at_np = np.zeros(n_envs, dtype=np.uint8)
        a0_np = np.zeros(n_envs, dtype=np.int32)
        a1_np = np.zeros(n_envs, dtype=np.int32)

        pol_idx = np.flatnonzero(~is_opp)
        if len(pol_idx) > 0:
            idx_t = torch.as_tensor(pol_idx, device=dev, dtype=torch.long)
            sub_masks = {k: v[idx_t] for k, v in masks_t.items()}
            sub_extras = slice_v2_extras(extras_t, idx_t)
            with torch.inference_mode(), amp_ctx:
                at_t, a0_t, a1_t, _, _, _ = model.act(
                    obs_t[idx_t],
                    sub_masks,
                    deterministic=False,
                    need_entropy=False,
                    extras=sub_extras,
                )
            act_cpu = torch.stack([at_t, a0_t, a1_t], dim=-1).cpu().numpy()
            at_np[pol_idx] = act_cpu[:, 0].astype(np.uint8)
            a0_np[pol_idx] = act_cpu[:, 1].astype(np.int32)
            a1_np[pol_idx] = act_cpu[:, 2].astype(np.int32)

        if opp_model is not None and is_opp.any():
            opp_idx = np.flatnonzero(is_opp)
            idx_t = torch.as_tensor(opp_idx, device=dev, dtype=torch.long)
            sub_masks = {k: v[idx_t] for k, v in masks_t.items()}
            sub_extras = slice_v2_extras(extras_t, idx_t)
            with torch.inference_mode(), amp_ctx:
                at_t, a0_t, a1_t, _, _, _ = opp_model.act(
                    obs_t[idx_t],
                    sub_masks,
                    deterministic=False,
                    need_entropy=False,
                    extras=sub_extras,
                )
            act_cpu = torch.stack([at_t, a0_t, a1_t], dim=-1).cpu().numpy()
            at_np[opp_idx] = act_cpu[:, 0].astype(np.uint8)
            a0_np[opp_idx] = act_cpu[:, 1].astype(np.int32)
            a1_np[opp_idx] = act_cpu[:, 2].astype(np.int32)
        elif use_plat_opp and is_opp.any():
            p_at, p_a0, p_a1 = vec.platinum_actions()
            opp_idx = np.flatnonzero(is_opp)
            at_np[opp_idx] = p_at[opp_idx]
            a0_np[opp_idx] = p_a0[opp_idx]
            a1_np[opp_idx] = p_a1[opp_idx]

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
    extra_chunks: dict[str, list[np.ndarray]] = {k: [] for k in V2_EXTRA_KEYS}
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

    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (cfg.use_amp and dev.type == "cuda")
        else contextlib.nullcontext()
    )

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
            extras_t = v2_extras_np_to_torch(state, dev)
            masks_t = masks_np_to_torch(state, dev)

            at_np = np.zeros(total_b, dtype=np.uint8)
            a0_np = np.zeros(total_b, dtype=np.int32)
            a1_np = np.zeros(total_b, dtype=np.int32)

            active = ~settled_b
            root_team_west = root_slots <= 4
            cur_west = slots <= 4
            use_plat_opp = cfg.opponent_platinum and opp_model is None
            is_opp = active & (cur_west != root_team_west) & ((opp_model is not None) | use_plat_opp)
            is_root_turn = active & (slots == root_slots) & (waves == root_waves)

            # Group 1: baseline greedy root-wave turn (or deterministic if opp not separate)
            greedy_mask = active & is_root_turn & is_baseline
            # Group 2: diversified exploratory root-wave turn
            explore_mask = active & is_root_turn & (~is_baseline)
            # Group 3: opponent turn when separate opponent_ckpt or PlatinumBot provided
            # Group 4: remaining learner-model turns (later waves / teammate / self-play opponent)
            other_pol_mask = active & (~greedy_mask) & (~explore_mask) & (~is_opp)

            if greedy_mask.any():
                g_idx = np.flatnonzero(greedy_mask)
                idx_t = torch.as_tensor(g_idx, device=dev, dtype=torch.long)
                sub_m = {k: v[idx_t] for k, v in masks_t.items()}
                sub_e = slice_v2_extras(extras_t, idx_t)
                with torch.inference_mode(), amp_ctx:
                    at_t, a0_t, a1_t, _, _, _ = model.act(
                        obs_t[idx_t],
                        sub_m,
                        deterministic=True,
                        need_entropy=False,
                        extras=sub_e,
                    )
                act_cpu = torch.stack([at_t, a0_t, a1_t], dim=-1).cpu().numpy()
                at_np[g_idx] = act_cpu[:, 0].astype(np.uint8)
                a0_np[g_idx] = act_cpu[:, 1].astype(np.int32)
                a1_np[g_idx] = act_cpu[:, 2].astype(np.int32)

            if explore_mask.any():
                e_idx = np.flatnonzero(explore_mask)
                idx_t = torch.as_tensor(e_idx, device=dev, dtype=torch.long)
                sub_m = {k: v[idx_t] for k, v in masks_t.items()}
                sub_e = slice_v2_extras(extras_t, idx_t)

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

                with torch.inference_mode(), amp_ctx:
                    at_t, a0_t, a1_t, _, _, _ = model.act(
                        obs_t[idx_t],
                        sub_m,
                        deterministic=False,
                        need_entropy=False,
                        temperature=cfg.search_temp,
                        extras=sub_e,
                    )
                act_cpu = torch.stack([at_t, a0_t, a1_t], dim=-1).cpu().numpy()
                at_np[e_idx] = act_cpu[:, 0].astype(np.uint8)
                a0_np[e_idx] = act_cpu[:, 1].astype(np.int32)
                a1_np[e_idx] = act_cpu[:, 2].astype(np.int32)

            if other_pol_mask.any():
                o_idx = np.flatnonzero(other_pol_mask)
                idx_t = torch.as_tensor(o_idx, device=dev, dtype=torch.long)
                sub_m = {k: v[idx_t] for k, v in masks_t.items()}
                sub_e = slice_v2_extras(extras_t, idx_t)
                with torch.inference_mode(), amp_ctx:
                    at_t, a0_t, a1_t, _, _, _ = model.act(
                        obs_t[idx_t],
                        sub_m,
                        deterministic=False,
                        need_entropy=False,
                        temperature=cfg.opp_temp,
                        extras=sub_e,
                    )
                act_cpu = torch.stack([at_t, a0_t, a1_t], dim=-1).cpu().numpy()
                at_np[o_idx] = act_cpu[:, 0].astype(np.uint8)
                a0_np[o_idx] = act_cpu[:, 1].astype(np.int32)
                a1_np[o_idx] = act_cpu[:, 2].astype(np.int32)

            if opp_model is not None and is_opp.any():
                op_idx = np.flatnonzero(is_opp)
                idx_t = torch.as_tensor(op_idx, device=dev, dtype=torch.long)
                sub_m = {k: v[idx_t] for k, v in masks_t.items()}
                sub_e = slice_v2_extras(extras_t, idx_t)
                with torch.inference_mode(), amp_ctx:
                    at_t, a0_t, a1_t, _, _, _ = opp_model.act(
                        obs_t[idx_t],
                        sub_m,
                        deterministic=False,
                        need_entropy=False,
                        temperature=cfg.opp_temp,
                        extras=sub_e,
                    )
                act_cpu = torch.stack([at_t, a0_t, a1_t], dim=-1).cpu().numpy()
                at_np[op_idx] = act_cpu[:, 0].astype(np.uint8)
                a0_np[op_idx] = act_cpu[:, 1].astype(np.int32)
                a1_np[op_idx] = act_cpu[:, 2].astype(np.int32)
            elif use_plat_opp and is_opp.any():
                p_at, p_a0, p_a1 = vec.platinum_actions()
                op_idx = np.flatnonzero(is_opp)
                at_np[op_idx] = p_at[op_idx]
                a0_np[op_idx] = p_a0[op_idx]
                a1_np[op_idx] = p_a1[op_idx]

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

        # Score leaf states: exact +/-1/0 on terminal games, else clipped critic V(s)
        # flipped into `root_slots`' team perspective.
        with torch.inference_mode(), amp_ctx:
            leaf_vals = (
                model.value(
                    torch.as_tensor(state["obs"], device=dev, dtype=torch.float32),
                    extras=v2_extras_np_to_torch(state, dev),
                )
                .float()
                .cpu()
                .numpy()
            )
        leaf_slots = state["current_slots"]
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
                v_root = _bootstrap_value_for_slot(
                    float(leaf_vals[bi_i]), int(leaf_slots[bi_i]), int(root_slots[bi_i])
                )
                scores[bi_i] = float(np.clip(v_root, -1.0, 1.0))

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
            weight = (1.0 + max(0.0, margin)) / max(1, len(tr))

            step_ids = np.asarray([item[0] for item in tr], dtype=np.int64)
            # Extract per-step slices for this winning branch.
            b_obs = np.stack([saved_states[sid]["obs"][best_idx] for sid in step_ids], axis=0)
            obs_chunks.append(b_obs.astype(np.float32))
            for ek in V2_EXTRA_KEYS:
                if ek in saved_states[0]:
                    b_ex = np.stack([saved_states[sid][ek][best_idx] for sid in step_ids], axis=0)
                    extra_chunks[ek].append(b_ex)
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
    for ek in V2_EXTRA_KEYS:
        if extra_chunks[ek]:
            dataset[ek] = np.concatenate(extra_chunks[ek], axis=0)
    for k in MASK_KEYS:
        dataset[k] = np.concatenate(mask_chunks[k], axis=0)

    return dataset, {
        "evaluated_roots": evaluated_roots,
        "improved_roots": improved_roots,
        "mean_margin": float(margin_sum / max(1, improved_roots)),
        "num_targets": int(dataset["obs"].shape[0]),
    }


_SHARD_EXTRA_SAVE_DTYPES: dict[str, Any] = {
    "unit_id_grid": np.uint16,
    "buff_bits": np.uint16,
    "buff_stacks": np.uint8,
    "wave_history": np.float32,
    "live_combat": np.float32,
    "tower_cells": np.int16,
}

_SHARD_EXTRA_LOAD_DTYPES: dict[str, Any] = {
    "unit_id_grid": np.int32,
    "buff_bits": np.int32,
    "buff_stacks": np.uint8,
    "wave_history": np.float32,
    "live_combat": np.float32,
    "tower_cells": np.int32,
}


def save_distill_shard(shard_path: str | Path, dataset: dict[str, np.ndarray]) -> dict[str, Any]:
    """Saves a search/distillation dataset shard in compact float16/uint16/int16/bool NPZ format."""
    p = Path(shard_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "obs": dataset["obs"].astype(np.float16),
        "atype": dataset["atype"].astype(np.uint8),
        "arg0": dataset["arg0"].astype(np.int16),
        "arg1": dataset["arg1"].astype(np.int16),
        "weights": dataset["weights"].astype(np.float32),
        "value_target": dataset["value_target"].astype(np.float32),
    }
    for ek, dt in _SHARD_EXTRA_SAVE_DTYPES.items():
        if ek in dataset:
            payload[ek] = dataset[ek].astype(dt)
    for k in MASK_KEYS:
        payload[k] = dataset[k].astype(np.bool_)
    np.savez_compressed(p, **payload)
    return {"path": str(p), "num_samples": int(dataset["obs"].shape[0])}


def load_distill_shard(shard_path: str | Path) -> dict[str, np.ndarray]:
    """Loads a saved distillation shard back into training-ready numpy arrays."""
    raw = np.load(shard_path)
    out: dict[str, np.ndarray] = {
        "obs": raw["obs"].astype(np.float32),
        "atype": raw["atype"].astype(np.int64),
        "arg0": raw["arg0"].astype(np.int64),
        "arg1": raw["arg1"].astype(np.int64),
        "weights": raw["weights"].astype(np.float32),
        "value_target": raw["value_target"].astype(np.float32),
    }
    for ek, dt in _SHARD_EXTRA_LOAD_DTYPES.items():
        if ek in raw:
            out[ek] = raw[ek].astype(dt)
    for k in MASK_KEYS:
        out[k] = raw[k].astype(np.bool_)
    return out


def _build_student_model(
    cfg: SearchDistillConfig, dev: torch.device
) -> tuple[Ltd2ActorCritic, dict[str, Any]]:
    if cfg.student_ckpt:
        return load_checkpoint(cfg.student_ckpt, device=dev)
    if cfg.student_arch is None:
        return load_checkpoint(cfg.init_ckpt, device=dev)
    bridge = ltd2_env_rs.EnvBridge(cfg.map_dir)
    if cfg.student_arch == "v2":
        pol_cfg = PolicyConfig.v2_from_bridge(
            bridge,
            hidden_dim=cfg.student_hidden_dim,
            num_blocks=cfg.student_num_blocks,
            spatial_channels=cfg.student_spatial_channels,
            spatial_blocks=cfg.student_spatial_blocks,
            unit_emb_dim=cfg.student_unit_emb_dim,
            value_bins=cfg.student_value_bins,
            aux_leak_head=cfg.student_aux_leak_head,
            use_entity_transformer=cfg.student_use_entity_transformer,
            entity_dim=cfg.student_entity_dim,
            entity_layers=cfg.student_entity_layers,
            entity_heads=cfg.student_entity_heads,
            max_entities=cfg.student_max_entities,
        )
    else:
        pol_cfg = PolicyConfig.from_bridge(
            bridge,
            hidden_dim=cfg.student_hidden_dim,
            num_blocks=cfg.student_num_blocks,
            use_spatial=True,
            spatial_channels=cfg.student_spatial_channels,
            arch_version="v1",
            value_bins=cfg.student_value_bins,
            aux_leak_head=cfg.student_aux_leak_head,
        )
    return Ltd2ActorCritic(pol_cfg).to(dev), {"student_arch": cfg.student_arch}


def generate_search_shards(
    cfg: SearchDistillConfig,
    shard_dir: str | Path,
    roots_per_shard: int = 256,
) -> dict[str, Any]:
    """Generates offline lookahead-verified transition shards locally on PC CPU (0 Colab CU)."""
    t0 = time.perf_counter()
    dev = _select_device(cfg.device)
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(cfg.base_seed)

    teacher, _ = load_checkpoint(cfg.init_ckpt, device=dev)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    opp_model: Ltd2ActorCritic | None = None
    if cfg.opponent_ckpt:
        opp_model, _ = load_checkpoint(cfg.opponent_ckpt, device=dev)
        opp_model.eval()
        for p in opp_model.parameters():
            p.requires_grad_(False)

    out_dir = Path(shard_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("shard_*.npz"))
    shard_idx = len(existing)

    remaining = cfg.num_roots
    total_targets = 0
    total_improved = 0
    total_eval_roots = 0
    shards_written: list[dict[str, Any]] = []

    while remaining > 0:
        n_this = min(remaining, max(1, roots_per_shard))
        sub_cfg = SearchDistillConfig(**{**asdict(cfg), "num_roots": n_this, "base_seed": cfg.base_seed + shard_idx * 10_000})
        roots = collect_root_snapshots(sub_cfg, teacher, opp_model, dev)
        dataset, stats = search_and_extract_targets(sub_cfg, roots, teacher, opp_model, dev)
        total_eval_roots += int(stats["evaluated_roots"])
        total_improved += int(stats["improved_roots"])
        if int(stats["num_targets"]) > 0:
            sp = out_dir / f"shard_{shard_idx:05d}.npz"
            info = save_distill_shard(sp, dataset)
            shards_written.append(info)
            total_targets += int(info["num_samples"])
            shard_idx += 1
        remaining -= n_this
        print(
            f"[search-shards] shard={shard_idx} roots={total_eval_roots}/{cfg.num_roots} "
            f"improved={total_improved} targets={total_targets} "
            f"elapsed={time.perf_counter() - t0:.0f}s",
            flush=True,
        )

    manifest = {
        "mode": cfg.mode,
        "teacher_ckpt": cfg.init_ckpt,
        "shards": shards_written,
        "total_targets": total_targets,
        "evaluated_roots": total_eval_roots,
        "improved_roots": total_improved,
        "elapsed_secs": float(time.perf_counter() - t0),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def train_from_shards(
    cfg: SearchDistillConfig,
    shard_dir: str | Path,
) -> tuple[Ltd2ActorCritic, dict[str, Any]]:
    """Trains a v2 (or v1) model + HL-Gauss critic for multiple epochs over offline shards (Colab or local GPU)."""
    t0 = time.perf_counter()
    dev = _select_device(cfg.device)
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (cfg.use_amp and dev.type == "cuda")
        else contextlib.nullcontext()
    )
    torch.manual_seed(cfg.base_seed)

    shard_paths = sorted(Path(shard_dir).glob("shard_*.npz"))
    if not shard_paths:
        raise FileNotFoundError(f"no shard_*.npz files found in {shard_dir}")

    student, init_extra = _build_student_model(cfg, dev)
    anchor_model: Ltd2ActorCritic | None = None
    if cfg.anchor_kl_coef > 0.0 and cfg.init_ckpt:
        anchor_model, _ = load_checkpoint(cfg.init_ckpt, device=dev)
        anchor_model.eval()
        for p in anchor_model.parameters():
            p.requires_grad_(False)

    try:
        opt = torch.optim.AdamW(
            student.parameters(), lr=cfg.lr, weight_decay=1e-4, fused=(dev.type == "cuda")
        )
    except TypeError:
        opt = torch.optim.AdamW(student.parameters(), lr=cfg.lr, weight_decay=1e-4)
    total_epochs = max(1, cfg.distill_epochs)
    epoch_losses: list[float] = []
    epoch_entropies: list[float] = []
    total_samples = 0
    rng = np.random.default_rng(cfg.base_seed)

    for ep in range(1, total_epochs + 1):
        # Cosine LR decay across epochs (down to 10% of initial LR).
        cos_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / max(1, total_epochs)))
        for pg in opt.param_groups:
            pg["lr"] = cfg.lr * cos_mult

        order = rng.permutation(len(shard_paths))
        loss_sum = 0.0
        ent_sum = 0.0
        batches = 0
        student.train()

        for si in order:
            ds = load_distill_shard(shard_paths[int(si)])
            n = int(ds["obs"].shape[0])
            if ep == 1:
                total_samples += n
            obs_t = torch.from_numpy(ds["obs"]).to(dev)
            extras_t = v2_extras_np_to_torch(ds, dev)
            atype_t = torch.from_numpy(ds["atype"]).to(dev)
            arg0_t = torch.from_numpy(ds["arg0"]).to(dev)
            arg1_t = torch.from_numpy(ds["arg1"]).to(dev)
            weight_t = torch.from_numpy(ds["weights"]).to(dev)
            vt_t = torch.from_numpy(ds["value_target"]).to(dev)
            masks_t = {k: torch.from_numpy(ds[k]).to(dev) for k in MASK_KEYS}

            perm = torch.randperm(n, device=dev)
            mb = min(cfg.batch_size, n)
            for start in range(0, n, mb):
                idx = perm[start : start + mb]
                mb_masks = {k: v[idx] for k, v in masks_t.items()}
                mb_extras = slice_v2_extras(extras_t, idx)
                with amp_ctx:
                    loss, stats = student.masked_distillation_loss(
                        obs_t[idx],
                        mb_masks,
                        atype_t[idx],
                        arg0_t[idx],
                        arg1_t[idx],
                        weights=weight_t[idx],
                        value_target=vt_t[idx],
                        value_coef=cfg.value_coef,
                        extras=mb_extras,
                    )
                    if anchor_model is not None and cfg.anchor_kl_coef > 0.0:
                        kl = student.kl_action_type_to(
                            anchor_model, obs_t[idx], mb_masks, extras=mb_extras
                        )
                        loss = loss + cfg.anchor_kl_coef * kl

                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite shard distillation loss at epoch {ep}: {loss.item()}")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.max_grad_norm)
                opt.step()
                loss_sum += float(stats["loss"])
                ent_sum += float(stats["entropy"])
                batches += 1

        epoch_losses.append(loss_sum / max(1, batches))
        epoch_entropies.append(ent_sum / max(1, batches))
        print(
            f"[train-shards] ep={ep}/{total_epochs} loss={epoch_losses[-1]:.4f} "
            f"ent={epoch_entropies[-1]:.3f} elapsed={time.perf_counter() - t0:.0f}s",
            flush=True,
        )

    eval_vs_init: dict[str, Any] | None = None
    if cfg.eval_games > 0 and cfg.init_ckpt:
        ref_eval = anchor_model if anchor_model is not None else load_checkpoint(cfg.init_ckpt, device=dev)[0]
        eval_vs_init = evaluate_vs_model(
            model=student,
            opponent_model=ref_eval,
            map_dir=cfg.map_dir,
            mode=cfg.mode,
            games=cfg.eval_games,
            device=str(dev),
            max_waves=cfg.max_waves,
            use_amp=cfg.use_amp,
            num_threads=cfg.num_threads,
        )

    eval_plat: dict[str, Any] | None = None
    if cfg.eval_vs_platinum and cfg.eval_games > 0:
        eval_plat = evaluate_vs_platinum(
            model=student,
            map_dir=cfg.map_dir,
            mode=cfg.mode,
            games=cfg.eval_games,
            device=str(dev),
            max_waves=cfg.max_waves,
            use_amp=cfg.use_amp,
            num_threads=cfg.num_threads,
        )

    summary = {
        "num_shards": len(shard_paths),
        "total_samples": total_samples,
        "epoch_losses": epoch_losses,
        "epoch_entropies": epoch_entropies,
        "eval_vs_init": eval_vs_init,
        "eval_vs_platinum": eval_plat,
        "elapsed_secs": float(time.perf_counter() - t0),
    }
    if cfg.out_ckpt:
        save_checkpoint(cfg.out_ckpt, student, extra={**init_extra, "train_shards": summary})
    return student, summary


def run_search_distillation(cfg: SearchDistillConfig) -> tuple[Ltd2ActorCritic, dict[str, Any]]:
    """Collects live states, searches lookahead branches in Rust, and distills winning lines."""
    t0 = time.perf_counter()
    dev = _select_device(cfg.device)
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (cfg.use_amp and dev.type == "cuda")
        else contextlib.nullcontext()
    )
    torch.manual_seed(cfg.base_seed)

    teacher_model, _ = load_checkpoint(cfg.init_ckpt, device=dev)
    teacher_model.eval()
    for p in teacher_model.parameters():
        p.requires_grad_(False)

    model, init_extra = _build_student_model(cfg, dev)

    opp_model: Ltd2ActorCritic | None = None
    if cfg.opponent_ckpt:
        opp_model, _ = load_checkpoint(cfg.opponent_ckpt, device=dev)
        opp_model.eval()
        for p in opp_model.parameters():
            p.requires_grad_(False)

    roots = collect_root_snapshots(cfg, teacher_model, opp_model, dev)
    dataset, search_stats = search_and_extract_targets(cfg, roots, teacher_model, opp_model, dev)

    n = int(search_stats["num_targets"])
    epoch_losses: list[float] = []
    if n > 0:
        obs_t = torch.from_numpy(dataset["obs"]).to(dev)
        extras_t = v2_extras_np_to_torch(dataset, dev)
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
                mb_extras = slice_v2_extras(extras_t, idx)
                with amp_ctx:
                    loss, _ = model.masked_distillation_loss(
                        obs_t[idx],
                        mb_masks,
                        atype_t[idx],
                        arg0_t[idx],
                        arg1_t[idx],
                        weights=weight_t[idx],
                        value_target=vt_t[idx],
                        value_coef=cfg.value_coef,
                        extras=mb_extras,
                    )
                    if cfg.anchor_kl_coef > 0.0:
                        kl = model.kl_action_type_to(
                            teacher_model, obs_t[idx], mb_masks, extras=mb_extras
                        )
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
            opponent_model=teacher_model,
            map_dir=cfg.map_dir,
            mode=cfg.mode,
            games=cfg.eval_games,
            device=str(dev),
            max_waves=cfg.max_waves,
            use_amp=cfg.use_amp,
            num_threads=cfg.num_threads,
        )

    eval_plat: dict[str, Any] | None = None
    if cfg.eval_vs_platinum and cfg.eval_games > 0:
        eval_plat = evaluate_vs_platinum(
            model=model,
            map_dir=cfg.map_dir,
            mode=cfg.mode,
            games=cfg.eval_games,
            device=str(dev),
            max_waves=cfg.max_waves,
            use_amp=cfg.use_amp,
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
                    "eval_vs_platinum": eval_plat,
                    "config": asdict(cfg),
                },
            },
        )

    summary = {
        **search_stats,
        "roots_collected": len(roots),
        "epoch_losses": epoch_losses,
        "eval_vs_init": eval_vs_init,
        "eval_vs_platinum": eval_plat,
        "elapsed_secs": float(time.perf_counter() - t0),
    }
    return model, summary


@dataclass
class SoftDistillConfig:
    """Config for Step C Option 1: soft temperature-scaled teacher warm-start into a v2 student."""

    map_dir: str
    teacher_ckpt: str
    out_ckpt: str | None = None
    mode: str = "2v2"
    num_envs: int = 32
    rollout_steps: int = 256
    rounds: int = 8
    platinum_prob: float = 0.35
    teacher_temp: float = 1.75
    label_smoothing: float = 0.10
    min_entropy: float = 1.0  # Stop early once student entropy hits floor (avoid sharp habit lock-in)
    epochs_per_round: int = 2
    batch_size: int = 256
    lr: float = 3e-4
    lr_end: float | None = None
    init_ckpt: str | None = None
    dagger_prob: float = 0.0
    eval_every: int = 0
    eval_games: int = 16
    eval_seed: int = 5700
    value_coef: float = 0.5
    sub_nll_coef: float = 0.5
    max_grad_norm: float = 1.0
    student_arch: str = "v2"
    hidden_dim: int = 640
    num_blocks: int = 5
    spatial_channels: int = 112
    spatial_blocks: int = 4
    unit_emb_dim: int = 32
    value_bins: int = 51
    aux_leak_head: bool = False
    use_entity_transformer: bool = True
    entity_dim: int = 192
    entity_layers: int = 2
    entity_heads: int = 4
    max_entities: int = 96
    max_waves: int = 21
    base_seed: int = 3000
    device: str = "auto"
    use_amp: bool = False
    num_threads: int | None = None


def run_soft_distillation(cfg: SoftDistillConfig) -> tuple[Ltd2ActorCritic, dict[str, Any]]:
    """Soft-distills macro economy/wave intuition from a teacher into a fresh v2 student at T=1.5-2.0.

    Stops early if policy entropy reaches `cfg.min_entropy` so the v2 student stays plastic for online PPO.
    """
    t0 = time.perf_counter()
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

    is_platinum_teacher = cfg.teacher_ckpt.strip().lower() == "platinum"
    teacher: Ltd2ActorCritic | None = None
    if not is_platinum_teacher:
        teacher, _ = load_checkpoint(cfg.teacher_ckpt, device=dev)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    if cfg.init_ckpt:
        student, _ = load_checkpoint(cfg.init_ckpt, device=dev)
    else:
        bridge = ltd2_env_rs.EnvBridge(cfg.map_dir)
        if cfg.student_arch == "v2":
            pol_cfg = PolicyConfig.v2_from_bridge(
                bridge,
                hidden_dim=cfg.hidden_dim,
                num_blocks=cfg.num_blocks,
                spatial_channels=cfg.spatial_channels,
                spatial_blocks=cfg.spatial_blocks,
                unit_emb_dim=cfg.unit_emb_dim,
                value_bins=cfg.value_bins,
                aux_leak_head=cfg.aux_leak_head,
                use_entity_transformer=cfg.use_entity_transformer,
                entity_dim=cfg.entity_dim,
                entity_layers=cfg.entity_layers,
                entity_heads=cfg.entity_heads,
                max_entities=cfg.max_entities,
            )
        else:
            pol_cfg = PolicyConfig.from_bridge(
                bridge,
                hidden_dim=cfg.hidden_dim,
                num_blocks=cfg.num_blocks,
                use_spatial=True,
                spatial_channels=cfg.spatial_channels,
                arch_version="v1",
                value_bins=cfg.value_bins,
                aux_leak_head=cfg.aux_leak_head,
            )
        student = Ltd2ActorCritic(pol_cfg).to(dev)
    try:
        opt = torch.optim.AdamW(
            student.parameters(), lr=cfg.lr, weight_decay=1e-4, fused=(dev.type == "cuda")
        )
    except TypeError:
        opt = torch.optim.AdamW(student.parameters(), lr=cfg.lr, weight_decay=1e-4)

    vec = ltd2_env_rs.PyVecEnv(
        cfg.map_dir,
        mode=cfg.mode,
        num_envs=cfg.num_envs,
        base_seed=cfg.base_seed,
        max_waves=cfg.max_waves,
        auto_reset=True,
        num_threads=cfg.num_threads,
    )
    state = vec.reset_all()
    env_plat_side = [
        (1 if (i % 2 == 0) else -1) if rng.random() < cfg.platinum_prob else 0
        for i in range(cfg.num_envs)
    ]
    env_dagger_side = [
        (1 if (i % 2 == 0) else -1) if (is_platinum_teacher and rng.random() < cfg.dagger_prob) else 0
        for i in range(cfg.num_envs)
    ]

    round_logs: list[dict[str, Any]] = []
    stopped_early_entropy = False
    total_samples = 0
    best_eval_plat_wr = -1.0
    saved_any_ckpt = False

    for rnd in range(1, cfg.rounds + 1):
        if cfg.lr_end is not None:
            frac = 0.0 if cfg.rounds <= 1 else float(rnd - 1) / float(cfg.rounds - 1)
            cur_lr = cfg.lr_end + 0.5 * (cfg.lr - cfg.lr_end) * (1.0 + math.cos(math.pi * frac))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
        else:
            cur_lr = cfg.lr

        obs_buf: list[np.ndarray] = []
        extra_buf: dict[str, list[np.ndarray]] = {k: [] for k in V2_EXTRA_KEYS}
        mask_buf: dict[str, list[np.ndarray]] = {k: [] for k in MASK_KEYS}
        at_buf: list[np.ndarray] = []
        a0_buf: list[np.ndarray] = []
        a1_buf: list[np.ndarray] = []
        vt_buf: list[np.ndarray] = []
        vv_buf: list[np.ndarray] = []
        # Track buffered sample locations per env for terminal outcome backfilling (platinum mode).
        pending_ep_steps: list[list[tuple[int, int, bool]]] = [[] for _ in range(cfg.num_envs)]

        student.eval()
        for _step in range(cfg.rollout_steps):
            obs_t = torch.as_tensor(state["obs"], device=dev, dtype=torch.float32)
            extras_t = v2_extras_np_to_torch(state, dev)
            masks_t = masks_np_to_torch(state, dev)
            slots = state["current_slots"]

            if is_platinum_teacher:
                # Always record PlatinumBot's action as the supervised label.
                p_at, p_a0, p_a1 = vec.platinum_actions()
                at_np = np.asarray(p_at, dtype=np.uint8)
                a0_np = np.asarray(p_a0, dtype=np.int32)
                a1_np = np.asarray(p_a1, dtype=np.int32)
                step_at_np = at_np.copy()
                step_a0_np = a0_np.copy()
                step_a1_np = a1_np.copy()
                t_idx = np.arange(cfg.num_envs, dtype=np.int64)

                # On DAgger envs, step the student's side using the student policy while still labeling with PlatinumBot.
                if cfg.dagger_prob > 0.0:
                    dag_mask = np.zeros(cfg.num_envs, dtype=bool)
                    for i in range(cfg.num_envs):
                        ds = env_dagger_side[i]
                        if ds == 0:
                            continue
                        is_west = int(slots[i]) <= 4
                        if (ds == 1 and is_west) or (ds == -1 and not is_west):
                            dag_mask[i] = True
                    if dag_mask.any():
                        d_idx = np.flatnonzero(dag_mask)
                        idx_t = torch.as_tensor(d_idx, device=dev, dtype=torch.long)
                        sub_m = {k: v[idx_t] for k, v in masks_t.items()}
                        sub_e = slice_v2_extras(extras_t, idx_t)
                        with torch.inference_mode(), amp_ctx:
                            st_at, st_a0, st_a1, _, _, _ = student.act(
                                obs_t[idx_t],
                                sub_m,
                                deterministic=False,
                                need_entropy=False,
                                temperature=1.0,
                                extras=sub_e,
                            )
                        st_cpu = torch.stack([st_at, st_a0, st_a1], dim=-1).cpu().numpy()
                        step_at_np[d_idx] = st_cpu[:, 0].astype(np.uint8)
                        step_a0_np[d_idx] = st_cpu[:, 1].astype(np.int32)
                        step_a1_np[d_idx] = st_cpu[:, 2].astype(np.int32)
            else:
                assert teacher is not None
                is_plat = np.zeros(cfg.num_envs, dtype=bool)
                for i in range(cfg.num_envs):
                    ps = env_plat_side[i]
                    if ps == 0:
                        continue
                    is_west = int(slots[i]) <= 4
                    if (ps == 1 and not is_west) or (ps == -1 and is_west):
                        is_plat[i] = True

                at_np = np.zeros(cfg.num_envs, dtype=np.uint8)
                a0_np = np.zeros(cfg.num_envs, dtype=np.int32)
                a1_np = np.zeros(cfg.num_envs, dtype=np.int32)

                # Keep teacher-turn transitions for soft distillation; skip teacher.act on PlatinumBot turns.
                t_idx = np.flatnonzero(~is_plat)
                if len(t_idx) > 0:
                    t_obs_t = torch.as_tensor(state["obs"][t_idx], device=dev, dtype=torch.float32)
                    t_extras_np = {k: state[k][t_idx] for k in V2_EXTRA_KEYS if k in state}
                    t_extras_t = v2_extras_np_to_torch(t_extras_np, dev)
                    t_masks_np = {k: state[k][t_idx] for k in MASK_KEYS}
                    t_masks_t = masks_np_to_torch(t_masks_np, dev)
                    with torch.inference_mode(), amp_ctx:
                        at_t, a0_t, a1_t, _, _, _ = teacher.act(
                            t_obs_t,
                            t_masks_t,
                            deterministic=False,
                            need_entropy=False,
                            temperature=cfg.teacher_temp,
                            extras=t_extras_t,
                        )
                    act_cpu = torch.stack([at_t, a0_t, a1_t], dim=-1).cpu().numpy()
                    at_np[t_idx] = act_cpu[:, 0].astype(np.uint8)
                    a0_np[t_idx] = act_cpu[:, 1].astype(np.int32)
                    a1_np[t_idx] = act_cpu[:, 2].astype(np.int32)

                if is_plat.any():
                    p_at, p_a0, p_a1 = vec.platinum_actions()
                    p_idx = np.flatnonzero(is_plat)
                    at_np[p_idx] = p_at[p_idx]
                    a0_np[p_idx] = p_a0[p_idx]
                    a1_np[p_idx] = p_a1[p_idx]

                step_at_np, step_a0_np, step_a1_np = at_np, a0_np, a1_np

            if len(t_idx) > 0:
                chunk_idx = len(vt_buf)
                obs_buf.append(state["obs"][t_idx])
                for ek in V2_EXTRA_KEYS:
                    if ek in state:
                        extra_buf[ek].append(state[ek][t_idx])
                for k in MASK_KEYS:
                    mask_buf[k].append(state[k][t_idx])
                at_buf.append(at_np[t_idx].astype(np.int64))
                a0_buf.append(a0_np[t_idx].astype(np.int64))
                a1_buf.append(a1_np[t_idx].astype(np.int64))
                vt_buf.append(np.zeros(len(t_idx), dtype=np.float32))
                vv_buf.append(np.zeros(len(t_idx), dtype=bool))
                if is_platinum_teacher:
                    for pos, ei in enumerate(t_idx):
                        # Only fit critic on pure PlatinumBot games (skip DAgger envs).
                        if env_dagger_side[int(ei)] == 0:
                            pending_ep_steps[int(ei)].append((chunk_idx, pos, int(slots[ei]) <= 4))

            state = vec.step_all(step_at_np, step_a0_np, step_a1_np)
            dones = state["dones"]
            winners = state["winners"] if is_platinum_teacher else None
            for i in range(cfg.num_envs):
                if bool(dones[i]):
                    if is_platinum_teacher and winners is not None:
                        if env_dagger_side[i] == 0:
                            w = int(winners[i])
                            for c_idx, pos, is_west in pending_ep_steps[i]:
                                if w == 0:
                                    vt_buf[c_idx][pos] = 0.0
                                elif (w == 1) == is_west:
                                    vt_buf[c_idx][pos] = 1.0
                                else:
                                    vt_buf[c_idx][pos] = -1.0
                                vv_buf[c_idx][pos] = True
                        pending_ep_steps[i].clear()
                    env_plat_side[i] = (
                        (1 if ((i + rnd) % 2 == 0) else -1)
                        if rng.random() < cfg.platinum_prob
                        else 0
                    )
                    env_dagger_side[i] = (
                        (1 if ((i + rnd) % 2 == 0) else -1)
                        if (is_platinum_teacher and rng.random() < cfg.dagger_prob)
                        else 0
                    )

        obs_all = torch.from_numpy(np.concatenate(obs_buf, axis=0)).to(dev)
        extras_all_np = {
            ek: np.concatenate(extra_buf[ek], axis=0) for ek in V2_EXTRA_KEYS if extra_buf[ek]
        }
        extras_all = v2_extras_np_to_torch(extras_all_np, dev)
        masks_all = {k: torch.from_numpy(np.concatenate(mask_buf[k], axis=0)).to(dev) for k in MASK_KEYS}
        at_all = torch.from_numpy(np.concatenate(at_buf, axis=0)).to(dev)
        a0_all = torch.from_numpy(np.concatenate(a0_buf, axis=0)).to(dev)
        a1_all = torch.from_numpy(np.concatenate(a1_buf, axis=0)).to(dev)
        vt_all = torch.from_numpy(np.concatenate(vt_buf, axis=0)).to(dev)
        vv_all = torch.from_numpy(np.concatenate(vv_buf, axis=0)).to(dev)

        n = int(obs_all.shape[0])
        total_samples += n
        mb = min(cfg.batch_size, n)
        student.train()
        loss_sum = 0.0
        ent_sum = 0.0
        vloss_sum = 0.0
        batches = 0

        # Precompute frozen teacher soft targets once per round instead of every epoch.
        t_at_probs_all: torch.Tensor | None = None
        t_val_all: torch.Tensor | None = None
        if not is_platinum_teacher and teacher is not None and n > 0:
            tp_chunks: list[torch.Tensor] = []
            tv_chunks: list[torch.Tensor] = []
            t_chunk = 512
            with torch.inference_mode(), amp_ctx:
                for ts in range(0, n, t_chunk):
                    te = min(n, ts + t_chunk)
                    sl_idx = torch.arange(ts, te, device=dev)
                    t_ex = slice_v2_extras(extras_all, sl_idx)
                    t_h = teacher.encode(obs_all[ts:te], extras=t_ex)
                    t_at_logits, _ = _safe_masked_logits(
                        teacher.action_type_head(t_h),
                        masks_all["action_types"][ts:te],
                        temperature=cfg.teacher_temp,
                    )
                    tp_chunks.append(F.softmax(t_at_logits, dim=-1))
                    tv_chunks.append(teacher.value_logits_to_scalar(teacher.value_head(t_h)))
            t_at_probs_all = torch.cat(tp_chunks, dim=0)
            t_val_all = torch.cat(tv_chunks, dim=0)

        for _ep in range(cfg.epochs_per_round):
            perm = torch.randperm(n, device=dev)
            for start in range(0, n, mb):
                idx = perm[start : start + mb]
                mb_masks = {k: v[idx] for k, v in masks_all.items()}
                mb_extras = slice_v2_extras(extras_all, idx)
                with amp_ctx:
                    if is_platinum_teacher:
                        loss, stats = student.soft_label_distillation_loss(
                            obs=obs_all[idx],
                            masks=mb_masks,
                            atype=at_all[idx],
                            arg0=a0_all[idx],
                            arg1=a1_all[idx],
                            label_smoothing=cfg.label_smoothing,
                            value_target=vt_all[idx],
                            value_valid=vv_all[idx],
                            value_coef=cfg.value_coef,
                            sub_nll_coef=cfg.sub_nll_coef,
                            extras=mb_extras,
                        )
                    else:
                        loss, stats = student.soft_teacher_distillation_loss(
                            teacher=teacher,
                            obs=obs_all[idx],
                            masks=mb_masks,
                            atype=at_all[idx],
                            arg0=a0_all[idx],
                            arg1=a1_all[idx],
                            temperature=cfg.teacher_temp,
                            value_coef=cfg.value_coef,
                            sub_nll_coef=cfg.sub_nll_coef,
                            extras=mb_extras,
                            teacher_at_probs=(t_at_probs_all[idx] if t_at_probs_all is not None else None),
                            teacher_val=(t_val_all[idx] if t_val_all is not None else None),
                        )
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite soft distillation loss at round {rnd}: {loss.item()}")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.max_grad_norm)
                opt.step()
                loss_sum += float(stats["loss"])
                ent_sum += float(stats["entropy"])
                vloss_sum += float(stats["v_loss"])
                batches += 1

        mean_ent = ent_sum / max(1, batches)
        rec: dict[str, Any] = {
            "round": rnd,
            "samples": n,
            "lr": float(cur_lr),
            "loss": loss_sum / max(1, batches),
            "v_loss": vloss_sum / max(1, batches),
            "entropy": mean_ent,
        }
        eval_str = ""
        if cfg.eval_every > 0 and (rnd % cfg.eval_every == 0 or rnd == cfg.rounds):
            ev = evaluate_vs_platinum(
                student,
                cfg.map_dir,
                mode=cfg.mode,
                games=cfg.eval_games,
                device=str(dev),
                max_waves=cfg.max_waves,
                base_seed=cfg.eval_seed,
                use_amp=cfg.use_amp,
                num_threads=cfg.num_threads,
            )
            ewr = float(ev["win_rate"])
            rec["eval_plat_wr"] = ewr
            eval_str = f" eval_plat={ewr:.3f}"
            if ewr >= best_eval_plat_wr:
                best_eval_plat_wr = ewr
                if cfg.out_ckpt:
                    save_checkpoint(
                        cfg.out_ckpt,
                        student,
                        extra={"soft_distill_best_round": rnd, "eval_plat_wr": ewr},
                    )
                    saved_any_ckpt = True
        round_logs.append(rec)
        print(
            f"[soft-distill] round={rnd}/{cfg.rounds} samples={n} lr={cur_lr:.2e} "
            f"loss={rec['loss']:.4f} v_loss={rec['v_loss']:.4f} ent={mean_ent:.3f}{eval_str}",
            flush=True,
        )
        if cfg.min_entropy > 0.0 and mean_ent <= cfg.min_entropy:
            stopped_early_entropy = True
            break

    summary = {
        "teacher_ckpt": cfg.teacher_ckpt,
        "init_ckpt": cfg.init_ckpt,
        "student_arch": cfg.student_arch,
        "dagger_prob": cfg.dagger_prob,
        "total_samples": total_samples,
        "rounds_completed": len(round_logs),
        "stopped_early_entropy": stopped_early_entropy,
        "best_eval_plat_wr": best_eval_plat_wr if best_eval_plat_wr >= 0.0 else None,
        "round_logs": round_logs,
        "elapsed_secs": float(time.perf_counter() - t0),
    }
    if cfg.out_ckpt and not saved_any_ckpt:
        save_checkpoint(cfg.out_ckpt, student, extra={"soft_distill": summary})
    return student, summary
