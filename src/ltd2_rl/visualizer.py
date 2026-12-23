"""Interactive neural-network activation & decision visualizer for Legion TD 2 v2+ models.

Records a real match from a trained `Ltd2ActorCritic` checkpoint (capturing live encoder
activations, residual trunk layer groups, `_PlacedTowerEntityEncoder` multi-head attention
weights, `14x9` `build_cell` probability heatmaps, action/sub-head policies, and 51-bin
HL-Gauss critic distributions) and renders a zero-dependency interactive HTML viewer.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import ltd2_env_rs
from ltd2_rl.action_codec import ActionType
from ltd2_rl.model import (
    Ltd2ActorCritic,
    _SpatialBoardEncoderV2,
    _safe_masked_logits,
    load_checkpoint,
    masks_np_to_torch,
    v2_extras_np_to_torch,
)

ACTION_LABELS: dict[int, str] = {
    int(ActionType.PASS): "Pass",
    int(ActionType.CHOOSE_VARIANT): "Mastermind",
    int(ActionType.BUILD): "Build",
    int(ActionType.UPGRADE): "Upgrade",
    int(ActionType.SELL): "Sell",
    int(ActionType.DOWNGRADE): "Downgrade",
    int(ActionType.TRAIN_WORKER): "Worker",
    int(ActionType.HIRE_MERC): "Hire Merc",
    int(ActionType.RESEARCH_KING): "King Upg",
    int(ActionType.USE_TOWER_ABILITY): "Ability",
    int(ActionType.CHOOSE_SPELL): "Spell",
    int(ActionType.PLACE_CHAMPION): "Champion",
    int(ActionType.REROLL): "Reroll",
    int(ActionType.MONEYLENDER): "Moneylend",
}

GRAPH_OUTPUT_ACTIONS: tuple[int, ...] = (
    int(ActionType.PASS),
    int(ActionType.BUILD),
    int(ActionType.UPGRADE),
    int(ActionType.TRAIN_WORKER),
    int(ActionType.HIRE_MERC),
    int(ActionType.RESEARCH_KING),
    int(ActionType.USE_TOWER_ABILITY),
)


def _pretty_unit(raw_id: str) -> str:
    s = raw_id
    for suf in ("_unit_id", "_powerup_id", "_ability_id", "_spell_id", "_research_id"):
        if s.endswith(suf):
            s = s[: -len(suf)]
    return " ".join(w.capitalize() for w in s.split("_") if w)


def _short_unit(raw_id: str) -> str:
    pretty = _pretty_unit(raw_id)
    parts = pretty.split()
    if len(parts) == 1:
        return parts[0][:7]
    return (parts[0][:3] + " " + parts[1][:3]).strip()


def _group_activations(vec: torch.Tensor, k: int) -> list[float]:
    """Pools a 1D activation vector into `k` normalized signed buckets in [-1, 1]."""
    arr = vec.detach().float().cpu().numpy().ravel()
    if arr.size == 0 or k <= 0:
        return [0.0] * max(0, k)
    chunks = np.array_split(arr, k)
    vals = np.array([float(c.mean()) if c.size else 0.0 for c in chunks], dtype=np.float32)
    scale = float(np.max(np.abs(vals))) + 1e-6
    return [round(float(v / scale), 3) for v in vals]


def _group_energy(vec: torch.Tensor, k: int) -> list[float]:
    """Pools a 1D activation vector into `k` RMS energy buckets in [0, 1]."""
    arr = vec.detach().float().cpu().numpy().ravel()
    if arr.size == 0 or k <= 0:
        return [0.0] * max(0, k)
    chunks = np.array_split(arr, k)
    vals = np.array([float(np.sqrt(np.mean(c * c))) if c.size else 0.0 for c in chunks], dtype=np.float32)
    scale = float(np.max(vals)) + 1e-6
    return [round(float(v / scale), 3) for v in vals]


def _compute_static_edge_weights(model: Ltd2ActorCritic) -> dict[str, list[list[float]]]:
    """Extracts coarse signed connectivity matrices between visual graph layers from real weights."""
    # Layer 0 (10 encoder nodes) -> Layer 1 (12 trunk mid nodes): derived from block projections
    # Layer 1 (12 trunk mid) -> Layer 2 (12 fused h nodes): derived from final ResBlock weight
    # Layer 2 (12 fused h) -> Layer 3 (8 output nodes: 7 actions + value): derived from action_type_head & value_head
    def _pool_mat(mat: np.ndarray, out_k: int, in_k: int) -> list[list[float]]:
        rows = np.array_split(mat, out_k, axis=0)
        out = np.zeros((out_k, in_k), dtype=np.float32)
        for r_i, r_chunk in enumerate(rows):
            cols = np.array_split(r_chunk, in_k, axis=1)
            for c_i, cell in enumerate(cols):
                out[r_i, c_i] = float(cell.mean()) if cell.size else 0.0
        scale = float(np.max(np.abs(out))) + 1e-6
        return [[round(float(v / scale), 3) for v in row] for row in out]

    hd = model.cfg.hidden_dim
    # L0->L1: use first block's fc1 weight (hd, hd) pooled to (12, 10)
    if len(model.blocks) > 0 and hasattr(model.blocks[0], "fc1"):
        w01 = model.blocks[0].fc1.weight.detach().float().cpu().numpy()
    else:
        w01 = np.eye(hd, dtype=np.float32)
    # L1->L2: use last block's fc2 weight pooled to (12, 12)
    if len(model.blocks) > 0 and hasattr(model.blocks[-1], "fc2"):
        w12 = model.blocks[-1].fc2.weight.detach().float().cpu().numpy()
    else:
        w12 = np.eye(hd, dtype=np.float32)

    # L2->L3: 7 selected action rows from action_type_head + 1 value row from value_head
    at_w = model.action_type_head.weight.detach().float().cpu().numpy()  # (num_at, hd)
    val_linears = [m for m in model.value_head.modules() if isinstance(m, torch.nn.Linear)]
    if len(val_linears) >= 2:
        v_w = (
            val_linears[-1].weight.detach().float().cpu().numpy()
            @ val_linears[0].weight.detach().float().cpu().numpy()
        )
    elif len(val_linears) == 1:
        v_w = val_linears[0].weight.detach().float().cpu().numpy()
    else:
        v_w = np.zeros((1, hd), dtype=np.float32)
    if v_w.shape[0] == model.cfg.value_bins and model.cfg.value_bins > 1:
        centers = model.value_bin_centers.detach().float().cpu().numpy()[:, None]
        v_row = (v_w * centers).mean(axis=0, keepdims=True)
    else:
        v_row = v_w[:1]
    out_rows = np.concatenate([at_w[list(GRAPH_OUTPUT_ACTIONS)], v_row], axis=0)  # (8, hd)

    return {
        "w01": _pool_mat(w01, 12, 10),
        "w12": _pool_mat(w12, 12, 12),
        "w23": _pool_mat(out_rows, 8, 12),
    }


@torch.no_grad()
def _forward_with_trace(
    model: Ltd2ActorCritic,
    obs_t: torch.Tensor,
    masks_t: dict[str, torch.Tensor],
    extras_t: dict[str, torch.Tensor],
    deterministic: bool = True,
) -> dict[str, Any]:
    """Runs one forward pass capturing real layer activations, entity attention, heatmaps, and heads."""
    # 1. Scalar trunk
    x = model.input_proj(obs_t)
    scalar_in = x[0]
    mid_idx = max(0, len(model.blocks) // 2 - 1)
    mid_act = x[0]
    for bi, blk in enumerate(model.blocks):
        x = blk(x)
        if bi == mid_idx:
            mid_act = x[0]
    h = F.silu(model.final_norm(x))

    uid = extras_t.get("unit_id_grid")
    buff_bits = extras_t.get("buff_bits")
    buff_stacks = extras_t.get("buff_stacks")
    live_combat = extras_t.get("live_combat")
    wave_history = extras_t.get("wave_history")
    tower_cells = extras_t.get("tower_cells")

    spatial_act = torch.zeros(1, device=obs_t.device)
    entity_act = torch.zeros(1, device=obs_t.device)
    wave_act = torch.zeros(1, device=obs_t.device)
    cell_feats: torch.Tensor | None = None
    attn_arcs: list[dict[str, Any]] = []

    if model.spatial_encoder is not None:
        if isinstance(model.spatial_encoder, _SpatialBoardEncoderV2):
            need_ent = model.entity_encoder is not None
            out_sp = model.spatial_encoder(
                obs_t,
                unit_id_grid=uid,
                buff_bits=buff_bits,
                buff_stacks=buff_stacks,
                live_combat=live_combat,
                return_entity_inputs=need_ent,
            )
            if need_ent:
                spatial_global, cell_feats, cont, resolved_uid, uemb, buff_feats = out_sp
                spatial_act = spatial_global[0]
                # Run entity encoder manually to extract Layer-2 multi-head attention weights!
                ee = model.entity_encoder
                assert ee is not None
                bsz = resolved_uid.shape[0]
                dtype = cont.dtype
                L = ee.total_tiles
                K = ee.max_entities
                uid_flat = resolved_uid.reshape(bsz, L)
                occ = uid_flat > 0
                score = occ.float() * 2.0 + ee.pos_tiebreak.unsqueeze(0)
                sel_vals, sel_idx = torch.topk(score, k=K, dim=-1)
                valid = sel_vals >= 1.5
                any_valid = valid.any(dim=-1)

                e_cont = cont.reshape(bsz, L, 4).gather(1, sel_idx.unsqueeze(-1).expand(-1, -1, 4))
                e_uemb = uemb.reshape(bsz, L, -1).gather(
                    1, sel_idx.unsqueeze(-1).expand(-1, -1, uemb.shape[-1])
                )
                e_lane = ee.lane_emb(ee.flat_lane_id[sel_idx]).to(dtype=dtype)
                e_coords = ee.flat_coords[sel_idx].to(dtype=dtype)
                parts = [e_uemb, e_cont]
                if ee.use_buff_grid:
                    if buff_feats is not None:
                        bf_flat = buff_feats.reshape(bsz, L, -1)
                        e_buff = bf_flat.gather(1, sel_idx.unsqueeze(-1).expand(-1, -1, bf_flat.shape[-1]))
                    else:
                        e_buff = torch.zeros((bsz, K, 9), device=cont.device, dtype=dtype)
                    parts.append(e_buff)
                parts.extend([e_lane, e_coords])
                ent_in = torch.cat(parts, dim=-1) * valid.to(dtype=dtype).unsqueeze(-1)
                ex = ee.in_proj(ent_in)
                safe_valid = valid.clone()
                safe_valid[:, 0] = safe_valid[:, 0] | (~any_valid)
                kpm = ~safe_valid
                last_attn_w: torch.Tensor | None = None
                for li, layer in enumerate(ee.layers):
                    normed = layer.attn_norm(ex)
                    need_w = li == len(ee.layers) - 1
                    attn_out, attn_w = layer.attn(
                        normed,
                        normed,
                        normed,
                        key_padding_mask=kpm,
                        need_weights=need_w,
                        average_attn_weights=True,
                    )
                    if need_w:
                        last_attn_w = attn_w
                    ex = ex + attn_out
                    ex = ex + layer.ffn(layer.ffn_norm(ex))
                ex = F.silu(ee.out_norm(ex))
                v_f = valid.to(dtype=ex.dtype).unsqueeze(-1)
                any_f = any_valid.to(dtype=ex.dtype).unsqueeze(-1)
                mean_pool = (ex * v_f).sum(dim=1) / v_f.sum(dim=1).clamp_min(1.0)
                max_pool = ex.masked_fill(~valid.unsqueeze(-1), -1e4).amax(dim=1) * any_f
                ent_out = ee.out_proj(torch.cat([mean_pool * any_f, max_pool], dim=-1)) * any_valid.to(
                    dtype=ex.dtype
                ).unsqueeze(-1)
                entity_act = ent_out[0]
                h = h + spatial_global + ent_out

                # Extract top Self-lane (lane 0) tower-to-tower attention arcs
                if last_attn_w is not None and bool(any_valid[0].item()):
                    w_mat = last_attn_w[0].float().cpu().numpy()  # (K, K)
                    s_idx = sel_idx[0].cpu().numpy()
                    s_val = valid[0].cpu().numpy()
                    self_positions: list[tuple[int, int, int]] = []  # (token_i, row, col)
                    for ti in range(K):
                        if not s_val[ti]:
                            continue
                        flat = int(s_idx[ti])
                        if flat < 126:  # lane 0 (Self)
                            self_positions.append((ti, flat // 9, flat % 9))
                    pairs: list[tuple[float, int, int, int, int]] = []
                    for a_pos in range(len(self_positions)):
                        ti, r1, c1 = self_positions[a_pos]
                        for b_pos in range(a_pos + 1, len(self_positions)):
                            tj, r2, c2 = self_positions[b_pos]
                            strength = 0.5 * (float(w_mat[ti, tj]) + float(w_mat[tj, ti]))
                            pairs.append((strength, r1, c1, r2, c2))
                    pairs.sort(key=lambda t: t[0], reverse=True)
                    max_s = pairs[0][0] if pairs else 1.0
                    for strength, r1, c1, r2, c2 in pairs[:10]:
                        if strength >= 0.04:
                            attn_arcs.append(
                                {
                                    "r1": r1,
                                    "c1": c1,
                                    "r2": r2,
                                    "c2": c2,
                                    "w": round(strength / max(1e-6, max_s), 3),
                                    "raw": round(strength, 3),
                                }
                            )
            else:
                spatial_global, cell_feats = out_sp
                spatial_act = spatial_global[0]
                h = h + spatial_global
        else:
            spatial_global, cell_feats = model.spatial_encoder(obs_t)
            spatial_act = spatial_global[0]
            h = h + spatial_global

    if model.wave_history_encoder is not None:
        wh_out = model.wave_history_encoder(
            wave_history, bsz=obs_t.shape[0], device=obs_t.device, dtype=h.dtype
        )
        wave_act = wh_out[0]
        h = h + wh_out

    # 2. Value head (51-bin HL-Gauss distribution + scalar expected value)
    v_raw = model.value_head(h)
    v_scalar = float(model.value_logits_to_scalar(v_raw)[0].item())
    if model.cfg.value_bins > 1:
        v_probs = F.softmax(v_raw[0].float(), dim=-1).cpu().numpy()
        v_bins = [round(float(p), 4) for p in v_probs]
    else:
        v_bins = [round(v_scalar, 4)]

    # 3. Action-type distribution + chosen action
    at_raw = model.action_type_head(h)
    at_logits, _ = _safe_masked_logits(at_raw, masks_t["action_types"], temperature=1.0)
    at_probs = F.softmax(at_logits[0], dim=-1).cpu().numpy()
    legal_at = masks_t["action_types"][0].cpu().numpy()
    if deterministic:
        chosen_at = int(np.argmax(at_probs))
    else:
        chosen_at = int(torch.multinomial(F.softmax(at_logits[0], dim=-1), 1).item())

    # 4. Sub-head details + build_cell 14x9 heatmap (computed whenever Build is legal!)
    chosen_a0 = 0
    chosen_a1 = 0
    sub_choices: list[dict[str, Any]] = []
    sub_title = ""
    build_heatmap: list[float] | None = None
    heatmap_fighter_idx: int | None = None

    if bool(legal_at[ActionType.BUILD]):
        bf_logits, _ = _safe_masked_logits(model.build_fighter_head(h), masks_t["build_fighters"])
        bf_probs = F.softmax(bf_logits[0], dim=-1).cpu().numpy()
        top_f = int(np.argmax(bf_probs)) if deterministic else int(
            torch.multinomial(F.softmax(bf_logits[0], dim=-1), 1).item()
        )
        heatmap_fighter_idx = top_f
        h_cell = h + model.fighter_emb(torch.tensor([top_f], device=obs_t.device, dtype=torch.long))
        bc_logits, _ = _safe_masked_logits(
            model._build_cell_logits(h_cell, cell_feats), masks_t["build_cells"]
        )
        bc_probs = F.softmax(bc_logits[0], dim=-1).cpu().numpy()
        build_heatmap = [round(float(p), 4) for p in bc_probs]
        if chosen_at == ActionType.BUILD:
            chosen_a0 = top_f
            chosen_a1 = int(np.argmax(bc_probs)) if deterministic else int(
                torch.multinomial(F.softmax(bc_logits[0], dim=-1), 1).item()
            )
            sub_title = "Build Fighter & Top Tiles"
            legal_f = np.flatnonzero(masks_t["build_fighters"][0].cpu().numpy())
            for fi in sorted(legal_f, key=lambda x: bf_probs[x], reverse=True)[:6]:
                sub_choices.append({"kind": "fighter", "idx": int(fi), "p": round(float(bf_probs[fi]), 4)})

    if chosen_at == ActionType.CHOOSE_VARIANT:
        v_logits, _ = _safe_masked_logits(model.variant_head(h), masks_t["variants"])
        vp = F.softmax(v_logits[0], dim=-1).cpu().numpy()
        chosen_a0 = int(np.argmax(vp))
        sub_title = "Mastermind Choice"
        for vi in np.argsort(-vp)[:6]:
            if masks_t["variants"][0, vi]:
                sub_choices.append({"kind": "variant", "idx": int(vi), "p": round(float(vp[vi]), 4)})

    elif chosen_at in (
        ActionType.UPGRADE,
        ActionType.SELL,
        ActionType.DOWNGRADE,
        ActionType.USE_TOWER_ABILITY,
        ActionType.PLACE_CHAMPION,
    ):
        if chosen_at == ActionType.UPGRADE:
            t_mask = masks_t["upgrade_targets"].any(dim=-1)
        elif chosen_at == ActionType.USE_TOWER_ABILITY:
            t_mask = masks_t["tower_abilities"].any(dim=-1)
        elif chosen_at == ActionType.SELL:
            t_mask = masks_t["sell_towers"]
        elif chosen_at == ActionType.DOWNGRADE:
            t_mask = masks_t["downgrade_towers"]
        else:
            t_mask = masks_t["champion_towers"]
        ts_logits, _ = _safe_masked_logits(
            model._tower_slot_logits(h, cell_feats, tower_cells), t_mask
        )
        tsp = F.softmax(ts_logits[0], dim=-1).cpu().numpy()
        chosen_a0 = int(np.argmax(tsp))
        t_cell = int(tower_cells[0, chosen_a0].item()) if tower_cells is not None else -1
        if chosen_at == ActionType.UPGRADE:
            h_u = model._tower_cond_hidden(
                h, torch.tensor([chosen_a0], device=obs_t.device), cell_feats, tower_cells
            )
            ut_logits, _ = _safe_masked_logits(
                model.upgrade_target_head(h_u), masks_t["upgrade_targets"][:, chosen_a0]
            )
            utp = F.softmax(ut_logits[0], dim=-1).cpu().numpy()
            chosen_a1 = int(np.argmax(utp))
            sub_title = "Upgrade Target"
            for ui in np.argsort(-utp)[:5]:
                if masks_t["upgrade_targets"][0, chosen_a0, ui]:
                    sub_choices.append(
                        {"kind": "fighter", "idx": int(ui), "p": round(float(utp[ui]), 4), "cell": t_cell}
                    )
        elif chosen_at == ActionType.USE_TOWER_ABILITY:
            h_a = model._tower_cond_hidden(
                h, torch.tensor([chosen_a0], device=obs_t.device), cell_feats, tower_cells
            )
            ab_logits, _ = _safe_masked_logits(
                model.ability_head(h_a), masks_t["tower_abilities"][:, chosen_a0]
            )
            abp = F.softmax(ab_logits[0], dim=-1).cpu().numpy()
            chosen_a1 = int(np.argmax(abp))
            sub_title = "Tower Ability"
            for ai in np.argsort(-abp)[:5]:
                if masks_t["tower_abilities"][0, chosen_a0, ai]:
                    sub_choices.append(
                        {"kind": "ability", "idx": int(ai), "p": round(float(abp[ai]), 4), "cell": t_cell}
                    )
        else:
            sub_title = f"{ACTION_LABELS[chosen_at]} Tower"
            for ti in np.argsort(-tsp)[:5]:
                if t_mask[0, ti]:
                    tc = int(tower_cells[0, ti].item()) if tower_cells is not None else -1
                    sub_choices.append({"kind": "tower_cell", "idx": tc, "p": round(float(tsp[ti]), 4)})

    elif chosen_at in (
        ActionType.HIRE_MERC,
        ActionType.RESEARCH_KING,
        ActionType.CHOOSE_SPELL,
        ActionType.REROLL,
    ):
        head, mkey, kind, title = {
            ActionType.HIRE_MERC: (model.merc_head, "mercs", "merc", "Mercenary Choice"),
            ActionType.RESEARCH_KING: (model.king_head, "king_researches", "king", "King Upgrade"),
            ActionType.CHOOSE_SPELL: (model.spell_head, "spells", "spell", "Legion Spell"),
            ActionType.REROLL: (model.reroll_head, "reroll_modes", "reroll", "Reroll Choice"),
        }[ActionType(chosen_at)]
        k_logits, _ = _safe_masked_logits(head(h), masks_t[mkey])
        kp = F.softmax(k_logits[0], dim=-1).cpu().numpy()
        chosen_a0 = int(np.argmax(kp))
        sub_title = title
        for ki in np.argsort(-kp)[:6]:
            if masks_t[mkey][0, ki]:
                sub_choices.append({"kind": kind, "idx": int(ki), "p": round(float(kp[ki]), 4)})

    # 5. Layer activations for visual neural-network graph (10 -> 12 -> 12 -> 8)
    l0 = (
        _group_energy(scalar_in, 2)
        + _group_energy(spatial_act, 3)
        + _group_energy(entity_act, 3)
        + _group_energy(wave_act, 2)
    )
    l1 = _group_activations(mid_act, 12)
    l2 = _group_activations(h[0], 12)
    l3 = [round(float(at_probs[aid]), 4) for aid in GRAPH_OUTPUT_ACTIONS] + [
        round(0.5 * (v_scalar + 1.0), 4)
    ]

    at_policy = [
        {"id": int(i), "label": ACTION_LABELS.get(int(i), f"Act{i}"), "p": round(float(at_probs[i]), 4)}
        for i in range(len(at_probs))
        if bool(legal_at[i])
    ]
    at_policy.sort(key=lambda d: d["p"], reverse=True)

    return {
        "chosen": (chosen_at, chosen_a0, chosen_a1),
        "v_scalar": round(v_scalar, 4),
        "v_bins": v_bins,
        "at_policy": at_policy,
        "sub_title": sub_title,
        "sub_choices": sub_choices,
        "build_heatmap": build_heatmap,
        "heatmap_fighter_idx": heatmap_fighter_idx,
        "attn_arcs": attn_arcs,
        "layers": {"l0": l0, "l1": l1, "l2": l2, "l3": l3},
    }


@dataclass
class VisualizerConfig:
    map_dir: str
    ckpt_path: str
    out_html: str
    opponent: str = "platinum"  # "platinum" | "gold" | "heuristic" | "self"
    mode: str = "2v2"
    seed: int = 4242
    max_waves: int = 21
    focus_slot: int = 1
    prefer_win: bool = True
    max_seed_tries: int = 6
    device: str = "auto"


def record_nn_trace(cfg: VisualizerConfig) -> dict[str, Any]:
    """Plays a real game and records full neural-network telemetry for `focus_slot`."""
    dev = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if cfg.device == "auto" else cfg.device
    )
    model, extra = load_checkpoint(cfg.ckpt_path, device=dev)
    model.eval()

    bridge = ltd2_env_rs.EnvBridge(cfg.map_dir)
    vi = bridge.vocab_info()
    layout = bridge.obs_layout()
    fighters = list(vi["fighters"])
    mercs = list(vi["mercs"])
    variants = list(vi["variants"])
    spells = list(vi["spells"])
    king_researches = list(vi["king_researches"])
    abilities = list(vi["tower_abilities"])
    self_off = int(layout.get("global_len", 17 + len(spells)))

    def _name_for(kind: str, idx: int) -> str:
        tbl = {
            "fighter": fighters,
            "merc": mercs,
            "variant": variants,
            "spell": spells,
            "king": king_researches,
            "ability": abilities,
        }.get(kind)
        if tbl is not None and 0 <= idx < len(tbl):
            return _pretty_unit(tbl[idx])
        if kind == "tower_cell" and idx >= 0:
            return f"Tile (r{idx // 9}, c{idx % 9})"
        return f"{kind} #{idx}"

    best_trace: dict[str, Any] | None = None
    tries = cfg.max_seed_tries if cfg.prefer_win else 1

    for attempt in range(tries):
        cur_seed = cfg.seed + attempt * 17
        vec = ltd2_env_rs.PyVecEnv(
            cfg.map_dir,
            mode=cfg.mode,
            num_envs=1,
            base_seed=cur_seed,
            max_waves=cfg.max_waves,
            auto_reset=False,
            num_threads=2,
        )
        st = vec.reset_all()
        frames: list[dict[str, Any]] = []
        winner = 0
        final_wave = 1

        for step_num in range(6000):
            if "dones" in st and bool(st["dones"][0]):
                winner = int(st["winners"][0])
                final_wave = int(st["terminal_waves"][0])
                break
            sl = int(st["current_slots"][0])
            w = int(st["waves"][0])
            is_west = sl <= 4

            if is_west or cfg.opponent == "self":
                obs_t = torch.as_tensor(st["obs"], device=dev, dtype=torch.float32)
                masks_t = masks_np_to_torch(st, dev)
                extras_t = v2_extras_np_to_torch(st, dev)
                if sl == cfg.focus_slot:
                    tr = _forward_with_trace(model, obs_t, masks_t, extras_t, deterministic=True)
                    at_i, a0_i, a1_i = tr["chosen"]

                    # Decode live scalars from obs[0]
                    o = st["obs"][0]
                    ph_idx = int(np.argmax(o[1:5]))
                    phase_name = ("Build", "Combat", "Intermission", "Over")[ph_idx]
                    own_king_hp = round(float(np.clip(o[7], 0.0, 1.0)) * 100.0, 1)
                    opp_king_hp = round(float(np.clip(o[12], 0.0, 1.0)) * 100.0, 1)
                    gold = int(round(float(o[self_off + 0]) * 500.0))
                    mythium = int(round(float(o[self_off + 1]) * 500.0))
                    workers = round(float(o[self_off + 3]) * 50.0, 1)
                    income = int(round(float(o[self_off + 4]) * 300.0))
                    fval = int(round(float(o[self_off + 5]) * 5000.0))

                    # Build sparse tower lists for Lane 0 (Self) & Lane 2 (Target Enemy)
                    g_self = st["unit_id_grid"][0, 0]
                    g_enemy = st["unit_id_grid"][0, 2]
                    self_towers = []
                    for r in range(14):
                        for c in range(9):
                            fid = int(g_self[r, c])
                            if fid > 0 and fid - 1 < len(fighters):
                                raw_u = fighters[fid - 1]
                                self_towers.append(
                                    {"r": r, "c": c, "name": _pretty_unit(raw_u), "short": _short_unit(raw_u)}
                                )
                    enemy_towers = []
                    for r in range(14):
                        for c in range(9):
                            fid = int(g_enemy[r, c])
                            if fid > 0 and fid - 1 < len(fighters):
                                raw_u = fighters[fid - 1]
                                enemy_towers.append(
                                    {"r": r, "c": c, "name": _pretty_unit(raw_u), "short": _short_unit(raw_u)}
                                )

                    # Human-readable summary of chosen move
                    act_lbl = ACTION_LABELS.get(at_i, f"Act{at_i}")
                    chosen_cell: int | None = None
                    if at_i == ActionType.BUILD and 0 <= a0_i < len(fighters):
                        chosen_cell = a1_i
                        desc = f"Build {_pretty_unit(fighters[a0_i])} @ (r{a1_i // 9}, c{a1_i % 9})"
                    elif at_i == ActionType.UPGRADE and 0 <= a1_i < len(fighters):
                        tc = int(st["tower_cells"][0, a0_i]) if "tower_cells" in st else -1
                        chosen_cell = tc if tc >= 0 else None
                        loc = f" @ (r{tc // 9}, c{tc % 9})" if tc >= 0 else ""
                        desc = f"Upgrade -> {_pretty_unit(fighters[a1_i])}{loc}"
                    elif at_i == ActionType.HIRE_MERC and 0 <= a0_i < len(mercs):
                        desc = f"Hire Merc: {_pretty_unit(mercs[a0_i])}"
                    elif at_i == ActionType.TRAIN_WORKER:
                        desc = "Train Worker (+1)"
                    elif at_i == ActionType.RESEARCH_KING and 0 <= a0_i < len(king_researches):
                        desc = f"King Upgrade: {_pretty_unit(king_researches[a0_i])}"
                    elif at_i == ActionType.CHOOSE_VARIANT and 0 <= a0_i < len(variants):
                        desc = f"Mastermind: {variants[a0_i]}"
                    elif at_i == ActionType.CHOOSE_SPELL and 0 <= a0_i < len(spells):
                        desc = f"Legion Spell: {_pretty_unit(spells[a0_i])}"
                    elif at_i == ActionType.USE_TOWER_ABILITY and 0 <= a1_i < len(abilities):
                        tc = int(st["tower_cells"][0, a0_i]) if "tower_cells" in st else -1
                        chosen_cell = tc if tc >= 0 else None
                        desc = f"Ability: {_pretty_unit(abilities[a1_i])}"
                    else:
                        desc = act_lbl

                    labeled_sub = [
                        {
                            "label": _name_for(sc["kind"], sc["idx"]),
                            "p": sc["p"],
                        }
                        for sc in tr["sub_choices"]
                    ]
                    hm_name = (
                        _pretty_unit(fighters[tr["heatmap_fighter_idx"]])
                        if tr["heatmap_fighter_idx"] is not None
                        and 0 <= tr["heatmap_fighter_idx"] < len(fighters)
                        else ""
                    )

                    frames.append(
                        {
                            "step": step_num,
                            "wave": w,
                            "phase": phase_name,
                            "is_pass": at_i == int(ActionType.PASS),
                            "act_id": at_i,
                            "act_label": act_lbl,
                            "desc": desc,
                            "chosen_cell": chosen_cell,
                            "gold": gold,
                            "mythium": mythium,
                            "workers": workers,
                            "income": income,
                            "fval": fval,
                            "own_king": own_king_hp,
                            "opp_king": opp_king_hp,
                            "self_towers": self_towers,
                            "enemy_towers": enemy_towers,
                            "v_scalar": tr["v_scalar"],
                            "v_bins": tr["v_bins"],
                            "at_policy": tr["at_policy"],
                            "sub_title": tr["sub_title"],
                            "sub_choices": labeled_sub,
                            "heatmap": tr["build_heatmap"],
                            "heatmap_unit": hm_name,
                            "attn_arcs": tr["attn_arcs"],
                            "layers": tr["layers"],
                        }
                    )
                else:
                    with torch.inference_mode():
                        at_t, a0_t, a1_t, _, _, _ = model.act(
                            obs_t, masks_t, deterministic=True, need_entropy=False, extras=extras_t
                        )
                    at_i, a0_i, a1_i = int(at_t[0].item()), int(a0_t[0].item()), int(a1_t[0].item())
            else:
                if cfg.opponent == "platinum":
                    oa, o0, o1 = vec.platinum_actions()
                elif cfg.opponent == "gold":
                    oa, o0, o1 = vec.gold_actions()
                else:
                    oa, o0, o1 = vec.heuristic_actions()
                at_i, a0_i, a1_i = int(oa[0]), int(o0[0]), int(o1[0])

            st = vec.step_all(
                np.array([at_i], dtype=np.uint8),
                np.array([a0_i], dtype=np.int32),
                np.array([a1_i], dtype=np.int32),
            )
            if bool(st["dones"][0]):
                winner = int(st["winners"][0])
                final_wave = int(st["terminal_waves"][0])
                break

        trace = {
            "meta": {
                "ckpt": Path(cfg.ckpt_path).name,
                "opponent": cfg.opponent.capitalize() + "Bot" if cfg.opponent != "self" else "Self-Play",
                "mode": cfg.mode,
                "seed": cur_seed,
                "winner": "West (Our NN)" if winner == 1 else ("East (Opponent)" if winner == -1 else "Draw"),
                "nn_won": winner == 1,
                "final_wave": final_wave,
                "total_frames": len(frames),
                "key_frames": sum(1 for f in frames if not f["is_pass"]),
                "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
                "update": extra.get("update"),
                "eval_plat_wr": extra.get("best_eval_plat_wr"),
            },
            "edges": _compute_static_edge_weights(model),
            "frames": frames,
        }
        best_trace = trace
        if winner == 1 or not cfg.prefer_win:
            break

    assert best_trace is not None
    return best_trace


def render_visualizer_html(trace: dict[str, Any]) -> str:
    """Renders a self-contained interactive HTML5/SVG/Canvas neural-network visualizer."""
    data_json = json.dumps(trace, separators=(",", ":"))
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Legion TD 2 Neural Network Live Visualizer</title>
<style>
  :root {{
    --bg: #070b14;
    --panel: #0d1424;
    --panel2: #121c33;
    --border: #1e2d4a;
    --text: #e2e8f0;
    --muted: #8ca0bf;
    --cyan: #38bdf8;
    --teal: #2dd4bf;
    --gold: #fbbf24;
    --coral: #fb7185;
    --violet: #a78bfa;
    --green: #4ade80;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: radial-gradient(circle at 20% 0%, #0f1b35 0%, var(--bg) 60%);
    color: var(--text);
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    overflow-x: hidden;
  }}
  header {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 12px 20px;
    background: rgba(13, 20, 36, 0.92);
    border-bottom: 1px solid var(--border);
    backdrop-filter: blur(8px);
  }}
  .title-grp h1 {{
    font-size: 16px;
    font-weight: 700;
    letter-spacing: 0.3px;
    display: flex;
    align-items: center;
    gap: 10px;
  }}
  .badge {{
    font-size: 11px;
    padding: 2px 8px;
    border-radius: 999px;
    font-weight: 600;
    background: rgba(56, 189, 248, 0.14);
    color: var(--cyan);
    border: 1px solid rgba(56, 189, 248, 0.35);
  }}
  .badge.win {{ background: rgba(74, 222, 128, 0.15); color: var(--green); border-color: rgba(74, 222, 128, 0.4); }}
  .badge.loss {{ background: rgba(251, 113, 133, 0.15); color: var(--coral); border-color: rgba(251, 113, 133, 0.4); }}
  .stats-strip {{
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    align-items: center;
    font-size: 12px;
  }}
  .stat-pill {{
    background: var(--panel2);
    border: 1px solid var(--border);
    padding: 5px 10px;
    border-radius: 8px;
    display: flex;
    gap: 6px;
    align-items: center;
  }}
  .stat-pill span.k {{ color: var(--muted); }}
  .stat-pill span.v {{ font-weight: 700; font-variant-numeric: tabular-nums; }}
  .king-bar {{
    width: 68px; height: 7px; background: #1e293b; border-radius: 4px; overflow: hidden;
  }}
  .king-fill {{ height: 100%; transition: width 0.2s ease; }}
  main {{
    flex: 1;
    display: grid;
    grid-template-columns: 350px minmax(420px, 1fr) 330px;
    gap: 14px;
    padding: 14px 18px;
    max-width: 1680px;
    width: 100%;
    margin: 0 auto;
  }}
  @media (max-width: 1220px) {{
    main {{ grid-template-columns: 1fr; }}
  }}
  .card {{
    background: rgba(13, 20, 36, 0.9);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 12px 14px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    box-shadow: 0 8px 30px rgba(0, 0, 0, 0.35);
  }}
  .card-hdr {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 12px;
    font-weight: 700;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.7px;
  }}
  .toggles {{ display: flex; gap: 8px; font-size: 11px; text-transform: none; letter-spacing: 0; }}
  .toggles label {{ display: flex; align-items: center; gap: 4px; cursor: pointer; color: var(--text); }}
  #board-wrap {{ position: relative; width: 100%; }}
  #board-svg {{ width: 100%; height: auto; display: block; border-radius: 8px; background: #080e1c; border: 1px solid #1b2844; }}
  #nn-canvas {{ width: 100%; height: 470px; display: block; border-radius: 8px; background: radial-gradient(circle at 50% 50%, #0e1930 0%, #070b14 100%); border: 1px solid #1b2844; }}
  .decision-banner {{
    background: linear-gradient(90deg, rgba(56, 189, 248, 0.16), rgba(167, 139, 250, 0.14));
    border: 1px solid rgba(56, 189, 248, 0.35);
    border-radius: 9px;
    padding: 10px 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
  }}
  .decision-banner .move {{ font-size: 15px; font-weight: 700; color: #fff; }}
  .decision-banner .conf {{ font-size: 12px; font-weight: 700; color: var(--cyan); font-variant-numeric: tabular-nums; }}
  .bar-list {{ display: flex; flex-direction: column; gap: 6px; }}
  .bar-row {{ display: grid; grid-template-columns: 96px 1fr 44px; align-items: center; gap: 8px; font-size: 12px; }}
  .bar-row .lbl {{ white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: var(--text); }}
  .bar-track {{ height: 9px; background: #162138; border-radius: 5px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 5px; transition: width 0.16s ease; }}
  .bar-pct {{ text-align: right; font-variant-numeric: tabular-nums; color: var(--muted); font-size: 11px; }}
  .bar-row.top .lbl {{ color: #fff; font-weight: 700; }}
  .bar-row.top .bar-pct {{ color: var(--cyan); font-weight: 700; }}
  #value-svg, #timeline-svg {{ width: 100%; display: block; background: #080e1c; border: 1px solid #1b2844; border-radius: 8px; }}
  #timeline-svg {{ cursor: pointer; }}
  footer {{
    background: rgba(13, 20, 36, 0.96);
    border-top: 1px solid var(--border);
    padding: 10px 20px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 12px;
  }}
  button {{
    background: var(--panel2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }}
  button:hover {{ border-color: var(--cyan); color: #fff; }}
  button.primary {{ background: rgba(56, 189, 248, 0.18); border-color: var(--cyan); color: var(--cyan); }}
  input[type="range"] {{ flex: 1; min-width: 180px; accent-color: var(--cyan); }}
  select {{ background: var(--panel2); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 5px 8px; font-size: 12px; }}
  .legend {{ font-size: 11px; color: var(--muted); display: flex; gap: 12px; flex-wrap: wrap; }}
  .dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 4px; }}
</style>
</head>
<body>
<header>
  <div class="title-grp">
    <h1>
      <span>LTD2 v2+ Neural Network Brain</span>
      <span class="badge" id="meta-ckpt"></span>
      <span class="badge" id="meta-result"></span>
    </h1>
  </div>
  <div class="stats-strip">
    <div class="stat-pill"><span class="k">Wave</span><span class="v" id="st-wave">-</span></div>
    <div class="stat-pill"><span class="k">Gold</span><span class="v" style="color:var(--gold)" id="st-gold">-</span></div>
    <div class="stat-pill"><span class="k">Mythium</span><span class="v" style="color:var(--violet)" id="st-myth">-</span></div>
    <div class="stat-pill"><span class="k">Workers</span><span class="v" style="color:var(--teal)" id="st-wrk">-</span></div>
    <div class="stat-pill"><span class="k">Value</span><span class="v" id="st-val">-</span></div>
    <div class="stat-pill">
      <span class="k">Our King</span>
      <div class="king-bar"><div class="king-fill" id="k-own" style="background:var(--green);width:100%"></div></div>
      <span class="k" style="margin-left:4px">Enemy</span>
      <div class="king-bar"><div class="king-fill" id="k-opp" style="background:var(--coral);width:100%"></div></div>
    </div>
  </div>
</header>

<main>
  <!-- LEFT: 14x9 SPATIAL BOARD + HEATMAP + ENTITY ATTENTION -->
  <section class="card">
    <div class="card-hdr">
      <span id="board-title">Self Lane (14&times;9)</span>
      <div class="toggles">
        <label><input type="checkbox" id="tog-heat" checked /> Heatmap</label>
        <label><input type="checkbox" id="tog-attn" checked /> Attention</label>
        <label><input type="checkbox" id="tog-enemy" /> Enemy</label>
      </div>
    </div>
    <div id="board-wrap">
      <svg id="board-svg" viewBox="0 0 324 516"></svg>
    </div>
    <div class="legend">
      <span><i class="dot" style="background:#38bdf8"></i>Build Cell Heatmap</span>
      <span><i class="dot" style="background:#fbbf24"></i>Transformer Attention</span>
      <span><i class="dot" style="background:#4ade80"></i>Chosen Tile</span>
    </div>
    <div style="font-size:11px;color:var(--muted)" id="heatmap-note"></div>
  </section>

  <!-- CENTER: LIVE ANIMATED NEURAL NETWORK GRAPH -->
  <section class="card">
    <div class="card-hdr">
      <span>Live Network Activations &amp; Weighted Connections</span>
      <span id="nn-arch-tag" style="color:var(--cyan)"></span>
    </div>
    <canvas id="nn-canvas"></canvas>
    <div class="decision-banner">
      <div>
        <div style="font-size:10px;color:var(--muted);text-transform:uppercase;letter-spacing:0.6px">Chosen Decision</div>
        <div class="move" id="dec-move">-</div>
      </div>
      <div class="conf" id="dec-conf">-</div>
    </div>
    <div class="legend">
      <span><i class="dot" style="background:#38bdf8"></i>Excitatory Signal (+)</span>
      <span><i class="dot" style="background:#fb7185"></i>Inhibitory Signal (&minus;)</span>
      <span><i class="dot" style="background:#fbbf24"></i>Winning Output Path</span>
    </div>
  </section>

  <!-- RIGHT: POLICY HEADS + 51-BIN HL-GAUSS CRITIC -->
  <section class="card">
    <div class="card-hdr"><span>Action-Type Policy Head</span><span id="frame-tag" style="color:var(--muted)"></span></div>
    <div class="bar-list" id="at-bars"></div>

    <div class="card-hdr" style="margin-top:6px"><span id="sub-title">Sub-Head Choices</span></div>
    <div class="bar-list" id="sub-bars"></div>

    <div class="card-hdr" style="margin-top:6px">
      <span>HL-Gauss 51-Bin Critic</span>
      <span id="win-prob-lbl" style="color:var(--green)">50.0% Win</span>
    </div>
    <svg id="value-svg" viewBox="0 0 300 115"></svg>

    <div class="card-hdr" style="margin-top:4px"><span>Match Win-Prob Timeline (click to jump)</span></div>
    <svg id="timeline-svg" viewBox="0 0 300 72"></svg>
  </section>
</main>

<footer>
  <button id="btn-prev">&laquo; Prev</button>
  <button id="btn-play" class="primary">&#9654; Play</button>
  <button id="btn-next">Next &raquo;</button>
  <label style="font-size:12px;display:flex;align-items:center;gap:6px">
    Speed:
    <select id="sel-speed">
      <option value="1400">0.5&times;</option>
      <option value="750" selected>1&times;</option>
      <option value="380">2&times;</option>
      <option value="160">4&times;</option>
    </select>
  </label>
  <label style="font-size:12px;display:flex;align-items:center;gap:5px;cursor:pointer">
    <input type="checkbox" id="tog-key" checked /> Key Moves Only (Skip Pass)
  </label>
  <input type="range" id="scrubber" min="0" max="0" value="0" />
  <span style="font-size:11px;color:var(--muted)" id="scrub-lbl">0 / 0</span>
</footer>

<script>
const TRACE = {data_json};
const META = TRACE.meta;
const EDGES = TRACE.edges;
const ALL_FRAMES = TRACE.frames;

const L0_LABELS = ["Obs-1","Obs-2","CNN-1","CNN-2","CNN-3","Ent-1","Ent-2","Ent-3","Hist-1","Hist-2"];
const L3_LABELS = ["Pass","Build","Upgrade","Worker","Merc","King","Ability","Win V(s)"];

let filtered = [];
let curIdx = 0;
let playing = false;
let playTimer = null;
let animPhase = 0;
let currentFrame = null;

function rebuildFilter() {{
  const keyOnly = document.getElementById("tog-key").checked;
  filtered = keyOnly ? ALL_FRAMES.filter(f => !f.is_pass) : ALL_FRAMES;
  if (filtered.length === 0) filtered = ALL_FRAMES;
  curIdx = Math.min(curIdx, filtered.length - 1);
  const sc = document.getElementById("scrubber");
  sc.max = Math.max(0, filtered.length - 1);
  sc.value = curIdx;
  renderFrame();
}}

function initHeader() {{
  document.getElementById("meta-ckpt").textContent = `${{META.ckpt}} (${{META.params_m}}M)`;
  const res = document.getElementById("meta-result");
  res.textContent = `${{META.nn_won ? "VICTORY" : "DEFEAT"}} vs ${{META.opponent}} • W${{META.final_wave}} • Seed ${{META.seed}}`;
  res.classList.add(META.nn_won ? "win" : "loss");
  document.getElementById("nn-arch-tag").textContent = `CNN + EntityTransf + 5x640 MLP`;
}}

function renderBoard(f) {{
  const svg = document.getElementById("board-svg");
  const showHeat = document.getElementById("tog-heat").checked;
  const showAttn = document.getElementById("tog-attn").checked;
  const showEnemy = document.getElementById("tog-enemy").checked;
  document.getElementById("board-title").textContent = showEnemy ? "Target Enemy Lane (14x9)" : "Self Lane (14x9)";

  const cw = 34, ch = 33, ox = 9, oy = 26;
  let html = "";
  // Front / Back banners
  html += `<text x="162" y="16" text-anchor="middle" fill="#38bdf8" font-size="10" font-weight="700" letter-spacing="1.2">&#9660; FRONT — WAVE SPAWN (row 0) &#9660;</text>`;
  html += `<text x="162" y="505" text-anchor="middle" fill="#fb7185" font-size="10" font-weight="700" letter-spacing="1.2">&#9650; BACK — KING SIDE (row 13) &#9650;</text>`;

  // Grid cells + heatmap
  const hm = (!showEnemy && showHeat) ? f.heatmap : null;
  let maxHm = 0.001;
  if (hm) {{ for (const p of hm) if (p > maxHm) maxHm = p; }}

  for (let r = 0; r < 14; r++) {{
    for (let c = 0; c < 9; c++) {{
      const x = ox + c * cw, y = oy + r * ch;
      const cellIdx = r * 9 + c;
      let fill = "#0c1426";
      let stroke = "#17233d";
      let titleTxt = `r${{r}}, c${{c}}`;
      if (hm && hm[cellIdx] > 0.002) {{
        const norm = Math.pow(hm[cellIdx] / maxHm, 0.55);
        const hue = 205 - norm * 165; // cyan -> gold -> magenta
        const alpha = (0.14 + 0.68 * norm).toFixed(2);
        fill = `hsla(${{hue.toFixed(0)}}, 92%, 56%, ${{alpha}})`;
        stroke = `hsla(${{hue.toFixed(0)}}, 95%, 68%, 0.7)`;
        titleTxt += ` • Build prob: ${{(hm[cellIdx]*100).toFixed(1)}}%`;
      }}
      html += `<rect x="${{x+1}}" y="${{y+1}}" width="${{cw-2}}" height="${{ch-2}}" rx="4" fill="${{fill}}" stroke="${{stroke}}" stroke-width="1"><title>${{titleTxt}}</title></rect>`;
      if (hm && hm[cellIdx] >= 0.06) {{
        html += `<text x="${{x + cw/2}}" y="${{y + ch/2 + 3}}" text-anchor="middle" fill="#fff" font-size="8.5" font-weight="700" pointer-events="none">${{Math.round(hm[cellIdx]*100)}}%</text>`;
      }}
    }}
  }}

  // Placed towers
  const towers = showEnemy ? f.enemy_towers : f.self_towers;
  for (const t of towers) {{
    const x = ox + t.c * cw, y = oy + t.r * ch;
    const isChosen = !showEnemy && f.chosen_cell === (t.r * 9 + t.c);
    const fill = showEnemy ? "#3b1728" : "#152b4d";
    const stroke = isChosen ? "#4ade80" : (showEnemy ? "#fb7185" : "#38bdf8");
    html += `<rect x="${{x+2}}" y="${{y+2}}" width="${{cw-4}}" height="${{ch-4}}" rx="5" fill="${{fill}}" stroke="${{stroke}}" stroke-width="${{isChosen ? 2.2 : 1.3}}"><title>${{t.name}} (r${{t.r}}, c${{t.c}})</title></rect>`;
    html += `<text x="${{x+cw/2}}" y="${{y+ch/2+3}}" text-anchor="middle" fill="#f8fafc" font-size="8" font-weight="700" pointer-events="none">${{t.short}}</text>`;
  }}

  // Highlight newly chosen build cell
  if (!showEnemy && f.chosen_cell !== null && f.chosen_cell >= 0) {{
    const r = Math.floor(f.chosen_cell / 9), c = f.chosen_cell % 9;
    const x = ox + c * cw, y = oy + r * ch;
    html += `<rect x="${{x+1}}" y="${{y+1}}" width="${{cw-2}}" height="${{ch-2}}" rx="5" fill="none" stroke="#4ade80" stroke-width="2.6" stroke-dasharray="4 2" />`;
  }}

  // Entity Transformer attention arcs
  if (!showEnemy && showAttn && f.attn_arcs && f.attn_arcs.length) {{
    for (const a of f.attn_arcs) {{
      const x1 = ox + a.c1 * cw + cw / 2, y1 = oy + a.r1 * ch + ch / 2;
      const x2 = ox + a.c2 * cw + cw / 2, y2 = oy + a.r2 * ch + ch / 2;
      const mx = (x1 + x2) / 2 + (y2 - y1) * 0.16;
      const my = (y1 + y2) / 2 - (x2 - x1) * 0.16;
      const op = (0.2 + 0.72 * a.w).toFixed(2);
      const sw = (1.0 + 2.4 * a.w).toFixed(1);
      html += `<path d="M ${{x1}} ${{y1}} Q ${{mx}} ${{my}} ${{x2}} ${{y2}}" fill="none" stroke="rgba(251,191,36,${{op}})" stroke-width="${{sw}}" stroke-linecap="round"><title>Entity Attention: ${{(a.raw*100).toFixed(1)}}%</title></path>`;
    }}
  }}
  svg.innerHTML = html;
  document.getElementById("heatmap-note").textContent = f.heatmap
    ? `Heatmap shows build_cell_head probabilities for top fighter: ${{f.heatmap_unit}}`
    : `Build not legal on this step (Combat / insufficient gold).`;
}}

function renderBars(containerId, items, colorFn) {{
  const el = document.getElementById(containerId);
  if (!items || !items.length) {{
    el.innerHTML = `<div style="font-size:11px;color:var(--muted)">No sub-arguments for this action.</div>`;
    return;
  }}
  el.innerHTML = items.slice(0, 6).map((it, idx) => {{
    const pct = (it.p * 100).toFixed(1);
    const col = colorFn(idx, it);
    return `<div class="bar-row ${{idx === 0 ? "top" : ""}}">
      <span class="lbl" title="${{it.label}}">${{it.label}}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${{Math.max(1.5, it.p*100)}}%;background:${{col}}"></div></div>
      <span class="bar-pct">${{pct}}%</span>
    </div>`;
  }}).join("");
}}

function renderValueCurve(f) {{
  const svg = document.getElementById("value-svg");
  const bins = f.v_bins;
  const n = bins.length;
  const winP = ((f.v_scalar + 1) * 50).toFixed(1);
  const lbl = document.getElementById("win-prob-lbl");
  lbl.textContent = `${{winP}}% Win (V=${{f.v_scalar >= 0 ? "+" : ""}}${{f.v_scalar.toFixed(2)}})`;
  lbl.style.color = f.v_scalar >= 0.05 ? "var(--green)" : (f.v_scalar <= -0.05 ? "var(--coral)" : "var(--gold)");

  const W = 300, H = 115, padL = 16, padR = 16, padT = 12, padB = 22;
  const uw = W - padL - padR, uh = H - padT - padB;
  const maxP = Math.max(0.05, ...bins);
  let pts = [];
  for (let i = 0; i < n; i++) {{
    const x = padL + (i / Math.max(1, n - 1)) * uw;
    const y = padT + uh - (bins[i] / maxP) * uh;
    pts.push(`${{x.toFixed(1)}},${{y.toFixed(1)}}`);
  }}
  const area = `${{padL}},${{padT + uh}} ` + pts.join(" ") + ` ${{(padL + uw).toFixed(1)}},${{padT + uh}}`;
  const vx = padL + ((f.v_scalar + 1) / 2) * uw;
  const midX = padL + uw / 2;

  svg.innerHTML = `
    <defs>
      <linearGradient id="vg" x1="0" x2="1" y1="0" y2="0">
        <stop offset="0%" stop-color="#fb7185" stop-opacity="0.55"/>
        <stop offset="50%" stop-color="#38bdf8" stop-opacity="0.45"/>
        <stop offset="100%" stop-color="#4ade80" stop-opacity="0.65"/>
      </linearGradient>
    </defs>
    <line x1="${{midX}}" y1="${{padT}}" x2="${{midX}}" y2="${{padT+uh}}" stroke="#263654" stroke-dasharray="3 3" />
    <polygon points="${{area}}" fill="url(#vg)" />
    <polyline points="${{pts.join(" ")}}" fill="none" stroke="#38bdf8" stroke-width="2" />
    <line x1="${{vx.toFixed(1)}}" y1="${{padT-2}}" x2="${{vx.toFixed(1)}}" y2="${{padT+uh}}" stroke="#fbbf24" stroke-width="2" />
    <text x="${{padL}}" y="${{H-6}}" fill="#fb7185" font-size="9">-1.0 Loss</text>
    <text x="${{midX}}" y="${{H-6}}" text-anchor="middle" fill="#8ca0bf" font-size="9">0.0 Even</text>
    <text x="${{W-padR}}" y="${{H-6}}" text-anchor="end" fill="#4ade80" font-size="9">+1.0 Win</text>
  `;
}}

function renderTimeline() {{
  const svg = document.getElementById("timeline-svg");
  const W = 300, H = 72, padX = 10, padY = 10;
  const uw = W - 2 * padX, uh = H - 2 * padY;
  const n = Math.max(1, filtered.length);
  let pts = [];
  for (let i = 0; i < filtered.length; i++) {{
    const x = padX + (i / Math.max(1, n - 1)) * uw;
    const y = padY + uh * (1 - (filtered[i].v_scalar + 1) / 2);
    pts.push(`${{x.toFixed(1)}},${{y.toFixed(1)}}`);
  }}
  const cx = padX + (curIdx / Math.max(1, n - 1)) * uw;
  const cy = padY + uh * (1 - (filtered[curIdx].v_scalar + 1) / 2);
  svg.innerHTML = `
    <line x1="${{padX}}" y1="${{H/2}}" x2="${{W-padX}}" y2="${{H/2}}" stroke="#243452" stroke-dasharray="3 3" />
    <polyline points="${{pts.join(" ")}}" fill="none" stroke="#2dd4bf" stroke-width="1.8" />
    <line x1="${{cx.toFixed(1)}}" y1="4" x2="${{cx.toFixed(1)}}" y2="${{H-4}}" stroke="#fbbf24" stroke-width="1.4" />
    <circle cx="${{cx.toFixed(1)}}" cy="${{cy.toFixed(1)}}" r="4" fill="#fbbf24" stroke="#070b14" stroke-width="1.5" />
  `;
}}

function drawNeuralGraph() {{
  const canvas = document.getElementById("nn-canvas");
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  if (rect.width < 10) return;
  if (canvas.width !== Math.round(rect.width * dpr) || canvas.height !== Math.round(rect.height * dpr)) {{
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
  }}
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const W = rect.width, H = rect.height;
  ctx.clearRect(0, 0, W, H);
  if (!currentFrame) return;

  const f = currentFrame;
  const layers = [f.layers.l0, f.layers.l1, f.layers.l2, f.layers.l3];
  const titles = ["Encoders (Obs/CNN/Ent/Hist)", "ResBlock Mid", "Fused Trunk h", "Decision Heads"];
  const xs = [W * 0.14, W * 0.38, W * 0.62, W * 0.85];

  function nodePos(li, ni) {{
    const count = layers[li].length;
    const top = 42, bot = H - 24;
    const step = count > 1 ? (bot - top) / (count - 1) : 0;
    return {{ x: xs[li], y: top + ni * step }};
  }}

  // Layer headers
  ctx.font = "600 10px Inter, sans-serif";
  ctx.fillStyle = "#7c93b8";
  ctx.textAlign = "center";
  for (let li = 0; li < 4; li++) {{
    ctx.fillText(titles[li], xs[li], 20);
  }}

  // Draw weighted connections + animated pulses
  const mats = [EDGES.w01, EDGES.w12, EDGES.w23];
  const winOutIdx = [0, 2, 3, 6, 7, 8, 9].indexOf(f.act_id);

  for (let li = 0; li < 3; li++) {{
    const mat = mats[li];
    const src = layers[li];
    const dst = layers[li + 1];
    for (let j = 0; j < dst.length; j++) {{
      const p2 = nodePos(li + 1, j);
      for (let i = 0; i < src.length; i++) {{
        const w = mat[j][i];
        const signal = src[i] * w;
        const mag = Math.abs(signal);
        if (mag < 0.08) continue;
        const p1 = nodePos(li, i);
        const isWinEdge = (li === 2 && j === winOutIdx && mag > 0.14);
        const alpha = Math.min(0.85, 0.08 + mag * (isWinEdge ? 1.15 : 0.65));
        ctx.strokeStyle = isWinEdge
          ? `rgba(251, 191, 36, ${{alpha.toFixed(2)}})`
          : (signal >= 0
              ? `rgba(56, 189, 248, ${{alpha.toFixed(2)}})`
              : `rgba(251, 113, 133, ${{alpha.toFixed(2)}})` );
        ctx.lineWidth = isWinEdge ? (1.2 + mag * 2.2) : (0.6 + mag * 1.4);
        ctx.beginPath();
        const cx = (p1.x + p2.x) / 2;
        ctx.moveTo(p1.x, p1.y);
        ctx.bezierCurveTo(cx, p1.y, cx, p2.y, p2.x, p2.y);
        ctx.stroke();

        // Flowing pulse dot on strongest edges
        if (mag > 0.34 || isWinEdge) {{
          const t = (animPhase + (i * 0.17 + j * 0.23 + li * 0.31)) % 1.0;
          const omt = 1 - t;
          const bx = omt*omt*omt*p1.x + 3*omt*omt*t*cx + 3*omt*t*t*cx + t*t*t*p2.x;
          const by = omt*omt*omt*p1.y + 3*omt*omt*t*p1.y + 3*omt*t*t*p2.y + t*t*t*p2.y;
          ctx.fillStyle = isWinEdge ? "#fbbf24" : (signal >= 0 ? "#7dd3fc" : "#fda4af");
          ctx.beginPath();
          ctx.arc(bx, by, isWinEdge ? 2.6 : 1.8, 0, Math.PI * 2);
          ctx.fill();
        }}
      }}
    }}
  }}

  // Draw nodes
  for (let li = 0; li < 4; li++) {{
    const vals = layers[li];
    for (let i = 0; i < vals.length; i++) {{
      const p = nodePos(li, i);
      const v = vals[i];
      const mag = Math.min(1.0, Math.abs(v));
      const isWinNode = (li === 3 && i === winOutIdx);
      const r = li === 3 ? (8 + mag * 7) : (6 + mag * 4.5);

      // Glow
      const grad = ctx.createRadialGradient(p.x, p.y, 1, p.x, p.y, r * 2.2);
      const glowCol = isWinNode ? "rgba(251,191,36,0.55)"
        : (v >= 0 ? `rgba(56,189,248,${{(0.15 + 0.45*mag).toFixed(2)}})` : `rgba(251,113,133,${{(0.15 + 0.45*mag).toFixed(2)}})`);
      grad.addColorStop(0, glowCol);
      grad.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(p.x, p.y, r * 2.2, 0, Math.PI * 2);
      ctx.fill();

      // Core circle
      ctx.fillStyle = isWinNode ? "#fbbf24" : (v >= 0 ? "#0ea5e9" : "#e11d48");
      ctx.globalAlpha = 0.25 + 0.75 * mag;
      ctx.beginPath();
      ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.globalAlpha = 1.0;
      ctx.strokeStyle = isWinNode ? "#fef08a" : "#e2e8f0";
      ctx.lineWidth = isWinNode ? 2.2 : 1.1;
      ctx.stroke();

      // Labels on L0 and L3
      if (li === 0) {{
        ctx.font = "600 10px Inter, sans-serif";
        ctx.fillStyle = "#cbd5e1";
        ctx.textAlign = "right";
        ctx.fillText(L0_LABELS[i], p.x - r - 6, p.y + 3);
      }} else if (li === 3) {{
        ctx.font = isWinNode ? "700 11px Inter, sans-serif" : "600 10px Inter, sans-serif";
        ctx.fillStyle = isWinNode ? "#fde047" : "#cbd5e1";
        ctx.textAlign = "left";
        const pct = Math.round(v * 100);
        ctx.fillText(`${{L3_LABELS[i]}} ${{pct}}%`, p.x + r + 7, p.y + 3.5);
      }}
    }}
  }}
}}

function animate() {{
  animPhase = (animPhase + 0.012) % 1.0;
  drawNeuralGraph();
  requestAnimationFrame(animate);
}}

function renderFrame() {{
  if (!filtered.length) return;
  const f = filtered[curIdx];
  currentFrame = f;

  document.getElementById("st-wave").textContent = `W${{f.wave}} (${{f.phase}})`;
  document.getElementById("st-gold").textContent = `${{f.gold}}g`;
  document.getElementById("st-myth").textContent = `${{f.mythium}}`;
  document.getElementById("st-wrk").textContent = `${{f.workers}}`;
  document.getElementById("st-val").textContent = `${{f.fval}}`;
  document.getElementById("k-own").style.width = `${{f.own_king}}%`;
  document.getElementById("k-opp").style.width = `${{f.opp_king}}%`;

  document.getElementById("dec-move").textContent = f.desc;
  const chosenProb = (f.at_policy.find(a => a.id === f.act_id)?.p || 0) * 100;
  document.getElementById("dec-conf").textContent = `${{chosenProb.toFixed(1)}}% confidence`;
  document.getElementById("frame-tag").textContent = `Step #${{f.step}}`;
  document.getElementById("sub-title").textContent = f.sub_title || "Sub-Head Choices";

  document.getElementById("scrubber").value = curIdx;
  document.getElementById("scrub-lbl").textContent = `${{curIdx + 1}} / ${{filtered.length}}`;

  renderBoard(f);
  renderBars("at-bars", f.at_policy, (idx) => idx === 0 ? "#38bdf8" : "#475569");
  renderBars("sub-bars", f.sub_choices, (idx) => idx === 0 ? "#a78bfa" : "#475569");
  renderValueCurve(f);
  renderTimeline();
}}

function setPlaying(p) {{
  playing = p;
  document.getElementById("btn-play").innerHTML = playing ? "&#10074;&#10074; Pause" : "&#9654; Play";
  if (playTimer) clearInterval(playTimer);
  if (playing) {{
    const ms = Number(document.getElementById("sel-speed").value);
    playTimer = setInterval(() => {{
      if (curIdx < filtered.length - 1) {{ curIdx++; renderFrame(); }}
      else {{ setPlaying(false); }}
    }}, ms);
  }}
}}

document.getElementById("btn-prev").onclick = () => {{ setPlaying(false); if (curIdx > 0) {{ curIdx--; renderFrame(); }} }};
document.getElementById("btn-next").onclick = () => {{ setPlaying(false); if (curIdx < filtered.length - 1) {{ curIdx++; renderFrame(); }} }};
document.getElementById("btn-play").onclick = () => {{ if (!playing && curIdx >= filtered.length - 1) curIdx = 0; setPlaying(!playing); }};
document.getElementById("sel-speed").onchange = () => {{ if (playing) setPlaying(true); }};
document.getElementById("tog-key").onchange = rebuildFilter;
document.getElementById("tog-heat").onchange = renderFrame;
document.getElementById("tog-attn").onchange = renderFrame;
document.getElementById("tog-enemy").onchange = renderFrame;
document.getElementById("scrubber").oninput = (e) => {{ setPlaying(false); curIdx = Number(e.target.value); renderFrame(); }};
document.getElementById("timeline-svg").onclick = (e) => {{
  const rect = e.currentTarget.getBoundingClientRect();
  const frac = Math.max(0, Math.min(1, (e.clientX - rect.left - 10) / Math.max(1, rect.width - 20)));
  setPlaying(false);
  curIdx = Math.round(frac * Math.max(0, filtered.length - 1));
  renderFrame();
}};
window.addEventListener("keydown", (e) => {{
  if (e.code === "Space") {{ e.preventDefault(); document.getElementById("btn-play").click(); }}
  else if (e.code === "ArrowRight") document.getElementById("btn-next").click();
  else if (e.code === "ArrowLeft") document.getElementById("btn-prev").click();
}});

initHeader();
rebuildFilter();
requestAnimationFrame(animate);
</script>
</body>
</html>
"""


def export_nn_visualizer(cfg: VisualizerConfig) -> dict[str, Any]:
    """Records a match trace and writes the self-contained interactive HTML viewer."""
    trace = record_nn_trace(cfg)
    html = render_visualizer_html(trace)
    out = Path(cfg.out_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return trace["meta"]
