"""Interactive 3Blue1Brown-style neural-network visualizer for Legion TD 2 v2+ models.

Records a real match from a trained `Ltd2ActorCritic` checkpoint (capturing live economy &
encoder inputs, all 5 residual trunk blocks, `_PlacedTowerEntityEncoder` multi-head
attention weights, `14x9` `build_cell` probability heatmaps, action/sub-head policies,
and 51-bin HL-Gauss critic distributions) and renders a zero-dependency interactive HTML viewer.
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
    int(ActionType.CHOOSE_SPELL),
    int(ActionType.SELL),
)

HIDDEN_NODES_PER_LAYER = 16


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


def _pool_mat(mat: np.ndarray, out_k: int, in_k: int) -> list[list[float]]:
    rows = np.array_split(mat, out_k, axis=0)
    out = np.zeros((out_k, in_k), dtype=np.float32)
    for r_i, r_chunk in enumerate(rows):
        cols = np.array_split(r_chunk, in_k, axis=1)
        for c_i, cell in enumerate(cols):
            out[r_i, c_i] = float(cell.mean()) if cell.size else 0.0
    scale = float(np.max(np.abs(out))) + 1e-6
    return [[round(float(v / scale), 3) for v in row] for row in out]


def _compute_static_edge_weights(model: Ltd2ActorCritic) -> list[list[list[float]]]:
    """Extracts per-layer signed connectivity matrices across all real ResBlocks + output heads."""
    hd = model.cfg.hidden_dim
    k_h = HIDDEN_NODES_PER_LAYER
    mats: list[list[list[float]]] = []

    # Edge 0: Input (16: 8 Econ/State + 3 CNN + 3 Entity + 2 WaveHist) -> Block 0 (16)
    if len(model.blocks) > 0 and hasattr(model.blocks[0], "fc1"):
        w0 = model.blocks[0].fc1.weight.detach().float().cpu().numpy()
    else:
        w0 = np.eye(hd, dtype=np.float32)
    mats.append(_pool_mat(w0, k_h, 16))

    # Edges 1..N-1: ResBlock i -> ResBlock i+1 (effective fc2 @ fc1 projection per block)
    num_blocks = max(1, len(model.blocks))
    for bi in range(num_blocks - 1):
        blk = model.blocks[bi + 1]
        if hasattr(blk, "fc1") and hasattr(blk, "fc2"):
            w_eff = (
                blk.fc2.weight.detach().float().cpu().numpy()
                @ blk.fc1.weight.detach().float().cpu().numpy()
            )
        else:
            w_eff = np.eye(hd, dtype=np.float32)
        mats.append(_pool_mat(w_eff, k_h, k_h))

    # Penultimate edge: Last ResBlock -> Fused Trunk h (if >= 1 block)
    last_blk = model.blocks[-1] if len(model.blocks) > 0 else None
    if last_blk is not None and hasattr(last_blk, "fc2"):
        wf = last_blk.fc2.weight.detach().float().cpu().numpy()
    else:
        wf = np.eye(hd, dtype=np.float32)
    mats.append(_pool_mat(wf, k_h, k_h))

    # Final edge: Fused Trunk h (16) -> 10 Decision Outputs (9 actions + Value V(s))
    at_w = model.action_type_head.weight.detach().float().cpu().numpy()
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
    out_rows = np.concatenate([at_w[list(GRAPH_OUTPUT_ACTIONS)], v_row], axis=0)  # (10, hd)
    mats.append(_pool_mat(out_rows, len(GRAPH_OUTPUT_ACTIONS) + 1, k_h))
    return mats


@torch.no_grad()
def _forward_with_trace(
    model: Ltd2ActorCritic,
    obs_t: torch.Tensor,
    masks_t: dict[str, torch.Tensor],
    extras_t: dict[str, torch.Tensor],
    econ_inputs: list[float],
    deterministic: bool = True,
) -> dict[str, Any]:
    """Runs one forward pass capturing all ResBlock activations, entity attention, heatmaps, and heads."""
    x = model.input_proj(obs_t)
    block_acts: list[list[float]] = []
    for blk in model.blocks:
        x = blk(x)
        block_acts.append(_group_activations(x[0], HIDDEN_NODES_PER_LAYER))
    if not block_acts:
        block_acts.append(_group_activations(x[0], HIDDEN_NODES_PER_LAYER))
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

                if last_attn_w is not None and bool(any_valid[0].item()):
                    w_mat = last_attn_w[0].float().cpu().numpy()
                    s_idx = sel_idx[0].cpu().numpy()
                    s_val = valid[0].cpu().numpy()
                    self_positions: list[tuple[int, int, int]] = []
                    for ti in range(K):
                        if not s_val[ti]:
                            continue
                        flat = int(s_idx[ti])
                        if flat < 126:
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

    v_raw = model.value_head(h)
    v_scalar = float(model.value_logits_to_scalar(v_raw)[0].item())
    if model.cfg.value_bins > 1:
        v_probs = F.softmax(v_raw[0].float(), dim=-1).cpu().numpy()
        v_bins = [round(float(p), 4) for p in v_probs]
    else:
        v_bins = [round(v_scalar, 4)]

    at_raw = model.action_type_head(h)
    at_logits, _ = _safe_masked_logits(at_raw, masks_t["action_types"], temperature=1.0)
    at_probs = F.softmax(at_logits[0], dim=-1).cpu().numpy()
    legal_at = masks_t["action_types"][0].cpu().numpy()
    if deterministic:
        chosen_at = int(np.argmax(at_probs))
    else:
        chosen_at = int(torch.multinomial(F.softmax(at_logits[0], dim=-1), 1).item())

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

    # Build full multi-layer activation stack:
    # Input (16: 8 Econ/State + 3 CNN + 3 Entity + 2 WaveHist) -> ResBlock 1..N (16 each) -> Fused h (16) -> 10 Outputs
    input_layer = (
        econ_inputs
        + _group_energy(spatial_act, 3)
        + _group_energy(entity_act, 3)
        + _group_energy(wave_act, 2)
    )
    fused_layer = _group_activations(h[0], HIDDEN_NODES_PER_LAYER)
    output_layer = [round(float(at_probs[aid]), 4) for aid in GRAPH_OUTPUT_ACTIONS] + [
        round(0.5 * (v_scalar + 1.0), 4)
    ]
    all_layers = [input_layer, *block_acts, fused_layer, output_layer]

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
        "layers": all_layers,
    }


@dataclass
class VisualizerConfig:
    map_dir: str
    ckpt_path: str
    out_html: str
    opponent: str = "platinum"
    mode: str = "2v2"
    seed: int = 4242
    max_waves: int = 21
    focus_slot: int = 1
    prefer_win: bool = True
    max_seed_tries: int = 6
    device: str = "auto"


def record_nn_trace(cfg: VisualizerConfig) -> dict[str, Any]:
    """Plays a real game and records full 7-layer neural-network telemetry for `focus_slot`."""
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

    num_blocks = max(1, len(model.blocks))
    layer_titles = (
        ["Inputs (Econ + Enc)"]
        + [f"ResBlk {i + 1}" for i in range(num_blocks)]
        + ["Fused h", "Outputs"]
    )
    layer_dims = (
        [f"{model.cfg.obs_dim}+sp"]
        + [f"{model.cfg.hidden_dim}" for _ in range(num_blocks)]
        + [f"{model.cfg.hidden_dim}", "Policy+V"]
    )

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
                    o = st["obs"][0]
                    ph_idx = int(np.argmax(o[1:5]))
                    phase_name = ("Build", "Combat", "Intermission", "Over")[ph_idx]
                    own_king_f = float(np.clip(o[7], 0.0, 1.0))
                    opp_king_f = float(np.clip(o[12], 0.0, 1.0))
                    own_king_hp = round(own_king_f * 100.0, 1)
                    opp_king_hp = round(opp_king_f * 100.0, 1)
                    gold = int(round(float(o[self_off + 0]) * 500.0))
                    mythium = int(round(float(o[self_off + 1]) * 500.0))
                    total_myth = int(round(float(o[self_off + 2]) * 2000.0))
                    workers = round(float(o[self_off + 3]) * 50.0, 1)
                    income = int(round(float(o[self_off + 4]) * 300.0))
                    fval = int(round(float(o[self_off + 5]) * 5000.0))

                    # 8 normalized economy/game-state input activations in [0, 1]
                    econ_inputs = [
                        round(float(np.clip(gold / 400.0, 0.0, 1.0)), 3),
                        round(float(np.clip(mythium / 200.0, 0.0, 1.0)), 3),
                        round(float(np.clip(workers / 25.0, 0.0, 1.0)), 3),
                        round(float(np.clip(income / 180.0, 0.0, 1.0)), 3),
                        round(float(np.clip(fval / 3000.0, 0.0, 1.0)), 3),
                        round(float(np.clip(w / 21.0, 0.0, 1.0)), 3),
                        round(own_king_f, 3),
                        round(opp_king_f, 3),
                    ]

                    tr = _forward_with_trace(
                        model, obs_t, masks_t, extras_t, econ_inputs=econ_inputs, deterministic=True
                    )
                    at_i, a0_i, a1_i = tr["chosen"]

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
                        {"label": _name_for(sc["kind"], sc["idx"]), "p": sc["p"]}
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
                            "total_myth": total_myth,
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
                "num_blocks": num_blocks,
                "hidden_dim": model.cfg.hidden_dim,
                "layer_titles": layer_titles,
                "layer_dims": layer_dims,
                "output_action_ids": list(GRAPH_OUTPUT_ACTIONS),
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
    """Renders a self-contained 3Blue1Brown-style interactive HTML5/SVG/Canvas visualizer."""
    data_json = json.dumps(trace, separators=(",", ":"))
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Legion TD 2 — 3Blue1Brown Neural Network Visualizer</title>
<style>
  :root {{
    --bg: #04070e;
    --panel: #0a101d;
    --panel2: #10192b;
    --border: #1b2842;
    --text: #e6edf7;
    --muted: #7f95b8;
    --blue: #58c4dd;
    --teal: #5cd0b3;
    --gold: #f0c451;
    --coral: #fc6255;
    --violet: #b189c6;
    --green: #83c167;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: var(--bg);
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
    gap: 10px;
    padding: 10px 18px;
    background: #080d18;
    border-bottom: 1px solid var(--border);
  }}
  .title-grp h1 {{
    font-size: 15px;
    font-weight: 700;
    letter-spacing: 0.25px;
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .badge {{
    font-size: 11px;
    padding: 2px 8px;
    border-radius: 999px;
    font-weight: 600;
    background: rgba(88, 196, 221, 0.14);
    color: var(--blue);
    border: 1px solid rgba(88, 196, 221, 0.35);
  }}
  .badge.win {{ background: rgba(131, 193, 103, 0.16); color: var(--green); border-color: rgba(131, 193, 103, 0.45); }}
  .badge.loss {{ background: rgba(252, 98, 85, 0.16); color: var(--coral); border-color: rgba(252, 98, 85, 0.45); }}
  .stats-strip {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; font-size: 12px; }}
  .stat-pill {{
    background: var(--panel2);
    border: 1px solid var(--border);
    padding: 4px 9px;
    border-radius: 7px;
    display: flex;
    gap: 6px;
    align-items: center;
  }}
  .stat-pill span.k {{ color: var(--muted); font-size: 11px; }}
  .stat-pill span.v {{ font-weight: 700; font-variant-numeric: tabular-nums; }}
  .king-bar {{ width: 64px; height: 7px; background: #182235; border-radius: 4px; overflow: hidden; }}
  .king-fill {{ height: 100%; transition: width 0.2s ease; }}
  main {{
    flex: 1;
    display: grid;
    grid-template-columns: 326px minmax(580px, 1fr) 316px;
    gap: 12px;
    padding: 12px 16px;
    max-width: 1860px;
    width: 100%;
    margin: 0 auto;
  }}
  @media (max-width: 1280px) {{ main {{ grid-template-columns: 1fr; }} }}
  .card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 11px;
    padding: 11px 13px;
    display: flex;
    flex-direction: column;
    gap: 9px;
  }}
  .card-hdr {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 11px;
    font-weight: 700;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.7px;
  }}
  .toggles {{ display: flex; gap: 8px; font-size: 11px; text-transform: none; letter-spacing: 0; }}
  .toggles label {{ display: flex; align-items: center; gap: 4px; cursor: pointer; color: var(--text); }}
  #board-svg {{ width: 100%; height: auto; display: block; border-radius: 8px; background: #050912; border: 1px solid #162238; }}
  #nn-canvas {{ width: 100%; height: 550px; display: block; border-radius: 8px; background: #03060c; border: 1px solid #162238; }}
  .econ-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 7px;
  }}
  .econ-box {{
    background: #070d18;
    border: 1px solid #17233a;
    border-radius: 8px;
    padding: 6px 8px;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }}
  .econ-top {{ display: flex; justify-content: space-between; align-items: baseline; font-size: 11px; }}
  .econ-top .ek {{ color: var(--muted); font-weight: 600; }}
  .econ-top .ev {{ font-weight: 700; font-variant-numeric: tabular-nums; }}
  .econ-bar {{ height: 4px; background: #142035; border-radius: 3px; overflow: hidden; }}
  .econ-fill {{ height: 100%; border-radius: 3px; transition: width 0.16s ease; }}
  .decision-banner {{
    background: linear-gradient(90deg, rgba(88, 196, 221, 0.14), rgba(240, 196, 81, 0.10));
    border: 1px solid rgba(88, 196, 221, 0.35);
    border-radius: 8px;
    padding: 9px 13px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
  }}
  .decision-banner .move {{ font-size: 14px; font-weight: 700; color: #fff; }}
  .decision-banner .conf {{ font-size: 12px; font-weight: 700; color: var(--gold); font-variant-numeric: tabular-nums; }}
  .bar-list {{ display: flex; flex-direction: column; gap: 6px; }}
  .bar-row {{ display: grid; grid-template-columns: 92px 1fr 44px; align-items: center; gap: 7px; font-size: 12px; }}
  .bar-row .lbl {{ white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: var(--text); }}
  .bar-track {{ height: 8px; background: #131d31; border-radius: 4px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 4px; transition: width 0.16s ease; }}
  .bar-pct {{ text-align: right; font-variant-numeric: tabular-nums; color: var(--muted); font-size: 11px; }}
  .bar-row.top .lbl {{ color: #fff; font-weight: 700; }}
  .bar-row.top .bar-pct {{ color: var(--blue); font-weight: 700; }}
  #value-svg, #timeline-svg {{ width: 100%; display: block; background: #050912; border: 1px solid #162238; border-radius: 8px; }}
  #timeline-svg {{ cursor: pointer; }}
  footer {{
    background: #080d18;
    border-top: 1px solid var(--border);
    padding: 9px 18px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 11px;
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
  button:hover {{ border-color: var(--blue); color: #fff; }}
  button.primary {{ background: rgba(88, 196, 221, 0.18); border-color: var(--blue); color: var(--blue); }}
  input[type="range"] {{ flex: 1; min-width: 180px; accent-color: var(--blue); }}
  select {{ background: var(--panel2); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 5px 8px; font-size: 12px; }}
  .legend {{ font-size: 11px; color: var(--muted); display: flex; gap: 12px; flex-wrap: wrap; }}
  .dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 4px; }}
</style>
</head>
<body>
<header>
  <div class="title-grp">
    <h1>
      <span>LTD2 v2+ Neural Network</span>
      <span class="badge" id="meta-ckpt"></span>
      <span class="badge" id="meta-result"></span>
    </h1>
  </div>
  <div class="stats-strip">
    <div class="stat-pill"><span class="k">Wave</span><span class="v" id="st-wave">-</span></div>
    <div class="stat-pill">
      <span class="k">Our King</span>
      <div class="king-bar"><div class="king-fill" id="k-own" style="background:var(--green);width:100%"></div></div>
      <span class="v" id="k-own-txt" style="font-size:11px">100%</span>
      <span class="k" style="margin-left:5px">Enemy</span>
      <div class="king-bar"><div class="king-fill" id="k-opp" style="background:var(--coral);width:100%"></div></div>
      <span class="v" id="k-opp-txt" style="font-size:11px">100%</span>
    </div>
  </div>
</header>

<main>
  <!-- LEFT: 14x9 SPATIAL BOARD + HEATMAP + ENTITY ATTENTION -->
  <section class="card">
    <div class="card-hdr">
      <span id="board-title">Self Lane (14&times;9)</span>
      <div class="toggles">
        <label><input type="checkbox" id="tog-heat" checked /> Heat</label>
        <label><input type="checkbox" id="tog-attn" checked /> Attn</label>
        <label><input type="checkbox" id="tog-enemy" /> Enemy</label>
      </div>
    </div>
    <svg id="board-svg" viewBox="0 0 324 516"></svg>
    <div class="legend">
      <span><i class="dot" style="background:#58c4dd"></i>Build Prob</span>
      <span><i class="dot" style="background:#f0c451"></i>Tower Attn</span>
      <span><i class="dot" style="background:#83c167"></i>Chosen</span>
    </div>
    <div style="font-size:11px;color:var(--muted)" id="heatmap-note"></div>
  </section>

  <!-- CENTER: 3BLUE1BROWN 7-LAYER NEURAL NETWORK + LIVE ECONOMY -->
  <section class="card">
    <div class="card-hdr">
      <span>Deep Network Activations (3Blue1Brown Style)</span>
      <span id="nn-arch-tag" style="color:var(--blue)"></span>
    </div>
    <!-- Live Economy Telemetry Strip -->
    <div class="econ-grid">
      <div class="econ-box">
        <div class="econ-top"><span class="ek">Gold</span><span class="ev" style="color:var(--gold)" id="ec-gold">0g</span></div>
        <div class="econ-bar"><div class="econ-fill" id="eb-gold" style="background:var(--gold);width:0%"></div></div>
      </div>
      <div class="econ-box">
        <div class="econ-top"><span class="ek">Mythium</span><span class="ev" style="color:var(--violet)" id="ec-myth">0</span></div>
        <div class="econ-bar"><div class="econ-fill" id="eb-myth" style="background:var(--violet);width:0%"></div></div>
      </div>
      <div class="econ-box">
        <div class="econ-top"><span class="ek">Workers / Inc</span><span class="ev" style="color:var(--teal)" id="ec-wrk">3 / 0</span></div>
        <div class="econ-bar"><div class="econ-fill" id="eb-wrk" style="background:var(--teal);width:0%"></div></div>
      </div>
      <div class="econ-box">
        <div class="econ-top"><span class="ek">Fighter Value</span><span class="ev" style="color:var(--blue)" id="ec-fval">0</span></div>
        <div class="econ-bar"><div class="econ-fill" id="eb-fval" style="background:var(--blue);width:0%"></div></div>
      </div>
    </div>

    <canvas id="nn-canvas"></canvas>

    <div class="decision-banner">
      <div>
        <div style="font-size:10px;color:var(--muted);text-transform:uppercase;letter-spacing:0.6px">Chosen Action</div>
        <div class="move" id="dec-move">-</div>
      </div>
      <div class="conf" id="dec-conf">-</div>
    </div>
    <div class="legend">
      <span><i class="dot" style="background:#ffffff"></i>Node Brightness = Activation</span>
      <span><i class="dot" style="background:#58c4dd"></i>Positive Weight (+)</span>
      <span><i class="dot" style="background:#fc6255"></i>Negative Weight (&minus;)</span>
      <span><i class="dot" style="background:#f0c451"></i>Winning Output</span>
    </div>
  </section>

  <!-- RIGHT: POLICY HEADS + 51-BIN HL-GAUSS CRITIC -->
  <section class="card">
    <div class="card-hdr"><span>Action-Type Policy</span><span id="frame-tag" style="color:var(--muted)"></span></div>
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

const INPUT_LABELS = [
  "Gold","Mythium","Workers","Income","FighterVal","Wave","OurKing","OppKing",
  "CNN-1","CNN-2","CNN-3","Entity-1","Entity-2","Entity-3","Hist-1","Hist-2"
];
const OUTPUT_LABELS = ["Pass","Build","Upgrade","Worker","Merc","King","Ability","Spell","Sell","Win V(s)"];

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
  document.getElementById("nn-arch-tag").textContent = `${{META.layer_titles.length}} Layers • ${{META.num_blocks}}x${{META.hidden_dim}} Trunk • ${{META.params_m}}M Params`;
}}

function renderBoard(f) {{
  const svg = document.getElementById("board-svg");
  const showHeat = document.getElementById("tog-heat").checked;
  const showAttn = document.getElementById("tog-attn").checked;
  const showEnemy = document.getElementById("tog-enemy").checked;
  document.getElementById("board-title").textContent = showEnemy ? "Target Enemy Lane (14x9)" : "Self Lane (14x9)";

  const cw = 34, ch = 33, ox = 9, oy = 26;
  let html = "";
  html += `<text x="162" y="16" text-anchor="middle" fill="#58c4dd" font-size="10" font-weight="700" letter-spacing="1.2">&#9660; FRONT — WAVE SPAWN (row 0) &#9660;</text>`;
  html += `<text x="162" y="505" text-anchor="middle" fill="#fc6255" font-size="10" font-weight="700" letter-spacing="1.2">&#9650; BACK — KING SIDE (row 13) &#9650;</text>`;

  const hm = (!showEnemy && showHeat) ? f.heatmap : null;
  let maxHm = 0.001;
  if (hm) {{ for (const p of hm) if (p > maxHm) maxHm = p; }}

  for (let r = 0; r < 14; r++) {{
    for (let c = 0; c < 9; c++) {{
      const x = ox + c * cw, y = oy + r * ch;
      const cellIdx = r * 9 + c;
      let fill = "#0a101d";
      let stroke = "#152137";
      let titleTxt = `r${{r}}, c${{c}}`;
      if (hm && hm[cellIdx] > 0.002) {{
        const norm = Math.pow(hm[cellIdx] / maxHm, 0.55);
        const hue = 200 - norm * 155;
        const alpha = (0.14 + 0.68 * norm).toFixed(2);
        fill = `hsla(${{hue.toFixed(0)}}, 85%, 56%, ${{alpha}})`;
        stroke = `hsla(${{hue.toFixed(0)}}, 90%, 68%, 0.72)`;
        titleTxt += ` • Build prob: ${{(hm[cellIdx]*100).toFixed(1)}}%`;
      }}
      html += `<rect x="${{x+1}}" y="${{y+1}}" width="${{cw-2}}" height="${{ch-2}}" rx="4" fill="${{fill}}" stroke="${{stroke}}" stroke-width="1"><title>${{titleTxt}}</title></rect>`;
      if (hm && hm[cellIdx] >= 0.06) {{
        html += `<text x="${{x + cw/2}}" y="${{y + ch/2 + 3}}" text-anchor="middle" fill="#fff" font-size="8.5" font-weight="700" pointer-events="none">${{Math.round(hm[cellIdx]*100)}}%</text>`;
      }}
    }}
  }}

  const towers = showEnemy ? f.enemy_towers : f.self_towers;
  for (const t of towers) {{
    const x = ox + t.c * cw, y = oy + t.r * ch;
    const isChosen = !showEnemy && f.chosen_cell === (t.r * 9 + t.c);
    const fill = showEnemy ? "#331420" : "#122642";
    const stroke = isChosen ? "#83c167" : (showEnemy ? "#fc6255" : "#58c4dd");
    html += `<rect x="${{x+2}}" y="${{y+2}}" width="${{cw-4}}" height="${{ch-4}}" rx="5" fill="${{fill}}" stroke="${{stroke}}" stroke-width="${{isChosen ? 2.2 : 1.3}}"><title>${{t.name}} (r${{t.r}}, c${{t.c}})</title></rect>`;
    html += `<text x="${{x+cw/2}}" y="${{y+ch/2+3}}" text-anchor="middle" fill="#f8fafc" font-size="8" font-weight="700" pointer-events="none">${{t.short}}</text>`;
  }}

  if (!showEnemy && f.chosen_cell !== null && f.chosen_cell >= 0) {{
    const r = Math.floor(f.chosen_cell / 9), c = f.chosen_cell % 9;
    const x = ox + c * cw, y = oy + r * ch;
    html += `<rect x="${{x+1}}" y="${{y+1}}" width="${{cw-2}}" height="${{ch-2}}" rx="5" fill="none" stroke="#83c167" stroke-width="2.5" stroke-dasharray="4 2" />`;
  }}

  if (!showEnemy && showAttn && f.attn_arcs && f.attn_arcs.length) {{
    for (const a of f.attn_arcs) {{
      const x1 = ox + a.c1 * cw + cw / 2, y1 = oy + a.r1 * ch + ch / 2;
      const x2 = ox + a.c2 * cw + cw / 2, y2 = oy + a.r2 * ch + ch / 2;
      const mx = (x1 + x2) / 2 + (y2 - y1) * 0.16;
      const my = (y1 + y2) / 2 - (x2 - x1) * 0.16;
      const op = (0.2 + 0.72 * a.w).toFixed(2);
      const sw = (1.0 + 2.3 * a.w).toFixed(1);
      html += `<path d="M ${{x1}} ${{y1}} Q ${{mx}} ${{my}} ${{x2}} ${{y2}}" fill="none" stroke="rgba(240,196,81,${{op}})" stroke-width="${{sw}}" stroke-linecap="round"><title>Entity Attention: ${{(a.raw*100).toFixed(1)}}%</title></path>`;
    }}
  }}
  svg.innerHTML = html;
  document.getElementById("heatmap-note").textContent = f.heatmap
    ? `Heatmap: build_cell_head probabilities for ${{f.heatmap_unit}}`
    : `Build not legal on this step.`;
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
        <stop offset="0%" stop-color="#fc6255" stop-opacity="0.55"/>
        <stop offset="50%" stop-color="#58c4dd" stop-opacity="0.45"/>
        <stop offset="100%" stop-color="#83c167" stop-opacity="0.65"/>
      </linearGradient>
    </defs>
    <line x1="${{midX}}" y1="${{padT}}" x2="${{midX}}" y2="${{padT+uh}}" stroke="#23324d" stroke-dasharray="3 3" />
    <polygon points="${{area}}" fill="url(#vg)" />
    <polyline points="${{pts.join(" ")}}" fill="none" stroke="#58c4dd" stroke-width="2" />
    <line x1="${{vx.toFixed(1)}}" y1="${{padT-2}}" x2="${{vx.toFixed(1)}}" y2="${{padT+uh}}" stroke="#f0c451" stroke-width="2" />
    <text x="${{padL}}" y="${{H-6}}" fill="#fc6255" font-size="9">-1.0 Loss</text>
    <text x="${{midX}}" y="${{H-6}}" text-anchor="middle" fill="#7f95b8" font-size="9">0.0 Even</text>
    <text x="${{W-padR}}" y="${{H-6}}" text-anchor="end" fill="#83c167" font-size="9">+1.0 Win</text>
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
    <line x1="${{padX}}" y1="${{H/2}}" x2="${{W-padX}}" y2="${{H/2}}" stroke="#23324d" stroke-dasharray="3 3" />
    <polyline points="${{pts.join(" ")}}" fill="none" stroke="#5cd0b3" stroke-width="1.8" />
    <line x1="${{cx.toFixed(1)}}" y1="4" x2="${{cx.toFixed(1)}}" y2="${{H-4}}" stroke="#f0c451" stroke-width="1.4" />
    <circle cx="${{cx.toFixed(1)}}" cy="${{cy.toFixed(1)}}" r="4" fill="#f0c451" stroke="#04070e" stroke-width="1.5" />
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
  ctx.fillStyle = "#03060c";
  ctx.fillRect(0, 0, W, H);
  if (!currentFrame) return;

  const f = currentFrame;
  const layers = f.layers;
  const nL = layers.length;
  const leftPad = 82, rightPad = 94, topPad = 36, botPad = 36;
  const xs = [];
  for (let li = 0; li < nL; li++) {{
    xs.push(leftPad + (li / Math.max(1, nL - 1)) * (W - leftPad - rightPad));
  }}

  function nodePos(li, ni) {{
    const count = layers[li].length;
    const span = H - topPad - botPad;
    const margin = li === nL - 1 ? 38 : 4;
    const top = topPad + margin, bot = H - botPad - margin;
    const step = count > 1 ? (bot - top) / (count - 1) : 0;
    return {{ x: xs[li], y: top + ni * step }};
  }}

  const winOutIdx = META.output_action_ids.indexOf(f.act_id);

  // Subtle 3Blue1Brown Econ vs Spatial bracket on the left input column
  const pEconTop = nodePos(0, 0), pEconBot = nodePos(0, 7);
  const pEncTop = nodePos(0, 8), pEncBot = nodePos(0, 15);
  ctx.strokeStyle = "rgba(240, 196, 81, 0.35)";
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(10, pEconTop.y - 6); ctx.lineTo(6, pEconTop.y - 6); ctx.lineTo(6, pEconBot.y + 6); ctx.lineTo(10, pEconBot.y + 6);
  ctx.stroke();
  ctx.strokeStyle = "rgba(88, 196, 221, 0.35)";
  ctx.beginPath();
  ctx.moveTo(10, pEncTop.y - 6); ctx.lineTo(6, pEncTop.y - 6); ctx.lineTo(6, pEncBot.y + 6); ctx.lineTo(10, pEncBot.y + 6);
  ctx.stroke();

  // 1. Dense 3Blue1Brown straight-line weighted web across all layers
  for (let li = 0; li < nL - 1; li++) {{
    const mat = EDGES[li];
    const src = layers[li];
    const dst = layers[li + 1];
    if (!mat) continue;
    for (let j = 0; j < dst.length; j++) {{
      const p2 = nodePos(li + 1, j);
      for (let i = 0; i < src.length; i++) {{
        const w = mat[j][i];
        const a = Math.abs(src[i]);
        const signal = src[i] * w;
        const mag = Math.abs(signal);
        const isLastWin = (li === nL - 2 && j === winOutIdx);
        // Subtle base web (3B1B style) + glowing active signals
        if (mag < 0.04 && !isLastWin) {{
          if ((i + j) % 3 !== 0) continue;
          ctx.strokeStyle = "rgba(100, 125, 165, 0.045)";
          ctx.lineWidth = 0.5;
        }} else if (isLastWin && mag > 0.06) {{
          const al = Math.min(0.92, 0.16 + mag * 1.1);
          ctx.strokeStyle = `rgba(240, 196, 81, ${{al.toFixed(2)}})`;
          ctx.lineWidth = 0.8 + mag * 1.8;
        }} else {{
          const al = Math.min(0.72, 0.04 + mag * 0.58 * (0.4 + 0.6 * a));
          ctx.strokeStyle = w >= 0
            ? `rgba(88, 196, 221, ${{al.toFixed(2)}})`
            : `rgba(252, 98, 85, ${{al.toFixed(2)}})`;
          ctx.lineWidth = 0.45 + mag * 1.25;
        }}
        const p1 = nodePos(li, i);
        ctx.beginPath();
        ctx.moveTo(p1.x, p1.y);
        ctx.lineTo(p2.x, p2.y);
        ctx.stroke();

        // Crisp flowing activation bead on top strongest pathways
        if (mag > 0.42 || (isLastWin && mag > 0.22)) {{
          const t = (animPhase + (i * 0.13 + j * 0.19 + li * 0.27)) % 1.0;
          const bx = p1.x + (p2.x - p1.x) * t;
          const by = p1.y + (p2.y - p1.y) * t;
          ctx.fillStyle = isLastWin ? "#fef08a" : (w >= 0 ? "#a5f3fc" : "#fca5a5");
          ctx.beginPath();
          ctx.arc(bx, by, isLastWin ? 2.1 : 1.4, 0, Math.PI * 2);
          ctx.fill();
        }}
      }}
    }}
  }}

  // 2. 3Blue1Brown crisp glowing circular neurons (dark core -> bright white fill by activation!)
  for (let li = 0; li < nL; li++) {{
    const vals = layers[li];
    for (let i = 0; i < vals.length; i++) {{
      const p = nodePos(li, i);
      const v = vals[i];
      const mag = Math.min(1.0, Math.abs(v));
      const isWinNode = (li === nL - 1 && i === winOutIdx);
      const isValNode = (li === nL - 1 && i === vals.length - 1);
      const r = li === nL - 1 ? 9.5 : 7.5;

      // Subtle outer halo for bright neurons
      if (mag > 0.25 || isWinNode) {{
        const halo = ctx.createRadialGradient(p.x, p.y, r * 0.5, p.x, p.y, r * 2.4);
        halo.addColorStop(0, isWinNode ? "rgba(240,196,81,0.55)" : `rgba(255,255,255,${{(0.22*mag).toFixed(2)}})`);
        halo.addColorStop(1, "rgba(0,0,0,0)");
        ctx.fillStyle = halo;
        ctx.beginPath();
        ctx.arc(p.x, p.y, r * 2.4, 0, Math.PI * 2);
        ctx.fill();
      }}

      // Dark base circle
      ctx.fillStyle = "#060b14";
      ctx.beginPath();
      ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
      ctx.fill();

      // 3B1B grayscale/white activation fill inside the neuron (gold for chosen output, green/red tint for V)
      if (isWinNode) {{
        ctx.fillStyle = `rgba(240, 196, 81, ${{(0.35 + 0.65 * mag).toFixed(2)}})`;
      }} else if (isValNode) {{
        ctx.fillStyle = v >= 0.5 ? `rgba(131, 193, 103, ${{(0.25 + 0.75 * mag).toFixed(2)}})` : `rgba(252, 98, 85, ${{(0.25 + 0.75 * (1-v)).toFixed(2)}})`;
      }} else {{
        const lum = Math.round(20 + 235 * Math.pow(mag, 0.75));
        ctx.fillStyle = `rgb(${{lum}},${{lum}},${{Math.min(255, lum + 12)}})`;
      }}
      ctx.beginPath();
      ctx.arc(p.x, p.y, r - 1.1, 0, Math.PI * 2);
      ctx.fill();

      // Crisp 3B1B white/cyan border ring
      ctx.strokeStyle = isWinNode ? "#fef08a" : (li === 0 && i < 8 ? "#f0c451" : (v >= 0 ? "#cbd5e1" : "#fc6255"));
      ctx.lineWidth = isWinNode ? 2.0 : 1.15;
      ctx.beginPath();
      ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
      ctx.stroke();

      // Input & Output labels
      if (li === 0) {{
        ctx.font = "600 10px Inter, sans-serif";
        ctx.fillStyle = i < 8 ? "#f0c451" : "#93c5fd";
        ctx.textAlign = "right";
        ctx.fillText(INPUT_LABELS[i], p.x - r - 6, p.y + 3.2);
      }} else if (li === nL - 1) {{
        ctx.font = isWinNode ? "700 11px Inter, sans-serif" : "600 10px Inter, sans-serif";
        ctx.fillStyle = isWinNode ? "#fde047" : "#cbd5e1";
        ctx.textAlign = "left";
        const pct = Math.round(v * 100);
        ctx.fillText(`${{OUTPUT_LABELS[i]}} ${{pct}}%`, p.x + r + 7, p.y + 3.5);
      }}
    }}
  }}

  // 3. Column Headers & Real Dimensions (bottom)
  ctx.textAlign = "center";
  for (let li = 0; li < nL; li++) {{
    ctx.font = "700 10px Inter, sans-serif";
    ctx.fillStyle = "#94a3b8";
    ctx.fillText(META.layer_titles[li], xs[li], 18);
    ctx.font = "500 9.5px ui-monospace, SFMono-Regular, monospace";
    ctx.fillStyle = "#526585";
    ctx.fillText(`(${{META.layer_dims[li]}})`, xs[li], H - 10);
  }}
}}

function animate() {{
  animPhase = (animPhase + 0.011) % 1.0;
  drawNeuralGraph();
  requestAnimationFrame(animate);
}}

function renderFrame() {{
  if (!filtered.length) return;
  const f = filtered[curIdx];
  currentFrame = f;

  document.getElementById("st-wave").textContent = `W${{f.wave}} (${{f.phase}})`;
  document.getElementById("k-own").style.width = `${{f.own_king}}%`;
  document.getElementById("k-own-txt").textContent = `${{Math.round(f.own_king)}}%`;
  document.getElementById("k-opp").style.width = `${{f.opp_king}}%`;
  document.getElementById("k-opp-txt").textContent = `${{Math.round(f.opp_king)}}%`;

  // Economy strip
  document.getElementById("ec-gold").textContent = `${{f.gold}}g`;
  document.getElementById("eb-gold").style.width = `${{Math.min(100, (f.gold / 400) * 100)}}%`;
  document.getElementById("ec-myth").textContent = `${{f.mythium}} (${{f.total_myth}})`;
  document.getElementById("eb-myth").style.width = `${{Math.min(100, (f.mythium / 200) * 100)}}%`;
  document.getElementById("ec-wrk").textContent = `${{f.workers}}w / +${{f.income}}`;
  document.getElementById("eb-wrk").style.width = `${{Math.min(100, (f.workers / 25) * 100)}}%`;
  document.getElementById("ec-fval").textContent = `${{f.fval}}`;
  document.getElementById("eb-fval").style.width = `${{Math.min(100, (f.fval / 3000) * 100)}}%`;

  document.getElementById("dec-move").textContent = f.desc;
  const chosenProb = (f.at_policy.find(a => a.id === f.act_id)?.p || 0) * 100;
  document.getElementById("dec-conf").textContent = `${{chosenProb.toFixed(1)}}% confidence`;
  document.getElementById("frame-tag").textContent = `Step #${{f.step}}`;
  document.getElementById("sub-title").textContent = f.sub_title || "Sub-Head Choices";

  document.getElementById("scrubber").value = curIdx;
  document.getElementById("scrub-lbl").textContent = `${{curIdx + 1}} / ${{filtered.length}}`;

  renderBoard(f);
  renderBars("at-bars", f.at_policy, (idx) => idx === 0 ? "#58c4dd" : "#3a4b68");
  renderBars("sub-bars", f.sub_choices, (idx) => idx === 0 ? "#b189c6" : "#3a4b68");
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
