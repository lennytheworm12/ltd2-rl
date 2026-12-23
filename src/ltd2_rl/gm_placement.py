"""Grandmaster placement heatmap prior and v2 -> v3 warm-start utilities.

Extracts empirical half-tile (`27x17 = 459`) or full-tile (`14x9 = 126`) fighter placement
distributions from high-Elo Legion TD 2 APIv2 replays (`data/high_elo_games.jsonl`), and
provides:
1. A compact `.npz` `GMPlacementPrior` for optional decaying KL guidance on `build_cell_head`
   during early `v3` PPO (zero distortion to macro, workers, mercs, Fiesta, or upgrades).
2. `warmstart_v3_checkpoint`: exact `v2+ (14x9) -> v3 (27x17)` weight transfer with optional
   placement-only prior calibration on `build_cell_head` so `v3` starts at full `v2+` strength
   with Grandmaster half-tile & split-tanking priors built in.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ltd2_rl.model import (
    Ltd2ActorCritic,
    PolicyConfig,
    load_checkpoint,
    save_checkpoint,
    transfer_v2_to_v3_weights,
)

WAVE_BUCKET_NAMES: tuple[str, str, str] = ("early_w1_4", "mid_w5_10", "late_w11_21")


def wave_to_bucket(wave: int) -> int:
    """Maps a 1-based wave number into `(0: W1-4, 1: W5-10, 2: W11+)`."""
    if wave <= 4:
        return 0
    if wave <= 10:
        return 1
    return 2


def api_coord_to_cell(gx: float, gz: float, half_tile: bool = True) -> tuple[int, int, int]:
    """Maps canonical APIv2 `(gx in [0.5, 8.5], gz in [0.5, 13.5])` to `(row, col, flat_cell)`.

    Matches `ltd2-env` canonical orientation: `row = 0` is front (spawn, `gz = 13.5`),
    `row = rows - 1` is back (King, `gz = 0.5`), `col = 0` is left/anchor edge (`gx = 0.5`).
    """
    if half_tile:
        rows, cols = 27, 17
        col = int(round((gx - 0.5) * 2.0))
        row = int(round((13.5 - gz) * 2.0))
    else:
        rows, cols = 14, 9
        col = int(round(gx - 0.5))
        row = int(round(13.5 - gz))
    row = max(0, min(rows - 1, row))
    col = max(0, min(cols - 1, col))
    return row, col, row * cols + col


def _parse_build_token(tok: str) -> tuple[str, float, float] | None:
    parts = tok.split(":")
    if len(parts) < 2 or "|" not in parts[1]:
        return None
    ut = parts[0].strip()
    if not ut:
        return None
    try:
        xs, zs = parts[1].split("|", 1)
        gx, gz = float(xs), float(zs)
    except ValueError:
        return None
    return ut, gx, gz


@dataclass
class GMPlacementPrior:
    """Smoothed empirical GM placement probability table `P_GM(cell | fighter_idx, wave_bucket)`."""

    fighter_ids: list[str]
    grid_rows: int
    grid_cols: int
    half_tile: bool
    counts: np.ndarray  # (F, 3, R, C) int32
    global_counts: np.ndarray  # (3, R, C) int32
    probs: np.ndarray  # (F, 3, R*C) float32, rows sum to 1.0
    stats: dict[str, Any]

    @property
    def grid_cells(self) -> int:
        return self.grid_rows * self.grid_cols

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p,
            fighter_ids=np.array(self.fighter_ids, dtype=object),
            grid_rows=np.int32(self.grid_rows),
            grid_cols=np.int32(self.grid_cols),
            half_tile=np.bool_(self.half_tile),
            counts=self.counts.astype(np.int32),
            global_counts=self.global_counts.astype(np.int32),
            probs=self.probs.astype(np.float32),
            stats_json=np.array(json.dumps(self.stats), dtype=object),
        )

    @classmethod
    def load(cls, path: str | Path) -> "GMPlacementPrior":
        data = np.load(Path(path), allow_pickle=True)
        stats_raw = data["stats_json"].item()
        stats = json.loads(stats_raw) if isinstance(stats_raw, str) else {}
        return cls(
            fighter_ids=[str(x) for x in data["fighter_ids"].tolist()],
            grid_rows=int(data["grid_rows"].item()),
            grid_cols=int(data["grid_cols"].item()),
            half_tile=bool(data["half_tile"].item()),
            counts=np.asarray(data["counts"], dtype=np.int32),
            global_counts=np.asarray(data["global_counts"], dtype=np.int32),
            probs=np.asarray(data["probs"], dtype=np.float32),
            stats=stats,
        )

    def to_torch_table(self, device: torch.device | str) -> torch.Tensor:
        """Returns contiguous `(num_fighters, 3, grid_cells)` float32 tensor on `device`."""
        return torch.as_tensor(np.ascontiguousarray(self.probs), dtype=torch.float32, device=device)


def build_gm_placement_prior(
    games_jsonl: str | Path,
    fighter_ids: list[str],
    *,
    half_tile: bool = True,
    min_elo: int = 2000,
    max_games: int | None = None,
    fighter_all_wave_alpha: float = 8.0,
    global_bucket_alpha: float = 4.0,
    uniform_floor: float = 1e-3,
) -> GMPlacementPrior:
    """Builds a smoothed Grandmaster placement prior from APIv2 `.jsonl` or `.json` replays.

    Only counts *newly placed* fighter positions per wave (`buildPerWave[w] - buildPerWave[w-1]`
    by `(unit_type, gx, gz)`) so static towers surviving 15 waves aren't over-counted 15x, and
    only keeps upgraded-in-place tiles if the unit type changed (e.g. Bone Warrior -> Bone Crusher)
    so upgrade-target positioning is represented accurately.
    """
    rows, cols = (27, 17) if half_tile else (14, 9)
    cells = rows * cols
    nf = len(fighter_ids)
    f_to_idx = {u: i for i, u in enumerate(fighter_ids)}

    counts = np.zeros((nf, 3, rows, cols), dtype=np.int32)
    global_counts = np.zeros((3, rows, cols), dtype=np.int32)

    p = Path(games_jsonl)
    if p.suffix.lower() == ".jsonl":
        raw_lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        games_iter = (json.loads(ln) for ln in raw_lines)
    else:
        loaded = json.loads(p.read_text(encoding="utf-8"))
        games_iter = iter(loaded if isinstance(loaded, list) else [])

    games_used = 0
    players_used = 0
    total_placements = 0
    unknown_units = 0
    half_x_cnt = 0
    half_z_cnt = 0
    half_any_cnt = 0
    elos: list[int] = []

    for g in games_iter:
        if max_games is not None and games_used >= max_games:
            break
        game_elo = int(g.get("gameElo") or 0)
        if game_elo < min_elo:
            continue
        players = g.get("playersData") or []
        if not players:
            continue
        games_used += 1
        if game_elo > 0:
            elos.append(game_elo)
        for pl in players:
            bpw = pl.get("buildPerWave") or []
            if not bpw:
                continue
            players_used += 1
            prev_entries: set[tuple[str, float, float]] = set()
            for w_idx, wave_list in enumerate(bpw):
                if not isinstance(wave_list, list):
                    continue
                wave = w_idx + 1
                bucket = wave_to_bucket(wave)
                cur_entries: set[tuple[str, float, float]] = set()
                for tok in wave_list:
                    if not isinstance(tok, str):
                        continue
                    parsed = _parse_build_token(tok)
                    if parsed is None:
                        continue
                    cur_entries.add(parsed)
                new_entries = cur_entries - prev_entries
                prev_entries = cur_entries
                for ut, gx, gz in new_entries:
                    fidx = f_to_idx.get(ut)
                    if fidx is None:
                        unknown_units += 1
                        continue
                    r, c, _ = api_coord_to_cell(gx, gz, half_tile=half_tile)
                    counts[fidx, bucket, r, c] += 1
                    global_counts[bucket, r, c] += 1
                    total_placements += 1
                    hx = abs(gx - round(gx)) < 1e-3
                    hz = abs(gz - round(gz)) < 1e-3
                    if hx:
                        half_x_cnt += 1
                    if hz:
                        half_z_cnt += 1
                    if hx or hz:
                        half_any_cnt += 1

    # Hierarchical Dirichlet smoothing:
    # fighter-bucket counts -> fighter all-wave distribution -> global bucket distribution -> uniform.
    eps = max(1e-6, float(uniform_floor))
    global_flat = global_counts.reshape(3, cells).astype(np.float64)
    global_probs = np.empty((3, cells), dtype=np.float64)
    for b in range(3):
        s = global_flat[b].sum()
        if s > 0.0:
            raw_p = global_flat[b] / s
        else:
            raw_p = np.full(cells, 1.0 / cells, dtype=np.float64)
        global_probs[b] = (1.0 - eps) * raw_p + eps / cells

    fighter_all = counts.sum(axis=1).reshape(nf, cells).astype(np.float64)
    probs = np.empty((nf, 3, cells), dtype=np.float32)
    for fi in range(nf):
        fa_sum = fighter_all[fi].sum()
        if fa_sum > 0.0:
            fa_p = (fighter_all[fi] + global_bucket_alpha * global_probs.mean(axis=0)) / (
                fa_sum + global_bucket_alpha
            )
        else:
            fa_p = global_probs.mean(axis=0)
        for b in range(3):
            fb = counts[fi, b].reshape(cells).astype(np.float64)
            fb_sum = fb.sum()
            numer = fb + fighter_all_wave_alpha * fa_p + global_bucket_alpha * global_probs[b]
            denom = fb_sum + fighter_all_wave_alpha + global_bucket_alpha
            p_vec = numer / max(denom, 1e-12)
            p_vec = (1.0 - eps) * p_vec + eps / cells
            p_vec /= p_vec.sum()
            probs[fi, b] = p_vec.astype(np.float32)

    stats = {
        "games_used": games_used,
        "players_used": players_used,
        "min_elo": min_elo,
        "median_elo": int(sorted(elos)[len(elos) // 2]) if elos else 0,
        "max_elo": max(elos) if elos else 0,
        "total_placements": total_placements,
        "unknown_units": unknown_units,
        "half_tile": half_tile,
        "grid_rows": rows,
        "grid_cols": cols,
        "half_x_frac": round(half_x_cnt / max(1, total_placements), 4),
        "half_z_frac": round(half_z_cnt / max(1, total_placements), 4),
        "half_any_frac": round(half_any_cnt / max(1, total_placements), 4),
    }
    return GMPlacementPrior(
        fighter_ids=list(fighter_ids),
        grid_rows=rows,
        grid_cols=cols,
        half_tile=half_tile,
        counts=counts,
        global_counts=global_counts,
        probs=probs,
        stats=stats,
    )


def compute_gm_placement_kl(
    cell_logits: torch.Tensor,
    legal_cells: torch.Tensor,
    fighter_idx: torch.Tensor,
    waves: torch.Tensor,
    prior_table: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Computes masked reverse KL `KL(pi_cell(. | s, fighter) || P_GM_legal(. | fighter, bucket))`.

    `cell_logits`: `(N, grid_cells)` raw logits for `ActionType.BUILD` rows.
    `legal_cells`: `(N, grid_cells)` bool mask of legal cells.
    `fighter_idx`: `(N,)` long chosen fighter index.
    `waves`: `(N,)` long 1-based wave number.
    `prior_table`: `(num_fighters, 3, grid_cells)` float32 smoothed GM probabilities.
    """
    if cell_logits.shape[0] == 0:
        return cell_logits.new_zeros(())
    buckets = torch.where(waves <= 4, 0, torch.where(waves <= 10, 1, 2)).long()
    f_safe = fighter_idx.long().clamp(0, prior_table.shape[0] - 1)
    p_gm = prior_table[f_safe, buckets].float()  # (N, C)
    mask = legal_cells.bool()
    has_legal = mask.any(dim=-1)
    p_gm_masked = torch.where(mask, p_gm, torch.zeros_like(p_gm))
    p_gm_norm = p_gm_masked / p_gm_masked.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    log_p_gm = p_gm_norm.clamp_min(1e-8).log()

    scaled = cell_logits.float() / max(float(temperature), 1e-4)
    masked_logits = scaled.masked_fill(~mask, -1e9)
    log_pi = F.log_softmax(masked_logits, dim=-1)
    pi = log_pi.exp()
    kl = (pi * (log_pi - log_p_gm)).sum(dim=-1)
    kl = torch.where(has_legal, kl.clamp_min(0.0), torch.zeros_like(kl))
    return kl.mean()


def make_v3_policy_config_from_v2(v2_cfg: PolicyConfig) -> PolicyConfig:
    """Derives the exact `27x17` (`459`-cell) `PolicyConfig` matching a `14x9` (`126`-cell) `v2+` model.

    Computes the exact Rust `ObsLayout` offsets for `grid_cells = 459` without requiring a live
    `EnvBridge` instance (verified against `ObsLayout::for_vocab` invariants).
    """
    if (v2_cfg.grid_rows, v2_cfg.grid_cols) != (14, 9):
        raise ValueError(
            f"expected 14x9 v2 config, got {v2_cfg.grid_rows}x{v2_cfg.grid_cols}"
        )
    old_c = 126
    new_c = 459
    delta_self = (new_c - old_c) * 5
    delta_ally = (new_c - old_c) * 4
    delta_enemy = (new_c - old_c) * 3

    d = dict(v2_cfg.__dict__)
    d["grid_rows"] = 27
    d["grid_cols"] = 17
    d["grid_cells"] = new_c
    d["half_tile"] = True
    d["self_grid_offset"] = v2_cfg.self_grid_offset
    d["ally_grid_offset"] = v2_cfg.ally_grid_offset + delta_self
    d["enemy1_grid_offset"] = v2_cfg.enemy1_grid_offset + delta_self + delta_ally
    d["enemy2_grid_offset"] = v2_cfg.enemy2_grid_offset + delta_self + delta_ally + delta_enemy
    d["obs_dim"] = v2_cfg.obs_dim + delta_self + delta_ally + 2 * delta_enemy
    return PolicyConfig(**d)


def warmstart_v3_checkpoint(
    src_ckpt: str | Path,
    out_ckpt: str | Path,
    *,
    prior: GMPlacementPrior | None = None,
    prior_blend_steps: int = 0,
    prior_lr: float = 3e-4,
    prior_blend_alpha: float = 0.35,
    device: str = "cpu",
) -> dict[str, Any]:
    """Converts a trained `v2+` (`14x9`) checkpoint into a `v3` (`27x17`) checkpoint.

    Optionally calibrates `build_cell_head.bias` (and optionally fine-tunes ONLY `build_cell_head`
    on synthetic fighter-conditioned queries if `prior_blend_steps > 0`) using a `GMPlacementPrior`
    while keeping 100% of the transferred trunk, spatial CNN, Entity Transformer, macro/econ heads,
    and value head untouched.
    """
    dev = torch.device(device)
    src_model, src_extra = load_checkpoint(src_ckpt, device=dev)
    v3_cfg = make_v3_policy_config_from_v2(src_model.cfg)
    v3_model = transfer_v2_to_v3_weights(src_model, v3_cfg, device=dev)

    calibration_info: dict[str, Any] = {"applied": False}
    if prior is not None and prior_blend_alpha > 0.0:
        if (prior.grid_rows, prior.grid_cols) != (27, 17):
            raise ValueError(
                f"GMPlacementPrior must be 27x17 for v3 warm-start, got {prior.grid_rows}x{prior.grid_cols}"
            )
        # Blend global GM log-prior gently into `build_cell_head.bias` so every legal half-tile
        # immediately inherits the Grandmaster spatial density prior without distorting any trunk weight.
        p_global = prior.probs.mean(axis=(0, 1))  # (459,)
        log_p = np.log(np.clip(p_global, 1e-5, 1.0))
        log_p = log_p - float(log_p.mean())
        log_p_t = torch.as_tensor(log_p, dtype=torch.float32, device=dev)
        with torch.no_grad():
            bias = v3_model.build_cell_head.bias.float()
            a = float(np.clip(prior_blend_alpha, 0.0, 1.0))
            v3_model.build_cell_head.bias.copy_(
                ((1.0 - a) * bias + a * log_p_t).to(dtype=v3_model.build_cell_head.bias.dtype)
            )
        calibration_info = {
            "applied": True,
            "prior_blend_alpha": float(prior_blend_alpha),
            "prior_placements": int(prior.stats.get("total_placements", 0)),
        }

        if prior_blend_steps > 0:
            # Fine-tune ONLY `build_cell_head` on fighter-embedding queries so fighter-specific
            # GM priors (e.g. ranged-front vs melee-back, Butcher/APS aura centers) shape the
            # fighter-conditioned placement weights without altering any other head!
            prior_t = prior.to_torch_table(dev)  # (F, 3, 459)
            nf = min(v3_model.cfg.num_fighters, prior_t.shape[0])
            target_p = prior_t[:nf].mean(dim=1)  # (F, 459)
            target_p = target_p / target_p.sum(dim=-1, keepdim=True).clamp_min(1e-8)

            f_ids = torch.arange(nf, device=dev, dtype=torch.long)
            with torch.no_grad():
                f_queries = v3_model.fighter_emb(f_ids).detach()
                orig_logits = v3_model.build_cell_head(f_queries).detach()
                orig_p = F.softmax(orig_logits, dim=-1)
                blended_target = (1.0 - a) * orig_p + a * target_p
                blended_target = blended_target / blended_target.sum(dim=-1, keepdim=True).clamp_min(1e-8)

            opt = torch.optim.Adam(v3_model.build_cell_head.parameters(), lr=prior_lr)
            last_loss = 0.0
            for _ in range(prior_blend_steps):
                opt.zero_grad()
                logits = v3_model.build_cell_head(f_queries)
                loss = -(blended_target * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
                loss.backward()
                opt.step()
                last_loss = float(loss.item())
            calibration_info["fighter_head_steps"] = int(prior_blend_steps)
            calibration_info["final_ce_loss"] = round(last_loss, 4)

    out_extra = dict(src_extra)
    out_extra["warmstarted_from"] = str(src_ckpt)
    out_extra["v3_half_tile"] = True
    out_extra["gm_calibration"] = calibration_info
    save_checkpoint(out_ckpt, v3_model, extra=out_extra)
    return {
        "src_ckpt": str(src_ckpt),
        "out_ckpt": str(out_ckpt),
        "src_obs_dim": int(src_model.cfg.obs_dim),
        "dst_obs_dim": int(v3_model.cfg.obs_dim),
        "src_grid": f"{src_model.cfg.grid_rows}x{src_model.cfg.grid_cols}",
        "dst_grid": f"{v3_model.cfg.grid_rows}x{v3_model.cfg.grid_cols}",
        "gm_calibration": calibration_info,
    }
