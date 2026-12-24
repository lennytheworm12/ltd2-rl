"""Grandmaster mercenary send prior for v3 PPO & Exploiter training.

Extracts empirical wave-conditioned mercenary distributions `P_GM(merc | wave)` from
high-Elo Legion TD 2 APIv2 replays (`data/high_elo_games.jsonl`) and provides a compact
`.npz` `GMMercPrior` plus masked KL guidance (`compute_gm_merc_kl`) on `merc_head`.

By default, sends are weighted by `mythium_cost` rather than raw unit count: if a GM sends
`1x Shaman (320m) + 1x Snail (20m)` on Wave 16, mythium-weighting assigns 94% mass to Shaman
so the policy buys high-tier power sends *first* when holding pooled mythium at `PreIncome` /
`BuildPreSpawn`, and naturally finishes off leftover 20-40m with filler Snails once T3 mercs
become masked out.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

MAX_WAVES = 21


@dataclass
class GMMercPrior:
    """Smoothed empirical GM mercenary probability table `P_GM(merc | wave_1based)`."""

    merc_ids: list[str]
    counts: np.ndarray  # (21, M) int32 raw send counts
    weighted_counts: np.ndarray  # (21, M) float64 mythium-weighted (or raw) counts
    probs: np.ndarray  # (21, M) float32, rows sum to 1.0
    stats: dict[str, Any]

    @property
    def num_mercs(self) -> int:
        return len(self.merc_ids)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p,
            merc_ids=np.array(self.merc_ids, dtype=object),
            counts=self.counts.astype(np.int32),
            weighted_counts=self.weighted_counts.astype(np.float64),
            probs=self.probs.astype(np.float32),
            stats_json=np.array(json.dumps(self.stats), dtype=object),
        )

    @classmethod
    def load(cls, path: str | Path) -> "GMMercPrior":
        data = np.load(Path(path), allow_pickle=True)
        stats_raw = data["stats_json"].item()
        stats = json.loads(stats_raw) if isinstance(stats_raw, str) else {}
        return cls(
            merc_ids=[str(x) for x in data["merc_ids"].tolist()],
            counts=np.asarray(data["counts"], dtype=np.int32),
            weighted_counts=np.asarray(data["weighted_counts"], dtype=np.float64),
            probs=np.asarray(data["probs"], dtype=np.float32),
            stats=stats,
        )

    def to_torch_table(self, device: torch.device | str) -> torch.Tensor:
        """Returns contiguous `(21, num_mercs)` float32 tensor on `device`."""
        return torch.as_tensor(np.ascontiguousarray(self.probs), dtype=torch.float32, device=device)


def _build_merc_name_lookup(
    merc_ids: list[str],
    unit_meta: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, int], np.ndarray]:
    """Maps lowercase display names & raw unit IDs to merc vocab indices, plus mythium costs."""
    name_to_idx: dict[str, int] = {}
    costs = np.full(len(merc_ids), 20.0, dtype=np.float64)
    meta = unit_meta or {}
    for idx, mid in enumerate(merc_ids):
        name_to_idx[mid.lower()] = idx
        stripped = mid.lower().removesuffix("_unit_id").replace("_", " ")
        name_to_idx[stripped] = idx
        info = meta.get(mid) or {}
        disp = str(info.get("name") or "").strip().lower()
        if disp:
            name_to_idx[disp] = idx
        mc = float(info.get("mythium_cost") or 0.0)
        if mc > 0.0:
            costs[idx] = mc
    return name_to_idx, costs


def build_gm_merc_prior(
    games_jsonl: str | Path,
    merc_ids: list[str],
    unit_meta: dict[str, dict[str, Any]] | None = None,
    *,
    min_elo: int = 2000,
    max_games: int | None = None,
    weight_by_mythium: bool = True,
    neighbor_wave_alpha: float = 0.15,
    global_alpha: float = 10.0,
    uniform_floor: float = 1e-3,
) -> GMMercPrior:
    """Builds a smoothed `(21, num_mercs)` GM mercenary prior from APIv2 `.jsonl`/`.json` replays."""
    nm = len(merc_ids)
    name_to_idx, costs = _build_merc_name_lookup(merc_ids, unit_meta)

    counts = np.zeros((MAX_WAVES, nm), dtype=np.int32)
    weighted = np.zeros((MAX_WAVES, nm), dtype=np.float64)

    p = Path(games_jsonl)
    if p.suffix.lower() == ".jsonl":
        raw_lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        games_iter = (json.loads(ln) for ln in raw_lines)
    else:
        loaded = json.loads(p.read_text(encoding="utf-8"))
        games_iter = iter(loaded if isinstance(loaded, list) else [])

    games_used = 0
    players_used = 0
    total_sends = 0
    unmapped_sends = 0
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
            mpw = pl.get("mercenariesSentPerWave") or []
            if not mpw:
                continue
            players_used += 1
            for w_idx, wave_mercs in enumerate(mpw):
                if w_idx >= MAX_WAVES or not isinstance(wave_mercs, list):
                    continue
                for raw_name in wave_mercs:
                    if not isinstance(raw_name, str):
                        continue
                    midx = name_to_idx.get(raw_name.strip().lower())
                    if midx is None:
                        unmapped_sends += 1
                        continue
                    counts[w_idx, midx] += 1
                    weighted[w_idx, midx] += costs[midx] if weight_by_mythium else 1.0
                    total_sends += 1

    # Hierarchical smoothing: wave -> adjacent-wave blend -> global -> uniform floor.
    eps = max(1e-6, float(uniform_floor))
    glob_sum = weighted.sum(axis=0)
    if glob_sum.sum() > 0.0:
        glob_p = glob_sum / glob_sum.sum()
    else:
        glob_p = np.full(nm, 1.0 / max(1, nm), dtype=np.float64)
    glob_p = (1.0 - eps) * glob_p + eps / max(1, nm)

    # Normalize raw wave rows first so neighbor blending doesn't let high-count mid waves drown Wave 21.
    wave_raw_p = np.zeros((MAX_WAVES, nm), dtype=np.float64)
    wave_totals = weighted.sum(axis=1)
    for w in range(MAX_WAVES):
        if wave_totals[w] > 0.0:
            wave_raw_p[w] = weighted[w] / wave_totals[w]
        else:
            wave_raw_p[w] = glob_p

    probs = np.empty((MAX_WAVES, nm), dtype=np.float32)
    nb_a = float(np.clip(neighbor_wave_alpha, 0.0, 0.5))
    for w in range(MAX_WAVES):
        base_w = weighted[w].copy()
        w_sum = base_w.sum()
        # Blend lightly with immediate adjacent waves for smooth wave-20/21 tails.
        nb_p = np.zeros(nm, dtype=np.float64)
        nb_cnt = 0
        if w > 0:
            nb_p += wave_raw_p[w - 1]
            nb_cnt += 1
        if w + 1 < MAX_WAVES:
            nb_p += wave_raw_p[w + 1]
            nb_cnt += 1
        prior_w = (1.0 - nb_a) * glob_p + nb_a * (nb_p / max(1, nb_cnt))
        eff_alpha = global_alpha * (float(costs.mean()) if weight_by_mythium else 1.0)
        smoothed = (base_w + eff_alpha * prior_w) / (w_sum + eff_alpha)
        smoothed = (1.0 - eps) * smoothed + eps / max(1, nm)
        smoothed /= smoothed.sum()
        probs[w] = smoothed.astype(np.float32)

    stats = {
        "games_used": games_used,
        "players_used": players_used,
        "min_elo": min_elo,
        "median_elo": int(np.median(elos)) if elos else 0,
        "total_sends": total_sends,
        "unmapped_sends": unmapped_sends,
        "weight_by_mythium": bool(weight_by_mythium),
    }
    return GMMercPrior(
        merc_ids=list(merc_ids),
        counts=counts,
        weighted_counts=weighted,
        probs=probs,
        stats=stats,
    )


def compute_gm_merc_kl(
    merc_logits: torch.Tensor,
    merc_mask: torch.Tensor,
    wave_1based: torch.Tensor,
    prior_table: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Computes `KL(pi_merc(. | mask) || P_GM(. | wave, mask))` over legal mercenaries.

    Only states with >= 2 legal mercenaries contribute (1-choice states have zero KL).
    """
    if merc_logits.numel() == 0:
        return merc_logits.new_zeros(())
    mask_b = merc_mask.bool()
    n_legal = mask_b.sum(dim=-1)
    active = n_legal >= 2
    if not bool(active.any()):
        return merc_logits.new_zeros(())

    logits_a = merc_logits[active].float()
    if temperature != 1.0:
        logits_a = logits_a / float(temperature)
    mask_a = mask_b[active]
    w_idx = (wave_1based[active].long() - 1).clamp(0, prior_table.shape[0] - 1)

    masked_logits = logits_a.masked_fill(~mask_a, -1e9)
    pi_logp = F.log_softmax(masked_logits, dim=-1)
    pi_p = pi_logp.exp()

    q_raw = prior_table[w_idx].to(device=logits_a.device, dtype=torch.float32)
    q_masked = q_raw * mask_a.to(torch.float32)
    q_sum = q_masked.sum(dim=-1, keepdim=True)
    # Fallback to uniform over legal mercs if prior mass on legal subset ever underflows.
    uniform_legal = mask_a.to(torch.float32) / mask_a.sum(dim=-1, keepdim=True).clamp(min=1).to(torch.float32)
    q_norm = torch.where(q_sum > 1e-8, q_masked / q_sum.clamp(min=1e-8), uniform_legal)
    q_logp = q_norm.clamp(min=1e-8).log()

    kl_per = (pi_p * (pi_logp - q_logp)).masked_fill(~mask_a, 0.0).sum(dim=-1)
    return kl_per.mean().clamp(min=0.0)
