"""Prioritized Fictitious Self-Play (PFSP) opponent league and Elo tracker."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ltd2_rl.model import Ltd2ActorCritic, load_checkpoint

HEURISTIC_OPPONENT = "heuristic"
GOLD_OPPONENT = "gold"
PLATINUM_OPPONENT = "platinum"
DIAMOND_OPPONENT = "diamond"
FIXED_OPPONENTS = (HEURISTIC_OPPONENT, GOLD_OPPONENT, PLATINUM_OPPONENT, DIAMOND_OPPONENT)


@dataclass
class OpponentEntry:
    name: str
    ckpt_path: str | None
    elo: float = 1000.0
    games: int = 0
    learner_wins: int = 0
    learner_losses: int = 0
    learner_draws: int = 0
    ema_win_rate: float = 0.5
    fingerprint: dict[str, float] | None = None

    def learner_win_rate(self) -> float:
        """Smoothed win rate against this opponent from the learner's perspective."""
        return (self.learner_wins + 0.5 * self.learner_draws + 1.0) / (self.games + 2.0)


def _fingerprint_uniqueness_scores(entries: list[OpponentEntry]) -> dict[str, float]:
    """Returns `[0, 1]` behavioral uniqueness (nearest-neighbor L2 distance) per entry."""
    valid = [e for e in entries if e.fingerprint]
    if len(valid) < 2:
        return {e.name: 0.0 for e in entries}
    shared_keys = sorted(set.intersection(*(set(e.fingerprint.keys()) for e in valid if e.fingerprint)))
    if not shared_keys:
        return {e.name: 0.0 for e in entries}
    mat = np.array(
        [[float(e.fingerprint[k]) for k in shared_keys] for e in valid if e.fingerprint],
        dtype=np.float64,
    )
    std = mat.std(axis=0)
    std = np.where(std > 1e-8, std, 1.0)
    z = (mat - mat.mean(axis=0)) / std
    # Pairwise Euclidean distance matrix
    diff = z[:, None, :] - z[None, :, :]
    dists = np.sqrt(np.sum(diff * diff, axis=-1))
    np.fill_diagonal(dists, np.inf)
    nn_dist = dists.min(axis=1)
    max_d = float(nn_dist.max()) if float(nn_dist.max()) > 1e-9 else 1.0
    scores = {e.name: 0.0 for e in entries}
    for i, e in enumerate(valid):
        scores[e.name] = float(nn_dist[i] / max_d)
    return scores


class OpponentPool:
    """Maintains frozen past snapshots, PFSP sampling weights, and anchored Elo ratings."""

    def __init__(self, max_snapshots: int = 12, max_cached: int | None = None) -> None:
        self.max_snapshots = max_snapshots
        # Keep the full active snapshot pool hot in memory so rollouts never reload checkpoints per step.
        self.max_cached = max(16, max_snapshots) if max_cached is None else max(1, max_cached)
        self.learner_elo: float = 1000.0
        self.entries: dict[str, OpponentEntry] = {
            HEURISTIC_OPPONENT: OpponentEntry(name=HEURISTIC_OPPONENT, ckpt_path=None, elo=1000.0),
            GOLD_OPPONENT: OpponentEntry(name=GOLD_OPPONENT, ckpt_path=None, elo=1250.0),
            PLATINUM_OPPONENT: OpponentEntry(name=PLATINUM_OPPONENT, ckpt_path=None, elo=1400.0),
            DIAMOND_OPPONENT: OpponentEntry(name=DIAMOND_OPPONENT, ckpt_path=None, elo=1600.0),
        }
        self._snapshot_order: list[str] = []
        self._model_cache: OrderedDict[str, Ltd2ActorCritic] = OrderedDict()
        self.cross_play: dict[str, dict[str, dict[str, float]]] = {}

    def snapshots(self) -> list[OpponentEntry]:
        return [self.entries[k] for k in self._snapshot_order if k in self.entries]

    def add_snapshot(
        self,
        name: str,
        ckpt_path: str | Path,
        protected: set[str] | None = None,
        elo: float | None = None,
        fingerprint: dict[str, float] | None = None,
        diversity_weight: float = 0.0,
    ) -> None:
        path_str = str(ckpt_path)
        snap_elo = self.learner_elo if elo is None else float(elo)
        if name in self.entries:
            self.entries[name].ckpt_path = path_str
            self.entries[name].elo = snap_elo
            if fingerprint is not None:
                self.entries[name].fingerprint = dict(fingerprint)
            self._model_cache.pop(name, None)
            return

        if len(self._snapshot_order) >= self.max_snapshots and self.max_snapshots > 0:
            candidates = (
                [k for k in self._snapshot_order if k not in protected]
                if protected
                else list(self._snapshot_order)
            )
            if not candidates:
                candidates = list(self._snapshot_order)
            dw = float(max(0.0, diversity_weight))
            if dw > 0.0:
                all_snaps = [self.entries[k] for k in self._snapshot_order if k in self.entries]
                uniq = _fingerprint_uniqueness_scores(all_snaps)
                # Prune the easiest AND least behaviorally unique non-protected snapshot.
                victim = max(
                    candidates,
                    key=lambda k: (
                        self.entries[k].learner_win_rate() - dw * uniq.get(k, 0.0),
                        -self._snapshot_order.index(k),
                    ),
                )
            else:
                # Prune the easiest (highest learner win rate) oldest non-protected snapshot.
                victim = max(
                    candidates,
                    key=lambda k: (self.entries[k].learner_win_rate(), -self._snapshot_order.index(k)),
                )
            self._snapshot_order.remove(victim)
            self.entries.pop(victim, None)
            self._model_cache.pop(victim, None)

        self.entries[name] = OpponentEntry(
            name=name,
            ckpt_path=path_str,
            elo=snap_elo,
            fingerprint=dict(fingerprint) if fingerprint is not None else None,
        )
        self._snapshot_order.append(name)

    def record_cross_play(
        self, row_opp: str, col_opp: str, win_rate: float, games: int
    ) -> None:
        """Records cross-play payoff `P(row_opp beats col_opp)` for PSRO / regression audits."""
        self.cross_play.setdefault(row_opp, {})[col_opp] = {
            "win_rate": float(np.clip(win_rate, 0.0, 1.0)),
            "games": float(max(0, int(games))),
        }

    def sample_league_opponent(self, rng: np.random.Generator) -> OpponentEntry | None:
        """Samples a frozen snapshot using PFSP weighting `(1 - ema_wr)^2 + 0.15`."""
        snaps = self.snapshots()
        if not snaps:
            return None
        weights = np.array([(1.0 - e.ema_win_rate) ** 2 + 0.15 for e in snaps], dtype=np.float64)
        probs = weights / weights.sum()
        idx = int(rng.choice(len(snaps), p=probs))
        return snaps[idx]

    def sample_active_opponents(self, rng: np.random.Generator, k: int = 3) -> list[OpponentEntry]:
        """Samples up to `k` distinct PFSP snapshots for the current rollout update."""
        snaps = self.snapshots()
        if not snaps or k <= 0:
            return []
        if len(snaps) <= k:
            return list(snaps)
        weights = np.array([(1.0 - e.ema_win_rate) ** 2 + 0.15 for e in snaps], dtype=np.float64)
        probs = weights / weights.sum()
        idxs = rng.choice(len(snaps), size=k, replace=False, p=probs)
        return [snaps[int(i)] for i in idxs]

    def compute_dynamic_mix(
        self,
        *,
        heuristic_prob: float = 0.0,
        include_gold: bool = True,
        self_play_weight: float = 0.22,
        min_self_play: float = 0.20,
        plat_unlock_gold_wr: float = 0.55,
        plat_full_gold_wr: float = 0.85,
    ) -> dict[str, float]:
        """Computes adaptive PFSP opponent probabilities from rolling EMA win rates.

        Concentrates rollouts on opponents currently beating the learner (e.g. GoldBot
        while learner lags behind GoldBot), shrinks weak snapshots automatically, and
        smoothly unlocks PlatinumBot once rolling GoldBot win rate exceeds `plat_unlock_gold_wr`.
        When `include_gold=False`, retires GoldBot (`0%`) and leaves PlatinumBot ungated.
        """
        p_heur = float(np.clip(heuristic_prob, 0.0, 0.5))
        rem = max(0.0, 1.0 - p_heur)

        gold_ema = float(np.clip(self.entries[GOLD_OPPONENT].ema_win_rate, 0.0, 1.0))
        plat_ema = float(np.clip(self.entries[PLATINUM_OPPONENT].ema_win_rate, 0.0, 1.0))
        snaps = self.snapshots()

        if include_gold:
            w_gold = (1.0 - gold_ema) ** 2 + 0.05
            span = max(1e-6, plat_full_gold_wr - plat_unlock_gold_wr)
            plat_gate = float(np.clip((gold_ema - plat_unlock_gold_wr) / span, 0.0, 1.0))
            w_plat = plat_gate * ((1.0 - plat_ema) ** 2 + 0.10)
        else:
            w_gold = 0.0
            w_plat = (1.0 - plat_ema) ** 2 + 0.08
        if snaps:
            hardest_loss = max(1.0 - float(np.clip(e.ema_win_rate, 0.0, 1.0)) for e in snaps)
            w_league = 0.45 * (hardest_loss ** 2) + 0.02
        else:
            w_league = 0.0
        w_sp = max(1e-6, float(self_play_weight))

        tot = w_sp + w_gold + w_plat + w_league
        p_sp = rem * (w_sp / tot)
        p_gold = rem * (w_gold / tot)
        p_plat = rem * (w_plat / tot)
        p_league = rem * (w_league / tot)

        # Enforce a self-play floor so the policy never overfits to a single fixed bot.
        sp_floor = min(rem, max(0.0, float(min_self_play)))
        if p_sp < sp_floor and (p_gold + p_plat + p_league) > 1e-9:
            scale = (rem - sp_floor) / (p_gold + p_plat + p_league)
            p_sp = sp_floor
            p_gold *= scale
            p_plat *= scale
            p_league *= scale

        return {
            "self_play": float(p_sp),
            "gold": float(p_gold),
            "platinum": float(p_plat),
            "league": float(p_league),
            "heuristic": float(p_heur),
        }

    def get_model(self, opp_name: str, device: torch.device) -> Ltd2ActorCritic:
        if opp_name in self._model_cache:
            model = self._model_cache.pop(opp_name)
            self._model_cache[opp_name] = model
            return model
        entry = self.entries[opp_name]
        if not entry.ckpt_path:
            raise ValueError(f"opponent '{opp_name}' has no checkpoint path")
        model, _ = load_checkpoint(entry.ckpt_path, device=device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self._model_cache[opp_name] = model
        while len(self._model_cache) > self.max_cached:
            self._model_cache.popitem(last=False)
        return model

    def record_match(
        self,
        opp_name: str,
        learner_score: float,
        k_factor: float = 24.0,
        ema_alpha: float = 0.05,
    ) -> None:
        """Updates learner/opponent win stats, rolling EMA win rate, and anchored Elo ratings."""
        entry = self.entries.get(opp_name)
        if entry is None:
            return
        entry.games += 1
        if learner_score > 0.75:
            entry.learner_wins += 1
        elif learner_score < 0.25:
            entry.learner_losses += 1
        else:
            entry.learner_draws += 1
        score_f = float(np.clip(learner_score, 0.0, 1.0))
        entry.ema_win_rate = (1.0 - ema_alpha) * entry.ema_win_rate + ema_alpha * score_f

        expected = 1.0 / (1.0 + 10.0 ** ((entry.elo - self.learner_elo) / 400.0))
        delta = k_factor * (learner_score - expected)
        self.learner_elo += delta
        # Keep HeuristicBot anchored at 1000 Elo so ratings stay calibrated over long runs.
        if opp_name != HEURISTIC_OPPONENT:
            entry.elo -= 0.25 * delta

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "learner_elo": self.learner_elo,
            "max_snapshots": self.max_snapshots,
            "snapshot_order": list(self._snapshot_order),
            "entries": {k: asdict(v) for k, v in self.entries.items()},
        }
        if self.cross_play:
            out["cross_play"] = self.cross_play
        return out

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, max_snapshots: int = 12) -> "OpponentPool":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        pool = cls(max_snapshots=int(data.get("max_snapshots", max_snapshots)))
        pool.learner_elo = float(data.get("learner_elo", 1000.0))
        pool._snapshot_order = [
            k for k in data.get("snapshot_order", []) if k not in FIXED_OPPONENTS
        ]
        entries: dict[str, OpponentEntry] = {}
        for k, raw in data.get("entries", {}).items():
            raw_copy = dict(raw)
            if "ema_win_rate" not in raw_copy:
                g = int(raw_copy.get("games", 0))
                w = int(raw_copy.get("learner_wins", 0))
                d = int(raw_copy.get("learner_draws", 0))
                raw_copy["ema_win_rate"] = (w + 0.5 * d + 1.0) / (g + 2.0)
            if "fingerprint" not in raw_copy:
                raw_copy["fingerprint"] = None
            entries[k] = OpponentEntry(**raw_copy)
        pool.cross_play = dict(data.get("cross_play", {}))
        if HEURISTIC_OPPONENT not in entries:
            entries[HEURISTIC_OPPONENT] = OpponentEntry(
                name=HEURISTIC_OPPONENT, ckpt_path=None, elo=1000.0
            )
        if GOLD_OPPONENT not in entries:
            entries[GOLD_OPPONENT] = OpponentEntry(
                name=GOLD_OPPONENT, ckpt_path=None, elo=1250.0
            )
        if PLATINUM_OPPONENT not in entries:
            entries[PLATINUM_OPPONENT] = OpponentEntry(
                name=PLATINUM_OPPONENT, ckpt_path=None, elo=1400.0
            )
        if DIAMOND_OPPONENT not in entries:
            entries[DIAMOND_OPPONENT] = OpponentEntry(
                name=DIAMOND_OPPONENT, ckpt_path=None, elo=1600.0
            )
        pool.entries = entries
        return pool
