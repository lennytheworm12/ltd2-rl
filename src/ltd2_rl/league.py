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
PLATINUM_OPPONENT = "platinum"
FIXED_OPPONENTS = (HEURISTIC_OPPONENT, PLATINUM_OPPONENT)


@dataclass
class OpponentEntry:
    name: str
    ckpt_path: str | None
    elo: float = 1000.0
    games: int = 0
    learner_wins: int = 0
    learner_losses: int = 0
    learner_draws: int = 0

    def learner_win_rate(self) -> float:
        """Smoothed win rate against this opponent from the learner's perspective."""
        return (self.learner_wins + 0.5 * self.learner_draws + 1.0) / (self.games + 2.0)


class OpponentPool:
    """Maintains frozen past snapshots, PFSP sampling weights, and anchored Elo ratings."""

    def __init__(self, max_snapshots: int = 12, max_cached: int | None = None) -> None:
        self.max_snapshots = max_snapshots
        # Keep the full active snapshot pool hot in memory so rollouts never reload checkpoints per step.
        self.max_cached = max(16, max_snapshots) if max_cached is None else max(1, max_cached)
        self.learner_elo: float = 1000.0
        self.entries: dict[str, OpponentEntry] = {
            HEURISTIC_OPPONENT: OpponentEntry(name=HEURISTIC_OPPONENT, ckpt_path=None, elo=1000.0),
            PLATINUM_OPPONENT: OpponentEntry(name=PLATINUM_OPPONENT, ckpt_path=None, elo=1400.0),
        }
        self._snapshot_order: list[str] = []
        self._model_cache: OrderedDict[str, Ltd2ActorCritic] = OrderedDict()

    def snapshots(self) -> list[OpponentEntry]:
        return [self.entries[k] for k in self._snapshot_order if k in self.entries]

    def add_snapshot(
        self,
        name: str,
        ckpt_path: str | Path,
        protected: set[str] | None = None,
    ) -> None:
        path_str = str(ckpt_path)
        if name in self.entries:
            self.entries[name].ckpt_path = path_str
            self.entries[name].elo = self.learner_elo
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
            elo=self.learner_elo,
        )
        self._snapshot_order.append(name)

    def sample_league_opponent(self, rng: np.random.Generator) -> OpponentEntry | None:
        """Samples a frozen snapshot using PFSP weighting `(1 - learner_wr)^2 + 0.15`."""
        snaps = self.snapshots()
        if not snaps:
            return None
        weights = np.array([(1.0 - e.learner_win_rate()) ** 2 + 0.15 for e in snaps], dtype=np.float64)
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
        weights = np.array([(1.0 - e.learner_win_rate()) ** 2 + 0.15 for e in snaps], dtype=np.float64)
        probs = weights / weights.sum()
        idxs = rng.choice(len(snaps), size=k, replace=False, p=probs)
        return [snaps[int(i)] for i in idxs]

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

    def record_match(self, opp_name: str, learner_score: float, k_factor: float = 24.0) -> None:
        """Updates learner/opponent win stats and anchored Elo ratings."""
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

        expected = 1.0 / (1.0 + 10.0 ** ((entry.elo - self.learner_elo) / 400.0))
        delta = k_factor * (learner_score - expected)
        self.learner_elo += delta
        # Keep HeuristicBot anchored at 1000 Elo so ratings stay calibrated over long runs.
        if opp_name != HEURISTIC_OPPONENT:
            entry.elo -= 0.25 * delta

    def to_dict(self) -> dict[str, Any]:
        return {
            "learner_elo": self.learner_elo,
            "max_snapshots": self.max_snapshots,
            "snapshot_order": list(self._snapshot_order),
            "entries": {k: asdict(v) for k, v in self.entries.items()},
        }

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
            entries[k] = OpponentEntry(**raw)
        if HEURISTIC_OPPONENT not in entries:
            entries[HEURISTIC_OPPONENT] = OpponentEntry(
                name=HEURISTIC_OPPONENT, ckpt_path=None, elo=1000.0
            )
        if PLATINUM_OPPONENT not in entries:
            entries[PLATINUM_OPPONENT] = OpponentEntry(
                name=PLATINUM_OPPONENT, ckpt_path=None, elo=1400.0
            )
        pool.entries = entries
        return pool
