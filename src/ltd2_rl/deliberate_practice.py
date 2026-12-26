"""Deliberate Practice for RL: Drill Bank Miner and isolated-skill / transfer evaluators.

Mines balanced snapshot drill banks from a baseline checkpoint (e.g. `u=300`) with exact
opponent-distribution control (`selfplay`, `platinum`, `diamond`, symmetric West/East) so
Arms A (Control), B (Random Resets), C (Deliberate Practice), and E (Mixed 50/50) can be
compared under identical opponents, rewards, architecture, and compute budgets.
"""

from __future__ import annotations

import contextlib
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time
from typing import Any
import xml.etree.ElementTree as ET

import ltd2_env_rs
import numpy as np
import torch

from ltd2_rl.action_codec import ActionType
from ltd2_rl.eval_suite import wilson_ci
from ltd2_rl.league import DIAMOND_OPPONENT, PLATINUM_OPPONENT
from ltd2_rl.model import (
    V2_EXTRA_KEYS,
    LazyMaskProvider,
    Ltd2ActorCritic,
    v2_extras_np_to_torch,
)
from ltd2_rl.ppo import _select_device

DEFAULT_WAVE_REC_VALUE: dict[int, int] = {
    1: 150, 2: 150, 3: 215, 4: 270, 5: 335, 6: 445, 7: 570,
    8: 700, 9: 820, 10: 1075, 11: 1380, 12: 1570, 13: 1920,
    14: 2200, 15: 2800, 16: 3350, 17: 4050, 18: 5000, 19: 6100,
    20: 7350, 21: 9000,
}

# Mercenary costs >= 80m count as mid/high-tier power sends (above Snail/Lizard/Brute/DT spam).
POWER_MERC_MIN_COST = 80


def load_wave_rec_values(map_dir: str | Path) -> dict[int, int]:
    xml_path = Path(map_dir) / "waves.xml"
    if not xml_path.exists():
        return dict(DEFAULT_WAVE_REC_VALUE)
    out: dict[int, int] = {}
    for elem in ET.parse(xml_path).getroot().findall("wave"):
        lvl = (elem.findtext("levelnum") or "").split(":::")[-1].strip()
        rv = (elem.findtext("recommendedvalue") or "").split(":::")[-1].strip()
        if lvl.isdigit() and rv.isdigit() and int(lvl) >= 1:
            out[int(lvl)] = int(rv)
    return out if out else dict(DEFAULT_WAVE_REC_VALUE)


@dataclass(frozen=True)
class DrillSnapshotMeta:
    idx: int
    opponent_kind: str  # "selfplay", "platinum", "diamond"
    policy_is_west: bool
    wave: int
    slot: int
    workers: float
    mythium: float
    value_ratio: float
    critic_v: float
    terminal_outcome: float  # 1.0 win, 0.5 draw, 0.0 loss for learner
    critic_surprise: float
    categories: tuple[str, ...]

    def to_env_match(self) -> tuple[str, int, str]:
        if self.opponent_kind == "selfplay":
            return ("self_play", 0, "self_play")
        opp_side = 1 if self.policy_is_west else -1
        if self.opponent_kind == "platinum":
            return ("platinum", opp_side, PLATINUM_OPPONENT)
        if self.opponent_kind == "diamond":
            return ("diamond", opp_side, DIAMOND_OPPONENT)
        raise ValueError(f"unsupported opponent_kind '{self.opponent_kind}'")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["categories"] = list(self.categories)
        return d


@dataclass
class DrillBank:
    name: str
    snapshots: list[Any]
    metas: list[DrillSnapshotMeta]
    mining_env_steps: int
    mining_secs: float

    def verify(self) -> None:
        if len(self.snapshots) != len(self.metas):
            raise AssertionError(
                f"DrillBank '{self.name}': len(snapshots)={len(self.snapshots)} != len(metas)={len(self.metas)}"
            )
        for i, (snap, meta) in enumerate(zip(self.snapshots, self.metas)):
            wi = int(snap.starting_income_west())
            ei = int(snap.starting_income_east())
            if meta.opponent_kind == "diamond":
                exp_wi = 0 if meta.policy_is_west else 10
                exp_ei = 10 if meta.policy_is_west else 0
            else:
                exp_wi, exp_ei = 0, 0
            if (wi, ei) != (exp_wi, exp_ei):
                raise AssertionError(
                    f"DrillBank '{self.name}' idx={i}: snapshot income ({wi},{ei}) != "
                    f"expected ({exp_wi},{exp_ei}) for {meta.opponent_kind} west={meta.policy_is_west}"
                )

    def env_match_list(self) -> list[tuple[str, int, str]]:
        return [m.to_env_match() for m in self.metas]

    def summary_dict(self) -> dict[str, Any]:
        opp_counts: dict[str, int] = {}
        wave_counts: dict[str, int] = {}
        cat_counts: dict[str, int] = {}
        for m in self.metas:
            opp_counts[m.opponent_kind] = opp_counts.get(m.opponent_kind, 0) + 1
            wk = str(m.wave)
            wave_counts[wk] = wave_counts.get(wk, 0) + 1
            for c in m.categories:
                cat_counts[c] = cat_counts.get(c, 0) + 1
        return {
            "name": self.name,
            "size": len(self.snapshots),
            "mining_env_steps": self.mining_env_steps,
            "mining_secs": round(self.mining_secs, 2),
            "by_opponent": opp_counts,
            "by_wave": dict(sorted(wave_counts.items(), key=lambda kv: int(kv[0]))),
            "by_category": cat_counts,
            "mean_wave": float(np.mean([m.wave for m in self.metas])) if self.metas else 0.0,
            "mean_workers": float(np.mean([m.workers for m in self.metas])) if self.metas else 0.0,
            "mean_critic_surprise": (
                float(np.mean([m.critic_surprise for m in self.metas])) if self.metas else 0.0
            ),
        }


def _classify_weakness_categories(
    *,
    wave: int,
    workers: float,
    mythium: float,
    value_ratio: float,
    can_worker: bool,
    critic_v: float,
    terminal_outcome: float,
) -> tuple[str, ...]:
    """Tags objective weakness categories for Wave 6–12 deliberate practice drills."""
    if not (6 <= wave <= 12):
        return ()
    cats: list[str] = []
    if can_worker and value_ratio >= 1.15 and workers <= 10.5:
        cats.append("econ_ceiling")
    if mythium >= 100.0:
        cats.append("high_myth_merc")
    if 0.80 <= value_ratio <= 1.15:
        cats.append("lean_defense")
    surprise = abs(critic_v - (2.0 * terminal_outcome - 1.0))
    if terminal_outcome < 0.25 and critic_v >= 0.10 and surprise >= 1.10:
        cats.append("high_surprise_loss")
    return tuple(cats)


@torch.no_grad()
def _mine_opponent_candidates(
    model: Ltd2ActorCritic,
    *,
    map_dir: str | Path,
    opponent_kind: str,
    games: int,
    base_seed: int,
    device: str,
    temperature: float,
    num_threads: int,
    max_steps: int = 15_000,
) -> tuple[list[tuple[Any, DrillSnapshotMeta]], int]:
    """Collects candidate Build-phase snapshots across Waves 2–14 with resolved terminal outcomes."""
    dev = _select_device(device)
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if dev.type == "cuda"
        else contextlib.nullcontext()
    )
    obs_dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
    model = model.to(dev).eval()
    rec_values = load_wave_rec_values(map_dir)
    global_len = int(
        ltd2_env_rs.EnvBridge(str(map_dir), half_tile=model.cfg.half_tile).obs_layout()["global_len"]
    )

    bonus = 10 if opponent_kind == "diamond" else 0
    n_west = (games + 1) // 2
    n_east = games - n_west
    sides: list[tuple[int, np.ndarray, int, bool]]
    if opponent_kind == "selfplay":
        sides = [(games, np.ones(games, dtype=bool), base_seed, True)]
    elif bonus == 0:
        pw = np.array([i < n_west for i in range(games)], dtype=bool)
        sides = [(games, pw, base_seed, True)]
    else:
        sides = []
        if n_west > 0:
            sides.append((n_west, np.ones(n_west, dtype=bool), base_seed, True))
        if n_east > 0:
            sides.append((n_east, np.zeros(n_east, dtype=bool), base_seed + n_west, False))

    candidates: list[tuple[Any, DrillSnapshotMeta]] = []
    total_steps = 0

    for n_games, policy_west_arr, side_seed, env_pol_west in sides:
        kw: dict[str, Any] = {}
        if model.cfg.half_tile:
            kw["half_tile"] = True
        if bonus > 0:
            if env_pol_west:
                kw["starting_income_east"] = bonus
            else:
                kw["starting_income_west"] = bonus
        vec = ltd2_env_rs.PyVecEnv(
            str(map_dir),
            mode="2v2",
            num_envs=n_games,
            base_seed=side_seed,
            max_waves=21,
            auto_reset=False,
            num_threads=min(num_threads, max(1, n_games)),
            **kw,
        )
        state = vec.reset_all()
        done_flags = np.zeros(n_games, dtype=bool)
        winners = np.zeros(n_games, dtype=np.int8)
        per_env_snaps: list[list[dict[str, Any]]] = [[] for _ in range(n_games)]
        taken_wave_slot: set[tuple[int, int, int]] = set()

        step = 0
        while not bool(done_flags.all()) and step < max_steps:
            obs_np = state["obs"]
            slots = state["current_slots"]
            waves = state["waves"]
            phases = state["phases"]
            at_masks = state["action_types"]
            active = ~done_flags

            if opponent_kind == "selfplay":
                pol_turn = active
                opp_turn = np.zeros(n_games, dtype=bool)
            else:
                slot_west = slots <= 4
                pol_turn = active & (slot_west == policy_west_arr)
                opp_turn = active & (slot_west != policy_west_arr)

            at_np = np.zeros(n_games, dtype=np.uint8)
            a0_np = np.zeros(n_games, dtype=np.int32)
            a1_np = np.zeros(n_games, dtype=np.int32)

            if pol_turn.any():
                pos_p = np.flatnonzero(pol_turn)
                obs_t = torch.from_numpy(np.ascontiguousarray(obs_np[pos_p])).to(
                    device=dev, dtype=obs_dt, non_blocking=True
                )
                ext_t = v2_extras_np_to_torch(
                    {k: state[k][pos_p] for k in V2_EXTRA_KEYS if k in state}, dev
                )
                mk_t = LazyMaskProvider(state, pos_p, dev)
                with torch.inference_mode(), amp_ctx:
                    at_t, a0_t, a1_t, _, _, val_t = model.act(
                        obs_t,
                        mk_t,
                        deterministic=False,
                        need_entropy=False,
                        temperature=temperature,
                        extras=ext_t,
                    )
                act_cpu = torch.stack([at_t, a0_t, a1_t], dim=-1).cpu().numpy()
                val_cpu = val_t.float().cpu().numpy()
                at_np[pos_p] = act_cpu[:, 0].astype(np.uint8)
                a0_np[pos_p] = act_cpu[:, 1].astype(np.int32)
                a1_np[pos_p] = act_cpu[:, 2].astype(np.int32)

                # Capture at most 1 Build-phase snapshot per (env, wave, slot) across Waves 2–14.
                for li, ei_raw in enumerate(pos_p):
                    ei = int(ei_raw)
                    w = int(waves[ei])
                    ph = int(phases[ei])
                    sl = int(slots[ei])
                    if ph == 0 and 2 <= w <= 14:
                        key = (ei, w, sl)
                        if key not in taken_wave_slot:
                            taken_wave_slot.add(key)
                            workers = float(obs_np[ei, global_len + 3]) * 50.0
                            mythium = float(obs_np[ei, global_len + 1]) * 500.0
                            fval = float(obs_np[ei, global_len + 5]) * 5000.0
                            rv = float(rec_values.get(w, 1000))
                            per_env_snaps[ei].append(
                                {
                                    "snapshot": vec.snapshot_env(ei),
                                    "policy_is_west": bool(sl <= 4) if opponent_kind == "selfplay" else bool(policy_west_arr[ei]),
                                    "wave": w,
                                    "slot": sl,
                                    "workers": workers,
                                    "mythium": mythium,
                                    "value_ratio": fval / max(1.0, rv),
                                    "can_worker": bool(at_masks[ei, int(ActionType.TRAIN_WORKER)]),
                                    "critic_v": float(val_cpu[li]),
                                }
                            )

            if opp_turn.any():
                p_at, p_a0, p_a1 = vec.platinum_actions()
                pos_o = np.flatnonzero(opp_turn)
                at_np[pos_o] = p_at[pos_o]
                a0_np[pos_o] = p_a0[pos_o]
                a1_np[pos_o] = p_a1[pos_o]

            state = vec.step_all(at_np, a0_np, a1_np)
            total_steps += int(active.sum())
            newly_done = state["dones"] & (~done_flags)
            if newly_done.any():
                winners = np.where(newly_done, state["winners"], winners)
                done_flags |= newly_done
            step += 1

        for ei in range(n_games):
            w_val = int(winners[ei])
            for raw in per_env_snaps[ei]:
                pw = bool(raw["policy_is_west"])
                if w_val == 0:
                    outcome = 0.5
                elif (w_val == 1 and pw) or (w_val == -1 and not pw):
                    outcome = 1.0
                else:
                    outcome = 0.0
                cats = _classify_weakness_categories(
                    wave=int(raw["wave"]),
                    workers=float(raw["workers"]),
                    mythium=float(raw["mythium"]),
                    value_ratio=float(raw["value_ratio"]),
                    can_worker=bool(raw["can_worker"]),
                    critic_v=float(raw["critic_v"]),
                    terminal_outcome=outcome,
                )
                surprise = abs(float(raw["critic_v"]) - (2.0 * outcome - 1.0))
                meta = DrillSnapshotMeta(
                    idx=-1,
                    opponent_kind=opponent_kind,
                    policy_is_west=pw,
                    wave=int(raw["wave"]),
                    slot=int(raw["slot"]),
                    workers=float(raw["workers"]),
                    mythium=float(raw["mythium"]),
                    value_ratio=float(raw["value_ratio"]),
                    critic_v=float(raw["critic_v"]),
                    terminal_outcome=outcome,
                    critic_surprise=surprise,
                    categories=cats,
                )
                candidates.append((raw["snapshot"], meta))

    return candidates, total_steps


def _select_balanced_bank(
    name: str,
    by_opp: dict[str, list[tuple[Any, DrillSnapshotMeta]]],
    quotas: dict[str, int],
    *,
    weakness_only: bool,
    rng: np.random.Generator,
    mining_env_steps: int,
    mining_secs: float,
) -> DrillBank:
    snaps: list[Any] = []
    metas: list[DrillSnapshotMeta] = []
    for opp, target_n in quotas.items():
        pool = by_opp.get(opp, [])
        if weakness_only:
            elig = [item for item in pool if len(item[1].categories) > 0]
            # Prioritize multi-category & high-surprise drills while preserving broad diversity.
            if not elig:
                elig = [item for item in pool if 6 <= item[1].wave <= 12]
        else:
            elig = list(pool)
        if not elig:
            continue
        order = rng.permutation(len(elig))
        if weakness_only:
            # Stable sort by priority bucket (high_surprise_loss / multi-cat first) with random tiebreak.
            scored = []
            for idx_p in order:
                m = elig[int(idx_p)][1]
                prio = len(m.categories) + (1 if "high_surprise_loss" in m.categories else 0)
                scored.append((prio, int(idx_p)))
            scored.sort(key=lambda t: t[0], reverse=True)
            chosen_idx = [idx_p for _, idx_p in scored[:target_n]]
        else:
            chosen_idx = [int(i) for i in order[:target_n]]

        for ci in chosen_idx:
            sp, mt = elig[ci]
            snaps.append(sp)
            metas.append(
                DrillSnapshotMeta(
                    idx=len(metas),
                    opponent_kind=mt.opponent_kind,
                    policy_is_west=mt.policy_is_west,
                    wave=mt.wave,
                    slot=mt.slot,
                    workers=mt.workers,
                    mythium=mt.mythium,
                    value_ratio=mt.value_ratio,
                    critic_v=mt.critic_v,
                    terminal_outcome=mt.terminal_outcome,
                    critic_surprise=mt.critic_surprise,
                    categories=mt.categories if weakness_only else ("random_midgame",),
                )
            )
    bank = DrillBank(
        name=name,
        snapshots=snaps,
        metas=metas,
        mining_env_steps=mining_env_steps,
        mining_secs=mining_secs,
    )
    bank.verify()
    return bank


def mine_drill_banks(
    model: Ltd2ActorCritic,
    *,
    map_dir: str | Path,
    train_games_per_opp: dict[str, int] | None = None,
    eval_games_per_opp: dict[str, int] | None = None,
    train_bank_quotas: dict[str, int] | None = None,
    eval_bank_quotas: dict[str, int] | None = None,
    seed_train: int = 110000,
    seed_eval: int = 190000,
    device: str = "cuda",
    temperature: float = 0.90,
    num_threads: int = 8,
) -> tuple[DrillBank, DrillBank, DrillBank]:
    """Mines `(random_bank, weakness_bank, held_out_drills)` with matched opponent distributions."""
    t_games = train_games_per_opp or {"selfplay": 64, "platinum": 48, "diamond": 48}
    e_games = eval_games_per_opp or {"selfplay": 16, "platinum": 16, "diamond": 24}
    # Strict 50% selfplay / 25% platinum / 25% diamond mix matching the controlled PPO opponent mix.
    t_quotas = train_bank_quotas or {"selfplay": 480, "platinum": 240, "diamond": 240}
    e_quotas = eval_bank_quotas or {"selfplay": 16, "platinum": 16, "diamond": 32}

    t0 = time.perf_counter()
    train_cands: dict[str, list[tuple[Any, DrillSnapshotMeta]]] = {}
    train_steps = 0
    for idx_o, (opp, ng) in enumerate(t_games.items()):
        cands, st = _mine_opponent_candidates(
            model,
            map_dir=map_dir,
            opponent_kind=opp,
            games=ng,
            base_seed=seed_train + idx_o * 5000,
            device=device,
            temperature=temperature,
            num_threads=num_threads,
        )
        train_cands[opp] = cands
        train_steps += st
    train_secs = time.perf_counter() - t0

    rng = np.random.default_rng(seed_train)
    random_bank = _select_balanced_bank(
        "random_midgame",
        train_cands,
        t_quotas,
        weakness_only=False,
        rng=rng,
        mining_env_steps=train_steps,
        mining_secs=train_secs,
    )
    weakness_bank = _select_balanced_bank(
        "weakness_drills",
        train_cands,
        t_quotas,
        weakness_only=True,
        rng=rng,
        mining_env_steps=train_steps,
        mining_secs=train_secs,
    )

    t1 = time.perf_counter()
    eval_cands: dict[str, list[tuple[Any, DrillSnapshotMeta]]] = {}
    eval_steps = 0
    for idx_o, (opp, ng) in enumerate(e_games.items()):
        cands, st = _mine_opponent_candidates(
            model,
            map_dir=map_dir,
            opponent_kind=opp,
            games=ng,
            base_seed=seed_eval + idx_o * 5000,
            device=device,
            temperature=temperature,
            num_threads=num_threads,
        )
        eval_cands[opp] = cands
        eval_steps += st
    eval_secs = time.perf_counter() - t1

    held_out_drills = _select_balanced_bank(
        "held_out_weakness_drills",
        eval_cands,
        e_quotas,
        weakness_only=True,
        rng=np.random.default_rng(seed_eval),
        mining_env_steps=eval_steps,
        mining_secs=eval_secs,
    )
    return random_bank, weakness_bank, held_out_drills


@torch.no_grad()
def evaluate_on_drill_bank(
    model: Ltd2ActorCritic,
    anchor_model: Ltd2ActorCritic,
    drill_bank: DrillBank,
    *,
    map_dir: str | Path,
    device: str = "cuda",
    num_threads: int = 8,
    max_steps: int = 15_000,
) -> dict[str, Any]:
    """Evaluates `model` deterministically on every snapshot in `drill_bank` (measures H1 Exposure).

    On `selfplay` drills, the learner team plays `model` against frozen `anchor_model` (`u=300`)
    so gains over baseline are measured cleanly; on `platinum`/`diamond` drills, the opponent
    uses `PlatinumBot` with the snapshot's baked-in starting income.
    """
    n = len(drill_bank.snapshots)
    if n == 0:
        return {"n": 0, "score_rate": 0.0, "wilson_95_ci": [0.0, 1.0]}

    dev = _select_device(device)
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if dev.type == "cuda"
        else contextlib.nullcontext()
    )
    obs_dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
    model = model.to(dev).eval()
    anchor_model = anchor_model.to(dev).eval()

    bridge = ltd2_env_rs.EnvBridge(str(map_dir), half_tile=model.cfg.half_tile)
    global_len = int(bridge.obs_layout()["global_len"])
    vi = bridge.vocab_info()
    unit_meta = vi.get("unit_meta", {})
    merc_costs = np.array(
        [int(unit_meta.get(mid, {}).get("mythium_cost", 20)) for mid in vi["mercs"]],
        dtype=np.int32,
    )

    vec = ltd2_env_rs.PyVecEnv.from_snapshots(
        drill_bank.snapshots, auto_reset=False, num_threads=min(num_threads, max(1, n))
    )
    state = vec.observe_all()
    done_flags = np.zeros(n, dtype=bool)
    winners = np.zeros(n, dtype=np.int8)
    term_waves = np.zeros(n, dtype=np.int32)
    pol_west_arr = np.array([m.policy_is_west for m in drill_bank.metas], dtype=bool)
    is_sp_arr = np.array([m.opponent_kind == "selfplay" for m in drill_bank.metas], dtype=bool)
    max_workers = np.array([m.workers for m in drill_bank.metas], dtype=np.float32)
    merc_counts = np.zeros(len(merc_costs), dtype=np.int64)

    step = 0
    while not bool(done_flags.all()) and step < max_steps:
        obs_np = state["obs"]
        slots = state["current_slots"]
        active = ~done_flags
        slot_west = slots <= 4
        pol_turn = active & (slot_west == pol_west_arr)
        opp_sp_turn = active & (~pol_turn) & is_sp_arr
        opp_bot_turn = active & (~pol_turn) & (~is_sp_arr)

        at_np = np.zeros(n, dtype=np.uint8)
        a0_np = np.zeros(n, dtype=np.int32)
        a1_np = np.zeros(n, dtype=np.int32)

        if pol_turn.any():
            pos_p = np.flatnonzero(pol_turn)
            obs_t = torch.from_numpy(np.ascontiguousarray(obs_np[pos_p])).to(
                device=dev, dtype=obs_dt, non_blocking=True
            )
            ext_t = v2_extras_np_to_torch(
                {k: state[k][pos_p] for k in V2_EXTRA_KEYS if k in state}, dev
            )
            mk_t = LazyMaskProvider(state, pos_p, dev)
            with torch.inference_mode(), amp_ctx:
                at_t, a0_t, a1_t, _, _, _ = model.act(
                    obs_t, mk_t, deterministic=True, need_entropy=False, extras=ext_t
                )
            act_cpu = torch.stack([at_t, a0_t, a1_t], dim=-1).cpu().numpy()
            at_np[pos_p] = act_cpu[:, 0].astype(np.uint8)
            a0_np[pos_p] = act_cpu[:, 1].astype(np.int32)
            a1_np[pos_p] = act_cpu[:, 2].astype(np.int32)
            for ei in pos_p:
                ei_i = int(ei)
                w_cur = float(obs_np[ei_i, global_len + 3]) * 50.0
                if w_cur > max_workers[ei_i]:
                    max_workers[ei_i] = w_cur
                if int(at_np[ei_i]) == int(ActionType.HIRE_MERC):
                    m_idx = int(a0_np[ei_i])
                    if 0 <= m_idx < len(merc_counts):
                        merc_counts[m_idx] += 1

        if opp_sp_turn.any():
            pos_o = np.flatnonzero(opp_sp_turn)
            obs_o = torch.from_numpy(np.ascontiguousarray(obs_np[pos_o])).to(
                device=dev, dtype=obs_dt, non_blocking=True
            )
            ext_o = v2_extras_np_to_torch(
                {k: state[k][pos_o] for k in V2_EXTRA_KEYS if k in state}, dev
            )
            mk_o = LazyMaskProvider(state, pos_o, dev)
            with torch.inference_mode(), amp_ctx:
                oat, oa0, oa1, _, _, _ = anchor_model.act(
                    obs_o, mk_o, deterministic=True, need_entropy=False, extras=ext_o
                )
            oact = torch.stack([oat, oa0, oa1], dim=-1).cpu().numpy()
            at_np[pos_o] = oact[:, 0].astype(np.uint8)
            a0_np[pos_o] = oact[:, 1].astype(np.int32)
            a1_np[pos_o] = oact[:, 2].astype(np.int32)

        if opp_bot_turn.any():
            p_at, p_a0, p_a1 = vec.platinum_actions()
            pos_b = np.flatnonzero(opp_bot_turn)
            at_np[pos_b] = p_at[pos_b]
            a0_np[pos_b] = p_a0[pos_b]
            a1_np[pos_b] = p_a1[pos_b]

        state = vec.step_all(at_np, a0_np, a1_np)
        newly_done = state["dones"] & (~done_flags)
        if newly_done.any():
            winners = np.where(newly_done, state["winners"], winners)
            tw = state.get("terminal_waves", state["waves"])
            term_waves = np.where(newly_done, tw, term_waves)
            done_flags |= newly_done
        step += 1

    scores: list[float] = []
    by_opp_scores: dict[str, list[float]] = {}
    for i, meta in enumerate(drill_bank.metas):
        w_val = int(winners[i])
        if w_val == 0:
            sc = 0.5
        elif (w_val == 1 and meta.policy_is_west) or (w_val == -1 and not meta.policy_is_west):
            sc = 1.0
        else:
            sc = 0.0
        scores.append(sc)
        by_opp_scores.setdefault(meta.opponent_kind, []).append(sc)

    score_sum = float(sum(scores))
    ci_lo, ci_hi = wilson_ci(score_sum, n)
    tot_mercs = int(merc_counts.sum())
    if tot_mercs > 0:
        p_m = merc_counts / float(tot_mercs)
        merc_entropy = float(-np.sum(np.where(p_m > 0, p_m * np.log(np.maximum(p_m, 1e-12)), 0.0)))
        power_frac = float(merc_counts[merc_costs >= POWER_MERC_MIN_COST].sum() / float(tot_mercs))
        mean_merc_cost = float((merc_counts * merc_costs).sum() / float(tot_mercs))
    else:
        merc_entropy = 0.0
        power_frac = 0.0
        mean_merc_cost = 0.0

    return {
        "n": n,
        "score_rate": float(score_sum / max(1, n)),
        "wilson_95_ci": [ci_lo, ci_hi],
        "by_opponent": {k: float(np.mean(v)) for k, v in by_opp_scores.items()},
        "mean_max_workers": float(max_workers.mean()),
        "mean_term_wave": float(term_waves.mean()),
        "merc_hires": tot_mercs,
        "merc_entropy": merc_entropy,
        "power_merc_frac": power_frac,
        "mean_merc_cost": mean_merc_cost,
    }
