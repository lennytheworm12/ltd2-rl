"""Fixed-seed held-out evaluation suite with Wilson 95% CIs, behavioral fingerprints, and cross-play."""

from __future__ import annotations

import contextlib
import math
from pathlib import Path
from typing import Any

import ltd2_env_rs
import numpy as np
import torch

from ltd2_rl.action_codec import ActionType
from ltd2_rl.model import (
    V2_EXTRA_KEYS,
    LazyMaskProvider,
    Ltd2ActorCritic,
    v2_extras_np_to_torch,
)
from ltd2_rl.ppo import _select_device, evaluate_vs_model
from ltd2_rl.rollout_utils import compute_rollout_fingerprint

TIER_BONUS_INCOME: dict[str, int] = {
    "platinum": 0,
    "diamond": 10,
    "expert": 20,
    "master": 30,
}

# Mercenary costs >= 80m count as mid/high-tier power sends (above Snail/Lizard/Brute/DT spam).
POWER_MERC_MIN_COST = 80


def summarize_merc_counts(
    merc_counts: np.ndarray,
    merc_costs: np.ndarray,
    merc_names: list[str],
    top_k: int = 5,
) -> dict[str, Any]:
    """Computes merc diversity, mean cost, power-merc share (>=80m), and top-k breakdown."""
    tot = int(merc_counts.sum())
    if tot <= 0:
        return {
            "merc_hires": 0,
            "power_merc_frac": 0.0,
            "mean_merc_cost": 0.0,
            "merc_entropy": 0.0,
            "top_mercs": [],
        }
    probs = merc_counts.astype(np.float64) / float(tot)
    nz = probs > 0.0
    entropy = float(-np.sum(probs[nz] * np.log(probs[nz])))
    power_frac = float(merc_counts[merc_costs >= POWER_MERC_MIN_COST].sum() / float(tot))
    mean_cost = float((merc_counts * merc_costs).sum() / float(tot))
    order = np.argsort(-merc_counts)
    top_mercs: list[dict[str, Any]] = []
    for idx in order[:top_k]:
        cnt = int(merc_counts[idx])
        if cnt <= 0:
            break
        top_mercs.append(
            {
                "name": merc_names[int(idx)],
                "cost": int(merc_costs[int(idx)]),
                "count": cnt,
                "frac": float(cnt / float(tot)),
            }
        )
    return {
        "merc_hires": tot,
        "power_merc_frac": power_frac,
        "mean_merc_cost": mean_cost,
        "merc_entropy": entropy,
        "top_mercs": top_mercs,
    }


def wilson_ci(score_sum: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Exact Wilson score confidence interval for win-rate in `[0, 1]`."""
    if n <= 0:
        return 0.0, 1.0
    p = float(np.clip(score_sum / float(n), 0.0, 1.0))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return float(max(0.0, center - half)), float(min(1.0, center + half))


@torch.no_grad()
def evaluate_tier_with_fingerprint(
    model: Ltd2ActorCritic,
    map_dir: str | Path,
    *,
    tier: str = "platinum",
    mode: str = "2v2",
    games: int = 64,
    base_seed: int = 50000,
    device: str = "auto",
    deterministic: bool = True,
    use_amp: bool = True,
    num_threads: int = 8,
    pre_income_ms: int = 0,
    pool_combat_mercs: bool = False,
    max_steps: int = 15_000,
) -> dict[str, Any]:
    """Evaluates `model` on fixed symmetric West/East seeds and records behavioral fingerprint."""
    if tier not in TIER_BONUS_INCOME:
        raise ValueError(f"unknown tier '{tier}', choose from {sorted(TIER_BONUS_INCOME)}")
    bonus = TIER_BONUS_INCOME[tier]
    dev = _select_device(device)
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (use_amp and dev.type == "cuda")
        else contextlib.nullcontext()
    )
    obs_dt = torch.bfloat16 if (use_amp and dev.type == "cuda") else torch.float32
    model = model.to(dev).eval()
    bridge = ltd2_env_rs.EnvBridge(str(map_dir))
    obs_global_len = int(bridge.obs_layout()["global_len"])

    n_west = (games + 1) // 2
    n_east = games - n_west
    sides: list[tuple[int, np.ndarray, int, bool]]
    if bonus == 0:
        pol_w = np.array([i < n_west for i in range(games)], dtype=bool)
        sides = [(games, pol_w, base_seed, True)]
    else:
        sides = []
        if n_west > 0:
            sides.append((n_west, np.ones(n_west, dtype=bool), base_seed, True))
        if n_east > 0:
            sides.append((n_east, np.zeros(n_east, dtype=bool), base_seed + n_west, False))

    wins = losses = draws = 0
    west_wins = east_wins = 0
    all_waves: list[int] = []
    action_counts = np.zeros(len(ActionType), dtype=np.int64)
    workers_by_wave: dict[int, list[float]] = {5: [], 10: [], 15: []}
    overbuild_w10: list[float] = []

    for n_games, policy_west_arr, side_seed, env_pol_west in sides:
        kw: dict[str, Any] = {}
        if model.cfg.half_tile:
            kw["half_tile"] = True
        if pre_income_ms > 0:
            kw["pre_income_ms"] = int(pre_income_ms)
        if pool_combat_mercs:
            kw["pool_combat_mercs"] = True
        if bonus > 0:
            if env_pol_west:
                kw["starting_income_east"] = bonus
            else:
                kw["starting_income_west"] = bonus
        vec = ltd2_env_rs.PyVecEnv(
            str(map_dir),
            mode=mode,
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
        term_waves = np.zeros(n_games, dtype=np.int32)
        recorded_w: set[tuple[int, int, int]] = set()

        step = 0
        while not bool(done_flags.all()) and step < max_steps:
            obs_np = state["obs"]
            slots = state["current_slots"]
            waves = state["waves"]
            phases = state["phases"]
            active = ~done_flags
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
                extras_t = v2_extras_np_to_torch(
                    {k: state[k][pos_p] for k in V2_EXTRA_KEYS if k in state}, dev
                )
                masks_t = LazyMaskProvider(state, pos_p, dev)
                with torch.inference_mode(), amp_ctx:
                    at_t, a0_t, a1_t, _, _, _ = model.act(
                        obs_t,
                        masks_t,
                        deterministic=deterministic,
                        need_entropy=False,
                        extras=extras_t,
                    )
                act_cpu = torch.stack([at_t, a0_t, a1_t], dim=-1).cpu().numpy()
                at_np[pos_p] = act_cpu[:, 0].astype(np.uint8)
                a0_np[pos_p] = act_cpu[:, 1].astype(np.int32)
                a1_np[pos_p] = act_cpu[:, 2].astype(np.int32)

                for ei in pos_p:
                    ei_i = int(ei)
                    chosen = int(at_np[ei_i])
                    action_counts[chosen] += 1
                    w_cur = int(waves[ei_i])
                    if (
                        int(phases[ei_i]) == 0
                        and chosen == int(ActionType.PASS)
                        and w_cur in workers_by_wave
                    ):
                        key = (ei_i, w_cur, int(slots[ei_i]))
                        if key not in recorded_w:
                            recorded_w.add(key)
                            workers_by_wave[w_cur].append(
                                float(obs_np[ei_i, obs_global_len + 3]) * 50.0
                            )
                            if w_cur == 10:
                                overbuild_w10.append(
                                    (float(obs_np[ei_i, obs_global_len + 5]) * 5000.0) / 1075.0
                                )

            if opp_turn.any():
                p_at, p_a0, p_a1 = vec.platinum_actions()
                pos_o = np.flatnonzero(opp_turn)
                at_np[pos_o] = p_at[pos_o]
                a0_np[pos_o] = p_a0[pos_o]
                a1_np[pos_o] = p_a1[pos_o]

            state = vec.step_all(at_np, a0_np, a1_np)
            newly_done = state["dones"] & (~done_flags)
            if newly_done.any():
                winners = np.where(newly_done, state["winners"], winners)
                tw = state.get("terminal_waves", state["waves"])
                term_waves = np.where(newly_done, tw, term_waves)
                done_flags |= newly_done
            step += 1

        for ei in range(n_games):
            all_waves.append(int(term_waves[ei]))
            w_val = int(winners[ei])
            pw = bool(policy_west_arr[ei])
            if w_val == 0:
                draws += 1
            elif (w_val == 1 and pw) or (w_val == -1 and not pw):
                wins += 1
                if pw:
                    west_wins += 1
                else:
                    east_wins += 1
            else:
                losses += 1

    score_sum = wins + 0.5 * draws
    ci_lo, ci_hi = wilson_ci(score_sum, games)
    mean_wave = float(np.mean(all_waves)) if all_waves else 0.0
    fp = compute_rollout_fingerprint(
        action_counts,
        mean_wave=mean_wave,
        workers_by_wave=workers_by_wave,
        overbuild_w10=overbuild_w10,
    )
    return {
        "tier": tier,
        "opponent_bonus_income": bonus,
        "games": games,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "score_rate": float(score_sum / max(1, games)),
        "win_rate": float(wins / max(1, games)),
        "wilson_95_ci": [ci_lo, ci_hi],
        "west_wins": west_wins,
        "west_games": n_west,
        "east_wins": east_wins,
        "east_games": n_east,
        "avg_wave": mean_wave,
        "fingerprint": fp,
    }


def evaluate_cross_play_matrix(
    models: dict[str, Ltd2ActorCritic],
    map_dir: str | Path,
    *,
    mode: str = "2v2",
    games_per_pair: int = 32,
    base_seed: int = 70000,
    device: str = "auto",
    deterministic: bool = True,
    use_amp: bool = True,
    num_threads: int = 8,
    pre_income_ms: int = 0,
    pool_combat_mercs: bool = False,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Evaluates every ordered pair `(A, B)` (`A != B`) and returns symmetric payoff matrix."""
    names = list(models.keys())
    matrix: dict[str, dict[str, dict[str, Any]]] = {n: {} for n in names}
    pair_idx = 0
    for i, a_name in enumerate(names):
        matrix[a_name][a_name] = {"score_rate": 0.5, "games": 0, "wilson_95_ci": [0.5, 0.5]}
        for j in range(i + 1, len(names)):
            b_name = names[j]
            res = evaluate_vs_model(
                models[a_name],
                models[b_name],
                str(map_dir),
                mode=mode,
                games=games_per_pair,
                device=device,
                base_seed=base_seed + pair_idx * 500,
                deterministic=deterministic,
                use_amp=use_amp,
                num_threads=num_threads,
                pre_income_ms=pre_income_ms,
                pool_combat_mercs=pool_combat_mercs,
            )
            a_score = res["wins"] + 0.5 * res["draws"]
            b_score = res["losses"] + 0.5 * res["draws"]
            a_ci = list(wilson_ci(a_score, games_per_pair))
            b_ci = list(wilson_ci(b_score, games_per_pair))
            matrix[a_name][b_name] = {
                "score_rate": float(a_score / max(1, games_per_pair)),
                "wins": res["wins"],
                "losses": res["losses"],
                "draws": res["draws"],
                "games": games_per_pair,
                "wilson_95_ci": a_ci,
            }
            matrix[b_name][a_name] = {
                "score_rate": float(b_score / max(1, games_per_pair)),
                "wins": res["losses"],
                "losses": res["wins"],
                "draws": res["draws"],
                "games": games_per_pair,
                "wilson_95_ci": b_ci,
            }
            pair_idx += 1
    return matrix


@torch.no_grad()
def evaluate_match_with_fingerprints(
    model_a: Ltd2ActorCritic,
    model_b: Ltd2ActorCritic,
    map_dir: str | Path,
    *,
    mode: str = "2v2",
    games: int = 64,
    base_seed: int = 80000,
    device: str = "auto",
    deterministic: bool = True,
    use_amp: bool = True,
    num_threads: int = 8,
    pre_income_ms: int = 0,
    pool_combat_mercs: bool = False,
    max_waves: int = 21,
    max_steps: int = 15_000,
) -> dict[str, Any]:
    """Mirror-paired head-to-head match (`model_a` vs `model_b`) with full telemetry for both sides.

    Uses exact mirror-paired seeds (`base_seed + i` played once as West and once as East) so
    identical models deterministically score an exact 50.0% and variance is halved.
    """
    if model_a.cfg.half_tile != model_b.cfg.half_tile:
        raise ValueError(
            f"model_a.half_tile ({model_a.cfg.half_tile}) != model_b.half_tile ({model_b.cfg.half_tile})"
        )
    dev = _select_device(device)
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (use_amp and dev.type == "cuda")
        else contextlib.nullcontext()
    )
    obs_dt = torch.bfloat16 if (use_amp and dev.type == "cuda") else torch.float32
    model_a = model_a.to(dev).eval()
    model_b = model_b.to(dev).eval()

    bridge = ltd2_env_rs.EnvBridge(str(map_dir), half_tile=model_a.cfg.half_tile)
    obs_global_len = int(bridge.obs_layout()["global_len"])
    vi = bridge.vocab_info()
    unit_meta = vi.get("unit_meta", {})
    merc_ids: list[str] = list(vi["mercs"])
    merc_names = [str(unit_meta.get(mid, {}).get("name") or mid) for mid in merc_ids]
    merc_costs = np.array(
        [int(unit_meta.get(mid, {}).get("mythium_cost", 20)) for mid in merc_ids],
        dtype=np.int32,
    )

    n_west = (games + 1) // 2
    n_east = games - n_west
    pair_seeds = [int(base_seed + i) for i in range(n_west)] + [
        int(base_seed + i) for i in range(n_east)
    ]

    kw: dict[str, Any] = {}
    if model_a.cfg.half_tile:
        kw["half_tile"] = True
    if pre_income_ms > 0:
        kw["pre_income_ms"] = int(pre_income_ms)
    if pool_combat_mercs:
        kw["pool_combat_mercs"] = True

    vec = ltd2_env_rs.PyVecEnv(
        str(map_dir),
        mode=mode,
        num_envs=games,
        base_seed=base_seed,
        max_waves=max_waves,
        auto_reset=False,
        num_threads=min(num_threads, max(1, games)),
        **kw,
    )
    state = vec.reset_all(seeds=pair_seeds)
    done_flags = np.zeros(games, dtype=bool)
    winners = np.zeros(games, dtype=np.int8)
    term_waves = np.zeros(games, dtype=np.int32)
    a_is_west = np.array([i < n_west for i in range(games)], dtype=bool)

    def _new_side_tracker() -> dict[str, Any]:
        return {
            "action_counts": np.zeros(len(ActionType), dtype=np.int64),
            "merc_counts": np.zeros(len(merc_costs), dtype=np.int64),
            "workers_by_wave": {5: [], 10: [], 15: []},
            "overbuild_w10": [],
            "recorded_w": set(),
            "max_workers": {},  # (env_i, slot) -> peak workers observed
        }

    tr_a = _new_side_tracker()
    tr_b = _new_side_tracker()

    def _record_side(
        tr: dict[str, Any],
        pos_idx: np.ndarray,
        obs_np: np.ndarray,
        slots: np.ndarray,
        waves: np.ndarray,
        phases: np.ndarray,
        at_np: np.ndarray,
        a0_np: np.ndarray,
    ) -> None:
        for ei in pos_idx:
            ei_i = int(ei)
            sl = int(slots[ei_i])
            chosen = int(at_np[ei_i])
            tr["action_counts"][chosen] += 1
            w_now = float(obs_np[ei_i, obs_global_len + 3]) * 50.0
            mk = (ei_i, sl)
            prev_max = tr["max_workers"].get(mk, 0.0)
            if w_now > prev_max:
                tr["max_workers"][mk] = w_now
            if chosen == int(ActionType.HIRE_MERC):
                m_idx = int(a0_np[ei_i])
                if 0 <= m_idx < len(tr["merc_counts"]):
                    tr["merc_counts"][m_idx] += 1
            w_cur = int(waves[ei_i])
            if (
                int(phases[ei_i]) == 0
                and chosen == int(ActionType.PASS)
                and w_cur in tr["workers_by_wave"]
            ):
                key = (ei_i, w_cur, sl)
                if key not in tr["recorded_w"]:
                    tr["recorded_w"].add(key)
                    tr["workers_by_wave"][w_cur].append(w_now)
                    if w_cur == 10:
                        tr["overbuild_w10"].append(
                            (float(obs_np[ei_i, obs_global_len + 5]) * 5000.0) / 1075.0
                        )

    step = 0
    while not bool(done_flags.all()) and step < max_steps:
        obs_np = state["obs"]
        slots = state["current_slots"]
        waves = state["waves"]
        phases = state["phases"]
        active = ~done_flags
        slot_west = slots <= 4
        a_turn = active & (slot_west == a_is_west)
        b_turn = active & (slot_west != a_is_west)

        at_np = np.zeros(games, dtype=np.uint8)
        a0_np = np.zeros(games, dtype=np.int32)
        a1_np = np.zeros(games, dtype=np.int32)

        if a_turn.any():
            pos_a = np.flatnonzero(a_turn)
            obs_a = torch.from_numpy(np.ascontiguousarray(obs_np[pos_a])).to(
                device=dev, dtype=obs_dt, non_blocking=True
            )
            ext_a = v2_extras_np_to_torch(
                {k: state[k][pos_a] for k in V2_EXTRA_KEYS if k in state}, dev
            )
            mk_a = LazyMaskProvider(state, pos_a, dev)
            with torch.inference_mode(), amp_ctx:
                at_t, a0_t, a1_t, _, _, _ = model_a.act(
                    obs_a, mk_a, deterministic=deterministic, need_entropy=False, extras=ext_a
                )
            act_cpu = torch.stack([at_t, a0_t, a1_t], dim=-1).cpu().numpy()
            at_np[pos_a] = act_cpu[:, 0].astype(np.uint8)
            a0_np[pos_a] = act_cpu[:, 1].astype(np.int32)
            a1_np[pos_a] = act_cpu[:, 2].astype(np.int32)
            _record_side(tr_a, pos_a, obs_np, slots, waves, phases, at_np, a0_np)

        if b_turn.any():
            pos_b = np.flatnonzero(b_turn)
            obs_b = torch.from_numpy(np.ascontiguousarray(obs_np[pos_b])).to(
                device=dev, dtype=obs_dt, non_blocking=True
            )
            ext_b = v2_extras_np_to_torch(
                {k: state[k][pos_b] for k in V2_EXTRA_KEYS if k in state}, dev
            )
            mk_b = LazyMaskProvider(state, pos_b, dev)
            with torch.inference_mode(), amp_ctx:
                at_t, a0_t, a1_t, _, _, _ = model_b.act(
                    obs_b, mk_b, deterministic=deterministic, need_entropy=False, extras=ext_b
                )
            act_cpu = torch.stack([at_t, a0_t, a1_t], dim=-1).cpu().numpy()
            at_np[pos_b] = act_cpu[:, 0].astype(np.uint8)
            a0_np[pos_b] = act_cpu[:, 1].astype(np.int32)
            a1_np[pos_b] = act_cpu[:, 2].astype(np.int32)
            _record_side(tr_b, pos_b, obs_np, slots, waves, phases, at_np, a0_np)

        state = vec.step_all(at_np, a0_np, a1_np)
        newly_done = state["dones"] & (~done_flags)
        if newly_done.any():
            winners = np.where(newly_done, state["winners"], winners)
            tw = state.get("terminal_waves", state["waves"])
            term_waves = np.where(newly_done, tw, term_waves)
            done_flags |= newly_done
        step += 1

    wins = losses = draws = 0
    west_wins = east_wins = 0
    for i in range(games):
        w_val = int(winners[i])
        aw = bool(a_is_west[i])
        if w_val == 0:
            draws += 1
        elif (w_val == 1 and aw) or (w_val == -1 and not aw):
            wins += 1
            if aw:
                west_wins += 1
            else:
                east_wins += 1
        else:
            losses += 1

    mean_wave = float(np.mean(term_waves)) if games > 0 else 0.0
    score_sum = wins + 0.5 * draws
    ci_lo, ci_hi = wilson_ci(score_sum, games)

    def _finalize_side(tr: dict[str, Any]) -> dict[str, Any]:
        fp = compute_rollout_fingerprint(
            tr["action_counts"],
            mean_wave=mean_wave,
            workers_by_wave=tr["workers_by_wave"],
            overbuild_w10=tr["overbuild_w10"],
        )
        fp["mean_max_workers"] = (
            float(np.mean(list(tr["max_workers"].values()))) if tr["max_workers"] else 0.0
        )
        fp.update(summarize_merc_counts(tr["merc_counts"], merc_costs, merc_names))
        return fp

    return {
        "games": games,
        "mode": mode,
        "pre_income_ms": int(pre_income_ms),
        "pool_combat_mercs": bool(pool_combat_mercs),
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "score_rate": float(score_sum / max(1, games)),
        "win_rate": float(wins / max(1, games)),
        "wilson_95_ci": [ci_lo, ci_hi],
        "west_wins": west_wins,
        "west_games": n_west,
        "east_wins": east_wins,
        "east_games": n_east,
        "avg_wave": mean_wave,
        "model_a_telemetry": _finalize_side(tr_a),
        "model_b_telemetry": _finalize_side(tr_b),
    }
