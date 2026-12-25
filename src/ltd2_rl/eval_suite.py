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
