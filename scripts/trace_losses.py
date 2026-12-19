"""Trace wave-by-wave economy/value/mythium/leak% diagnostics for a checkpoint's losses vs PlatinumBot."""

from __future__ import annotations

import argparse
import contextlib
import json

import ltd2_env_rs
import numpy as np
import torch

from ltd2_rl.model import load_checkpoint, masks_np_to_torch, v2_extras_np_to_torch
from ltd2_rl.ppo import _select_device


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True, help="Checkpoint path (.pt)")
    p.add_argument("--map", required=True, help="Path to extracted legiontd2_2v2 map dir")
    p.add_argument("--mode", choices=["1v1", "2v2"], default="2v2")
    p.add_argument("--games", type=int, default=32)
    p.add_argument("--base-seed", type=int, default=5700)
    p.add_argument("--max-waves", type=int, default=21)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--device", default="auto")
    p.add_argument("--amp", dest="use_amp", action="store_true", default=False)
    args = p.parse_args()

    dev = _select_device(args.device)
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (args.use_amp and dev.type == "cuda")
        else contextlib.nullcontext()
    )
    model, _ = load_checkpoint(args.ckpt, device=dev)
    model.eval()

    bridge = ltd2_env_rs.EnvBridge(args.map)
    layout = bridge.obs_layout()
    self_off = int(layout["global_len"])
    # Global king hp: index 7 is own_king hp_frac, index 12 is opp_king hp_frac.
    # Self econ starts at self_off:
    # [0]=gold/500, [1]=mythium/500, [2]=total_mythium/2000, [3]=workers/50, [4]=income/300, [5]=value/5000.

    vec = ltd2_env_rs.PyVecEnv(
        args.map,
        mode=args.mode,
        num_envs=args.games,
        base_seed=args.base_seed,
        max_waves=args.max_waves,
        auto_reset=False,
        num_threads=args.threads,
    )
    state = vec.reset_all()
    done_flags = np.zeros(args.games, dtype=bool)
    winners = np.zeros(args.games, dtype=np.int8)
    term_waves = np.zeros(args.games, dtype=np.int32)
    policy_west = np.array([i < (args.games + 1) // 2 for i in range(args.games)], dtype=bool)

    # Per-game wave snapshots for the policy's primary lane + completed-wave leak%.
    wave_logs: list[dict[int, dict[str, float]]] = [{} for _ in range(args.games)]
    leak_logs: list[dict[int, dict[str, float]]] = [{} for _ in range(args.games)]
    last_cw = np.zeros(args.games, dtype=np.int32)

    guard = 0
    while not bool(done_flags.all()) and guard < 15_000:
        obs_np = state["obs"]
        slots = state["current_slots"]
        waves = state["waves"]
        phases = state["phases"]

        # Record start-of-build or combat snapshot for policy slots once per wave.
        for i in range(args.games):
            if done_flags[i]:
                continue
            sl = int(slots[i])
            if (sl <= 4) == bool(policy_west[i]):
                w = int(waves[i])
                # Capture the last Build-phase decision (phase == 0) of each wave.
                if int(phases[i]) == 0:
                    row = obs_np[i]
                    entry = wave_logs[i].setdefault(w, {})
                    prefix = f"s{sl}_"
                    entry[prefix + "gold"] = float(row[self_off + 0] * 500.0)
                    entry[prefix + "myth"] = float(row[self_off + 1] * 500.0)
                    entry[prefix + "wk"] = float(row[self_off + 3] * 50.0)
                    entry[prefix + "inc"] = float(row[self_off + 4] * 300.0)
                    entry[prefix + "val"] = float(row[self_off + 5] * 5000.0)
                    entry["own_king_hp"] = float(row[7])
                    entry["opp_king_hp"] = float(row[12])

        obs_t = torch.as_tensor(obs_np, device=dev, dtype=torch.float32)
        extras_t = v2_extras_np_to_torch(state, dev)
        masks_t = masks_np_to_torch(state, dev)
        with torch.inference_mode(), amp_ctx:
            at_t, a0_t, a1_t, _, _, _ = model.act(
                obs_t, masks_t, deterministic=True, need_entropy=False, extras=extras_t
            )
        act_cpu = torch.stack([at_t, a0_t, a1_t], dim=-1).cpu().numpy()
        at_np = act_cpu[:, 0].astype(np.uint8)
        a0_np = act_cpu[:, 1].astype(np.int32)
        a1_np = act_cpu[:, 2].astype(np.int32)
        p_at, p_a0, p_a1 = vec.platinum_actions()

        for i in range(args.games):
            if done_flags[i]:
                at_np[i] = 0
                a0_np[i] = 0
                a1_np[i] = 0
                continue
            if (int(slots[i]) <= 4) != bool(policy_west[i]):
                at_np[i] = p_at[i]
                a0_np[i] = p_a0[i]
                a1_np[i] = p_a1[i]

        state = vec.step_all(at_np, a0_np, a1_np)
        cw = state["last_completed_waves"]
        leaks = state["last_wave_leaks"]
        for i in range(args.games):
            if int(cw[i]) > int(last_cw[i]):
                w_done = int(cw[i])
                last_cw[i] = w_done
                p_slots = [1, 2] if policy_west[i] else [5, 6]
                e_slots = [5, 6] if policy_west[i] else [1, 2]
                if args.mode == "1v1":
                    p_slots = p_slots[:1]
                    e_slots = e_slots[:1]
                leak_logs[i][w_done] = {
                    "pol_leak_pct": float(
                        np.mean([max(0.0, leaks[i, s]) * 100.0 for s in p_slots])
                    ),
                    "plat_leak_pct": float(
                        np.mean([max(0.0, leaks[i, s]) * 100.0 for s in e_slots])
                    ),
                }

        newly_done = state["dones"] & (~done_flags)
        if newly_done.any():
            winners = np.where(newly_done, state["winners"], winners)
            term_waves = np.where(newly_done, state["terminal_waves"], term_waves)
            done_flags |= newly_done
        guard += 1

    wins, losses, draws = 0, 0, 0
    loss_reports = []
    for i in range(args.games):
        w = int(winners[i])
        won = (w == 1 and policy_west[i]) or (w == -1 and not policy_west[i])
        if w == 0:
            draws += 1
        elif won:
            wins += 1
        else:
            losses += 1
            waves_summary = []
            for w_num in sorted(set(wave_logs[i].keys()) | set(leak_logs[i].keys())):
                wl = wave_logs[i].get(w_num, {})
                ll = leak_logs[i].get(w_num, {})
                p_slots = [1, 2] if policy_west[i] else [5, 6]
                if args.mode == "1v1":
                    p_slots = p_slots[:1]
                vals = [wl.get(f"s{s}_val", 0.0) for s in p_slots]
                wks = [wl.get(f"s{s}_wk", 0.0) for s in p_slots]
                myths = [wl.get(f"s{s}_myth", 0.0) for s in p_slots]
                golds = [wl.get(f"s{s}_gold", 0.0) for s in p_slots]
                waves_summary.append(
                    {
                        "wave": w_num,
                        "val_avg": round(float(np.mean(vals)), 1),
                        "wk_avg": round(float(np.mean(wks)), 1),
                        "gold_avg": round(float(np.mean(golds)), 1),
                        "myth_avg": round(float(np.mean(myths)), 1),
                        "own_king": round(wl.get("own_king_hp", -1.0), 3),
                        "opp_king": round(wl.get("opp_king_hp", -1.0), 3),
                        "pol_leak%": round(ll.get("pol_leak_pct", -1.0), 1),
                        "plat_leak%": round(ll.get("plat_leak_pct", -1.0), 1),
                    }
                )
            loss_reports.append(
                {
                    "game": i,
                    "seed": args.base_seed + i,
                    "policy_side": "West" if policy_west[i] else "East",
                    "lost_on_wave": int(term_waves[i]),
                    "waves": waves_summary,
                }
            )

    out = {
        "ckpt": args.ckpt,
        "mode": args.mode,
        "games": args.games,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": wins / max(1, args.games),
        "loss_waves": [r["lost_on_wave"] for r in loss_reports],
        "losses_detail": loss_reports,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
