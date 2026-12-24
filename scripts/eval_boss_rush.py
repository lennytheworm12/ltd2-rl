#!/usr/bin/env python3
"""Exhibition benchmark against official Legion TD 2 bot tiers (Platinum -> Grandmaster).

Official `SetupBots.cs` runs the identical `BotDifficulty.Hard` brain for all tiers Platinum+
and grants a flat Wave-1 starting income bonus:
  Platinum (+0), Diamond (+10), Expert (+20), Master (+30), Senior Master (+40), Grandmaster (+50).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ltd2_rl.model import load_checkpoint
from ltd2_rl.ppo import evaluate_vs_platinum

TIERS: list[tuple[str, int]] = [
    ("platinum", 0),
    ("diamond", 10),
    ("expert", 20),
    ("master", 30),
    ("senior_master", 40),
    ("grandmaster", 50),
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map", required=True, help="Path to extracted legiontd2_2v2 map dir")
    p.add_argument("--ckpt", required=True, help="Trained policy checkpoint (.pt)")
    p.add_argument("--mode", choices=["1v1", "2v2"], default="2v2")
    p.add_argument("--games", type=int, default=32, help="Total symmetric games per tier (half West, half East)")
    p.add_argument("--tiers", default="platinum,diamond,expert", help="Comma-separated tiers to evaluate")
    p.add_argument("--seed", type=int, default=9000)
    p.add_argument("--device", default="auto")
    p.add_argument("--stochastic", action="store_true", help="Sample actions stochastically instead of argmax")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--pre-income-ms", type=int, default=0)
    p.add_argument("--pool-combat-mercs", action="store_true")
    p.add_argument("--out", default="", help="Optional JSON output path")
    args = p.parse_args()

    tier_map = dict(TIERS)
    wanted = [t.strip().lower() for t in args.tiers.split(",") if t.strip()]
    for t in wanted:
        if t not in tier_map:
            raise SystemExit(f"Unknown tier '{t}'. Choose from: {', '.join(tier_map)}")

    model, _ = load_checkpoint(args.ckpt, device="cpu")
    model.eval()
    print(f"Checkpoint: {args.ckpt} | mode={args.mode} | games/tier={args.games} | det={not args.stochastic} | device={args.device}")
    print("-" * 82)

    results = []
    for idx, name in enumerate(wanted):
        bonus = tier_map[name]
        t0 = time.perf_counter()
        res = evaluate_vs_platinum(
            model,
            args.map,
            mode=args.mode,
            games=args.games,
            device=args.device,
            base_seed=args.seed + idx * 1000,
            deterministic=not args.stochastic,
            use_amp=(args.device != "cpu"),
            num_threads=args.threads,
            opponent_bonus_income=bonus,
            pre_income_ms=args.pre_income_ms,
            pool_combat_mercs=args.pool_combat_mercs,
        )
        dt = time.perf_counter() - t0
        res["tier"] = name
        res["elapsed_s"] = round(dt, 2)
        results.append(res)
        print(
            f"{name.upper():<14} (+{bonus:2d} inc) | "
            f"WR: {100.0 * res['win_rate']:5.1f}% ({res['wins']:2d}W-{res['losses']:2d}L-{res['draws']}D) | "
            f"W:{res['west_wins']}/{res['west_games']} E:{res['east_wins']}/{res['east_games']} | "
            f"avg_wave={res['avg_wave']:4.1f} | {dt:5.1f}s"
        )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"ckpt": args.ckpt, "results": results}, indent=2), encoding="utf-8")
        print(f"Saved JSON report to {out_path}")


if __name__ == "__main__":
    main()
