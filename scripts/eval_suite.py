#!/usr/bin/env python3
"""Fixed-seed benchmark suite: Wilson 95% CIs, behavioral fingerprints, and cross-play matrix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from ltd2_rl.eval_suite import evaluate_cross_play_matrix, evaluate_tier_with_fingerprint
from ltd2_rl.model import load_checkpoint


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map", required=True, help="Path to extracted legiontd2_2v2 map dir")
    p.add_argument("--ckpt", action="append", required=True, help="Checkpoint path(s) (repeatable)")
    p.add_argument("--tiers", default="platinum,diamond,expert")
    p.add_argument("--mode", choices=["1v1", "2v2"], default="2v2")
    p.add_argument("--games", type=int, default=64, help="Fixed held-out games per tier")
    p.add_argument("--cross-games", type=int, default=32, help="Games per pair in cross-play matrix")
    p.add_argument("--seed", type=int, default=50000)
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--pre-income-ms", type=int, default=0)
    p.add_argument("--pool-combat-mercs", action="store_true")
    p.add_argument("--out", default="", help="Optional JSON report path")
    args = p.parse_args()

    tiers = [t.strip().lower() for t in args.tiers.split(",") if t.strip()]
    models = {}
    tier_results: dict[str, list[dict]] = {}

    for ckpt_str in args.ckpt:
        name = Path(ckpt_str).stem
        model, _ = load_checkpoint(ckpt_str, device="cpu")
        model.eval()
        models[name] = model
        tier_results[name] = []
        print(f"=== {name} ({ckpt_str}) ===")
        for idx, tier in enumerate(tiers):
            t0 = time.perf_counter()
            res = evaluate_tier_with_fingerprint(
                model,
                args.map,
                tier=tier,
                mode=args.mode,
                games=args.games,
                base_seed=args.seed + idx * 1000,
                device=args.device,
                use_amp=(args.device != "cpu"),
                num_threads=args.threads,
                pre_income_ms=args.pre_income_ms,
                pool_combat_mercs=args.pool_combat_mercs,
            )
            res["elapsed_s"] = round(time.perf_counter() - t0, 2)
            tier_results[name].append(res)
            ci = res["wilson_95_ci"]
            fp = res["fingerprint"]
            w10 = fp.get("w10_workers", float("nan"))
            w15 = fp.get("w15_workers", float("nan"))
            ob10 = fp.get("overbuild_w10", float("nan"))
            print(
                f"  {tier.upper():<10} | Score: {100*res['score_rate']:5.1f}% "
                f"[{100*ci[0]:4.1f}–{100*ci[1]:4.1f}%] "
                f"({res['wins']}W-{res['losses']}L-{res['draws']}D) | "
                f"W10={w10:4.1f} W15={w15:4.1f} OB10={ob10:4.2f}x | "
                f"avgW={res['avg_wave']:4.1f} | {res['elapsed_s']:.1f}s"
            )

    cross_play = {}
    if len(models) >= 2 and args.cross_games > 0:
        print("\n=== Cross-Play Matrix ===")
        cross_play = evaluate_cross_play_matrix(
            models,
            args.map,
            mode=args.mode,
            games_per_pair=args.cross_games,
            base_seed=args.seed + 20000,
            device=args.device,
            use_amp=(args.device != "cpu"),
            num_threads=args.threads,
            pre_income_ms=args.pre_income_ms,
            pool_combat_mercs=args.pool_combat_mercs,
        )
        for row_name, cols in cross_play.items():
            cells = " | ".join(
                f"{col}:{100*vals['score_rate']:4.1f}%" for col, vals in cols.items()
            )
            print(f"  {row_name:<20} -> {cells}")

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {"tiers": tier_results, "cross_play": cross_play}
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved benchmark JSON to {out_p}")


if __name__ == "__main__":
    main()
