"""Evaluate a saved checkpoint against HeuristicBot, PlatinumBot, or another checkpoint."""

from __future__ import annotations

import argparse
import json

from ltd2_rl.model import load_checkpoint
from ltd2_rl.ppo import evaluate_vs_heuristic, evaluate_vs_model, evaluate_vs_platinum


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True, help="Checkpoint path (.pt)")
    p.add_argument("--map", required=True, help="Path to extracted legiontd2_2v2 map dir")
    p.add_argument("--mode", choices=["1v1", "2v2"], default="2v2")
    p.add_argument(
        "--opponent",
        default="heuristic",
        help="'heuristic', 'platinum', or path to another checkpoint (.pt)",
    )
    p.add_argument("--games", type=int, default=32)
    p.add_argument("--base-seed", type=int, default=5700)
    p.add_argument("--max-waves", type=int, default=21)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--device", default="auto")
    p.add_argument("--amp", dest="use_amp", action="store_true", default=False)
    args = p.parse_args()

    model, _ = load_checkpoint(args.ckpt, device="cpu")
    opp = args.opponent.strip()
    if opp.lower() == "heuristic":
        res = evaluate_vs_heuristic(
            model=model,
            map_dir=args.map,
            mode=args.mode,
            games=args.games,
            device=args.device,
            max_waves=args.max_waves,
            base_seed=args.base_seed,
            use_amp=args.use_amp,
            num_threads=args.threads,
        )
    elif opp.lower() == "platinum":
        res = evaluate_vs_platinum(
            model=model,
            map_dir=args.map,
            mode=args.mode,
            games=args.games,
            device=args.device,
            max_waves=args.max_waves,
            base_seed=args.base_seed,
            use_amp=args.use_amp,
            num_threads=args.threads,
        )
    else:
        opp_model, _ = load_checkpoint(opp, device="cpu")
        res = evaluate_vs_model(
            model=model,
            opponent_model=opp_model,
            map_dir=args.map,
            mode=args.mode,
            games=args.games,
            device=args.device,
            max_waves=args.max_waves,
            base_seed=args.base_seed,
            use_amp=args.use_amp,
            num_threads=args.threads,
        )
    res["opponent"] = opp
    res["base_seed"] = args.base_seed
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
