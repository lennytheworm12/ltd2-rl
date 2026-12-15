"""Evaluate a saved checkpoint against Rust HeuristicBot equally on West and East."""

from __future__ import annotations

import argparse
import json

from ltd2_rl.model import load_checkpoint
from ltd2_rl.ppo import evaluate_vs_heuristic


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True, help="Checkpoint path (.pt)")
    p.add_argument("--map", required=True, help="Path to extracted legiontd2_2v2 map dir")
    p.add_argument("--mode", choices=["1v1", "2v2"], default="1v1")
    p.add_argument("--games", type=int, default=8)
    p.add_argument("--max-waves", type=int, default=21)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    model, _ = load_checkpoint(args.ckpt, device="cpu")
    res = evaluate_vs_heuristic(
        model=model,
        map_dir=args.map,
        mode=args.mode,
        games=args.games,
        device=args.device,
        max_waves=args.max_waves,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
