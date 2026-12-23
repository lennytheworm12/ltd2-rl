"""Build a Grandmaster 27x17 half-tile placement prior and/or warm-start a v2+ checkpoint to v3."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import ltd2_env_rs

from ltd2_rl.gm_placement import (
    GMPlacementPrior,
    build_gm_placement_prior,
    warmstart_v3_checkpoint,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map", required=True, help="Path to extracted legiontd2_2v2 map dir")
    p.add_argument(
        "--games",
        default="data/high_elo_games.jsonl",
        help="Path to high-Elo APIv2 match JSON/JSONL file",
    )
    p.add_argument(
        "--out-prior",
        default="data/gm_placement_prior_27x17.npz",
        help="Output .npz path for the smoothed GM placement heatmap prior",
    )
    p.add_argument("--min-elo", type=int, default=2000)
    p.add_argument("--full-tile", action="store_true", help="Build 14x9 prior instead of 27x17 half-tile")
    p.add_argument(
        "--warmstart-src",
        default=None,
        help="Optional v2+ (14x9) checkpoint (.pt) to transfer into a v3 (27x17) checkpoint",
    )
    p.add_argument(
        "--warmstart-out",
        default=None,
        help="Output path for the warm-started v3 (27x17) checkpoint (.pt)",
    )
    p.add_argument("--prior-blend-alpha", type=float, default=0.30)
    p.add_argument("--prior-blend-steps", type=int, default=120)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    bridge = ltd2_env_rs.EnvBridge(args.map)
    fighter_ids = list(bridge.vocab_info()["fighters"])
    half_tile = not args.full_tile

    prior_path = Path(args.out_prior)
    if args.games and Path(args.games).exists():
        prior = build_gm_placement_prior(
            args.games,
            fighter_ids,
            half_tile=half_tile,
            min_elo=args.min_elo,
        )
        prior.save(prior_path)
        print("Built GM placement prior:", json.dumps(prior.stats, indent=2))
    elif prior_path.exists():
        prior = GMPlacementPrior.load(prior_path)
        print("Loaded existing GM placement prior:", json.dumps(prior.stats, indent=2))
    else:
        prior = None

    if args.warmstart_src:
        if not args.warmstart_out:
            raise SystemExit("error: --warmstart-out is required when --warmstart-src is set")
        report = warmstart_v3_checkpoint(
            args.warmstart_src,
            args.warmstart_out,
            prior=prior if half_tile else None,
            prior_blend_steps=args.prior_blend_steps,
            prior_blend_alpha=args.prior_blend_alpha,
            device=args.device,
        )
        print("Warm-started v3 checkpoint:", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
