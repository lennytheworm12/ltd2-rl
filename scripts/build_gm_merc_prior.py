#!/usr/bin/env python3
"""Build a Grandmaster wave-conditioned mercenary prior `.npz` from APIv2 replays."""
from __future__ import annotations

import argparse
import json

import ltd2_env_rs

from ltd2_rl.gm_merc import build_gm_merc_prior


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map", required=True, help="Path to extracted legiontd2_2v2 map dir")
    p.add_argument("--games", required=True, help="Path to high_elo_games.jsonl")
    p.add_argument("--out", default="data/gm_merc_prior.npz", help="Output .npz path")
    p.add_argument("--min-elo", type=int, default=2000)
    p.add_argument("--raw-counts", action="store_true", help="Weight by unit count instead of mythium cost")
    args = p.parse_args()

    bridge = ltd2_env_rs.EnvBridge(args.map)
    vi = bridge.vocab_info()
    merc_ids = list(vi["mercs"])
    unit_meta = vi.get("unit_meta", {})

    prior = build_gm_merc_prior(
        args.games,
        merc_ids,
        unit_meta,
        min_elo=args.min_elo,
        weight_by_mythium=not args.raw_counts,
    )
    prior.save(args.out)
    print(f"Saved GMMercPrior to {args.out}")
    print("Stats:", json.dumps(prior.stats, indent=2))
    print("\nTop-4 mythium-weighted GM mercs per wave:")
    for w in (1, 3, 6, 8, 10, 13, 15, 16, 17, 18, 20, 21):
        row = prior.probs[w - 1]
        top_idx = row.argsort()[::-1][:4]
        items = ", ".join(
            f"{unit_meta.get(merc_ids[i], {}).get('name', merc_ids[i])} {100.0 * row[i]:.1f}%"
            for i in top_idx
        )
        print(f"  W{w:02d}: {items}")


if __name__ == "__main__":
    main()
