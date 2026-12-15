"""Build a Behavior Cloning .npz dataset from Legion TD 2 APIv2 match history JSONs."""

from __future__ import annotations

import argparse
import json

import ltd2_env_rs

from ltd2_rl.bc import convert_api_games_to_bc


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", required=True, help="Path to APIv2 games JSON array")
    p.add_argument("--map", required=True, help="Path to extracted legiontd2_2v2 map dir")
    p.add_argument("--out", required=True, help="Output .npz dataset path")
    p.add_argument("--min-elo", type=int, default=0)
    p.add_argument("--max-games", type=int, default=None)
    args = p.parse_args()

    bridge = ltd2_env_rs.EnvBridge(args.map)
    stats = convert_api_games_to_bc(
        games_path=args.games,
        bridge=bridge,
        out_npz=args.out,
        min_elo=args.min_elo,
        max_games=args.max_games,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
