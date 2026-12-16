"""Fetch high-Elo Legion TD 2 APIv2 match replays into a resumable JSONL corpus."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from ltd2_rl.api_fetch import FetchConfig, fetch_games


def _load_api_key(key_file: str | None) -> str:
    if key_file:
        return Path(key_file).read_text(encoding="utf-8").strip()
    env_key = os.environ.get("LTD2_API_KEY", "").strip()
    if env_key:
        return env_key
    raise SystemExit("error: provide --api-key-file or set LTD2_API_KEY")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="data/high_elo_games.jsonl", help="Output .jsonl path")
    p.add_argument("--target-games", type=int, default=500)
    p.add_argument("--min-elo", type=int, default=2000)
    p.add_argument("--version-prefix", default="v26.12")
    p.add_argument("--queue-type", default="Normal")
    p.add_argument("--mode", choices=["leaderboard", "recent"], default="leaderboard")
    p.add_argument("--max-players", type=int, default=200)
    p.add_argument("--player-offset", type=int, default=0)
    p.add_argument("--pages-per-player", type=int, default=2)
    p.add_argument("--delay", type=float, default=0.35)
    p.add_argument("--api-key-file", default=None, help="Path to text file containing API key")
    args = p.parse_args()

    api_key = _load_api_key(args.api_key_file)
    cfg = FetchConfig(
        mode=args.mode,
        target_games=args.target_games,
        min_elo=args.min_elo,
        version_prefix=args.version_prefix,
        queue_type=args.queue_type,
        max_players=args.max_players,
        player_offset=args.player_offset,
        pages_per_player=args.pages_per_player,
        delay_secs=args.delay,
    )
    stats = fetch_games(api_key=api_key, cfg=cfg, out_jsonl=args.out)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
