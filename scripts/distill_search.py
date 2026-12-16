"""Run lookahead search distillation over forkable Rust snapshots to jump across local minima."""

from __future__ import annotations

import argparse
import json

from ltd2_rl.search_distill import SearchDistillConfig, run_search_distillation


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map", required=True, help="Path to extracted legiontd2_2v2 map dir")
    p.add_argument("--init", required=True, help="Input policy checkpoint (.pt)")
    p.add_argument("--out", default=None, help="Output distilled checkpoint (.pt)")
    p.add_argument("--mode", choices=["1v1", "2v2"], default="1v1")
    p.add_argument("--opponent-ckpt", default=None, help="Optional opponent checkpoint for search rollouts")
    p.add_argument("--roots", type=int, default=64)
    p.add_argument("--roots-per-batch", type=int, default=16)
    p.add_argument("--branches", type=int, default=8)
    p.add_argument("--lookahead-waves", type=int, default=2)
    p.add_argument("--min-wave", type=int, default=1)
    p.add_argument("--max-wave", type=int, default=18)
    p.add_argument("--max-waves", type=int, default=21)
    p.add_argument("--search-temp", type=float, default=1.35)
    p.add_argument("--opp-temp", type=float, default=1.0)
    p.add_argument("--min-margin", type=float, default=0.02)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--value-coef", type=float, default=0.25)
    p.add_argument("--anchor-kl", type=float, default=0.02)
    p.add_argument("--eval-games", type=int, default=16)
    p.add_argument("--seed", type=int, default=2000)
    p.add_argument("--threads", type=int, default=None, help="Cap Rust worker threads")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    cfg = SearchDistillConfig(
        map_dir=args.map,
        init_ckpt=args.init,
        out_ckpt=args.out,
        mode=args.mode,
        opponent_ckpt=args.opponent_ckpt,
        num_roots=args.roots,
        roots_per_batch=args.roots_per_batch,
        num_branches=args.branches,
        lookahead_waves=args.lookahead_waves,
        min_wave=args.min_wave,
        max_wave=args.max_wave,
        max_waves=args.max_waves,
        search_temp=args.search_temp,
        opp_temp=args.opp_temp,
        min_margin=args.min_margin,
        distill_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        value_coef=args.value_coef,
        anchor_kl_coef=args.anchor_kl,
        eval_games=args.eval_games,
        base_seed=args.seed,
        device=args.device,
        num_threads=args.threads,
    )
    _, summary = run_search_distillation(cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
