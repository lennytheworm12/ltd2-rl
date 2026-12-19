"""Run lookahead search distillation over forkable Rust snapshots (online or two-stage PC-CPU/Colab-GPU sharded)."""

from __future__ import annotations

import argparse
import json

from ltd2_rl.search_distill import (
    SearchDistillConfig,
    generate_search_shards,
    run_search_distillation,
    train_from_shards,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map", required=True, help="Path to extracted legiontd2_2v2 map dir")
    p.add_argument("--init", required=True, help="Teacher/initial policy checkpoint (.pt)")
    p.add_argument("--out", default=None, help="Output distilled checkpoint (.pt)")
    p.add_argument("--mode", choices=["1v1", "2v2"], default="1v1")
    p.add_argument("--opponent-ckpt", default=None, help="Optional opponent checkpoint for search rollouts")
    p.add_argument("--opponent-platinum", action="store_true", default=False, help="Search against Rust PlatinumBot")
    p.add_argument("--student-ckpt", default=None, help="Optional student checkpoint to warm-start instead of --init")
    p.add_argument("--student-arch", choices=["v1", "v2"], default=None, help="Train a fresh student architecture from teacher search")
    p.add_argument("--student-hidden-dim", type=int, default=640)
    p.add_argument("--student-num-blocks", type=int, default=5)
    p.add_argument("--student-spatial-channels", type=int, default=112)
    p.add_argument("--student-spatial-blocks", type=int, default=4)
    p.add_argument("--student-unit-emb-dim", type=int, default=32)
    p.add_argument("--student-value-bins", type=int, default=51)
    p.add_argument("--student-aux-leak-head", action="store_true", default=False)
    p.add_argument(
        "--no-student-entity-transformer",
        dest="student_use_entity_transformer",
        action="store_false",
        default=True,
    )
    p.add_argument("--student-entity-dim", type=int, default=192)
    p.add_argument("--student-entity-layers", type=int, default=2)
    p.add_argument("--student-entity-heads", type=int, default=4)
    p.add_argument("--student-max-entities", type=int, default=96)
    p.add_argument("--generate-shards", default=None, help="Stage 1 (PC CPU): write lookahead targets to shard_*.npz dir and exit")
    p.add_argument("--roots-per-shard", type=int, default=256)
    p.add_argument("--train-shards", default=None, help="Stage 2 (Colab/local GPU): train student from existing shard_*.npz dir")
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
    p.add_argument("--eval-vs-platinum", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=2000)
    p.add_argument("--threads", type=int, default=None, help="Cap Rust worker threads")
    p.add_argument("--device", default="auto")
    p.add_argument("--amp", dest="use_amp", action="store_true", default=False)
    args = p.parse_args()

    cfg = SearchDistillConfig(
        map_dir=args.map,
        init_ckpt=args.init,
        out_ckpt=args.out,
        mode=args.mode,
        opponent_ckpt=args.opponent_ckpt,
        opponent_platinum=args.opponent_platinum,
        student_ckpt=args.student_ckpt,
        student_arch=args.student_arch,
        student_hidden_dim=args.student_hidden_dim,
        student_num_blocks=args.student_num_blocks,
        student_spatial_channels=args.student_spatial_channels,
        student_spatial_blocks=args.student_spatial_blocks,
        student_unit_emb_dim=args.student_unit_emb_dim,
        student_value_bins=args.student_value_bins,
        student_aux_leak_head=args.student_aux_leak_head,
        student_use_entity_transformer=args.student_use_entity_transformer,
        student_entity_dim=args.student_entity_dim,
        student_entity_layers=args.student_entity_layers,
        student_entity_heads=args.student_entity_heads,
        student_max_entities=args.student_max_entities,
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
        eval_vs_platinum=args.eval_vs_platinum,
        base_seed=args.seed,
        device=args.device,
        use_amp=args.use_amp,
        num_threads=args.threads,
    )
    if args.generate_shards:
        summary = generate_search_shards(cfg, args.generate_shards, roots_per_shard=args.roots_per_shard)
    elif args.train_shards:
        _, summary = train_from_shards(cfg, args.train_shards)
    else:
        _, summary = run_search_distillation(cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
