"""Soft temperature-scaled warm-start distillation from a v1 teacher into a fresh v2 model.

Stops early once student entropy drops to `--min-entropy` (default 1.0) so the v2 architecture
gains macro economy/wave intuition without locking into v1's blurry placement habits.
"""

from __future__ import annotations

import argparse
import json

from ltd2_rl.search_distill import SoftDistillConfig, run_soft_distillation


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map", required=True, help="Path to extracted legiontd2_2v2 map dir")
    p.add_argument(
        "--teacher",
        required=True,
        help="Frozen teacher checkpoint (.pt), or 'platinum' for native PlatinumBot soft warm-start",
    )
    p.add_argument("--init", default=None, help="Optional initial student checkpoint (.pt) to continue distilling")
    p.add_argument("--out", required=True, help="Output warm-started v2 checkpoint (.pt)")
    p.add_argument("--mode", choices=["1v1", "2v2"], default="2v2")
    p.add_argument("--num-envs", type=int, default=32)
    p.add_argument("--rollout-steps", type=int, default=256)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--platinum-prob", type=float, default=0.35)
    p.add_argument("--temp", type=float, default=1.75, help="Teacher distillation temperature (recommended 1.5-2.0)")
    p.add_argument("--label-smoothing", type=float, default=0.10, help="Masked action-type label smoothing for --teacher platinum")
    p.add_argument("--min-entropy", type=float, default=1.0, help="Stop early once student entropy drops to this floor")
    p.add_argument("--epochs-per-round", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-end", type=float, default=None, help="Optional cosine decay target LR")
    p.add_argument("--dagger-prob", type=float, default=0.0, help="Fraction of envs where student drives 1 side under PlatinumBot labels")
    p.add_argument("--eval-every", type=int, default=0, help="Evaluate vs PlatinumBot every N rounds (saves best to --out)")
    p.add_argument("--eval-games", type=int, default=16)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--sub-nll-coef", type=float, default=0.5)
    p.add_argument("--arch", choices=["v1", "v2"], default="v2")
    p.add_argument("--hidden-dim", type=int, default=640)
    p.add_argument("--num-blocks", type=int, default=5)
    p.add_argument("--spatial-channels", type=int, default=112)
    p.add_argument("--spatial-blocks", type=int, default=4)
    p.add_argument("--unit-emb-dim", type=int, default=32)
    p.add_argument("--value-bins", type=int, default=51)
    p.add_argument("--aux-leak-head", action="store_true", default=False)
    p.add_argument("--no-entity-transformer", dest="use_entity_transformer", action="store_false", default=True)
    p.add_argument("--entity-dim", type=int, default=192)
    p.add_argument("--entity-layers", type=int, default=2)
    p.add_argument("--entity-heads", type=int, default=4)
    p.add_argument("--max-entities", type=int, default=96)
    p.add_argument("--max-waves", type=int, default=21)
    p.add_argument("--seed", type=int, default=3000)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--device", default="auto")
    p.add_argument("--amp", dest="use_amp", action="store_true", default=False)
    args = p.parse_args()

    cfg = SoftDistillConfig(
        map_dir=args.map,
        teacher_ckpt=args.teacher,
        init_ckpt=args.init,
        out_ckpt=args.out,
        mode=args.mode,
        num_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
        rounds=args.rounds,
        platinum_prob=args.platinum_prob,
        teacher_temp=args.temp,
        label_smoothing=args.label_smoothing,
        min_entropy=args.min_entropy,
        epochs_per_round=args.epochs_per_round,
        batch_size=args.batch_size,
        lr=args.lr,
        lr_end=args.lr_end,
        dagger_prob=args.dagger_prob,
        eval_every=args.eval_every,
        eval_games=args.eval_games,
        value_coef=args.value_coef,
        sub_nll_coef=args.sub_nll_coef,
        student_arch=args.arch,
        hidden_dim=args.hidden_dim,
        num_blocks=args.num_blocks,
        spatial_channels=args.spatial_channels,
        spatial_blocks=args.spatial_blocks,
        unit_emb_dim=args.unit_emb_dim,
        value_bins=args.value_bins,
        aux_leak_head=args.aux_leak_head,
        use_entity_transformer=args.use_entity_transformer,
        entity_dim=args.entity_dim,
        entity_layers=args.entity_layers,
        entity_heads=args.entity_heads,
        max_entities=args.max_entities,
        max_waves=args.max_waves,
        base_seed=args.seed,
        device=args.device,
        use_amp=args.use_amp,
        num_threads=args.threads,
    )
    _, summary = run_soft_distillation(cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
