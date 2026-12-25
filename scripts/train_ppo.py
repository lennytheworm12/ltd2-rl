"""Run resumable self-play + PFSP league masked factored PPO training in 1v1 or 2v2 mode."""

from __future__ import annotations

import argparse
import json

from ltd2_rl.ppo import PPOConfig, train_ppo


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map", required=True, help="Path to extracted legiontd2_2v2 map dir")
    p.add_argument("--mode", choices=["1v1", "2v2"], default="1v1")
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--rollout-steps", type=int, default=512)
    p.add_argument("--updates", type=int, default=100)
    p.add_argument("--max-waves", type=int, default=21)
    p.add_argument("--arch", choices=["v1", "v2"], default="v1", help="Model architecture version")
    p.add_argument("--hidden-dim", type=int, default=None)
    p.add_argument("--num-blocks", type=int, default=None)
    p.add_argument("--spatial", dest="use_spatial", action="store_true", default=True)
    p.add_argument("--no-spatial", dest="use_spatial", action="store_false")
    p.add_argument("--spatial-channels", type=int, default=None)
    p.add_argument("--spatial-blocks", type=int, default=4)
    p.add_argument("--unit-emb-dim", type=int, default=32)
    p.add_argument("--value-bins", type=int, default=None, help="1=scalar MSE (v1), 51=HL-Gauss (v2)")
    p.add_argument("--vf-coef", type=float, default=0.5, help="Critic loss weight (use 0.15-0.25 for 51-bin HL-Gauss)")
    p.add_argument("--gamma", type=float, default=0.995, help="GAE discount factor (use 0.997-0.998 for long-horizon worker ROI)")
    p.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda parameter")
    p.add_argument(
        "--wave-gae",
        dest="wave_based_gae",
        action="store_true",
        default=False,
        help="Apply GAE lambda/gamma decay only across wave transitions rather than per action click",
    )
    p.add_argument("--aux-leak-head", action="store_true", default=False)
    p.add_argument("--aux-leak-coef", type=float, default=0.0)
    p.add_argument("--no-entity-transformer", dest="use_entity_transformer", action="store_false", default=None)
    p.add_argument("--entity-dim", type=int, default=192)
    p.add_argument("--entity-layers", type=int, default=2)
    p.add_argument("--entity-heads", type=int, default=4)
    p.add_argument("--max-entities", type=int, default=96)
    p.add_argument(
        "--league-ckpt",
        action="append",
        default=[],
        help="Extra frozen sparring checkpoint(s) added to opponent league (repeatable)",
    )
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-end", type=float, default=None)
    p.add_argument(
        "--critic-warmup-updates",
        type=int,
        default=0,
        help="Freeze actor and shared trunk for the first N updates so value_head warms up cleanly",
    )
    p.add_argument(
        "--critic-warmup-lr",
        type=float,
        default=3e-4,
        help="Learning rate for value_head during critic warmup",
    )
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--ent-coef-end", type=float, default=None)
    p.add_argument("--sub-ent-weight", type=float, default=0.0, help="Sub-head entropy weight (default 0.0 to avoid multi-head bias)")
    p.add_argument(
        "--no-wave-step-weighting",
        dest="wave_step_weighting",
        action="store_false",
        default=True,
        help="Disable 1/steps_in_wave PPO sample weighting",
    )
    p.add_argument("--minibatch-size", type=int, default=256)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--self-play-prob", type=float, default=0.50)
    p.add_argument("--league-prob", type=float, default=0.30)
    p.add_argument("--heuristic-prob", type=float, default=0.20)
    p.add_argument("--gold-prob", type=float, default=0.0)
    p.add_argument("--platinum-prob", type=float, default=0.0)
    p.add_argument(
        "--dynamic-opponents",
        action="store_true",
        default=False,
        help="Dynamically adapt GoldBot/PlatinumBot/league/self-play mix via rolling EMA PFSP",
    )
    p.add_argument(
        "--no-gold",
        dest="dynamic_include_gold",
        action="store_false",
        default=True,
        help="With --dynamic-opponents, retire GoldBot (0%) and leave PlatinumBot ungated",
    )
    p.add_argument("--init", default=None, help="Optional initial BC/PPO checkpoint (.pt)")
    p.add_argument("--bc-kl", type=float, default=0.0, help="Initial KL penalty toward --init")
    p.add_argument("--bc-kl-end", type=float, default=0.0, help="Target KL penalty after decay")
    p.add_argument(
        "--bc-kl-decay-updates",
        type=int,
        default=None,
        help="Linearly anneal --bc-kl down to --bc-kl-end by this update",
    )
    p.add_argument(
        "--bc-kl-sub-weight",
        type=float,
        default=1.0,
        help="Weight of sub-head k3 KL (build_fighter, build_cell, upgrade, merc, etc.) inside --bc-kl",
    )
    p.add_argument(
        "--drop-truncated",
        action="store_true",
        default=False,
        help="Train only on completed episodes with exact terminal outcomes (drops truncated rollout tails)",
    )
    p.add_argument(
        "--carry-truncated",
        action="store_true",
        default=False,
        help="Carry incomplete episode traces across updates instead of dropping them (eliminates long-game survivorship bias)",
    )
    p.add_argument(
        "--max-carry-updates",
        type=int,
        default=2,
        help="Max updates an incomplete episode trace may be carried before eviction (default 2)",
    )
    p.add_argument(
        "--no-pin-memory",
        dest="pin_memory",
        action="store_false",
        default=True,
        help="Disable double-buffered pinned-memory CUDA minibatch prefetching",
    )
    p.add_argument(
        "--league-diversity-weight",
        type=float,
        default=0.0,
        help="Behavioral uniqueness protection weight during league snapshot pruning (e.g. 0.35)",
    )
    p.add_argument("--temp-start", type=float, default=1.0)
    p.add_argument("--temp-end", type=float, default=1.0)
    p.add_argument(
        "--no-peer-only-value",
        dest="peer_only_value_loss",
        action="store_false",
        default=True,
    )
    p.add_argument(
        "--no-eval-vs-init",
        dest="eval_vs_init",
        action="store_false",
        default=True,
    )
    p.add_argument(
        "--no-eval-vs-platinum",
        dest="eval_vs_platinum",
        action="store_false",
        default=True,
    )
    p.add_argument("--out", default=None, help="Optional final PPO checkpoint (.pt)")
    p.add_argument("--run-dir", default=None, help="Directory for metrics.jsonl, league.json, best/latest checkpoints")
    p.add_argument("--resume", action="store_true", help="Resume from <run-dir>/checkpoints/latest.pt")
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--eval-games", type=int, default=16)
    p.add_argument("--snapshot-every", type=int, default=25)
    p.add_argument("--save-latest-every", type=int, default=5, help="Save checkpoints/latest.pt every N updates")
    p.add_argument("--max-snapshots", type=int, default=12)
    p.add_argument("--active-league-k", type=int, default=1, help="Number of active PFSP league snapshots per update")
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=None, help="Cap Rust simulation worker threads")
    p.add_argument("--amp", dest="use_amp", action="store_true", default=False)
    p.add_argument(
        "--async-rollout",
        action="store_true",
        default=False,
        help="Use PyAsyncVecEnv ready-batch stepping to overlap Rust combat sim with GPU inference",
    )
    p.add_argument("--async-min-batch", type=int, default=0, help="Min ready envs per async inference batch (0=auto)")
    p.add_argument("--async-max-batch", type=int, default=0, help="Max ready envs per async inference batch (0=auto)")
    p.add_argument(
        "--half-tile",
        action="store_true",
        default=False,
        help="Enable v3 half-tile 27x17 (459-cell) offset placement grid",
    )
    p.add_argument(
        "--exploiter-target",
        default=None,
        help="AlphaStar-style Main Exploiter mode: train primarily against this frozen champion checkpoint (.pt)",
    )
    p.add_argument(
        "--exploiter-self-play-prob",
        type=float,
        default=0.15,
        help="Fraction of Exploiter envs using self-play alongside --exploiter-target (default 0.15)",
    )
    p.add_argument(
        "--gm-placement-prior",
        default=None,
        help="Optional GM placement heatmap prior (.npz) for decaying KL guidance on build_cell_head",
    )
    p.add_argument("--gm-placement-kl", type=float, default=0.0, help="Initial GM build_cell KL weight")
    p.add_argument("--gm-placement-kl-end", type=float, default=0.0, help="Final GM build_cell KL weight")
    p.add_argument(
        "--gm-placement-kl-decay-updates",
        type=int,
        default=None,
        help="Linearly anneal --gm-placement-kl down to --gm-placement-kl-end over N updates",
    )
    p.add_argument(
        "--gm-merc-prior",
        default=None,
        help="Optional GM mercenary prior (.npz) for decaying KL guidance on merc_head",
    )
    p.add_argument("--gm-merc-kl", type=float, default=0.0, help="Initial GM merc_head KL weight")
    p.add_argument("--gm-merc-kl-end", type=float, default=0.0, help="Final GM merc_head KL weight")
    p.add_argument(
        "--gm-merc-kl-decay-updates",
        type=int,
        default=None,
        help="Linearly anneal --gm-merc-kl down to --gm-merc-kl-end over N updates",
    )
    p.add_argument(
        "--pre-income-ms",
        type=int,
        default=0,
        help="Enable PreIncome checkpoint N ms before PayIncome (recommended: 100 for v3)",
    )
    p.add_argument(
        "--pool-combat-mercs",
        action="store_true",
        help="Mask HireMerc during active mid-wave Combat ticks so wave mythium pools into PreIncome/BuildPreSpawn",
    )
    p.add_argument(
        "--reset-merc-head",
        action="store_true",
        help="Re-initialize merc_head orthogonally at start of run (ideal for Exploiters escaping Snail/Brute bias)",
    )
    args = p.parse_args()

    is_v2 = args.arch == "v2"
    hidden_dim = args.hidden_dim if args.hidden_dim is not None else (640 if is_v2 else 256)
    num_blocks = args.num_blocks if args.num_blocks is not None else (5 if is_v2 else 2)
    spatial_channels = (
        args.spatial_channels if args.spatial_channels is not None else (112 if is_v2 else 48)
    )
    value_bins = args.value_bins if args.value_bins is not None else (51 if is_v2 else 1)

    cfg = PPOConfig(
        map_dir=args.map,
        mode=args.mode,
        num_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
        total_updates=args.updates,
        minibatch_size=args.minibatch_size,
        ppo_epochs=args.ppo_epochs,
        ent_coef=args.ent_coef,
        ent_coef_end=args.ent_coef_end,
        sub_ent_weight=args.sub_ent_weight,
        wave_step_weighting=args.wave_step_weighting,
        vf_coef=args.vf_coef,
        critic_warmup_updates=args.critic_warmup_updates,
        critic_warmup_lr=args.critic_warmup_lr,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        wave_based_gae=args.wave_based_gae,
        max_waves=args.max_waves,
        hidden_dim=hidden_dim,
        num_blocks=num_blocks,
        use_spatial=args.use_spatial,
        spatial_channels=spatial_channels,
        arch_version=args.arch,
        unit_emb_dim=args.unit_emb_dim,
        spatial_blocks=args.spatial_blocks,
        value_bins=value_bins,
        aux_leak_head=args.aux_leak_head,
        aux_leak_coef=args.aux_leak_coef,
        use_entity_transformer=args.use_entity_transformer,
        entity_dim=args.entity_dim,
        entity_layers=args.entity_layers,
        entity_heads=args.entity_heads,
        max_entities=args.max_entities,
        league_ckpts=tuple(args.league_ckpt),
        lr=args.lr,
        lr_end=args.lr_end,
        self_play_prob=args.self_play_prob,
        league_prob=args.league_prob,
        heuristic_prob=args.heuristic_prob,
        gold_prob=args.gold_prob,
        platinum_prob=args.platinum_prob,
        dynamic_opponents=args.dynamic_opponents,
        dynamic_include_gold=args.dynamic_include_gold,
        bc_kl_coef=args.bc_kl,
        bc_kl_end=args.bc_kl_end,
        bc_kl_decay_updates=args.bc_kl_decay_updates,
        bc_kl_sub_weight=args.bc_kl_sub_weight,
        drop_truncated=args.drop_truncated,
        carry_truncated=args.carry_truncated,
        max_carry_updates=args.max_carry_updates,
        pin_memory=args.pin_memory,
        league_diversity_weight=args.league_diversity_weight,
        temp_start=args.temp_start,
        temp_end=args.temp_end,
        peer_only_value_loss=args.peer_only_value_loss,
        eval_vs_init=args.eval_vs_init,
        eval_vs_platinum=args.eval_vs_platinum,
        init_ckpt=args.init,
        out_ckpt=args.out,
        run_dir=args.run_dir,
        resume=args.resume,
        eval_every=args.eval_every,
        eval_games=args.eval_games,
        snapshot_every=args.snapshot_every,
        save_latest_every=args.save_latest_every,
        max_snapshots=args.max_snapshots,
        active_league_k=args.active_league_k,
        log_every=args.log_every,
        device=args.device,
        use_amp=args.use_amp,
        num_threads=args.threads,
        async_rollout=args.async_rollout,
        async_min_batch=args.async_min_batch,
        async_max_batch=args.async_max_batch,
        half_tile=args.half_tile,
        exploiter_target_ckpt=args.exploiter_target,
        exploiter_self_play_prob=args.exploiter_self_play_prob,
        gm_placement_prior=args.gm_placement_prior,
        gm_placement_kl=args.gm_placement_kl,
        gm_placement_kl_end=args.gm_placement_kl_end,
        gm_placement_kl_decay_updates=args.gm_placement_kl_decay_updates,
        gm_merc_prior=args.gm_merc_prior,
        gm_merc_kl=args.gm_merc_kl,
        gm_merc_kl_end=args.gm_merc_kl_end,
        gm_merc_kl_decay_updates=args.gm_merc_kl_decay_updates,
        pre_income_ms=args.pre_income_ms,
        pool_combat_mercs=args.pool_combat_mercs,
        reset_merc_head=args.reset_merc_head,
    )
    _model, hist = train_ppo(cfg)
    print(json.dumps({"updates_recorded": len(hist), "last": hist[-1] if hist else None}, indent=2))


if __name__ == "__main__":
    main()
