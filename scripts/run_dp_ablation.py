#!/usr/bin/env python3
"""Phase 1 Controlled Deliberate Practice Ablation (Arms A, B, C, E) from u=300.

Compares four compute-matched training distributions from identical `snap_upd_00300.pt` weights,
identical opponent mix (50% self-play/league, 25% Platinum, 25% Diamond), identical pure
terminal win/loss reward, and identical `--carry-truncated --wave-gae` PPO optimizer:
  - Arm A (`control`):             100% Wave-1 fresh starts
  - Arm B (`random_resets`):       100% resets to uniformly sampled Wave 2–14 snapshots
  - Arm C (`deliberate_practice`): 100% resets to mined Wave 6–12 weakness drill snapshots
  - Arm E (`mixed_50_50`):          50% Wave 6–12 weakness drills + 50% Wave-1 fresh starts

Measures H1 (Exposure on held-out Wave 6–12 drills) and H2 (Transfer on fresh Wave-1 games vs
u=300, Platinum, Diamond, Expert + Wave 1–5 opening regression + W10/W15 workers + merc diversity)
with full compute accounting (including snapshot mining steps and wall-clock GPU-hours).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from ltd2_rl.deliberate_practice import (
    DrillBank,
    evaluate_on_drill_bank,
    mine_drill_banks,
)
from ltd2_rl.eval_suite import (
    evaluate_tier_with_fingerprint,
    wilson_ci,
)
from ltd2_rl.model import Ltd2ActorCritic, load_checkpoint
from ltd2_rl.ppo import PPOConfig, evaluate_vs_model, train_ppo


@dataclass(frozen=True)
class ArmSpec:
    arm_id: str
    label: str
    bank_kind: str  # "none", "random", "weakness"
    reset_prob: float


ARMS: tuple[ArmSpec, ...] = (
    ArmSpec("A_control", "Arm A — Control (Wave-1)", "none", 0.0),
    ArmSpec("B_random_resets", "Arm B — Random Resets (W2–14)", "random", 1.0),
    ArmSpec("C_deliberate_practice", "Arm C — Deliberate Practice (W6–12)", "weakness", 1.0),
    ArmSpec("E_mixed_50_50", "Arm E — Mixed 50/50 (Drills + W1)", "weakness", 0.50),
)


def _eval_vs_anchor(
    model: Ltd2ActorCritic,
    anchor: Ltd2ActorCritic,
    map_dir: str,
    games: int,
    seed: int,
    device: str,
    threads: int,
) -> dict[str, Any]:
    res = evaluate_vs_model(
        model,
        anchor,
        map_dir,
        mode="2v2",
        games=games,
        device=device,
        base_seed=seed,
        deterministic=True,
        use_amp=(device != "cpu"),
        num_threads=threads,
    )
    score_sum = res["wins"] + 0.5 * res["draws"]
    lo, hi = wilson_ci(score_sum, games)
    return {
        "games": games,
        "wins": res["wins"],
        "losses": res["losses"],
        "draws": res["draws"],
        "score_rate": float(score_sum / max(1, games)),
        "wilson_95_ci": [lo, hi],
    }


def _eval_checkpoint_curve(
    ckpt_path: Path,
    anchor: Ltd2ActorCritic,
    held_out_drills: DrillBank,
    map_dir: str,
    *,
    curve_games: int,
    device: str,
    threads: int,
    seed: int,
) -> dict[str, Any]:
    model, extra = load_checkpoint(ckpt_path, device="cpu")
    model.eval()
    drill_res = evaluate_on_drill_bank(
        model, anchor, held_out_drills, map_dir=map_dir, device=device, num_threads=threads
    )
    diam_res = evaluate_tier_with_fingerprint(
        model,
        map_dir,
        tier="diamond",
        mode="2v2",
        games=curve_games,
        base_seed=seed,
        device=device,
        use_amp=(device != "cpu"),
        num_threads=threads,
    )
    anc_res = _eval_vs_anchor(
        model, anchor, map_dir, games=curve_games, seed=seed + 1000, device=device, threads=threads
    )
    return {
        "ckpt": ckpt_path.name,
        "update": int(extra.get("update", 0)),
        "total_env_steps": int(extra.get("total_env_steps", 0)),
        "drills": drill_res,
        "diamond_w1": diam_res,
        "vs_u300_w1": anc_res,
    }


def _eval_checkpoint_final(
    ckpt_path: Path,
    anchor: Ltd2ActorCritic,
    held_out_drills: DrillBank,
    map_dir: str,
    *,
    final_games: int,
    device: str,
    threads: int,
    seed: int,
) -> dict[str, Any]:
    model, extra = load_checkpoint(ckpt_path, device="cpu")
    model.eval()
    drill_res = evaluate_on_drill_bank(
        model, anchor, held_out_drills, map_dir=map_dir, device=device, num_threads=threads
    )
    tiers: dict[str, Any] = {}
    for idx_t, tier in enumerate(("platinum", "diamond", "expert")):
        tiers[tier] = evaluate_tier_with_fingerprint(
            model,
            map_dir,
            tier=tier,
            mode="2v2",
            games=final_games,
            base_seed=seed + idx_t * 2000,
            device=device,
            use_amp=(device != "cpu"),
            num_threads=threads,
        )
    anc_res = _eval_vs_anchor(
        model, anchor, map_dir, games=final_games, seed=seed + 8000, device=device, threads=threads
    )
    return {
        "ckpt": ckpt_path.name,
        "update": int(extra.get("update", 0)),
        "total_env_steps": int(extra.get("total_env_steps", 0)),
        "drills": drill_res,
        "tiers": tiers,
        "vs_u300_w1": anc_res,
    }


def render_report(summary: dict[str, Any]) -> str:
    lines = [
        "# Phase 1 Deliberate Practice Ablation (`u=300` Baseline)",
        "",
        f"**Init Checkpoint:** `{summary['init_ckpt']}` · **Budget/Arm:** `{summary['steps_per_arm']:,}` env steps (`{summary['updates_per_arm']}` updates) · **Opponent Mix:** `50% Self-Play/League · 25% Platinum · 25% Diamond`",
        "",
        "## 1. Snapshot Drill Banks (Mining Compute Accounted)",
        "",
        "| Bank | Size | Mining Steps | Mining Secs | Mean Wave | Mean Wkrs | Mean Critic Surprise | Opponents |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for b in summary.get("banks", {}).values():
        opps = ", ".join(f"{k}:{v}" for k, v in b["by_opponent"].items())
        lines.append(
            f"| `{b['name']}` | {b['size']} | {b['mining_env_steps']:,} | {b['mining_secs']:.1f}s | "
            f"{b['mean_wave']:.1f} | {b['mean_workers']:.1f} | {b['mean_critic_surprise']:.2f} | {opps} |"
        )

    lines.extend(
        [
            "",
            "## 2. Final Held-Out Evaluation (H1 Drills + H2 Full Wave-1 Transfer)",
            "",
            "| Arm | Total Steps (+Mining) | Train GPU-min | **H1 Drills** `[95% CI]` | **vs `u=300` W1** | **Platinum W1** | **Diamond W1** | **Expert W1** | Diam W5 / W10 / W15 | Drill Power-Merc % |",
            "| :--- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    def _row(label: str, total_steps: int, gpu_min: float, ev: dict[str, Any]) -> str:
        dr = ev["drills"]
        dci = dr["wilson_95_ci"]
        pl = ev["tiers"]["platinum"]
        di = ev["tiers"]["diamond"]
        ex = ev["tiers"]["expert"]
        anc = ev["vs_u300_w1"]
        fp = di["fingerprint"]
        w5 = fp.get("w5_workers", float("nan"))
        w10 = fp.get("w10_workers", float("nan"))
        w15 = fp.get("w15_workers", float("nan"))
        return (
            f"| `{label}` | {total_steps:,} | {gpu_min:.1f}m | "
            f"**{100*dr['score_rate']:.1f}%** `[{100*dci[0]:.0f}–{100*dci[1]:.0f}%]` | "
            f"**{100*anc['score_rate']:.1f}%** | {100*pl['score_rate']:.1f}% | "
            f"**{100*di['score_rate']:.1f}%** | {100*ex['score_rate']:.1f}% | "
            f"{w5:.1f} / {w10:.1f} / {w15:.1f} | {100*dr['power_merc_frac']:.1f}% |"
        )

    if "baseline_u300" in summary:
        lines.append(_row("u=300 (anchor)", 0, 0.0, summary["baseline_u300"]))
    for arm_id, data in summary.get("arms", {}).items():
        if "final_eval" in data:
            lines.append(
                _row(
                    arm_id,
                    int(data.get("total_accounted_steps", 0)),
                    float(data.get("train_secs", 0.0)) / 60.0,
                    data["final_eval"],
                )
            )

    lines.extend(["", "## 3. Learning Curves (H1 Drills & H2 Diamond/u=300 Over Compute Budget)", ""])
    lines.append("| Arm | Update | Env Steps | H1 Drills | Diamond W1 | vs `u=300` W1 | Diam W10 Wkrs | Drill Power-Merc % |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm_id, data in summary.get("arms", {}).items():
        for pt in data.get("curve", []):
            di_fp = pt["diamond_w1"]["fingerprint"]
            lines.append(
                f"| `{arm_id}` | {pt['update']} | {pt['total_env_steps']:,} | "
                f"{100*pt['drills']['score_rate']:.1f}% | "
                f"{100*pt['diamond_w1']['score_rate']:.1f}% | "
                f"{100*pt['vs_u300_w1']['score_rate']:.1f}% | "
                f"{di_fp.get('w10_workers', float('nan')):.1f} | "
                f"{100*pt['drills']['power_merc_frac']:.1f}% |"
            )

    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map", required=True)
    p.add_argument("--init-ckpt", required=True)
    p.add_argument("--out-dir", default="runs/dp_phase1_u300")
    p.add_argument("--arms", default="A_control,B_random_resets,C_deliberate_practice,E_mixed_50_50")
    p.add_argument("--num-envs", type=int, default=128)
    p.add_argument("--rollout-steps", type=int, default=1024)
    p.add_argument("--updates-per-arm", type=int, default=24, help="24 * 128 * 1024 = 3.15M steps/arm")
    p.add_argument("--eval-every-updates", type=int, default=6)
    p.add_argument("--curve-games", type=int, default=32)
    p.add_argument("--final-games", type=int, default=64)
    p.add_argument("--train-bank-size", type=int, default=960)
    p.add_argument("--eval-bank-size", type=int, default=64)
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=10)
    p.add_argument("--seed", type=int, default=100000)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    report_path = out_dir / "report.md"

    wanted = [x.strip() for x in args.arms.split(",") if x.strip()]
    arm_map = {a.arm_id: a for a in ARMS}
    for w in wanted:
        if w not in arm_map:
            raise SystemExit(f"Unknown arm '{w}'. Choose from: {', '.join(arm_map)}")

    steps_per_arm = args.num_envs * args.rollout_steps * args.updates_per_arm
    anchor_model, _ = load_checkpoint(args.init_ckpt, device="cpu")
    anchor_model.eval()

    summary: dict[str, Any]
    if args.resume and summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary = {
            "init_ckpt": Path(args.init_ckpt).name,
            "num_envs": args.num_envs,
            "rollout_steps": args.rollout_steps,
            "updates_per_arm": args.updates_per_arm,
            "steps_per_arm": steps_per_arm,
            "banks": {},
            "arms": {},
        }

    # 1. Mine drill banks (strictly matching 50% selfplay / 25% platinum / 25% diamond).
    print("=== Step 1: Mining Balanced Snapshot Drill Banks from u=300 ===")
    t_q = {
        "selfplay": args.train_bank_size // 2,
        "platinum": args.train_bank_size // 4,
        "diamond": args.train_bank_size - (args.train_bank_size // 2) - (args.train_bank_size // 4),
    }
    e_q = {
        "selfplay": args.eval_bank_size // 4,
        "platinum": args.eval_bank_size // 4,
        "diamond": args.eval_bank_size - 2 * (args.eval_bank_size // 4),
    }
    random_bank, weakness_bank, held_out_drills = mine_drill_banks(
        anchor_model,
        map_dir=args.map,
        train_bank_quotas=t_q,
        eval_bank_quotas=e_q,
        seed_train=args.seed + 10000,
        seed_eval=args.seed + 90000,
        device=args.device,
        num_threads=args.threads,
    )
    for b in (random_bank, weakness_bank, held_out_drills):
        bs = b.summary_dict()
        summary["banks"][b.name] = bs
        print(
            f"  {b.name:<25} | size={bs['size']:4d} | meanW={bs['mean_wave']:4.1f} | "
            f"opps={bs['by_opponent']} | cats={bs['by_category']} | "
            f"mined {bs['mining_env_steps']:,} steps in {bs['mining_secs']:.1f}s"
        )

    # 2. Evaluate baseline u=300 anchor once.
    if "baseline_u300" not in summary:
        print("\n=== Step 2: Evaluating Baseline u=300 Anchor ===")
        t0 = time.perf_counter()
        summary["baseline_u300"] = _eval_checkpoint_final(
            Path(args.init_ckpt),
            anchor_model,
            held_out_drills,
            args.map,
            final_games=args.final_games,
            device=args.device,
            threads=args.threads,
            seed=args.seed + 200000,
        )
        dr = summary["baseline_u300"]["drills"]["score_rate"]
        di = summary["baseline_u300"]["tiers"]["diamond"]["score_rate"]
        pl = summary["baseline_u300"]["tiers"]["platinum"]["score_rate"]
        ex = summary["baseline_u300"]["tiers"]["expert"]["score_rate"]
        print(
            f"  u=300 baseline | H1 Drills={100*dr:.1f}% | Plat={100*pl:.1f}% | "
            f"Diam={100*di:.1f}% | Exp={100*ex:.1f}% | {time.perf_counter()-t0:.1f}s"
        )
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        report_path.write_text(render_report(summary), encoding="utf-8")

    # 3. Run each experimental arm sequentially under identical compute & opponent distribution.
    for arm_idx, arm_id in enumerate(wanted):
        spec = arm_map[arm_id]
        if args.resume and arm_id in summary["arms"] and "final_eval" in summary["arms"][arm_id]:
            print(f"\n=== Skipping completed {spec.label} (--resume) ===")
            continue

        print(f"\n=== Running {spec.label} ({steps_per_arm:,} steps) ===")
        arm_dir = out_dir / arm_id
        snap_bank = (
            random_bank
            if spec.bank_kind == "random"
            else (weakness_bank if spec.bank_kind == "weakness" else None)
        )
        mining_steps = snap_bank.mining_env_steps if snap_bank is not None else 0
        mining_secs = snap_bank.mining_secs if snap_bank is not None else 0.0

        cfg = PPOConfig(
            map_dir=args.map,
            mode="2v2",
            num_envs=args.num_envs,
            rollout_steps=args.rollout_steps,
            total_updates=args.updates_per_arm,
            minibatch_size=512,
            ppo_epochs=2,
            gamma=1.0,
            gae_lambda=0.95,
            wave_based_gae=True,
            ent_coef=0.0004,
            ent_coef_end=0.0001,
            sub_ent_weight=0.0,
            wave_step_weighting=False,
            vf_coef=0.2,
            bc_kl_coef=0.0,
            bc_kl_end=0.0,
            drop_truncated=True,
            carry_truncated=True,
            max_carry_updates=2,
            pin_memory=True,
            league_diversity_weight=0.35,
            temp_start=0.90,
            temp_end=0.85,
            peer_only_value_loss=False,
            eval_vs_init=False,
            eval_vs_platinum=False,
            lr=1.5e-5,
            lr_end=5e-6,
            # Exact 50% self-play/league, 25% Platinum, 25% Diamond (diamond_prob=0.25 takes 25% of envs;
            # on the remaining 75%: 1/3 Platinum = 25% total, 2/3 Self-play+League = 50% total!).
            diamond_prob=0.25,
            platinum_prob=1.0 / 3.0,
            self_play_prob=7.0 / 15.0,
            league_prob=3.0 / 15.0,
            heuristic_prob=0.0,
            gold_prob=0.0,
            dynamic_opponents=False,
            league_ckpts=(str(args.init_ckpt),),
            active_league_k=3,
            aux_leak_head=True,
            aux_leak_coef=0.1,
            init_ckpt=str(args.init_ckpt),
            run_dir=str(arm_dir),
            resume=args.resume and (arm_dir / "checkpoints" / "latest.pt").exists(),
            eval_every=0,
            snapshot_every=args.eval_every_updates,
            save_latest_every=args.eval_every_updates,
            log_every=2,
            base_seed=args.seed + 300000 + arm_idx * 10000,
            device=args.device,
            use_amp=(args.device != "cpu"),
            num_threads=args.threads,
            async_rollout=True,
            async_min_batch=max(16, args.num_envs // 2),
            async_max_batch=max(32, (args.num_envs * 3) // 4),
            reset_snapshots=snap_bank.snapshots if snap_bank is not None else None,
            reset_snapshot_meta=snap_bank.env_match_list() if snap_bank is not None else None,
            snapshot_reset_prob=spec.reset_prob,
        )

        t_train = time.perf_counter()
        _trained_model, hist = train_ppo(cfg)
        train_secs = time.perf_counter() - t_train

        ckpt_dir = arm_dir / "checkpoints"
        curve_ckpts = sorted(ckpt_dir.glob("snap_upd_*.pt"))
        print(f"  Training done in {train_secs/60.0:.1f}m. Evaluating {len(curve_ckpts)} learning-curve checkpoints...")
        curve_pts = []
        for cp in curve_ckpts:
            pt = _eval_checkpoint_curve(
                cp,
                anchor_model,
                held_out_drills,
                args.map,
                curve_games=args.curve_games,
                device=args.device,
                threads=args.threads,
                seed=args.seed + 500000,
            )
            curve_pts.append(pt)
            print(
                f"    {cp.name} | Drills={100*pt['drills']['score_rate']:5.1f}% | "
                f"Diam={100*pt['diamond_w1']['score_rate']:5.1f}% | "
                f"vs_u300={100*pt['vs_u300_w1']['score_rate']:5.1f}% | "
                f"W10={pt['diamond_w1']['fingerprint'].get('w10_workers', float('nan')):4.1f}"
            )

        final_ckpt = ckpt_dir / "latest.pt"
        print(f"  Running final {args.final_games}-game multi-tier evaluation on {final_ckpt.name}...")
        final_ev = _eval_checkpoint_final(
            final_ckpt,
            anchor_model,
            held_out_drills,
            args.map,
            final_games=args.final_games,
            device=args.device,
            threads=args.threads,
            seed=args.seed + 200000,  # exact same held-out seeds as baseline_u300!
        )
        dr = final_ev["drills"]["score_rate"]
        di = final_ev["tiers"]["diamond"]["score_rate"]
        pl = final_ev["tiers"]["platinum"]["score_rate"]
        ex = final_ev["tiers"]["expert"]["score_rate"]
        an = final_ev["vs_u300_w1"]["score_rate"]
        print(
            f"  FINAL {arm_id} | Drills={100*dr:.1f}% | vs_u300={100*an:.1f}% | "
            f"Plat={100*pl:.1f}% | Diam={100*di:.1f}% | Exp={100*ex:.1f}%"
        )

        last_steps = int(hist[-1]["total_env_steps"]) if hist else steps_per_arm
        summary["arms"][arm_id] = {
            "label": spec.label,
            "reset_prob": spec.reset_prob,
            "train_secs": round(train_secs, 2),
            "mining_secs": round(mining_secs, 2),
            "train_env_steps": last_steps,
            "mining_env_steps": mining_steps,
            "total_accounted_steps": last_steps + mining_steps,
            "total_episodes": int(sum(r.get("episodes", 0) for r in hist)),
            "drill_episodes": int(sum(r.get("drill_episodes", 0) for r in hist)),
            "curve": curve_pts,
            "final_eval": final_ev,
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        report_path.write_text(render_report(summary), encoding="utf-8")
        del _trained_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\nAll requested arms complete. Report saved to {report_path}")


if __name__ == "__main__":
    main()
