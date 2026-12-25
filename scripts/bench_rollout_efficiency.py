#!/usr/bin/env python3
"""Controlled benchmark of rollout data retention, encoder caching, and pinned minibatch prefetching."""

from __future__ import annotations

import argparse
import contextlib
import json
import time

import ltd2_env_rs
import numpy as np
import torch

from ltd2_rl.cached_inference import CachedEncoderRunner
from ltd2_rl.model import (
    V2_EXTRA_KEYS,
    LazyMaskProvider,
    load_checkpoint,
    v2_extras_np_to_torch,
)
from ltd2_rl.ppo import PPOConfig, train_ppo
from ltd2_rl.rollout_utils import MinibatchPrefetcher


def bench_encoder_cache(ckpt: str, map_dir: str, device: str, num_envs: int, steps: int) -> dict:
    dev = torch.device(device)
    model, _ = load_checkpoint(ckpt, device=dev)
    model.eval()
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if dev.type == "cuda"
        else contextlib.nullcontext()
    )
    obs_dt = torch.bfloat16 if dev.type == "cuda" else torch.float32

    results = {}
    for mode_name, use_cache in (("uncached", False), ("cached", True)):
        vec = ltd2_env_rs.PyVecEnv(
            map_dir, mode="2v2", num_envs=num_envs, base_seed=7777, auto_reset=True, num_threads=8
        )
        state = vec.reset_all()
        runner = CachedEncoderRunner(model)
        env_ids = np.arange(num_envs, dtype=np.int64)
        all_pos = np.arange(num_envs, dtype=np.int64)

        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        nn_secs = 0.0
        for _ in range(steps):
            t_nn = time.perf_counter()
            obs_np = state["obs"]
            obs_t = torch.from_numpy(np.ascontiguousarray(obs_np)).to(
                device=dev, dtype=obs_dt, non_blocking=True
            )
            ext_np = {k: state[k] for k in V2_EXTRA_KEYS if k in state}
            ext_t = v2_extras_np_to_torch(ext_np, dev)
            masks_t = LazyMaskProvider(state, all_pos, dev)
            with torch.inference_mode(), amp_ctx:
                if use_cache:
                    at_t, a0_t, a1_t, _, _, _ = runner.act(
                        obs_np,
                        obs_t,
                        masks_t,
                        ext_np,
                        ext_t,
                        env_ids,
                        state["current_slots"],
                        deterministic=True,
                        need_entropy=False,
                    )
                else:
                    at_t, a0_t, a1_t, _, _, _ = model.act(
                        obs_t, masks_t, deterministic=True, need_entropy=False, extras=ext_t
                    )
            act_cpu = torch.stack([at_t, a0_t, a1_t], dim=-1).cpu().numpy()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            nn_secs += time.perf_counter() - t_nn
            state = vec.step_all(
                act_cpu[:, 0].astype(np.uint8),
                act_cpu[:, 1].astype(np.int32),
                act_cpu[:, 2].astype(np.int32),
            )
        total_secs = time.perf_counter() - t0
        results[mode_name] = {
            "total_secs": round(total_secs, 3),
            "nn_secs": round(nn_secs, 3),
            "sps": round((num_envs * steps) / max(1e-6, total_secs), 1),
            "history_hit_rate": round(runner.stats.history_hit_rate, 4) if use_cache else 0.0,
            "spatial_hit_rate": round(runner.stats.spatial_hit_rate, 4) if use_cache else 0.0,
        }
    return results


def bench_prefetcher(ckpt: str, device: str, n_samples: int, mb_size: int, epochs: int) -> dict:
    dev = torch.device(device)
    model, _ = load_checkpoint(ckpt, device=dev)
    model.eval()
    cfg = model.cfg
    rng = np.random.RandomState(0)
    batch_np = {
        "obs": rng.randn(n_samples, cfg.obs_dim).astype(np.float32),
        "unit_id_grid": rng.randint(0, cfg.num_fighters, size=(n_samples, 4, cfg.grid_rows, cfg.grid_cols), dtype=np.uint16),
        "buff_bits": rng.randint(0, 256, size=(n_samples, 4, cfg.grid_rows, cfg.grid_cols), dtype=np.uint16),
        "buff_stacks": rng.rand(n_samples, 4, cfg.grid_rows, cfg.grid_cols).astype(np.float32),
        "live_combat": rng.rand(n_samples, 4, 4).astype(np.float32),
        "wave_history": rng.randn(n_samples, cfg.wave_history_len, cfg.wave_history_dim).astype(np.float32),
        "action_types": rng.rand(n_samples, cfg.num_action_types) > 0.2,
    }
    present_extras = ("unit_id_grid", "buff_bits", "buff_stacks", "live_combat", "wave_history")
    mask_keys = ("action_types",)
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if dev.type == "cuda"
        else contextlib.nullcontext()
    )

    out = {}
    for name, pin in (("direct_pageable", False), ("pinned_prefetch", True)):
        pf = MinibatchPrefetcher(
            batch_np, present_extras, mask_keys, dev, max_batch_size=mb_size, pin_memory=pin
        )
        perm = torch.randperm(n_samples)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(epochs):
            for _i, _idx, mb_obs, mb_ex, _mb_mk in pf.iter_minibatches(perm, mb_size):
                with torch.no_grad(), amp_ctx:
                    _h = model.encode(mb_obs, extras=mb_ex)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        out[name] = {"secs": round(dt, 3), "samples_per_sec": round((n_samples * epochs) / max(1e-6, dt), 1)}
    return out


def audit_retention(ckpt: str, map_dir: str, device: str, num_envs: int, rollout_steps: int, updates: int) -> dict:
    import tempfile

    out = {}
    for mode_name, carry in (("drop_truncated", False), ("carry_truncated", True)):
        with tempfile.TemporaryDirectory() as td:
            _, hist = train_ppo(
                PPOConfig(
                    map_dir=map_dir,
                    mode="2v2",
                    num_envs=num_envs,
                    rollout_steps=rollout_steps,
                    total_updates=updates,
                    minibatch_size=512,
                    ppo_epochs=1,
                    gamma=1.0,
                    gae_lambda=0.99,
                    wave_based_gae=True,
                    drop_truncated=True,
                    carry_truncated=carry,
                    max_carry_updates=2,
                    init_ckpt=ckpt,
                    lr=0.0,
                    self_play_prob=1.0,
                    league_prob=0.0,
                    heuristic_prob=0.0,
                    eval_every=0,
                    snapshot_every=0,
                    save_latest_every=0,
                    log_every=0,
                    device=device,
                    use_amp=(device == "cuda"),
                    num_threads=8,
                    run_dir=td,
                )
            )
            tot_col = sum(r["collected_samples"] for r in hist)
            tot_used = sum(r["samples"] for r in hist)
            tot_drop = sum(r["dropped_samples"] for r in hist)
            tot_ep = sum(r["episodes"] for r in hist)
            tot_comp = sum(r["complete_episodes"] for r in hist)
            bands = ("w1_5", "w6_10", "w11_15", "w16p")
            band_ret = {}
            for b in bands:
                bc = sum(r["wave_band_collected"][b] for r in hist)
                bu = sum(r["wave_band_used"][b] for r in hist)
                band_ret[b] = {
                    "collected": bc,
                    "used": bu,
                    "retention_rate": round(bu / max(1, bc), 4),
                }
            out[mode_name] = {
                "collected_samples": tot_col,
                "used_samples": tot_used,
                "dropped_samples": tot_drop,
                "overall_retention": round(tot_used / max(1, tot_col), 4),
                "episodes": tot_ep,
                "complete_episodes": tot_comp,
                "complete_ep_frac": round(tot_comp / max(1, tot_ep), 4),
                "by_wave_band": band_ret,
            }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--steps", type=int, default=160)
    p.add_argument("--audit-retention", action="store_true")
    p.add_argument("--ret-envs", type=int, default=32)
    p.add_argument("--ret-steps", type=int, default=768)
    p.add_argument("--ret-updates", type=int, default=3)
    args = p.parse_args()

    out = {}
    if args.audit_retention:
        out["retention_audit"] = audit_retention(
            args.ckpt, args.map, args.device, args.ret_envs, args.ret_steps, args.ret_updates
        )
    else:
        out["encoder_cache"] = bench_encoder_cache(
            args.ckpt, args.map, args.device, args.num_envs, args.steps
        )
        out["minibatch_prefetch"] = bench_prefetcher(
            args.ckpt, args.device, n_samples=16384, mb_size=512, epochs=2
        )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
