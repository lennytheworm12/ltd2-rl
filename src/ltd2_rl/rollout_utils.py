"""Rollout carry-over compaction, pinned minibatch prefetching, and behavioral fingerprinting.

Pure library utilities for `ltd2_rl.ppo`:
1. `compact_carried_traces`: carries incomplete episode traces across PPO updates with a hard
   staleness bound so long economic games never suffer `--drop-truncated` survivorship bias.
2. `MinibatchPrefetcher`: overlaps CPU-to-GPU minibatch transfers with GPU backward passes
   using two small pinned CPU staging buffers and a dedicated CUDA transfer stream.
3. `compute_rollout_fingerprint`: summarizes per-update strategic behavior for diversity-aware
   league snapshot retention.
"""

from __future__ import annotations

from typing import Any, Iterator

import numpy as np
import torch

from ltd2_rl.action_codec import ActionType
from ltd2_rl.model import V2_EXTRA_KEYS, v2_extras_np_to_torch

WAVE_BANDS: tuple[str, ...] = ("w1_5", "w6_10", "w11_15", "w16p")


def wave_band_name(wave: int) -> str:
    if wave <= 5:
        return "w1_5"
    if wave <= 10:
        return "w6_10"
    if wave <= 15:
        return "w11_15"
    return "w16p"


def empty_wave_band_counts() -> dict[str, int]:
    return {k: 0 for k in WAVE_BANDS}


def compact_carried_traces(
    pending: list[dict[int, dict[str, Any]]],
    active_traces: dict[tuple[int, int], list[dict[str, Any]]],
    rollout_states: list[dict[str, np.ndarray]],
    mask_keys: tuple[str, ...],
    max_carry_updates: int = 2,
) -> tuple[dict[str, np.ndarray] | None, int, int, dict[str, int], set[int]]:
    """Compacts unfinished traces into one contiguous state dict for the next PPO update.

    Any `(env_idx, slot)` trace whose oldest record exceeds `max_carry_updates` is dropped so
    off-policy staleness has an explicit upper bound.

    Returns:
        `(carried_state, n_carried, n_dropped, dropped_by_band, dropped_env_ids)`
    """
    if max_carry_updates < 0:
        raise ValueError(f"max_carry_updates must be >= 0, got {max_carry_updates}")

    dropped_by_band = empty_wave_band_counts()
    dropped_envs: set[int] = set()
    n_dropped = 0

    # Group all records belonging to each active (env, slot) trace so we drop/keep whole traces.
    env_slots: set[tuple[int, int]] = set(active_traces.keys())
    for ei, p_map in enumerate(pending):
        for sl in p_map:
            env_slots.add((ei, sl))

    surviving_records: list[dict[str, Any]] = []
    for ei, sl in sorted(env_slots):
        tr = active_traces.get((ei, sl), [])
        pend = pending[ei].get(sl)
        all_recs = list(tr) + ([pend] if pend is not None else [])
        if not all_recs:
            continue
        max_next_age = max(int(r.get("carry_age", 0)) + 1 for r in all_recs)
        if max_next_age > max_carry_updates:
            active_traces.pop((ei, sl), None)
            pending[ei].pop(sl, None)
            dropped_envs.add(ei)
            for r in all_recs:
                n_dropped += 1
                dropped_by_band[wave_band_name(int(r.get("wave", 0)))] += 1
            continue
        for r in all_recs:
            r["carry_age"] = int(r.get("carry_age", 0)) + 1
            surviving_records.append(r)

    n_carried = len(surviving_records)
    if n_carried == 0 or not rollout_states:
        return None, 0, n_dropped, dropped_by_band, dropped_envs

    sample0 = rollout_states[0]
    present_extras = tuple(k for k in V2_EXTRA_KEYS if k in sample0)
    all_keys = ("obs",) + present_extras + mask_keys

    step_idx = np.asarray([int(r["step_idx"]) for r in surviving_records], dtype=np.int64)
    env_idx = np.asarray([int(r["env_idx"]) for r in surviving_records], dtype=np.int64)

    carried_state: dict[str, np.ndarray] = {
        k: np.empty((n_carried, *sample0[k].shape[1:]), dtype=sample0[k].dtype)
        for k in all_keys
    }

    order = np.argsort(step_idx, kind="stable")
    s_sorted = step_idx[order]
    e_sorted = env_idx[order]
    counts = np.bincount(s_sorted, minlength=len(rollout_states))
    pos = 0
    for t, cnt in enumerate(counts):
        c = int(cnt)
        if c == 0:
            continue
        dst = order[pos : pos + c]
        e = e_sorted[pos : pos + c]
        st = rollout_states[t]
        for k in all_keys:
            carried_state[k][dst] = st[k][e]
        pos += c

    for compact_row, rec in enumerate(surviving_records):
        rec["step_idx"] = 0
        rec["env_idx"] = compact_row

    return carried_state, n_carried, n_dropped, dropped_by_band, dropped_envs


class MinibatchPrefetcher:
    """Double-buffered pinned-CPU -> GPU minibatch streamer with CUDA transfer stream overlap."""

    def __init__(
        self,
        batch_np: dict[str, np.ndarray],
        present_extras: tuple[str, ...],
        mask_keys: tuple[str, ...],
        device: torch.device,
        max_batch_size: int,
        pin_memory: bool = True,
    ) -> None:
        self._batch = batch_np
        self._present_extras = present_extras
        self._mask_keys = mask_keys
        self._dev = device
        self._max_b = max(1, int(max_batch_size))
        self._use_cuda_prefetch = bool(pin_memory and device.type == "cuda" and torch.cuda.is_available())
        self._stream: torch.cuda.Stream | None = None
        self._pinned_bufs: list[dict[str, torch.Tensor]] = []

        if self._use_cuda_prefetch:
            self._stream = torch.cuda.Stream(device=device)
            for _ in range(2):
                buf: dict[str, torch.Tensor] = {}
                buf["obs"] = torch.empty(
                    (self._max_b, *batch_np["obs"].shape[1:]),
                    dtype=torch.float32,
                    pin_memory=True,
                )
                for k in present_extras:
                    arr = batch_np[k]
                    np_dt = np.int32 if arr.dtype == np.uint16 else arr.dtype
                    t_dt = torch.from_numpy(np.empty(0, dtype=np_dt)).dtype
                    buf[k] = torch.empty((self._max_b, *arr.shape[1:]), dtype=t_dt, pin_memory=True)
                for k in mask_keys:
                    arr = batch_np[k]
                    buf[k] = torch.empty(
                        (self._max_b, *arr.shape[1:]), dtype=torch.bool, pin_memory=True
                    )
                self._pinned_bufs.append(buf)

    def _slice_direct(
        self, rows_idx: Any
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        mb_obs = torch.from_numpy(np.ascontiguousarray(self._batch["obs"][rows_idx])).to(
            device=self._dev, non_blocking=True
        )
        mb_ex = v2_extras_np_to_torch(
            {k: self._batch[k][rows_idx] for k in self._present_extras}, self._dev
        )
        mb_mk = {
            k: torch.from_numpy(np.ascontiguousarray(self._batch[k][rows_idx])).to(
                device=self._dev, dtype=torch.bool, non_blocking=True
            )
            for k in self._mask_keys
        }
        return mb_obs, mb_ex, mb_mk

    def _stage_to_gpu(
        self, rows_idx: np.ndarray, buf_slot: int
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        assert self._stream is not None
        b = len(rows_idx)
        buf = self._pinned_bufs[buf_slot]
        # Gather directly into preallocated pinned host memory.
        np.take(self._batch["obs"], rows_idx, axis=0, out=buf["obs"].numpy()[:b])
        for k in self._present_extras:
            arr = self._batch[k]
            dst_np = buf[k].numpy()[:b]
            if arr.dtype == np.uint16:
                dst_np[...] = arr[rows_idx].astype(np.int32, copy=False)
            else:
                np.take(arr, rows_idx, axis=0, out=dst_np)
        for k in self._mask_keys:
            np.take(self._batch[k], rows_idx, axis=0, out=buf[k].numpy()[:b])

        with torch.cuda.stream(self._stream):
            mb_obs = buf["obs"][:b].to(device=self._dev, non_blocking=True)
            mb_ex: dict[str, torch.Tensor] = {}
            for k in self._present_extras:
                dt = torch.long if k in ("unit_id_grid", "buff_bits", "tower_cells") else torch.float32
                mb_ex[k] = buf[k][:b].to(device=self._dev, non_blocking=True).to(dtype=dt)
            mb_mk = {
                k: buf[k][:b].to(device=self._dev, dtype=torch.bool, non_blocking=True)
                for k in self._mask_keys
            }
        return mb_obs, mb_ex, mb_mk

    def iter_minibatches(
        self, perm_cpu: torch.Tensor, mb_size: int
    ) -> Iterator[tuple[int, torch.Tensor, torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]]:
        """Yields `(mb_idx, idx_gpu, mb_obs, mb_extras, mb_masks)` with async H2D prefetching."""
        n = int(perm_cpu.shape[0])
        if n == 0:
            return
        chunks = [perm_cpu[s : s + mb_size] for s in range(0, n, mb_size)]
        if not self._use_cuda_prefetch or mb_size > self._max_b:
            for mb_idx, idx_cpu in enumerate(chunks):
                idx_dev = idx_cpu.to(device=self._dev, non_blocking=True)
                mb_obs, mb_ex, mb_mk = self._slice_direct(idx_cpu.numpy())
                yield mb_idx, idx_dev, mb_obs, mb_ex, mb_mk
            return

        assert self._stream is not None
        cur_stream = torch.cuda.current_stream(self._dev)
        # Prime buffer 0 before entering the compute loop.
        next_batch = self._stage_to_gpu(chunks[0].numpy(), 0)
        for mb_idx, idx_cpu in enumerate(chunks):
            cur_batch = next_batch
            cur_stream.wait_stream(self._stream)
            mb_obs, mb_ex, mb_mk = cur_batch
            mb_obs.record_stream(cur_stream)
            for v in mb_ex.values():
                v.record_stream(cur_stream)
            for v in mb_mk.values():
                v.record_stream(cur_stream)
            idx_dev = idx_cpu.to(device=self._dev, non_blocking=True)

            # Overlap staging of minibatch mb_idx + 1 with compute on mb_idx.
            if mb_idx + 1 < len(chunks):
                # Ensure the compute stream has finished reading the other slot before reusing it.
                self._stream.wait_stream(cur_stream)
                next_batch = self._stage_to_gpu(chunks[mb_idx + 1].numpy(), (mb_idx + 1) % 2)
            yield mb_idx, idx_dev, mb_obs, mb_ex, mb_mk


def compute_rollout_fingerprint(
    action_counts: np.ndarray,
    mean_wave: float,
    workers_by_wave: dict[int, list[float]],
    overbuild_w10: list[float],
) -> dict[str, float]:
    """Computes a compact behavioral fingerprint from live rollout statistics."""
    tot = max(1, int(action_counts.sum()))
    fp: dict[str, float] = {
        "avg_wave": float(mean_wave),
        "worker_act_frac": float(action_counts[ActionType.TRAIN_WORKER] / tot),
        "build_act_frac": float(action_counts[ActionType.BUILD] / tot),
        "upgrade_act_frac": float(action_counts[ActionType.UPGRADE] / tot),
        "merc_act_frac": float(action_counts[ActionType.HIRE_MERC] / tot),
        "king_act_frac": float(action_counts[ActionType.RESEARCH_KING] / tot),
    }
    for w in (5, 10, 15):
        vals = workers_by_wave.get(w)
        if vals:
            fp[f"w{w}_workers"] = float(np.mean(vals))
    if overbuild_w10:
        fp["overbuild_w10"] = float(np.mean(overbuild_w10))
    return fp
