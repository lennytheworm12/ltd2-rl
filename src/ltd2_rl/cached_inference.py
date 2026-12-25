"""Bit-exact encoder output caching for frozen-weight rollout & evaluation inference.

Exploits two structural invariances in `Ltd2ActorCritic`:
1. `_WaveHistoryEncoder` depends only on `extras["wave_history"]`, which updates at most once
   per completed wave (~95% cache hit rate within a match).
2. `_SpatialBoardEncoderV2` + `_PlacedTowerEntityEncoder` depend only on the 4-lane grid slices,
   `unit_id_grid`, `buff_bits`, `buff_stacks`, and `live_combat`, which stay identical across
   consecutive non-placement clicks (`TrainWorker`, `HireMerc`, `ResearchKing`, `Reroll`, `Pass`).

All cache lookups verify exact byte/array equality before reusing a cached tensor, guaranteeing
mathematically exact equivalence with uncached `model.encode_with_spatial`. Call `clear()`
whenever model weights change (e.g., after a PPO optimizer step).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ltd2_rl.model import (
    Ltd2ActorCritic,
    _SpatialBoardEncoderV2,
)


@dataclass
class CacheStats:
    total_rows: int = 0
    history_hits: int = 0
    spatial_hits: int = 0

    @property
    def history_hit_rate(self) -> float:
        return self.history_hits / max(1, self.total_rows)

    @property
    def spatial_hit_rate(self) -> float:
        return self.spatial_hits / max(1, self.total_rows)


class CachedEncoderRunner:
    """Bit-exact per-(env_id, slot) encoder cache for a frozen `Ltd2ActorCritic`."""

    def __init__(self, model: Ltd2ActorCritic) -> None:
        self.model = model
        self.cfg = model.cfg
        self._hist_cache: dict[tuple[int, int], tuple[bytes, torch.Tensor]] = {}
        self._spatial_cache: dict[
            tuple[int, int], tuple[bytes, torch.Tensor, torch.Tensor | None]
        ] = {}
        self.stats = CacheStats()

        # Precompute exact grid slice bounds inside flattened `obs`.
        cells = self.cfg.grid_cells
        self._grid_slices: tuple[tuple[int, int], ...] = (
            (self.cfg.self_grid_offset, self.cfg.self_grid_offset + cells * 5),
            (self.cfg.ally_grid_offset, self.cfg.ally_grid_offset + cells * 4),
            (self.cfg.enemy1_grid_offset, self.cfg.enemy1_grid_offset + cells * 3),
            (self.cfg.enemy2_grid_offset, self.cfg.enemy2_grid_offset + cells * 3),
        )

    def clear(self) -> None:
        """Clears all cached tensors (MUST be called after any model weight update)."""
        self._hist_cache.clear()
        self._spatial_cache.clear()

    def reset_stats(self) -> None:
        self.stats = CacheStats()

    def _spatial_key(
        self,
        obs_row: np.ndarray,
        row_i: int,
        extras_np: dict[str, np.ndarray] | None,
    ) -> bytes:
        parts: list[bytes] = [
            obs_row[a:b].tobytes() for (a, b) in self._grid_slices
        ]
        if extras_np is not None:
            for k in ("unit_id_grid", "buff_bits", "buff_stacks", "live_combat"):
                arr = extras_np.get(k)
                if arr is not None:
                    parts.append(np.ascontiguousarray(arr[row_i]).tobytes())
        return b"".join(parts)

    @torch.no_grad()
    def encode_with_spatial(
        self,
        obs_np: np.ndarray,
        obs_t: torch.Tensor,
        extras_np: dict[str, np.ndarray] | None,
        extras_t: dict[str, torch.Tensor] | None,
        env_ids: np.ndarray,
        slots: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Exact drop-in for `model.encode_with_spatial` with verified byte-exact caching."""
        bsz = obs_t.shape[0]
        device = obs_t.device
        model = self.model
        self.stats.total_rows += bsz

        # 1. Always run the fast scalar/MLP trunk on the full batch.
        x = model.input_proj(obs_t)
        for blk in model.blocks:
            x = blk(x)
        h_trunk = F.silu(model.final_norm(x))
        h = h_trunk
        dtype = h_trunk.dtype

        keys = [(int(env_ids[i]), int(slots[i])) for i in range(bsz)]

        # 2. Spatial CNN + Entity Transformer (cached when board + live_combat bytes match).
        cell_feats: torch.Tensor | None = None
        if model.spatial_encoder is not None:
            sp_miss_idx: list[int] = []
            sp_miss_keys: list[bytes] = []
            sp_out = torch.empty_like(h_trunk)
            cf_out: torch.Tensor | None = None

            for i, ek in enumerate(keys):
                s_bytes = self._spatial_key(obs_np[i], i, extras_np)
                cached = self._spatial_cache.get(ek)
                if cached is not None and cached[0] == s_bytes and cached[1].device == device and cached[1].dtype == dtype:
                    self.stats.spatial_hits += 1
                    sp_out[i] = cached[1]
                    if cached[2] is not None:
                        if cf_out is None:
                            cf_out = torch.empty(
                                (bsz, *cached[2].shape), device=device, dtype=cached[2].dtype
                            )
                        cf_out[i] = cached[2]
                else:
                    sp_miss_idx.append(i)
                    sp_miss_keys.append(s_bytes)

            if sp_miss_idx:
                idx_t = torch.as_tensor(sp_miss_idx, device=device, dtype=torch.long)
                sub_obs = obs_t[idx_t]
                uid = extras_t.get("unit_id_grid")[idx_t] if (extras_t and "unit_id_grid" in extras_t) else None
                bb = extras_t.get("buff_bits")[idx_t] if (extras_t and "buff_bits" in extras_t) else None
                bs = extras_t.get("buff_stacks")[idx_t] if (extras_t and "buff_stacks" in extras_t) else None
                lc = extras_t.get("live_combat")[idx_t] if (extras_t and "live_combat" in extras_t) else None

                if isinstance(model.spatial_encoder, _SpatialBoardEncoderV2):
                    need_ent = model.entity_encoder is not None
                    out_sp = model.spatial_encoder(
                        sub_obs,
                        unit_id_grid=uid,
                        buff_bits=bb,
                        buff_stacks=bs,
                        live_combat=lc,
                        return_entity_inputs=need_ent,
                    )
                    if need_ent:
                        sp_g, sub_cf, cont, r_uid, uemb, bf = out_sp
                        assert model.entity_encoder is not None
                        sub_comb = (sp_g + model.entity_encoder(cont, r_uid, uemb, bf)).to(dtype=dtype)
                    else:
                        sp_g, sub_cf = out_sp
                        sub_comb = sp_g.to(dtype=dtype)
                else:
                    sp_g, sub_cf = model.spatial_encoder(sub_obs)
                    sub_comb = sp_g.to(dtype=dtype)

                if sub_cf is not None and cf_out is None:
                    cf_out = torch.empty(
                        (bsz, *sub_cf.shape[1:]), device=device, dtype=sub_cf.dtype
                    )

                for j, orig_i in enumerate(sp_miss_idx):
                    sp_out[orig_i] = sub_comb[j]
                    cf_j = sub_cf[j] if sub_cf is not None else None
                    if cf_out is not None and cf_j is not None:
                        cf_out[orig_i] = cf_j
                    self._spatial_cache[keys[orig_i]] = (
                        sp_miss_keys[j],
                        sub_comb[j].detach(),
                        cf_j.detach() if cf_j is not None else None,
                    )

            h = h + sp_out
            cell_feats = cf_out

        # 3. Wave History Transformer (cached when 12x16 wave_history bytes match).
        if model.wave_history_encoder is not None:
            wh_np = extras_np.get("wave_history") if extras_np is not None else None
            wh_t = extras_t.get("wave_history") if extras_t is not None else None
            if wh_np is None or wh_t is None:
                h = h + model.wave_history_encoder(None, bsz=bsz, device=device, dtype=dtype)
            else:
                wh_miss_idx: list[int] = []
                wh_miss_keys: list[bytes] = []
                wh_out = torch.empty_like(h_trunk)
                for i, ek in enumerate(keys):
                    w_bytes = np.ascontiguousarray(wh_np[i]).tobytes()
                    cached_w = self._hist_cache.get(ek)
                    if (
                        cached_w is not None
                        and cached_w[0] == w_bytes
                        and cached_w[1].device == device
                        and cached_w[1].dtype == dtype
                    ):
                        self.stats.history_hits += 1
                        wh_out[i] = cached_w[1]
                    else:
                        wh_miss_idx.append(i)
                        wh_miss_keys.append(w_bytes)
                if wh_miss_idx:
                    idx_t = torch.as_tensor(wh_miss_idx, device=device, dtype=torch.long)
                    sub_wh = model.wave_history_encoder(
                        wh_t[idx_t], bsz=len(wh_miss_idx), device=device, dtype=dtype
                    ).to(dtype=dtype)
                    for j, orig_i in enumerate(wh_miss_idx):
                        wh_out[orig_i] = sub_wh[j]
                        self._hist_cache[keys[orig_i]] = (wh_miss_keys[j], sub_wh[j].detach())
                h = h + wh_out

        return h, cell_feats

    @torch.no_grad()
    def act(
        self,
        obs_np: np.ndarray,
        obs_t: torch.Tensor,
        masks: Any,
        extras_np: dict[str, np.ndarray] | None,
        extras_t: dict[str, torch.Tensor] | None,
        env_ids: np.ndarray,
        slots: np.ndarray,
        *,
        deterministic: bool = False,
        need_entropy: bool = False,
        temperature: float = 1.0,
        sub_ent_weight: float = 0.1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact cached drop-in for `model.act(...)`."""
        encoded = self.encode_with_spatial(obs_np, obs_t, extras_np, extras_t, env_ids, slots)
        return self.model.act(
            obs_t,
            masks,
            deterministic=deterministic,
            need_entropy=need_entropy,
            temperature=temperature,
            extras=extras_t,
            sub_ent_weight=sub_ent_weight,
            precomputed_encoded=encoded,
        )
