"""Factored masked Residual-MLP + 2D Spatial Board Actor-Critic (v1 & v2) for unified 1v1 and 2v2 Legion TD 2."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ltd2_rl.action_codec import ActionType


def _ortho_linear(in_dim: int, out_dim: int, std: float = 2**0.5) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim)
    nn.init.orthogonal_(layer.weight, gain=std)
    nn.init.zeros_(layer.bias)
    return layer


class _ResBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.fc1 = _ortho_linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fc2 = _ortho_linear(dim, dim, std=0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(x))
        h = self.fc1(h)
        h = F.silu(self.norm2(h))
        h = self.fc2(h)
        return x + h


class _SpatialResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = min(8, channels)
        while channels % groups != 0 and groups > 1:
            groups -= 1
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        nn.init.orthogonal_(self.conv1.weight, gain=2**0.5)
        nn.init.zeros_(self.conv1.bias)
        nn.init.orthogonal_(self.conv2.weight, gain=0.5)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return x + h


class _SpatialBoardEncoder(nn.Module):
    """2D ConvNet over stacked `(self, ally, enemy1, enemy2)` lane boards (`14x9` or `27x17`)."""

    def __init__(
        self,
        cfg: "PolicyConfig",
    ) -> None:
        super().__init__()
        self.rows = int(cfg.grid_rows)
        self.cols = int(cfg.grid_cols)
        self.cells = self.rows * self.cols
        assert cfg.grid_cells == self.cells, (
            f"expected {self.cells} cells ({self.rows}x{self.cols}), got {cfg.grid_cells}"
        )

        self.self_off = cfg.self_grid_offset
        self.ally_off = cfg.ally_grid_offset
        self.e1_off = cfg.enemy1_grid_offset
        self.e2_off = cfg.enemy2_grid_offset

        in_ch = 5 + 4 + 3 + 3  # 15 channels stacked across all 4 lanes
        c = cfg.spatial_channels
        self.stem = nn.Conv2d(in_ch, c, kernel_size=3, padding=1)
        nn.init.orthogonal_(self.stem.weight, gain=2**0.5)
        nn.init.zeros_(self.stem.bias)
        self.blocks = nn.ModuleList([_SpatialResBlock(c), _SpatialResBlock(c)])
        groups = min(8, c)
        while c % groups != 0 and groups > 1:
            groups -= 1
        self.out_norm = nn.GroupNorm(groups, c)
        self.global_proj = _ortho_linear(2 * c, cfg.hidden_dim, std=0.5)

    def _extract_lane(self, obs: torch.Tensor, offset: int, ch: int) -> torch.Tensor:
        bsz = obs.shape[0]
        raw = obs[:, offset : offset + self.cells * ch]
        return raw.view(bsz, self.rows, self.cols, ch).permute(0, 3, 1, 2)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        boards = torch.cat(
            [
                self._extract_lane(obs, self.self_off, 5),
                self._extract_lane(obs, self.ally_off, 4),
                self._extract_lane(obs, self.e1_off, 3),
                self._extract_lane(obs, self.e2_off, 3),
            ],
            dim=1,
        )
        feat = self.stem(boards)
        for blk in self.blocks:
            feat = blk(feat)
        feat = F.silu(self.out_norm(feat))  # (B, C, 14, 9)

        avg_pool = feat.mean(dim=(2, 3))
        max_pool = feat.amax(dim=(2, 3))
        spatial_global = self.global_proj(torch.cat([avg_pool, max_pool], dim=-1))
        cell_feats = feat.permute(0, 2, 3, 1).reshape(obs.shape[0], self.cells, -1)
        return spatial_global, cell_feats


class _SpatialBoardEncoderV2(nn.Module):
    """Per-lane shared 2D ResNet + learned Unit-ID & Buff embeddings + live-combat cross-lane fusion.

    Runs a shared ResNet independently over each lane `(self, ally, enemy1, enemy2)`
    on either full-tile (`14x9`, v2+) or half-tile (`27x17`, v3) grids.
    """

    def __init__(self, cfg: "PolicyConfig") -> None:
        super().__init__()
        self.rows = int(cfg.grid_rows)
        self.cols = int(cfg.grid_cols)
        self.cells = self.rows * self.cols
        assert cfg.grid_cells == self.cells, (
            f"expected {self.cells} cells ({self.rows}x{self.cols}), got {cfg.grid_cells}"
        )

        self.num_fighters = cfg.num_fighters
        self.self_off = cfg.self_grid_offset
        self.ally_off = cfg.ally_grid_offset
        self.e1_off = cfg.enemy1_grid_offset
        self.e2_off = cfg.enemy2_grid_offset
        self.use_buff_grid = cfg.use_buff_grid
        self.buff_bit_count = cfg.buff_bit_count
        self.use_live_combat = cfg.use_live_combat

        # Exact fighter identity embedding (0 = empty cell padding).
        self.unit_emb = nn.Embedding(cfg.num_fighters + 1, cfg.unit_emb_dim, padding_idx=0)
        nn.init.normal_(self.unit_emb.weight, std=0.05)
        with torch.no_grad():
            self.unit_emb.weight[0].zero_()

        if self.use_buff_grid:
            self.register_buffer(
                "buff_shifts",
                torch.arange(self.buff_bit_count, dtype=torch.long),
                persistent=False,
            )
            buff_ch = self.buff_bit_count + 1
        else:
            buff_ch = 0
        self.buff_ch = buff_ch

        # Aligned per-lane continuous channels: (present, value, upgraded_this_wave, has_buffs)
        # [+ buff_bits(8) + buff_stacks(1)] + unit_emb(D_emb).
        in_ch = 4 + buff_ch + cfg.unit_emb_dim
        c = cfg.spatial_channels
        self.stem = nn.Conv2d(in_ch, c, kernel_size=3, padding=1)
        nn.init.orthogonal_(self.stem.weight, gain=2**0.5)
        nn.init.zeros_(self.stem.bias)
        self.blocks = nn.ModuleList([_SpatialResBlock(c) for _ in range(cfg.spatial_blocks)])
        groups = min(8, c)
        while c % groups != 0 and groups > 1:
            groups -= 1
        self.out_norm = nn.GroupNorm(groups, c)

        # Cross-lane token fusion (4 lane tokens: self, ally, enemy1, enemy2).
        raw_tok = min(256, max(64, cfg.hidden_dim // 2))
        d_tok = max(32, (raw_tok // 4) * 4)
        self.d_tok = d_tok
        lane_in_dim = 2 * c + (4 if self.use_live_combat else 0)
        self.lane_in = _ortho_linear(lane_in_dim, d_tok, std=1.0)
        self.lane_pos_emb = nn.Parameter(torch.zeros(1, 4, d_tok))
        nn.init.normal_(self.lane_pos_emb, std=0.02)

        self.attn_norm = nn.LayerNorm(d_tok)
        self.cross_attn = nn.MultiheadAttention(d_tok, num_heads=4, batch_first=True)
        self.ffn_norm = nn.LayerNorm(d_tok)
        self.ffn = nn.Sequential(
            _ortho_linear(d_tok, 2 * d_tok),
            nn.SiLU(),
            _ortho_linear(2 * d_tok, d_tok, std=0.5),
        )
        self.fusion_norm = nn.LayerNorm(d_tok)
        self.global_proj = _ortho_linear(4 * d_tok, cfg.hidden_dim, std=0.5)

    def _extract_lane_raw(self, obs: torch.Tensor, offset: int, ch: int) -> torch.Tensor:
        bsz = obs.shape[0]
        raw = obs[:, offset : offset + self.cells * ch]
        return raw.view(bsz, self.rows, self.cols, ch)

    def _build_lane_inputs(
        self, obs: torch.Tensor, unit_id_grid: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = obs.shape[0]
        s_raw = self._extract_lane_raw(obs, self.self_off, 5)
        a_raw = self._extract_lane_raw(obs, self.ally_off, 4)
        e1_raw = self._extract_lane_raw(obs, self.e1_off, 3)
        e2_raw = self._extract_lane_raw(obs, self.e2_off, 3)

        zeros1 = torch.zeros((bsz, self.rows, self.cols, 1), device=obs.device, dtype=obs.dtype)
        zeros2 = torch.zeros((bsz, self.rows, self.cols, 2), device=obs.device, dtype=obs.dtype)

        s_cont = s_raw[..., :4]
        a_cont = torch.cat([a_raw[..., :3], zeros1], dim=-1)
        e1_cont = torch.cat([e1_raw[..., :2], zeros2], dim=-1)
        e2_cont = torch.cat([e2_raw[..., :2], zeros2], dim=-1)
        # (B, 4, 14, 9, 4)
        cont = torch.stack([s_cont, a_cont, e1_cont, e2_cont], dim=1)

        if unit_id_grid is not None:
            uid = unit_id_grid.to(device=obs.device, dtype=torch.long).clamp(0, self.num_fighters)
        else:
            # Exact recovery fallback when called without explicit integer unit_id_grid (e.g. legacy .npz).
            uid_norm = torch.stack(
                [s_raw[..., 4], a_raw[..., 3], e1_raw[..., 2], e2_raw[..., 2]], dim=1
            )
            uid = torch.round(uid_norm.float() * float(self.num_fighters)).long().clamp(0, self.num_fighters)
        return cont, uid

    def _build_buff_feats(
        self,
        bsz: int,
        device: torch.device,
        dtype: torch.dtype,
        buff_bits: torch.Tensor | None,
        buff_stacks: torch.Tensor | None,
    ) -> torch.Tensor:
        if buff_bits is not None:
            bits_f = (
                (buff_bits.to(device=device, dtype=torch.long).unsqueeze(-1) >> self.buff_shifts) & 1
            ).to(dtype=dtype)
        else:
            bits_f = torch.zeros(
                (bsz, 4, self.rows, self.cols, self.buff_bit_count), device=device, dtype=dtype
            )
        if buff_stacks is not None:
            stacks_f = (
                (buff_stacks.to(device=device, dtype=dtype) / 10.0).clamp(0.0, 5.0).unsqueeze(-1)
            )
        else:
            stacks_f = torch.zeros((bsz, 4, self.rows, self.cols, 1), device=device, dtype=dtype)
        return torch.cat([bits_f, stacks_f], dim=-1)

    def forward(
        self,
        obs: torch.Tensor,
        unit_id_grid: torch.Tensor | None = None,
        buff_bits: torch.Tensor | None = None,
        buff_stacks: torch.Tensor | None = None,
        live_combat: torch.Tensor | None = None,
        return_entity_inputs: bool = False,
    ) -> tuple[Any, ...]:
        bsz = obs.shape[0]
        cont, uid = self._build_lane_inputs(obs, unit_id_grid)  # (B, 4, 14, 9, 4), (B, 4, 14, 9)
        uemb = self.unit_emb(uid).to(dtype=cont.dtype)  # (B, 4, 14, 9, D_emb)
        buff_feats: torch.Tensor | None = None
        if self.use_buff_grid:
            buff_feats = self._build_buff_feats(
                bsz, obs.device, cont.dtype, buff_bits, buff_stacks
            )
            x = torch.cat([cont, buff_feats, uemb], dim=-1)
        else:
            x = torch.cat([cont, uemb], dim=-1)
        x = x.permute(0, 1, 4, 2, 3).reshape(bsz * 4, -1, self.rows, self.cols)

        feat = self.stem(x)
        for blk in self.blocks:
            feat = blk(feat)
        feat = F.silu(self.out_norm(feat))  # (B*4, C, 14, 9)
        feat = feat.view(bsz, 4, -1, self.rows, self.cols)

        # Pure self-lane cell features for Build & Tower-targeted logits (no cross-lane contamination).
        self_feat = feat[:, 0]  # (B, C, 14, 9)
        cell_feats = self_feat.permute(0, 2, 3, 1).reshape(bsz, self.cells, -1)

        # Pool each lane independently -> 4 lane tokens [+ causal live_combat] -> cross-lane attention.
        avg_pool = feat.mean(dim=(3, 4))  # (B, 4, C)
        max_pool = feat.amax(dim=(3, 4))  # (B, 4, C)
        lane_vec = torch.cat([avg_pool, max_pool], dim=-1)
        if self.use_live_combat:
            if live_combat is not None:
                lc = live_combat.to(device=obs.device, dtype=lane_vec.dtype)
            else:
                lc = torch.zeros((bsz, 4, 4), device=obs.device, dtype=lane_vec.dtype)
            lane_vec = torch.cat([lane_vec, lc], dim=-1)

        tokens = self.lane_in(lane_vec) + self.lane_pos_emb
        normed = self.attn_norm(tokens)
        attn_out, _ = self.cross_attn(normed, normed, normed, need_weights=False)
        tokens = tokens + attn_out
        tokens = tokens + self.ffn(self.ffn_norm(tokens))
        tokens = F.silu(self.fusion_norm(tokens))

        spatial_global = self.global_proj(tokens.reshape(bsz, 4 * self.d_tok))
        if return_entity_inputs:
            return spatial_global, cell_feats, cont, uid, uemb, buff_feats
        return spatial_global, cell_feats


class _WaveHistoryEncoder(nn.Module):
    """Pre-norm Transformer encoder over the last 12 completed waves (12x16), zero-safe on wave 1."""

    def __init__(self, cfg: "PolicyConfig") -> None:
        super().__init__()
        self.seq_len = cfg.wave_history_len
        self.in_dim = cfg.wave_history_dim
        d_w = 128
        self.d_w = d_w
        self.in_proj = _ortho_linear(self.in_dim, d_w)
        self.pos_emb = nn.Parameter(torch.zeros(1, self.seq_len, d_w))
        nn.init.normal_(self.pos_emb, std=0.02)

        self.attn_norm = nn.LayerNorm(d_w)
        self.attn = nn.MultiheadAttention(d_w, num_heads=4, batch_first=True)
        self.ffn_norm = nn.LayerNorm(d_w)
        self.ffn = nn.Sequential(
            _ortho_linear(d_w, 2 * d_w),
            nn.SiLU(),
            _ortho_linear(2 * d_w, d_w, std=0.5),
        )
        self.out_norm = nn.LayerNorm(d_w)
        self.out_proj = _ortho_linear(d_w, cfg.hidden_dim, std=0.5)

    def forward(
        self,
        wave_history: torch.Tensor | None,
        bsz: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if wave_history is None:
            return torch.zeros((bsz, self.out_proj.out_features), device=device, dtype=dtype)
        wh = wave_history.to(device=device, dtype=dtype)
        valid = wh[..., self.in_dim - 1] > 0.5  # (B, seq_len)
        any_valid = valid.any(dim=-1)  # (B,)

        # Ensure at least 1 unmasked key per row so softmax never sees all -inf (wave 1).
        safe_valid = valid.clone()
        safe_valid[:, 0] = safe_valid[:, 0] | (~any_valid)
        key_padding_mask = ~safe_valid

        x = self.in_proj(wh) + self.pos_emb.to(dtype=dtype)
        normed = self.attn_norm(x)
        attn_out, _ = self.attn(
            normed, normed, normed, key_padding_mask=key_padding_mask, need_weights=False
        )
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        x = F.silu(self.out_norm(x))

        v_f = valid.to(dtype=x.dtype).unsqueeze(-1)
        pooled = (x * v_f).sum(dim=1) / v_f.sum(dim=1).clamp_min(1.0)
        any_f = any_valid.to(dtype=x.dtype).unsqueeze(-1)
        out = self.out_proj(pooled * any_f)
        return out * any_valid.to(dtype=out.dtype).unsqueeze(-1)


class _EntityTransformerLayer(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.attn_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads=num_heads, batch_first=True)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            _ortho_linear(dim, 2 * dim),
            nn.SiLU(),
            _ortho_linear(2 * dim, dim, std=0.5),
        )

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        normed = self.attn_norm(x)
        attn_out, _ = self.attn(
            normed, normed, normed, key_padding_mask=key_padding_mask, need_weights=False
        )
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x


class _PlacedTowerEntityEncoder(nn.Module):
    """AlphaStar-style Entity Transformer over up to `max_entities` occupied towers across all 4 lanes."""

    def __init__(self, cfg: "PolicyConfig") -> None:
        super().__init__()
        self.rows = int(cfg.grid_rows)
        self.cols = int(cfg.grid_cols)
        self.cells = self.rows * self.cols
        self.total_tiles = 4 * self.cells
        self.max_entities = min(int(cfg.max_entities), self.total_tiles)
        self.use_buff_grid = cfg.use_buff_grid
        self.lane_emb_dim = 16

        self.lane_emb = nn.Embedding(4, self.lane_emb_dim)
        nn.init.normal_(self.lane_emb.weight, std=0.05)

        # Deterministic tie-breaker for topk selection on CPU/CUDA (strictly decreasing by tile index).
        self.register_buffer(
            "pos_tiebreak",
            torch.linspace(0.5, 0.0, self.total_tiles, dtype=torch.float32),
            persistent=False,
        )
        flat_idx = torch.arange(self.total_tiles, dtype=torch.long)
        flat_lane = flat_idx // self.cells
        flat_cell = flat_idx % self.cells
        flat_row = (flat_cell // self.cols).float() / float(self.rows - 1)
        flat_col = (flat_cell % self.cols).float() / float(self.cols - 1)
        self.register_buffer("flat_lane_id", flat_lane, persistent=False)
        self.register_buffer("flat_coords", torch.stack([flat_row, flat_col], dim=-1), persistent=False)

        buff_ch = (cfg.buff_bit_count + 1) if cfg.use_buff_grid else 0
        feat_dim = cfg.unit_emb_dim + 4 + buff_ch + self.lane_emb_dim + 2
        d_e = cfg.entity_dim
        self.in_proj = _ortho_linear(feat_dim, d_e)
        self.layers = nn.ModuleList(
            [_EntityTransformerLayer(d_e, cfg.entity_heads) for _ in range(cfg.entity_layers)]
        )
        self.out_norm = nn.LayerNorm(d_e)
        self.out_proj = _ortho_linear(2 * d_e, cfg.hidden_dim, std=0.5)

    def forward(
        self,
        cont: torch.Tensor,
        uid: torch.Tensor,
        uemb: torch.Tensor,
        buff_feats: torch.Tensor | None,
    ) -> torch.Tensor:
        bsz = uid.shape[0]
        dtype = cont.dtype
        L = self.total_tiles
        K = self.max_entities

        uid_flat = uid.reshape(bsz, L)
        occ = uid_flat > 0
        score = occ.float() * 2.0 + self.pos_tiebreak.unsqueeze(0)
        sel_vals, sel_idx = torch.topk(score, k=K, dim=-1)  # (B, K)
        valid = sel_vals >= 1.5  # (B, K)
        any_valid = valid.any(dim=-1)  # (B,)

        cont_flat = cont.reshape(bsz, L, 4)
        uemb_flat = uemb.reshape(bsz, L, -1)
        e_cont = cont_flat.gather(1, sel_idx.unsqueeze(-1).expand(-1, -1, 4))
        e_uemb = uemb_flat.gather(1, sel_idx.unsqueeze(-1).expand(-1, -1, uemb_flat.shape[-1]))
        e_lane = self.lane_emb(self.flat_lane_id[sel_idx]).to(dtype=dtype)
        e_coords = self.flat_coords[sel_idx].to(dtype=dtype)

        parts = [e_uemb, e_cont]
        if self.use_buff_grid:
            if buff_feats is not None:
                bf_flat = buff_feats.reshape(bsz, L, -1)
                e_buff = bf_flat.gather(1, sel_idx.unsqueeze(-1).expand(-1, -1, bf_flat.shape[-1]))
            else:
                e_buff = torch.zeros((bsz, K, 9), device=cont.device, dtype=dtype)
            parts.append(e_buff)
        parts.extend([e_lane, e_coords])

        ent_in = torch.cat(parts, dim=-1) * valid.to(dtype=dtype).unsqueeze(-1)
        x = self.in_proj(ent_in)

        # Prevent all-masked softmax NaNs on empty boards (wave 1 before first build).
        safe_valid = valid.clone()
        safe_valid[:, 0] = safe_valid[:, 0] | (~any_valid)
        key_padding_mask = ~safe_valid
        for layer in self.layers:
            x = layer(x, key_padding_mask)
        x = F.silu(self.out_norm(x))

        v_f = valid.to(dtype=x.dtype).unsqueeze(-1)
        any_f = any_valid.to(dtype=x.dtype).unsqueeze(-1)
        mean_pool = (x * v_f).sum(dim=1) / v_f.sum(dim=1).clamp_min(1.0)
        max_pool = x.masked_fill(~valid.unsqueeze(-1), -1e4).amax(dim=1) * any_f
        pooled = torch.cat([mean_pool * any_f, max_pool], dim=-1)
        out = self.out_proj(pooled)
        return out * any_valid.to(dtype=out.dtype).unsqueeze(-1)


@dataclass
class PolicyConfig:
    obs_dim: int
    num_fighters: int
    num_mercs: int
    num_variants: int
    num_spells: int
    num_king_researches: int
    num_abilities: int
    grid_cells: int = 126
    grid_rows: int = 14
    grid_cols: int = 9
    half_tile: bool = False
    max_towers: int = 64
    num_action_types: int = len(ActionType)
    hidden_dim: int = 256
    num_blocks: int = 2
    use_spatial: bool = False
    spatial_channels: int = 48
    self_grid_offset: int = 0
    ally_grid_offset: int = 0
    enemy1_grid_offset: int = 0
    enemy2_grid_offset: int = 0
    arch_version: str = "v1"
    unit_emb_dim: int = 32
    spatial_blocks: int = 4
    value_bins: int = 1
    value_min: float = -1.0
    value_max: float = 1.0
    hl_gauss_sigma_ratio: float = 0.75
    aux_leak_head: bool = False
    buff_bit_count: int = 8
    wave_history_len: int = 12
    wave_history_dim: int = 16
    use_buff_grid: bool = False
    use_live_combat: bool = False
    use_wave_history: bool = False
    use_spatial_tower_head: bool = False
    use_entity_transformer: bool = False
    entity_dim: int = 192
    entity_layers: int = 2
    entity_heads: int = 4
    max_entities: int = 96

    @classmethod
    def from_bridge(
        cls,
        bridge: Any,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        use_spatial: bool = True,
        spatial_channels: int = 48,
        arch_version: str = "v1",
        unit_emb_dim: int = 32,
        spatial_blocks: int = 4,
        value_bins: int = 1,
        value_min: float = -1.0,
        value_max: float = 1.0,
        hl_gauss_sigma_ratio: float = 0.75,
        aux_leak_head: bool = False,
        use_buff_grid: bool = False,
        use_live_combat: bool = False,
        use_wave_history: bool = False,
        use_spatial_tower_head: bool = False,
        use_entity_transformer: bool = False,
        entity_dim: int = 192,
        entity_layers: int = 2,
        entity_heads: int = 4,
        max_entities: int = 96,
    ) -> "PolicyConfig":
        info = bridge.vocab_info()
        layout = bridge.obs_layout()
        grid_rows = int(info.get("grid_rows", 14))
        grid_cols = int(info.get("grid_cols", 9))
        grid_cells = int(info["grid_cells"])
        half_tile = bool(info.get("half_tile", grid_cells == 459))
        nf = len(info["fighters"])
        nv = len(info["variants"])
        ns = len(info["spells"])
        enemy_prefix = 2 + nv + ns + nf
        return cls(
            obs_dim=int(bridge.obs_dim()),
            num_fighters=nf,
            num_mercs=len(info["mercs"]),
            num_variants=nv,
            num_spells=ns,
            num_king_researches=len(info["king_researches"]),
            num_abilities=len(info["tower_abilities"]),
            grid_cells=grid_cells,
            grid_rows=grid_rows,
            grid_cols=grid_cols,
            half_tile=half_tile,
            max_towers=int(info["max_towers"]),
            num_action_types=int(info["action_type_count"]),
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            use_spatial=use_spatial,
            spatial_channels=spatial_channels,
            self_grid_offset=int(layout["ally_offset"]) - grid_cells * 5,
            ally_grid_offset=int(layout["enemy_1_offset"]) - grid_cells * 4,
            enemy1_grid_offset=int(layout["enemy_1_offset"]) + enemy_prefix,
            enemy2_grid_offset=int(layout["enemy_2_offset"]) + enemy_prefix,
            arch_version=arch_version,
            unit_emb_dim=unit_emb_dim,
            spatial_blocks=spatial_blocks,
            value_bins=value_bins,
            value_min=value_min,
            value_max=value_max,
            hl_gauss_sigma_ratio=hl_gauss_sigma_ratio,
            aux_leak_head=aux_leak_head,
            buff_bit_count=int(info.get("buff_bit_count", 8)),
            wave_history_len=int(info.get("wave_history_len", 12)),
            wave_history_dim=int(info.get("wave_history_dim", 16)),
            use_buff_grid=use_buff_grid,
            use_live_combat=use_live_combat,
            use_wave_history=use_wave_history,
            use_spatial_tower_head=use_spatial_tower_head,
            use_entity_transformer=use_entity_transformer,
            entity_dim=entity_dim,
            entity_layers=entity_layers,
            entity_heads=entity_heads,
            max_entities=max_entities,
        )

    @classmethod
    def v2_from_bridge(
        cls,
        bridge: Any,
        hidden_dim: int = 640,
        num_blocks: int = 5,
        spatial_channels: int = 112,
        spatial_blocks: int = 4,
        unit_emb_dim: int = 32,
        value_bins: int = 51,
        aux_leak_head: bool = False,
        use_buff_grid: bool = True,
        use_live_combat: bool = True,
        use_wave_history: bool = True,
        use_spatial_tower_head: bool = True,
        use_entity_transformer: bool = True,
        entity_dim: int = 192,
        entity_layers: int = 2,
        entity_heads: int = 4,
        max_entities: int = 96,
    ) -> "PolicyConfig":
        """Factory for the v2+ hybrid per-lane spatial + Placed-Tower Entity Transformer + HL-Gauss architecture."""
        return cls.from_bridge(
            bridge,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            use_spatial=True,
            spatial_channels=spatial_channels,
            arch_version="v2",
            unit_emb_dim=unit_emb_dim,
            spatial_blocks=spatial_blocks,
            value_bins=value_bins,
            aux_leak_head=aux_leak_head,
            use_buff_grid=use_buff_grid,
            use_live_combat=use_live_combat,
            use_wave_history=use_wave_history,
            use_spatial_tower_head=use_spatial_tower_head,
            use_entity_transformer=use_entity_transformer,
            entity_dim=entity_dim,
            entity_layers=entity_layers,
            entity_heads=entity_heads,
            max_entities=max_entities,
        )


def _safe_masked_logits(
    logits: torch.Tensor,
    mask: torch.Tensor,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Masks invalid entries safely without creating all-masked NaN rows."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    logits_f32 = logits.float()
    if temperature != 1.0:
        logits_f32 = logits_f32 / temperature
    has_valid = mask.any(dim=-1)
    safe_mask = torch.where(has_valid.unsqueeze(-1), mask, torch.ones_like(mask))
    masked = logits_f32.masked_fill(~safe_mask, -1e9)
    return masked, has_valid


def _sample_or_argmax(
    logits: torch.Tensor,
    mask: torch.Tensor,
    deterministic: bool,
    need_entropy: bool = True,
    temperature: float = 1.0,
    normalize_entropy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Samples (or takes argmax) from a safely masked categorical distribution via Gumbel-max."""
    masked_logits, has_valid = _safe_masked_logits(logits, mask, temperature=temperature)
    log_probs = F.log_softmax(masked_logits, dim=-1)
    if deterministic:
        idx = torch.argmax(masked_logits, dim=-1)
    else:
        gumbel = -torch.empty_like(masked_logits).exponential_().clamp_min_(1e-20).log()
        idx = torch.argmax(masked_logits + gumbel, dim=-1)
    chosen_lp = log_probs.gather(-1, idx.unsqueeze(-1)).squeeze(-1)
    chosen_lp = torch.where(has_valid, chosen_lp, torch.zeros_like(chosen_lp))
    if need_entropy:
        probs = log_probs.exp()
        entropy = -(probs * log_probs).sum(dim=-1)
        if normalize_entropy:
            n_legal = mask.sum(dim=-1).float()
            denom = n_legal.clamp_min(2.0).log()
            entropy = torch.where(n_legal > 1.0, entropy / denom, torch.zeros_like(entropy))
        entropy = torch.where(has_valid, entropy, torch.zeros_like(entropy))
    else:
        entropy = torch.zeros_like(chosen_lp)
    return idx, chosen_lp, entropy


def _eval_head(
    logits: torch.Tensor,
    mask: torch.Tensor,
    target: torch.Tensor,
    active: torch.Tensor,
    temperature: float = 1.0,
    normalize_entropy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes masked log-prob, entropy, and cross-entropy loss for selected rows."""
    masked_logits, has_valid = _safe_masked_logits(logits, mask, temperature=temperature)
    log_probs = F.log_softmax(masked_logits, dim=-1)
    probs = log_probs.exp()
    safe_target = target.clamp(min=0, max=logits.shape[-1] - 1)
    chosen_lp = log_probs.gather(-1, safe_target.unsqueeze(-1)).squeeze(-1)
    entropy = -(probs * log_probs).sum(dim=-1)
    if normalize_entropy:
        n_legal = mask.sum(dim=-1).float()
        denom = n_legal.clamp_min(2.0).log()
        entropy = torch.where(n_legal > 1.0, entropy / denom, torch.zeros_like(entropy))
    use = active & has_valid
    zero = torch.zeros_like(chosen_lp)
    return (
        torch.where(use, chosen_lp, zero),
        torch.where(use, entropy, zero),
        use,
    )


def masks_np_to_torch(state_dict: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    keys = (
        "action_types",
        "variants",
        "build_fighters",
        "build_cells",
        "upgrade_targets",
        "sell_towers",
        "downgrade_towers",
        "mercs",
        "king_researches",
        "tower_abilities",
        "spells",
        "champion_towers",
        "reroll_modes",
    )
    return {
        k: torch.from_numpy(np.ascontiguousarray(state_dict[k])).to(
            device=device, dtype=torch.bool, non_blocking=True
        )
        for k in keys
    }


class _LazyMaskView:
    """Slices and transfers only the exact active rollout rows of a boolean mask to `device`."""

    __slots__ = ("_arr", "_row_idx", "_device")

    def __init__(self, arr: np.ndarray, row_idx: np.ndarray, device: torch.device) -> None:
        self._arr = arr
        self._row_idx = row_idx
        self._device = device

    def __getitem__(self, idx: Any) -> torch.Tensor:
        if isinstance(idx, tuple):
            i0 = idx[0].detach().cpu().numpy() if isinstance(idx[0], torch.Tensor) else np.asarray(idx[0])
            rest = tuple(
                x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x for x in idx[1:]
            )
            sub = self._arr[(self._row_idx[i0], *rest)]
        else:
            i0 = idx.detach().cpu().numpy() if isinstance(idx, torch.Tensor) else np.asarray(idx)
            sub = self._arr[self._row_idx[i0]]
        return torch.from_numpy(np.ascontiguousarray(sub)).to(
            device=self._device, dtype=torch.bool, non_blocking=True
        )


class LazyMaskProvider:
    """Drop-in `masks` mapping for `model.act()` that only sends `action_types` upfront.

    Heavy sub-masks (`upgrade_targets`, `tower_abilities`, `build_cells`, etc.) are sliced
    for the few active envs only when that sub-head actually fires (~98% less mask PCIe traffic).
    """

    __slots__ = ("_state", "_row_idx", "_device", "_at_tensor")

    def __init__(
        self, state_dict: dict[str, np.ndarray], row_idx: np.ndarray, device: torch.device
    ) -> None:
        self._state = state_dict
        self._row_idx = np.asarray(row_idx, dtype=np.int64)
        self._device = device
        self._at_tensor = torch.from_numpy(
            np.ascontiguousarray(state_dict["action_types"][self._row_idx])
        ).to(device=device, dtype=torch.bool, non_blocking=True)

    def __getitem__(self, key: str) -> Any:
        if key == "action_types":
            return self._at_tensor
        return _LazyMaskView(self._state[key], self._row_idx, self._device)


V2_EXTRA_KEYS: tuple[str, ...] = (
    "unit_id_grid",
    "buff_bits",
    "buff_stacks",
    "wave_history",
    "live_combat",
    "tower_cells",
)


def grid_np_to_torch(state_dict: dict[str, Any], device: torch.device) -> torch.Tensor | None:
    raw = state_dict.get("unit_id_grid")
    if raw is None:
        return None
    if isinstance(raw, torch.Tensor):
        return raw.to(device=device, dtype=torch.long)
    return torch.as_tensor(raw, device=device, dtype=torch.long)


def v2_extras_np_to_torch(
    state_dict: dict[str, Any], device: torch.device
) -> dict[str, torch.Tensor]:
    """Converts all present v2+ side-channel arrays from `PyVecEnv` / shard dicts to device tensors."""
    out: dict[str, torch.Tensor] = {}
    for k in V2_EXTRA_KEYS:
        raw = state_dict.get(k)
        if raw is None:
            continue
        dt = torch.long if k in ("unit_id_grid", "buff_bits", "tower_cells") else torch.float32
        if isinstance(raw, torch.Tensor):
            out[k] = raw.to(device=device, dtype=dt, non_blocking=True)
        else:
            arr = np.asarray(raw)
            # Transfer compact integer types over PCIe and cast to int64 on GPU (2-4x less traffic).
            if arr.dtype == np.uint16:
                arr = arr.astype(np.int32)
            out[k] = torch.from_numpy(np.ascontiguousarray(arr)).to(
                device=device, non_blocking=True
            ).to(dtype=dt)
    return out


def slice_v2_extras(
    extras: dict[str, torch.Tensor] | None, idx: Any
) -> dict[str, torch.Tensor] | None:
    if not extras:
        return None
    return {k: v[idx] for k, v in extras.items()}


class Ltd2ActorCritic(nn.Module):
    """Unified 1v1/2v2 Spatial + Entity-Transformer + Residual-MLP Actor-Critic (v1, v2, v2+)."""

    def __init__(self, cfg: PolicyConfig) -> None:
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden_dim

        self.input_proj = nn.Sequential(
            nn.LayerNorm(cfg.obs_dim),
            _ortho_linear(cfg.obs_dim, h),
        )
        self.blocks = nn.ModuleList([_ResBlock(h) for _ in range(cfg.num_blocks)])
        self.final_norm = nn.LayerNorm(h)

        if cfg.use_spatial:
            if cfg.arch_version == "v2":
                self.spatial_encoder: nn.Module | None = _SpatialBoardEncoderV2(cfg)
            else:
                self.spatial_encoder = _SpatialBoardEncoder(cfg)
            self.cell_query: nn.Linear | None = _ortho_linear(h, cfg.spatial_channels, std=0.5)
        else:
            self.spatial_encoder = None
            self.cell_query = None

        if cfg.use_wave_history:
            self.wave_history_encoder: _WaveHistoryEncoder | None = _WaveHistoryEncoder(cfg)
        else:
            self.wave_history_encoder = None

        if cfg.use_entity_transformer and isinstance(self.spatial_encoder, _SpatialBoardEncoderV2):
            self.entity_encoder: _PlacedTowerEntityEncoder | None = _PlacedTowerEntityEncoder(cfg)
        else:
            self.entity_encoder = None

        if cfg.use_spatial_tower_head and cfg.use_spatial:
            self.tower_query: nn.Linear | None = _ortho_linear(h, cfg.spatial_channels, std=0.5)
            self.tower_cell_proj: nn.Linear | None = _ortho_linear(cfg.spatial_channels, h, std=0.5)
        else:
            self.tower_query = None
            self.tower_cell_proj = None

        # Conditional embeddings for auto-regressive sub-heads.
        self.fighter_emb = nn.Embedding(cfg.num_fighters, h)
        self.tower_emb = nn.Embedding(cfg.max_towers, h)
        nn.init.normal_(self.fighter_emb.weight, std=0.05)
        nn.init.normal_(self.tower_emb.weight, std=0.05)

        # Policy heads.
        self.action_type_head = _ortho_linear(h, cfg.num_action_types, std=0.01)
        self.variant_head = _ortho_linear(h, cfg.num_variants, std=0.01)
        self.build_fighter_head = _ortho_linear(h, cfg.num_fighters, std=0.01)
        self.build_cell_head = _ortho_linear(h, cfg.grid_cells, std=0.01)
        self.tower_slot_head = _ortho_linear(h, cfg.max_towers, std=0.01)
        self.upgrade_target_head = _ortho_linear(h, cfg.num_fighters, std=0.01)
        self.merc_head = _ortho_linear(h, cfg.num_mercs, std=0.01)
        self.king_head = _ortho_linear(h, cfg.num_king_researches, std=0.01)
        self.ability_head = _ortho_linear(h, cfg.num_abilities, std=0.01)
        self.spell_head = _ortho_linear(h, cfg.num_spells, std=0.01)
        self.reroll_head = _ortho_linear(h, 2, std=0.01)

        # Critic value head V(s): scalar MSE when value_bins == 1 (v1), HL-Gauss distributional when > 1 (v2).
        v_out = max(1, int(cfg.value_bins))
        self.value_head = nn.Sequential(
            _ortho_linear(h, h // 2),
            nn.SiLU(),
            _ortho_linear(h // 2, v_out, std=0.1 if v_out > 1 else 1.0),
        )
        if v_out > 1:
            centers = torch.linspace(cfg.value_min, cfg.value_max, v_out, dtype=torch.float32)
            bin_width = float(cfg.value_max - cfg.value_min) / float(v_out - 1)
            edges = torch.linspace(
                cfg.value_min - 0.5 * bin_width,
                cfg.value_max + 0.5 * bin_width,
                v_out + 1,
                dtype=torch.float32,
            )
            self.register_buffer("value_bin_centers", centers, persistent=False)
            self.register_buffer("value_bin_edges", edges, persistent=False)
            self._hl_gauss_sigma = float(cfg.hl_gauss_sigma_ratio) * bin_width
        else:
            self._hl_gauss_sigma = 0.0

        # Optional training-only auxiliary head predicting (own_leak_frac, enemy_leak_frac).
        if cfg.aux_leak_head:
            self.aux_leak_head: nn.Module | None = nn.Sequential(
                _ortho_linear(h, max(32, h // 4)),
                nn.SiLU(),
                _ortho_linear(max(32, h // 4), 2, std=0.1),
            )
        else:
            self.aux_leak_head = None

    def value_logits_to_scalar(self, v_raw: torch.Tensor) -> torch.Tensor:
        if self.cfg.value_bins > 1:
            probs = F.softmax(v_raw.float(), dim=-1)
            return (probs * self.value_bin_centers).sum(dim=-1)
        return v_raw.squeeze(-1).float()

    def hl_gauss_target_probs(self, targets: torch.Tensor) -> torch.Tensor:
        y = targets.float().clamp(self.cfg.value_min, self.cfg.value_max)
        denom = self._hl_gauss_sigma * math.sqrt(2.0)
        cdf = 0.5 * (1.0 + torch.erf((self.value_bin_edges.unsqueeze(0) - y.unsqueeze(-1)) / denom))
        probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(0.0)
        return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    def compute_value_loss(
        self,
        v_raw: torch.Tensor,
        targets: torch.Tensor,
        weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.cfg.value_bins > 1:
            target_probs = self.hl_gauss_target_probs(targets)
            log_probs = F.log_softmax(v_raw.float(), dim=-1)
            per_sample = -(target_probs * log_probs).sum(dim=-1)
        else:
            per_sample = (v_raw.squeeze(-1).float() - targets.float()).pow(2)
        if weights is None:
            return per_sample.mean()
        w = weights.float()
        w = w / w.sum().clamp_min(1e-8)
        return (per_sample * w).sum()

    def encode_with_spatial(
        self,
        obs: torch.Tensor,
        unit_id_grid: torch.Tensor | None = None,
        extras: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = self.input_proj(obs)
        for blk in self.blocks:
            x = blk(x)
        h = F.silu(self.final_norm(x))

        uid = (
            extras.get("unit_id_grid")
            if (extras is not None and unit_id_grid is None)
            else unit_id_grid
        )
        buff_bits = extras.get("buff_bits") if extras is not None else None
        buff_stacks = extras.get("buff_stacks") if extras is not None else None
        live_combat = extras.get("live_combat") if extras is not None else None
        wave_history = extras.get("wave_history") if extras is not None else None

        cell_feats: torch.Tensor | None = None
        if self.spatial_encoder is not None:
            if isinstance(self.spatial_encoder, _SpatialBoardEncoderV2):
                need_ent = self.entity_encoder is not None
                out_sp = self.spatial_encoder(
                    obs,
                    unit_id_grid=uid,
                    buff_bits=buff_bits,
                    buff_stacks=buff_stacks,
                    live_combat=live_combat,
                    return_entity_inputs=need_ent,
                )
                if need_ent:
                    spatial_global, cell_feats, cont, resolved_uid, uemb, buff_feats = out_sp
                    h = h + spatial_global + self.entity_encoder(
                        cont, resolved_uid, uemb, buff_feats
                    )
                else:
                    spatial_global, cell_feats = out_sp
                    h = h + spatial_global
            else:
                spatial_global, cell_feats = self.spatial_encoder(obs)
                h = h + spatial_global

        if self.wave_history_encoder is not None:
            h = h + self.wave_history_encoder(
                wave_history, bsz=obs.shape[0], device=obs.device, dtype=h.dtype
            )

        return h, cell_feats

    def encode(
        self,
        obs: torch.Tensor,
        unit_id_grid: torch.Tensor | None = None,
        extras: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        h, _ = self.encode_with_spatial(obs, unit_id_grid=unit_id_grid, extras=extras)
        return h

    def _build_cell_logits(
        self, h_cell: torch.Tensor, cell_feats: torch.Tensor | None
    ) -> torch.Tensor:
        logits = self.build_cell_head(h_cell)
        if cell_feats is not None and self.cell_query is not None:
            q = self.cell_query(h_cell)
            scale = float(self.cfg.spatial_channels) ** -0.5
            logits = logits.float() + torch.einsum("bnc,bc->bn", cell_feats.float(), q.float()) * scale
        return logits

    def _gather_tower_feats(
        self, cell_feats: torch.Tensor, tower_cells: torch.Tensor
    ) -> torch.Tensor:
        tc = tower_cells.to(device=cell_feats.device, dtype=torch.long)
        valid = (tc >= 0) & (tc < self.cfg.grid_cells)
        safe_tc = tc.clamp(0, self.cfg.grid_cells - 1).unsqueeze(-1).expand(
            -1, -1, cell_feats.shape[-1]
        )
        gathered = cell_feats.gather(1, safe_tc)
        return gathered * valid.to(dtype=gathered.dtype).unsqueeze(-1)

    def _tower_slot_logits(
        self,
        h_t: torch.Tensor,
        cell_feats_t: torch.Tensor | None,
        tower_cells_t: torch.Tensor | None,
    ) -> torch.Tensor:
        logits = self.tower_slot_head(h_t)
        if cell_feats_t is not None and self.tower_query is not None and tower_cells_t is not None:
            t_feats = self._gather_tower_feats(cell_feats_t, tower_cells_t)
            q = self.tower_query(h_t)
            scale = float(self.cfg.spatial_channels) ** -0.5
            logits = logits.float() + torch.einsum("bmc,bc->bm", t_feats.float(), q.float()) * scale
        return logits

    def _tower_cond_hidden(
        self,
        h_sub: torch.Tensor,
        t_slot: torch.Tensor,
        cell_feats_sub: torch.Tensor | None,
        tower_cells_sub: torch.Tensor | None,
    ) -> torch.Tensor:
        h_cond = h_sub + self.tower_emb(t_slot)
        if (
            cell_feats_sub is not None
            and self.tower_cell_proj is not None
            and tower_cells_sub is not None
        ):
            t_feats = self._gather_tower_feats(cell_feats_sub, tower_cells_sub)
            idx_s = t_slot.view(-1, 1, 1).expand(-1, 1, t_feats.shape[-1])
            chosen_feat = t_feats.gather(1, idx_s).squeeze(1)
            h_cond = h_cond + self.tower_cell_proj(chosen_feat.to(dtype=h_cond.dtype))
        return h_cond

    def value(
        self,
        obs: torch.Tensor,
        unit_id_grid: torch.Tensor | None = None,
        extras: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        v_raw = self.value_head(self.encode(obs, unit_id_grid=unit_id_grid, extras=extras))
        return self.value_logits_to_scalar(v_raw)

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        masks: dict[str, torch.Tensor],
        deterministic: bool = False,
        need_entropy: bool = True,
        temperature: float = 1.0,
        unit_id_grid: torch.Tensor | None = None,
        extras: dict[str, torch.Tensor] | None = None,
        sub_ent_weight: float = 0.1,
        precomputed_encoded: tuple[torch.Tensor, torch.Tensor | None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Samples a guaranteed-legal factored action `(atype, arg0, arg1, log_prob, entropy, value)`."""
        if precomputed_encoded is not None:
            h, cell_feats = precomputed_encoded
        else:
            h, cell_feats = self.encode_with_spatial(obs, unit_id_grid=unit_id_grid, extras=extras)
        tower_cells = extras.get("tower_cells") if extras is not None else None
        value = self.value_logits_to_scalar(self.value_head(h))
        bsz = obs.shape[0]
        device = obs.device

        at_logits = self.action_type_head(h)
        atype, total_lp, total_ent = _sample_or_argmax(
            at_logits,
            masks["action_types"],
            deterministic,
            need_entropy=need_entropy,
            temperature=temperature,
        )

        arg0 = torch.zeros(bsz, dtype=torch.long, device=device)
        arg1 = torch.zeros(bsz, dtype=torch.long, device=device)

        # Single 14-int GPU->CPU sync skips launching unused sub-heads on Pass/Worker steps.
        counts = torch.bincount(atype, minlength=self.cfg.num_action_types).cpu().tolist()

        # Head 1: ChooseVariant
        if counts[ActionType.CHOOSE_VARIANT]:
            idx = (atype == ActionType.CHOOSE_VARIANT).nonzero(as_tuple=True)[0]
            v_idx, v_lp, v_ent = _sample_or_argmax(
                self.variant_head(h[idx]),
                masks["variants"][idx],
                deterministic,
                need_entropy=need_entropy,
                temperature=temperature,
                normalize_entropy=True,
            )
            arg0[idx] = v_idx
            total_lp[idx] += v_lp
            if need_entropy:
                total_ent[idx] += sub_ent_weight * v_ent

        # Head 2: Build (fighter -> cell conditioned on fighter + 2D spatial cell features)
        if counts[ActionType.BUILD]:
            idx = (atype == ActionType.BUILD).nonzero(as_tuple=True)[0]
            h_bld = h[idx]
            f_idx, f_lp, f_ent = _sample_or_argmax(
                self.build_fighter_head(h_bld),
                masks["build_fighters"][idx],
                deterministic,
                need_entropy=need_entropy,
                temperature=temperature,
                normalize_entropy=True,
            )
            h_cell = h_bld + self.fighter_emb(f_idx.clamp(max=self.cfg.num_fighters - 1))
            cf_sub = cell_feats[idx] if cell_feats is not None else None
            c_idx, c_lp, c_ent = _sample_or_argmax(
                self._build_cell_logits(h_cell, cf_sub),
                masks["build_cells"][idx],
                deterministic,
                need_entropy=need_entropy,
                temperature=temperature,
                normalize_entropy=True,
            )
            arg0[idx] = f_idx
            arg1[idx] = c_idx
            total_lp[idx] += f_lp + c_lp
            if need_entropy:
                total_ent[idx] += 0.5 * sub_ent_weight * (f_ent + c_ent)

        # Heads 3, 4, 5, 9, 11: tower-targeted actions
        any_tower = (
            counts[ActionType.UPGRADE]
            + counts[ActionType.SELL]
            + counts[ActionType.DOWNGRADE]
            + counts[ActionType.USE_TOWER_ABILITY]
            + counts[ActionType.PLACE_CHAMPION]
        )
        if any_tower:
            m_tower = (
                (atype == ActionType.UPGRADE)
                | (atype == ActionType.SELL)
                | (atype == ActionType.DOWNGRADE)
                | (atype == ActionType.USE_TOWER_ABILITY)
                | (atype == ActionType.PLACE_CHAMPION)
            )
            idx_t = m_tower.nonzero(as_tuple=True)[0]
            at_sub = atype[idx_t]
            tower_mask = torch.zeros((idx_t.shape[0], self.cfg.max_towers), dtype=torch.bool, device=device)
            tower_mask = torch.where(
                (at_sub == ActionType.UPGRADE).unsqueeze(-1),
                masks["upgrade_targets"][idx_t].any(dim=-1),
                tower_mask,
            )
            tower_mask = torch.where(
                (at_sub == ActionType.SELL).unsqueeze(-1),
                masks["sell_towers"][idx_t],
                tower_mask,
            )
            tower_mask = torch.where(
                (at_sub == ActionType.DOWNGRADE).unsqueeze(-1),
                masks["downgrade_towers"][idx_t],
                tower_mask,
            )
            tower_mask = torch.where(
                (at_sub == ActionType.USE_TOWER_ABILITY).unsqueeze(-1),
                masks["tower_abilities"][idx_t].any(dim=-1),
                tower_mask,
            )
            tower_mask = torch.where(
                (at_sub == ActionType.PLACE_CHAMPION).unsqueeze(-1),
                masks["champion_towers"][idx_t],
                tower_mask,
            )
            cf_t = cell_feats[idx_t] if cell_feats is not None else None
            tc_t = tower_cells[idx_t] if tower_cells is not None else None
            t_idx, t_lp, t_ent = _sample_or_argmax(
                self._tower_slot_logits(h[idx_t], cf_t, tc_t),
                tower_mask,
                deterministic,
                need_entropy=need_entropy,
                temperature=temperature,
                normalize_entropy=True,
            )
            arg0[idx_t] = t_idx
            total_lp[idx_t] += t_lp
            if need_entropy:
                is_two_head = (at_sub == ActionType.UPGRADE) | (at_sub == ActionType.USE_TOWER_ABILITY)
                w_t = torch.where(is_two_head, 0.5 * sub_ent_weight, sub_ent_weight)
                total_ent[idx_t] += w_t * t_ent

            if counts[ActionType.UPGRADE]:
                idx_u = (atype == ActionType.UPGRADE).nonzero(as_tuple=True)[0]
                tu = arg0[idx_u].clamp(max=self.cfg.max_towers - 1)
                cf_u = cell_feats[idx_u] if cell_feats is not None else None
                tc_u = tower_cells[idx_u] if tower_cells is not None else None
                h_u = self._tower_cond_hidden(h[idx_u], tu, cf_u, tc_u)
                u_idx, u_lp, u_ent = _sample_or_argmax(
                    self.upgrade_target_head(h_u),
                    masks["upgrade_targets"][idx_u, tu],
                    deterministic,
                    need_entropy=need_entropy,
                    temperature=temperature,
                    normalize_entropy=True,
                )
                arg1[idx_u] = u_idx
                total_lp[idx_u] += u_lp
                if need_entropy:
                    total_ent[idx_u] += 0.5 * sub_ent_weight * u_ent

            if counts[ActionType.USE_TOWER_ABILITY]:
                idx_a = (atype == ActionType.USE_TOWER_ABILITY).nonzero(as_tuple=True)[0]
                ta = arg0[idx_a].clamp(max=self.cfg.max_towers - 1)
                cf_a = cell_feats[idx_a] if cell_feats is not None else None
                tc_a = tower_cells[idx_a] if tower_cells is not None else None
                h_a = self._tower_cond_hidden(h[idx_a], ta, cf_a, tc_a)
                a_idx, a_lp, a_ent = _sample_or_argmax(
                    self.ability_head(h_a),
                    masks["tower_abilities"][idx_a, ta],
                    deterministic,
                    need_entropy=need_entropy,
                    temperature=temperature,
                    normalize_entropy=True,
                )
                arg1[idx_a] = a_idx
                total_lp[idx_a] += a_lp
                if need_entropy:
                    total_ent[idx_a] += 0.5 * sub_ent_weight * a_ent

        # Heads 7, 8, 10, 12: HireMerc, ResearchKing, ChooseSpell, Reroll
        for at_id, head, mask_key in (
            (ActionType.HIRE_MERC, self.merc_head, "mercs"),
            (ActionType.RESEARCH_KING, self.king_head, "king_researches"),
            (ActionType.CHOOSE_SPELL, self.spell_head, "spells"),
            (ActionType.REROLL, self.reroll_head, "reroll_modes"),
        ):
            if counts[at_id]:
                idx = (atype == at_id).nonzero(as_tuple=True)[0]
                si, slp, sent = _sample_or_argmax(
                    head(h[idx]),
                    masks[mask_key][idx],
                    deterministic,
                    need_entropy=need_entropy,
                    temperature=temperature,
                    normalize_entropy=True,
                )
                arg0[idx] = si
                total_lp[idx] += slp
                if need_entropy:
                    total_ent[idx] += sub_ent_weight * sent

        return atype, arg0, arg1, total_lp, total_ent, value

    def evaluate_actions_rich(
        self,
        obs: torch.Tensor,
        masks: dict[str, torch.Tensor],
        atype: torch.Tensor,
        arg0: torch.Tensor,
        arg1: torch.Tensor,
        temperature: float = 1.0,
        unit_id_grid: torch.Tensor | None = None,
        extras: dict[str, torch.Tensor] | None = None,
        sub_ent_weight: float = 0.1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Evaluates `(log_prob, entropy, value, value_raw, aux_leak_logits, at_logits)` in a single pass."""
        h, cell_feats = self.encode_with_spatial(obs, unit_id_grid=unit_id_grid, extras=extras)
        tower_cells = extras.get("tower_cells") if extras is not None else None
        v_raw = self.value_head(h)
        value = self.value_logits_to_scalar(v_raw)
        aux_leak = self.aux_leak_head(h).float() if self.aux_leak_head is not None else None
        bsz = obs.shape[0]
        device = obs.device

        all_true = torch.ones(bsz, dtype=torch.bool, device=device)
        at_logits = self.action_type_head(h)
        total_lp, total_ent, _ = _eval_head(
            at_logits, masks["action_types"], atype, all_true, temperature=temperature
        )

        counts = torch.bincount(atype, minlength=self.cfg.num_action_types).cpu().tolist()

        # ChooseVariant
        if counts[ActionType.CHOOSE_VARIANT]:
            idx = (atype == ActionType.CHOOSE_VARIANT).nonzero(as_tuple=True)[0]
            all_sub = torch.ones(idx.shape[0], dtype=torch.bool, device=device)
            lp, ent, _ = _eval_head(
                self.variant_head(h[idx]),
                masks["variants"][idx],
                arg0[idx],
                all_sub,
                temperature=temperature,
                normalize_entropy=True,
            )
            total_lp = total_lp.index_add(0, idx, lp)
            total_ent = total_ent.index_add(0, idx, sub_ent_weight * ent)

        # Build
        if counts[ActionType.BUILD]:
            idx = (atype == ActionType.BUILD).nonzero(as_tuple=True)[0]
            all_sub = torch.ones(idx.shape[0], dtype=torch.bool, device=device)
            h_bld = h[idx]
            a0_sub = arg0[idx]
            lp_f, ent_f, _ = _eval_head(
                self.build_fighter_head(h_bld),
                masks["build_fighters"][idx],
                a0_sub,
                all_sub,
                temperature=temperature,
                normalize_entropy=True,
            )
            h_cell = h_bld + self.fighter_emb(a0_sub.clamp(min=0, max=self.cfg.num_fighters - 1))
            cf_sub = cell_feats[idx] if cell_feats is not None else None
            lp_c, ent_c, _ = _eval_head(
                self._build_cell_logits(h_cell, cf_sub),
                masks["build_cells"][idx],
                arg1[idx],
                all_sub,
                temperature=temperature,
                normalize_entropy=True,
            )
            total_lp = total_lp.index_add(0, idx, lp_f + lp_c)
            total_ent = total_ent.index_add(0, idx, 0.5 * sub_ent_weight * (ent_f + ent_c))

        # Tower slot head & conditional Upgrade/Ability heads
        any_tower = (
            counts[ActionType.UPGRADE]
            + counts[ActionType.SELL]
            + counts[ActionType.DOWNGRADE]
            + counts[ActionType.USE_TOWER_ABILITY]
            + counts[ActionType.PLACE_CHAMPION]
        )
        if any_tower:
            m_tower = (
                (atype == ActionType.UPGRADE)
                | (atype == ActionType.SELL)
                | (atype == ActionType.DOWNGRADE)
                | (atype == ActionType.USE_TOWER_ABILITY)
                | (atype == ActionType.PLACE_CHAMPION)
            )
            idx_t = m_tower.nonzero(as_tuple=True)[0]
            at_sub = atype[idx_t]
            all_sub_t = torch.ones(idx_t.shape[0], dtype=torch.bool, device=device)
            tower_mask = torch.zeros((idx_t.shape[0], self.cfg.max_towers), dtype=torch.bool, device=device)
            tower_mask = torch.where(
                (at_sub == ActionType.UPGRADE).unsqueeze(-1),
                masks["upgrade_targets"][idx_t].any(dim=-1),
                tower_mask,
            )
            tower_mask = torch.where(
                (at_sub == ActionType.SELL).unsqueeze(-1),
                masks["sell_towers"][idx_t],
                tower_mask,
            )
            tower_mask = torch.where(
                (at_sub == ActionType.DOWNGRADE).unsqueeze(-1),
                masks["downgrade_towers"][idx_t],
                tower_mask,
            )
            tower_mask = torch.where(
                (at_sub == ActionType.USE_TOWER_ABILITY).unsqueeze(-1),
                masks["tower_abilities"][idx_t].any(dim=-1),
                tower_mask,
            )
            tower_mask = torch.where(
                (at_sub == ActionType.PLACE_CHAMPION).unsqueeze(-1),
                masks["champion_towers"][idx_t],
                tower_mask,
            )
            cf_t = cell_feats[idx_t] if cell_feats is not None else None
            tc_t = tower_cells[idx_t] if tower_cells is not None else None
            lp_t, ent_t, _ = _eval_head(
                self._tower_slot_logits(h[idx_t], cf_t, tc_t),
                tower_mask,
                arg0[idx_t],
                all_sub_t,
                temperature=temperature,
                normalize_entropy=True,
            )
            is_two_head = (at_sub == ActionType.UPGRADE) | (at_sub == ActionType.USE_TOWER_ABILITY)
            w_t = torch.where(is_two_head, 0.5 * sub_ent_weight, sub_ent_weight)
            total_lp = total_lp.index_add(0, idx_t, lp_t)
            total_ent = total_ent.index_add(0, idx_t, w_t * ent_t)

            if counts[ActionType.UPGRADE]:
                idx_u = (atype == ActionType.UPGRADE).nonzero(as_tuple=True)[0]
                all_sub_u = torch.ones(idx_u.shape[0], dtype=torch.bool, device=device)
                tu = arg0[idx_u].clamp(min=0, max=self.cfg.max_towers - 1)
                cf_u = cell_feats[idx_u] if cell_feats is not None else None
                tc_u = tower_cells[idx_u] if tower_cells is not None else None
                h_u = self._tower_cond_hidden(h[idx_u], tu, cf_u, tc_u)
                lp_u, ent_u, _ = _eval_head(
                    self.upgrade_target_head(h_u),
                    masks["upgrade_targets"][idx_u, tu],
                    arg1[idx_u],
                    all_sub_u,
                    temperature=temperature,
                    normalize_entropy=True,
                )
                total_lp = total_lp.index_add(0, idx_u, lp_u)
                total_ent = total_ent.index_add(0, idx_u, 0.5 * sub_ent_weight * ent_u)

            if counts[ActionType.USE_TOWER_ABILITY]:
                idx_a = (atype == ActionType.USE_TOWER_ABILITY).nonzero(as_tuple=True)[0]
                all_sub_a = torch.ones(idx_a.shape[0], dtype=torch.bool, device=device)
                ta = arg0[idx_a].clamp(min=0, max=self.cfg.max_towers - 1)
                cf_a = cell_feats[idx_a] if cell_feats is not None else None
                tc_a = tower_cells[idx_a] if tower_cells is not None else None
                h_a = self._tower_cond_hidden(h[idx_a], ta, cf_a, tc_a)
                lp_a, ent_a, _ = _eval_head(
                    self.ability_head(h_a),
                    masks["tower_abilities"][idx_a, ta],
                    arg1[idx_a],
                    all_sub_a,
                    temperature=temperature,
                    normalize_entropy=True,
                )
                total_lp = total_lp.index_add(0, idx_a, lp_a)
                total_ent = total_ent.index_add(0, idx_a, 0.5 * sub_ent_weight * ent_a)

        # HireMerc, ResearchKing, ChooseSpell, Reroll
        for at_id, head, mask_key in (
            (ActionType.HIRE_MERC, self.merc_head, "mercs"),
            (ActionType.RESEARCH_KING, self.king_head, "king_researches"),
            (ActionType.CHOOSE_SPELL, self.spell_head, "spells"),
            (ActionType.REROLL, self.reroll_head, "reroll_modes"),
        ):
            if counts[at_id]:
                idx = (atype == at_id).nonzero(as_tuple=True)[0]
                all_sub = torch.ones(idx.shape[0], dtype=torch.bool, device=device)
                lp_k, ent_k, _ = _eval_head(
                    head(h[idx]),
                    masks[mask_key][idx],
                    arg0[idx],
                    all_sub,
                    temperature=temperature,
                    normalize_entropy=True,
                )
                total_lp = total_lp.index_add(0, idx, lp_k)
                total_ent = total_ent.index_add(0, idx, sub_ent_weight * ent_k)

        return total_lp, total_ent, value, v_raw, aux_leak, at_logits

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        masks: dict[str, torch.Tensor],
        atype: torch.Tensor,
        arg0: torch.Tensor,
        arg1: torch.Tensor,
        temperature: float = 1.0,
        unit_id_grid: torch.Tensor | None = None,
        extras: dict[str, torch.Tensor] | None = None,
        sub_ent_weight: float = 0.1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluates `(log_prob, entropy, value)` for a batch of actions."""
        total_lp, total_ent, value, _, _, _ = self.evaluate_actions_rich(
            obs,
            masks,
            atype,
            arg0,
            arg1,
            temperature=temperature,
            unit_id_grid=unit_id_grid,
            extras=extras,
            sub_ent_weight=sub_ent_weight,
        )
        return total_lp, total_ent, value

    def masked_distillation_loss(
        self,
        obs: torch.Tensor,
        masks: dict[str, torch.Tensor],
        atype: torch.Tensor,
        arg0: torch.Tensor,
        arg1: torch.Tensor,
        weights: torch.Tensor | None = None,
        value_target: torch.Tensor | None = None,
        value_coef: float = 0.25,
        unit_id_grid: torch.Tensor | None = None,
        extras: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Computes weighted forward-KL distillation NLL over masked factored targets + critic loss."""
        lp, ent, _val, v_raw, _, _ = self.evaluate_actions_rich(
            obs, masks, atype, arg0, arg1, unit_id_grid=unit_id_grid, extras=extras
        )
        if weights is not None:
            w = weights.float().clamp_min(0.0)
            nll = -(lp * w).sum() / w.sum().clamp_min(1e-8)
        else:
            nll = -lp.mean()
        loss = nll
        v_loss_val = 0.0
        if value_target is not None and value_coef > 0.0:
            v_loss = self.compute_value_loss(v_raw, value_target)
            loss = loss + value_coef * v_loss
            v_loss_val = float(v_loss.item())
        return loss, {
            "loss": float(loss.item()),
            "nll": float(nll.item()),
            "v_loss": v_loss_val,
            "entropy": float(ent.mean().item()),
        }

    def soft_teacher_distillation_loss(
        self,
        teacher: "Ltd2ActorCritic | None",
        obs: torch.Tensor,
        masks: dict[str, torch.Tensor],
        atype: torch.Tensor,
        arg0: torch.Tensor,
        arg1: torch.Tensor,
        temperature: float = 1.75,
        value_target: torch.Tensor | None = None,
        value_coef: float = 0.5,
        sub_nll_coef: float = 0.5,
        unit_id_grid: torch.Tensor | None = None,
        extras: dict[str, torch.Tensor] | None = None,
        teacher_at_probs: torch.Tensor | None = None,
        teacher_val: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Soft warm-start distillation from a teacher at elevated temperature `T` (prevents sharp habit lock-in).

        Matches masked teacher action-type soft probabilities `softmax(logits_T / T)` via forward KL,
        plus gentle temperature-scaled NLL on sampled teacher actions and HL-Gauss/MSE critic matching.
        When `teacher_at_probs` (and `teacher_val` or `value_target`) are precomputed, skips running `teacher`.
        """
        if teacher_at_probs is not None and (teacher_val is not None or value_target is not None or value_coef <= 0.0):
            t_at_probs = teacher_at_probs.float()
            has_v = masks["action_types"].any(dim=-1)
            t_val = (
                value_target.float()
                if value_target is not None
                else (
                    teacher_val.float()
                    if teacher_val is not None
                    else torch.zeros(obs.shape[0], device=obs.device, dtype=torch.float32)
                )
            )
        else:
            if teacher is None:
                raise ValueError("teacher must be provided when teacher_at_probs/teacher_val are not precomputed")
            with torch.no_grad():
                t_h = teacher.encode(obs, unit_id_grid=unit_id_grid, extras=extras)
                t_at_logits, has_v = _safe_masked_logits(
                    teacher.action_type_head(t_h), masks["action_types"], temperature=temperature
                )
                t_at_probs = F.softmax(t_at_logits, dim=-1)
                t_val = (
                    value_target.float()
                    if value_target is not None
                    else teacher.value_logits_to_scalar(teacher.value_head(t_h))
                )

        lp, ent, _val, v_raw, _, s_at_raw = self.evaluate_actions_rich(
            obs,
            masks,
            atype,
            arg0,
            arg1,
            temperature=1.0,
            unit_id_grid=unit_id_grid,
            extras=extras,
        )
        s_at_logits, _ = _safe_masked_logits(s_at_raw, masks["action_types"], temperature=1.0)
        s_at_lp = F.log_softmax(s_at_logits, dim=-1)
        soft_at_ce = -(t_at_probs * s_at_lp).sum(dim=-1)
        soft_at_ce = torch.where(has_v, soft_at_ce, torch.zeros_like(soft_at_ce)).mean()

        # Sub-head + joint action NLL on teacher's temperature-sampled actions.
        joint_nll = -lp.mean()
        v_loss = self.compute_value_loss(v_raw, t_val) if value_coef > 0.0 else torch.zeros_like(soft_at_ce)
        loss = soft_at_ce + sub_nll_coef * joint_nll + value_coef * v_loss
        return loss, {
            "loss": float(loss.item()),
            "soft_at_ce": float(soft_at_ce.item()),
            "joint_nll": float(joint_nll.item()),
            "v_loss": float(v_loss.item()),
            "entropy": float(ent.mean().item()),
        }

    def soft_label_distillation_loss(
        self,
        obs: torch.Tensor,
        masks: dict[str, torch.Tensor],
        atype: torch.Tensor,
        arg0: torch.Tensor,
        arg1: torch.Tensor,
        label_smoothing: float = 0.10,
        value_target: torch.Tensor | None = None,
        value_valid: torch.Tensor | None = None,
        value_coef: float = 0.25,
        sub_nll_coef: float = 0.5,
        unit_id_grid: torch.Tensor | None = None,
        extras: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Soft warm-start distillation from hard actions (e.g. PlatinumBot) with masked label smoothing."""
        lp, ent, _val, v_raw, _, s_at_raw = self.evaluate_actions_rich(
            obs,
            masks,
            atype,
            arg0,
            arg1,
            temperature=1.0,
            unit_id_grid=unit_id_grid,
            extras=extras,
        )
        mask_at = masks["action_types"]
        eps = float(max(0.0, min(0.5, label_smoothing)))
        num_at = s_at_raw.shape[-1]
        one_hot = F.one_hot(atype.clamp(0, num_at - 1), num_classes=num_at).float()
        uniform_legal = mask_at.float() / mask_at.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        smooth_at_probs = (1.0 - eps) * one_hot + eps * uniform_legal

        s_at_logits, has_v = _safe_masked_logits(s_at_raw, mask_at, temperature=1.0)
        soft_at_ce = -(smooth_at_probs * F.log_softmax(s_at_logits, dim=-1)).sum(dim=-1)
        soft_at_ce = torch.where(has_v, soft_at_ce, torch.zeros_like(soft_at_ce)).mean()

        joint_nll = -lp.mean()
        v_loss = torch.zeros_like(soft_at_ce)
        if value_target is not None and value_coef > 0.0:
            if value_valid is not None:
                if bool(value_valid.any()):
                    v_loss = self.compute_value_loss(v_raw[value_valid], value_target[value_valid])
            else:
                v_loss = self.compute_value_loss(v_raw, value_target)

        loss = soft_at_ce + sub_nll_coef * joint_nll + value_coef * v_loss
        return loss, {
            "loss": float(loss.item()),
            "soft_at_ce": float(soft_at_ce.item()),
            "joint_nll": float(joint_nll.item()),
            "v_loss": float(v_loss.item()),
            "entropy": float(ent.mean().item()),
        }

    def bc_loss(
        self,
        obs: torch.Tensor,
        atype: torch.Tensor,
        arg0: torch.Tensor,
        arg1: torch.Tensor,
        value_target: torch.Tensor,
        value_coef: float = 0.5,
        unit_id_grid: torch.Tensor | None = None,
        extras: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Unmasked supervised cross-entropy across active heads + critic loss for BC pretraining."""
        h, cell_feats = self.encode_with_spatial(obs, unit_id_grid=unit_id_grid, extras=extras)
        tower_cells = extras.get("tower_cells") if extras is not None else None
        v_raw = self.value_head(h)

        ce_type = F.cross_entropy(self.action_type_head(h).float(), atype)
        total_sub_ce = torch.zeros_like(ce_type)
        total_sub_cnt = 0

        def _add_ce(logits: torch.Tensor, target: torch.Tensor, active: torch.Tensor) -> None:
            nonlocal total_sub_ce, total_sub_cnt
            if active.any():
                idx = active.nonzero(as_tuple=False).squeeze(-1)
                valid_t = target[idx].clamp(min=0, max=logits.shape[-1] - 1)
                total_sub_ce = total_sub_ce + F.cross_entropy(logits[idx].float(), valid_t, reduction="sum")
                total_sub_cnt += int(idx.numel())

        _add_ce(self.variant_head(h), arg0, atype == ActionType.CHOOSE_VARIANT)
        m_bld = atype == ActionType.BUILD
        _add_ce(self.build_fighter_head(h), arg0, m_bld)
        h_cell = h + self.fighter_emb(arg0.clamp(min=0, max=self.cfg.num_fighters - 1))
        _add_ce(self._build_cell_logits(h_cell, cell_feats), arg1, m_bld)

        m_upg = atype == ActionType.UPGRADE
        t_slot = arg0.clamp(min=0, max=self.cfg.max_towers - 1)
        h_tower = self._tower_cond_hidden(h, t_slot, cell_feats, tower_cells)
        _add_ce(self._tower_slot_logits(h, cell_feats, tower_cells), arg0, m_upg)
        _add_ce(self.upgrade_target_head(h_tower), arg1, m_upg)

        _add_ce(self.merc_head(h), arg0, atype == ActionType.HIRE_MERC)
        _add_ce(self.king_head(h), arg0, atype == ActionType.RESEARCH_KING)
        _add_ce(self.spell_head(h), arg0, atype == ActionType.CHOOSE_SPELL)

        sub_loss = total_sub_ce / max(1, total_sub_cnt)
        v_loss = self.compute_value_loss(v_raw, value_target)
        loss = ce_type + sub_loss + value_coef * v_loss
        with torch.no_grad():
            acc = (self.action_type_head(h).argmax(dim=-1) == atype).float().mean().item()
        return loss, {
            "loss": float(loss.item()),
            "ce_type": float(ce_type.item()),
            "ce_sub": float(sub_loss.item()),
            "v_loss": float(v_loss.item()),
            "type_acc": float(acc),
        }

    def action_type_log_probs(
        self,
        obs: torch.Tensor,
        masks: dict[str, torch.Tensor],
        unit_id_grid: torch.Tensor | None = None,
        extras: dict[str, torch.Tensor] | None = None,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns `(masked_log_probs, has_valid_action)` for the action-type head."""
        logits, has_v = _safe_masked_logits(
            self.action_type_head(self.encode(obs, unit_id_grid=unit_id_grid, extras=extras)),
            masks["action_types"],
            temperature=temperature,
        )
        return F.log_softmax(logits, dim=-1), has_v

    def ref_action_log_probs(
        self,
        obs: torch.Tensor,
        masks: dict[str, torch.Tensor],
        atype: torch.Tensor,
        arg0: torch.Tensor,
        arg1: torch.Tensor,
        temperature: float = 1.0,
        unit_id_grid: torch.Tensor | None = None,
        extras: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(ref_at_log_probs, has_valid_action, ref_sub_log_prob)` in one forward pass.

        `ref_sub_log_prob` is `log pi_ref(arg0, arg1 | atype, s)` for the taken action, enabling
        unbiased k3 KL regularization across all sub-heads (`build_fighter`, `build_cell`,
        `upgrade_target`, `merc`, `king`, `ability`, `spell`, etc.) with zero extra PPO passes.
        """
        joint_lp, _ent, _val, _v_raw, _aux, at_raw = self.evaluate_actions_rich(
            obs,
            masks,
            atype,
            arg0,
            arg1,
            temperature=temperature,
            unit_id_grid=unit_id_grid,
            extras=extras,
            sub_ent_weight=0.0,
        )
        at_logits, has_v = _safe_masked_logits(at_raw, masks["action_types"], temperature=temperature)
        at_lp = F.log_softmax(at_logits, dim=-1)
        idx = torch.arange(obs.shape[0], device=obs.device)
        at_taken_lp = at_lp[idx, atype.clamp(0, at_lp.shape[-1] - 1)]
        sub_lp = joint_lp.float() - at_taken_lp.float()
        return at_lp, has_v, sub_lp

    @staticmethod
    def kl_full_action_from_eval(
        cur_at_logits: torch.Tensor,
        cur_joint_lp: torch.Tensor,
        atype: torch.Tensor,
        ref_at_lp: torch.Tensor,
        ref_sub_lp: torch.Tensor,
        mask_at: torch.Tensor,
        has_v: torch.Tensor,
        temperature: float = 1.0,
        sub_kl_weight: float = 1.0,
    ) -> torch.Tensor:
        """Exact masked KL on `action_type` + Schulman k3 KL on all conditional sub-heads."""
        cur_logits, _ = _safe_masked_logits(cur_at_logits, mask_at, temperature=temperature)
        cur_at_lp = F.log_softmax(cur_logits, dim=-1)
        cur_p = cur_at_lp.exp()
        kl_at = (cur_p * (cur_at_lp - ref_at_lp)).sum(dim=-1)
        if sub_kl_weight > 0.0:
            idx = torch.arange(cur_at_logits.shape[0], device=cur_at_logits.device)
            cur_at_taken = cur_at_lp[idx, atype.clamp(0, cur_at_lp.shape[-1] - 1)]
            cur_sub_lp = cur_joint_lp.float() - cur_at_taken.float()
            log_r = (ref_sub_lp.float() - cur_sub_lp).clamp(min=-20.0)
            # C1-smooth Schulman k3 KL with linear tail above log_r=2.0 (prevents exp blowup and dead gradients).
            log_r_c = log_r.clamp(max=2.0)
            kl_sub = ((log_r_c.exp() - 1.0 - log_r_c) + (math.e**2 - 1.0) * (log_r - log_r_c)).clamp_min(0.0)
            kl = kl_at + float(sub_kl_weight) * kl_sub
        else:
            kl = kl_at
        return torch.where(has_v, kl, torch.zeros_like(kl)).mean()

    @staticmethod
    def kl_action_type_from_logits(
        cur_at_logits: torch.Tensor,
        ref_lp: torch.Tensor,
        mask_at: torch.Tensor,
        has_v: torch.Tensor,
    ) -> torch.Tensor:
        """Computes mean masked KL(pi || ref_pi) reusing already-computed `cur_at_logits` and `ref_lp`."""
        cur_logits, _ = _safe_masked_logits(cur_at_logits, mask_at)
        cur_lp = F.log_softmax(cur_logits, dim=-1)
        cur_p = cur_lp.exp()
        kl = (cur_p * (cur_lp - ref_lp)).sum(dim=-1)
        return torch.where(has_v, kl, torch.zeros_like(kl)).mean()

    def kl_action_type_to(
        self,
        ref_model: "Ltd2ActorCritic",
        obs: torch.Tensor,
        masks: dict[str, torch.Tensor],
        unit_id_grid: torch.Tensor | None = None,
        extras: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Computes mean masked KL(pi || ref_pi) on the action-type distribution."""
        with torch.no_grad():
            ref_lp, has_v = ref_model.action_type_log_probs(
                obs, masks, unit_id_grid=unit_id_grid, extras=extras
            )
        cur_logits = self.action_type_head(
            self.encode(obs, unit_id_grid=unit_id_grid, extras=extras)
        )
        return self.kl_action_type_from_logits(cur_logits, ref_lp, masks["action_types"], has_v)


def transfer_v2_to_v3_weights(
    src: Ltd2ActorCritic,
    dst_cfg: PolicyConfig,
    device: torch.device | str | None = None,
) -> Ltd2ActorCritic:
    """Warm-starts a `v3` half-tile (`27x17 = 459`) model from a trained `v2+` (`14x9 = 126`) model.

    Because `27 = 2*14 - 1` and `17 = 2*9 - 1`, `align_corners=True` bilinear interpolation maps
    every full-tile `(r, c)` exactly onto even half-tile `(2*r, 2*c)` while smoothly interpolating
    the intermediate half-tile offsets. All shared trunk, CNN, Entity Transformer, wave-history,
    and non-cell head weights copy verbatim.
    """
    scfg = src.cfg
    if (scfg.grid_rows, scfg.grid_cols) != (14, 9):
        raise ValueError(
            f"transfer_v2_to_v3_weights expects a 14x9 source model, got {scfg.grid_rows}x{scfg.grid_cols}"
        )
    if (dst_cfg.grid_rows, dst_cfg.grid_cols) != (27, 17):
        raise ValueError(
            f"transfer_v2_to_v3_weights expects a 27x17 destination config, got {dst_cfg.grid_rows}x{dst_cfg.grid_cols}"
        )
    target_dev = next(src.parameters()).device if device is None else torch.device(device)
    dst = Ltd2ActorCritic(dst_cfg).to(target_dev)

    src_sd = src.state_dict()
    dst_sd = dst.state_dict()

    with torch.no_grad():
        for k, v in src_sd.items():
            if k in dst_sd and dst_sd[k].shape == v.shape:
                dst_sd[k].copy_(v.to(device=target_dev, dtype=dst_sd[k].dtype))

        # 1. Transfer `input_proj` (`Sequential(LayerNorm(obs_dim), Linear(obs_dim, H))`):
        #    - `input_proj.0.weight` & `input_proj.0.bias`: `(obs_dim,)` -> `(obs_dim_v3,)`
        #    - `input_proj.1.weight`: `(H, obs_dim)` -> `(H, obs_dim_v3)`
        s_blocks = [
            (scfg.self_grid_offset, scfg.grid_cells * 5, 5),
            (scfg.ally_grid_offset, scfg.grid_cells * 4, 4),
            (scfg.enemy1_grid_offset, scfg.grid_cells * 3, 3),
            (scfg.enemy2_grid_offset, scfg.grid_cells * 3, 3),
        ]
        d_blocks = [
            (dst_cfg.self_grid_offset, dst_cfg.grid_cells * 5, 5),
            (dst_cfg.ally_grid_offset, dst_cfg.grid_cells * 4, 4),
            (dst_cfg.enemy1_grid_offset, dst_cfg.grid_cells * 3, 3),
            (dst_cfg.enemy2_grid_offset, dst_cfg.grid_cells * 3, 3),
        ]

        def _transfer_obs_axis(w_src_2d: torch.Tensor) -> torch.Tensor:
            """Transfers `(R, obs_dim_v2)` -> `(R, obs_dim_v3)` preserving full-tile columns exactly."""
            rows_r = w_src_2d.shape[0]
            w_dst_2d = torch.zeros(
                (rows_r, dst_cfg.obs_dim), dtype=torch.float32, device=target_dev
            )
            s_cur = 0
            d_cur = 0
            for (s_off, s_len, ch), (d_off, d_len, _) in zip(s_blocks, d_blocks):
                pre_s = s_off - s_cur
                pre_d = d_off - d_cur
                assert pre_s == pre_d and pre_s >= 0, (
                    f"non-grid obs slice mismatch before grid offset: {pre_s} vs {pre_d}"
                )
                if pre_s > 0:
                    w_dst_2d[:, d_cur:d_off].copy_(w_src_2d[:, s_cur:s_off])
                g_src = w_src_2d[:, s_off : s_off + s_len].view(rows_r, 14, 9, ch)
                g_src_4d = g_src.permute(0, 3, 1, 2).reshape(rows_r * ch, 1, 14, 9)
                g_dst_4d = F.interpolate(
                    g_src_4d, size=(27, 17), mode="bilinear", align_corners=True
                )
                g_dst = (
                    g_dst_4d.view(rows_r, ch, 27, 17)
                    .permute(0, 2, 3, 1)
                    .reshape(rows_r, d_len)
                )
                w_dst_2d[:, d_off : d_off + d_len].copy_(g_dst)
                s_cur = s_off + s_len
                d_cur = d_off + d_len

            rem_s = scfg.obs_dim - s_cur
            rem_d = dst_cfg.obs_dim - d_cur
            assert rem_s == rem_d and rem_s >= 0, (
                f"trailing non-grid obs slice mismatch: {rem_s} vs {rem_d}"
            )
            if rem_s > 0:
                w_dst_2d[:, d_cur:].copy_(w_src_2d[:, s_cur:])
            return w_dst_2d

        # Match LayerNorm output scale across the sparser 459-cell obs vector:
        # adding empty zero cells reduces std(obs) by ~sqrt(obs_dim_v2 / obs_dim_v3).
        ln_scale = math.sqrt(float(scfg.obs_dim) / float(dst_cfg.obs_dim))
        if "input_proj.0.weight" in src_sd and "input_proj.0.weight" in dst_sd:
            ln_w = _transfer_obs_axis(src_sd["input_proj.0.weight"].float().to(target_dev).unsqueeze(0)).squeeze(0)
            dst_sd["input_proj.0.weight"].copy_(
                (ln_w * ln_scale).to(dtype=dst_sd["input_proj.0.weight"].dtype)
            )
        if "input_proj.0.bias" in src_sd and "input_proj.0.bias" in dst_sd:
            ln_b = _transfer_obs_axis(src_sd["input_proj.0.bias"].float().to(target_dev).unsqueeze(0)).squeeze(0)
            dst_sd["input_proj.0.bias"].copy_(ln_b.to(dtype=dst_sd["input_proj.0.bias"].dtype))
        if "input_proj.1.weight" in src_sd and "input_proj.1.weight" in dst_sd:
            lin_w = _transfer_obs_axis(src_sd["input_proj.1.weight"].float().to(target_dev))
            dst_sd["input_proj.1.weight"].copy_(lin_w.to(dtype=dst_sd["input_proj.1.weight"].dtype))

        # 2. Transfer `build_cell_head` (126 -> 459) via exact align_corners bilinear upsampling.
        if "build_cell_head.weight" in src_sd and "build_cell_head.weight" in dst_sd:
            bw_src = src_sd["build_cell_head.weight"].float().to(target_dev)  # (126, H)
            h_dim = bw_src.shape[1]
            bw_4d = bw_src.view(14, 9, h_dim).permute(2, 0, 1).unsqueeze(0)  # (1, H, 14, 9)
            bw_up = F.interpolate(bw_4d, size=(27, 17), mode="bilinear", align_corners=True)
            bw_dst = bw_up.squeeze(0).permute(1, 2, 0).reshape(459, h_dim)
            dst_sd["build_cell_head.weight"].copy_(
                bw_dst.to(dtype=dst_sd["build_cell_head.weight"].dtype)
            )
        if "build_cell_head.bias" in src_sd and "build_cell_head.bias" in dst_sd:
            bb_src = src_sd["build_cell_head.bias"].float().to(target_dev).view(1, 1, 14, 9)
            bb_up = F.interpolate(bb_src, size=(27, 17), mode="bilinear", align_corners=True)
            dst_sd["build_cell_head.bias"].copy_(
                bb_up.reshape(459).to(dtype=dst_sd["build_cell_head.bias"].dtype)
            )

    dst.load_state_dict(dst_sd)
    return dst


def save_checkpoint(path: str | Path, model: Ltd2ActorCritic, extra: dict[str, Any] | None = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": asdict(model.cfg),
        "state_dict": model.state_dict(),
        "extra": extra or {},
    }
    torch.save(payload, p)


def load_checkpoint(
    path: str | Path, device: torch.device | str = "cpu"
) -> tuple[Ltd2ActorCritic, dict[str, Any]]:
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    cfg = PolicyConfig(**payload["config"])
    model = Ltd2ActorCritic(cfg).to(device)
    model.load_state_dict(payload["state_dict"])
    return model, payload.get("extra", {})
