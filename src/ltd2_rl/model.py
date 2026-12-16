"""Factored masked Residual-MLP + 2D Spatial Board Actor-Critic for unified 1v1 and 2v2 Legion TD 2."""

from __future__ import annotations

from dataclasses import asdict, dataclass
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
    """2D ConvNet over stacked `(self, ally, enemy1, enemy2)` 14x9 lane boards."""

    def __init__(
        self,
        cfg: "PolicyConfig",
    ) -> None:
        super().__init__()
        self.rows = 14
        self.cols = 9
        self.cells = self.rows * self.cols
        assert cfg.grid_cells == self.cells, f"expected 126 cells, got {cfg.grid_cells}"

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

    @classmethod
    def from_bridge(
        cls,
        bridge: Any,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        use_spatial: bool = True,
        spatial_channels: int = 48,
    ) -> "PolicyConfig":
        info = bridge.vocab_info()
        layout = bridge.obs_layout()
        grid_cells = int(info["grid_cells"])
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes masked log-prob, entropy, and cross-entropy loss for selected rows."""
    masked_logits, has_valid = _safe_masked_logits(logits, mask, temperature=temperature)
    log_probs = F.log_softmax(masked_logits, dim=-1)
    probs = log_probs.exp()
    safe_target = target.clamp(min=0, max=logits.shape[-1] - 1)
    chosen_lp = log_probs.gather(-1, safe_target.unsqueeze(-1)).squeeze(-1)
    entropy = -(probs * log_probs).sum(dim=-1)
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
    return {k: torch.as_tensor(state_dict[k], device=device, dtype=torch.bool) for k in keys}


class Ltd2ActorCritic(nn.Module):
    """Unified 1v1/2v2 Spatial + Residual-MLP Actor-Critic with exact factored action masking."""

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
            self.spatial_encoder: _SpatialBoardEncoder | None = _SpatialBoardEncoder(cfg)
            self.cell_query: nn.Linear | None = _ortho_linear(h, cfg.spatial_channels, std=0.5)
        else:
            self.spatial_encoder = None
            self.cell_query = None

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

        # Critic value head V(s).
        self.value_head = nn.Sequential(
            _ortho_linear(h, h // 2),
            nn.SiLU(),
            _ortho_linear(h // 2, 1, std=1.0),
        )

    def encode_with_spatial(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = self.input_proj(obs)
        for blk in self.blocks:
            x = blk(x)
        h = F.silu(self.final_norm(x))
        if self.spatial_encoder is not None:
            spatial_global, cell_feats = self.spatial_encoder(obs)
            h = h + spatial_global
            return h, cell_feats
        return h, None

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        h, _ = self.encode_with_spatial(obs)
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

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.value_head(self.encode(obs)).squeeze(-1).float()

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        masks: dict[str, torch.Tensor],
        deterministic: bool = False,
        need_entropy: bool = True,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Samples a guaranteed-legal factored action `(atype, arg0, arg1, log_prob, entropy, value)`."""
        h, cell_feats = self.encode_with_spatial(obs)
        value = self.value_head(h).squeeze(-1).float()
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
            )
            arg0[idx] = v_idx
            total_lp[idx] += v_lp
            if need_entropy:
                total_ent[idx] += v_ent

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
            )
            h_cell = h_bld + self.fighter_emb(f_idx.clamp(max=self.cfg.num_fighters - 1))
            cf_sub = cell_feats[idx] if cell_feats is not None else None
            c_idx, c_lp, c_ent = _sample_or_argmax(
                self._build_cell_logits(h_cell, cf_sub),
                masks["build_cells"][idx],
                deterministic,
                need_entropy=need_entropy,
                temperature=temperature,
            )
            arg0[idx] = f_idx
            arg1[idx] = c_idx
            total_lp[idx] += f_lp + c_lp
            if need_entropy:
                total_ent[idx] += f_ent + c_ent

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
            t_idx, t_lp, t_ent = _sample_or_argmax(
                self.tower_slot_head(h[idx_t]),
                tower_mask,
                deterministic,
                need_entropy=need_entropy,
                temperature=temperature,
            )
            arg0[idx_t] = t_idx
            total_lp[idx_t] += t_lp
            if need_entropy:
                total_ent[idx_t] += t_ent

            if counts[ActionType.UPGRADE]:
                idx_u = (atype == ActionType.UPGRADE).nonzero(as_tuple=True)[0]
                tu = arg0[idx_u].clamp(max=self.cfg.max_towers - 1)
                h_u = h[idx_u] + self.tower_emb(tu)
                u_idx, u_lp, u_ent = _sample_or_argmax(
                    self.upgrade_target_head(h_u),
                    masks["upgrade_targets"][idx_u, tu],
                    deterministic,
                    need_entropy=need_entropy,
                    temperature=temperature,
                )
                arg1[idx_u] = u_idx
                total_lp[idx_u] += u_lp
                if need_entropy:
                    total_ent[idx_u] += u_ent

            if counts[ActionType.USE_TOWER_ABILITY]:
                idx_a = (atype == ActionType.USE_TOWER_ABILITY).nonzero(as_tuple=True)[0]
                ta = arg0[idx_a].clamp(max=self.cfg.max_towers - 1)
                h_a = h[idx_a] + self.tower_emb(ta)
                a_idx, a_lp, a_ent = _sample_or_argmax(
                    self.ability_head(h_a),
                    masks["tower_abilities"][idx_a, ta],
                    deterministic,
                    need_entropy=need_entropy,
                    temperature=temperature,
                )
                arg1[idx_a] = a_idx
                total_lp[idx_a] += a_lp
                if need_entropy:
                    total_ent[idx_a] += a_ent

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
                )
                arg0[idx] = si
                total_lp[idx] += slp
                if need_entropy:
                    total_ent[idx] += sent

        return atype, arg0, arg1, total_lp, total_ent, value

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        masks: dict[str, torch.Tensor],
        atype: torch.Tensor,
        arg0: torch.Tensor,
        arg1: torch.Tensor,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluates `(log_prob, entropy, value)` for a batch of actions."""
        h, cell_feats = self.encode_with_spatial(obs)
        value = self.value_head(h).squeeze(-1).float()
        bsz = obs.shape[0]
        device = obs.device

        all_true = torch.ones(bsz, dtype=torch.bool, device=device)
        total_lp, total_ent, _ = _eval_head(
            self.action_type_head(h), masks["action_types"], atype, all_true, temperature=temperature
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
            )
            total_lp = total_lp.index_add(0, idx, lp)
            total_ent = total_ent.index_add(0, idx, ent)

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
            )
            h_cell = h_bld + self.fighter_emb(a0_sub.clamp(min=0, max=self.cfg.num_fighters - 1))
            cf_sub = cell_feats[idx] if cell_feats is not None else None
            lp_c, ent_c, _ = _eval_head(
                self._build_cell_logits(h_cell, cf_sub),
                masks["build_cells"][idx],
                arg1[idx],
                all_sub,
                temperature=temperature,
            )
            total_lp = total_lp.index_add(0, idx, lp_f + lp_c)
            total_ent = total_ent.index_add(0, idx, ent_f + ent_c)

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
            lp_t, ent_t, _ = _eval_head(
                self.tower_slot_head(h[idx_t]),
                tower_mask,
                arg0[idx_t],
                all_sub_t,
                temperature=temperature,
            )
            total_lp = total_lp.index_add(0, idx_t, lp_t)
            total_ent = total_ent.index_add(0, idx_t, ent_t)

            if counts[ActionType.UPGRADE]:
                idx_u = (atype == ActionType.UPGRADE).nonzero(as_tuple=True)[0]
                all_sub_u = torch.ones(idx_u.shape[0], dtype=torch.bool, device=device)
                tu = arg0[idx_u].clamp(min=0, max=self.cfg.max_towers - 1)
                h_u = h[idx_u] + self.tower_emb(tu)
                lp_u, ent_u, _ = _eval_head(
                    self.upgrade_target_head(h_u),
                    masks["upgrade_targets"][idx_u, tu],
                    arg1[idx_u],
                    all_sub_u,
                    temperature=temperature,
                )
                total_lp = total_lp.index_add(0, idx_u, lp_u)
                total_ent = total_ent.index_add(0, idx_u, ent_u)

            if counts[ActionType.USE_TOWER_ABILITY]:
                idx_a = (atype == ActionType.USE_TOWER_ABILITY).nonzero(as_tuple=True)[0]
                all_sub_a = torch.ones(idx_a.shape[0], dtype=torch.bool, device=device)
                ta = arg0[idx_a].clamp(min=0, max=self.cfg.max_towers - 1)
                h_a = h[idx_a] + self.tower_emb(ta)
                lp_a, ent_a, _ = _eval_head(
                    self.ability_head(h_a),
                    masks["tower_abilities"][idx_a, ta],
                    arg1[idx_a],
                    all_sub_a,
                    temperature=temperature,
                )
                total_lp = total_lp.index_add(0, idx_a, lp_a)
                total_ent = total_ent.index_add(0, idx_a, ent_a)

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
                )
                total_lp = total_lp.index_add(0, idx, lp_k)
                total_ent = total_ent.index_add(0, idx, ent_k)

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
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Computes weighted forward-KL distillation NLL over masked factored targets."""
        lp, ent, val = self.evaluate_actions(obs, masks, atype, arg0, arg1)
        if weights is not None:
            w = weights.float().clamp_min(0.0)
            nll = -(lp * w).sum() / w.sum().clamp_min(1e-8)
        else:
            nll = -lp.mean()
        loss = nll
        v_loss_val = 0.0
        if value_target is not None and value_coef > 0.0:
            v_loss = F.mse_loss(val, value_target.float())
            loss = loss + value_coef * v_loss
            v_loss_val = float(v_loss.item())
        return loss, {
            "loss": float(loss.item()),
            "nll": float(nll.item()),
            "v_loss": v_loss_val,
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
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Unmasked supervised cross-entropy across active heads + value MSE for BC pretraining."""
        h, cell_feats = self.encode_with_spatial(obs)
        val_pred = self.value_head(h).squeeze(-1).float()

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
        h_tower = h + self.tower_emb(arg0.clamp(min=0, max=self.cfg.max_towers - 1))
        _add_ce(self.tower_slot_head(h), arg0, m_upg)
        _add_ce(self.upgrade_target_head(h_tower), arg1, m_upg)

        _add_ce(self.merc_head(h), arg0, atype == ActionType.HIRE_MERC)
        _add_ce(self.king_head(h), arg0, atype == ActionType.RESEARCH_KING)
        _add_ce(self.spell_head(h), arg0, atype == ActionType.CHOOSE_SPELL)

        sub_loss = total_sub_ce / max(1, total_sub_cnt)
        v_loss = F.mse_loss(val_pred, value_target)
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

    def kl_action_type_to(
        self, ref_model: "Ltd2ActorCritic", obs: torch.Tensor, masks: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Computes mean masked KL(pi || ref_pi) on the action-type distribution."""
        with torch.no_grad():
            ref_logits, has_v = _safe_masked_logits(
                ref_model.action_type_head(ref_model.encode(obs)), masks["action_types"]
            )
            ref_lp = F.log_softmax(ref_logits, dim=-1)
        cur_logits, _ = _safe_masked_logits(
            self.action_type_head(self.encode(obs)), masks["action_types"]
        )
        cur_lp = F.log_softmax(cur_logits, dim=-1)
        cur_p = cur_lp.exp()
        kl = (cur_p * (cur_lp - ref_lp)).sum(dim=-1)
        return torch.where(has_v, kl, torch.zeros_like(kl)).mean()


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
