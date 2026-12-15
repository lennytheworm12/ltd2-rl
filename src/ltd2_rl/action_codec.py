"""Factored discrete action definitions matching Rust `ltd2_env::ActionType`."""

from __future__ import annotations

from enum import IntEnum
import numpy as np


class ActionType(IntEnum):
    PASS = 0
    CHOOSE_VARIANT = 1
    BUILD = 2
    UPGRADE = 3
    SELL = 4
    DOWNGRADE = 5
    TRAIN_WORKER = 6
    HIRE_MERC = 7
    RESEARCH_KING = 8
    USE_TOWER_ABILITY = 9
    CHOOSE_SPELL = 10
    PLACE_CHAMPION = 11
    REROLL = 12
    MONEYLENDER = 13


TOWER_ACTION_TYPES = (
    int(ActionType.UPGRADE),
    int(ActionType.SELL),
    int(ActionType.DOWNGRADE),
    int(ActionType.USE_TOWER_ABILITY),
    int(ActionType.PLACE_CHAMPION),
)


def tower_slot_mask_np(atype: int, masks: dict[str, np.ndarray], env_idx: int) -> np.ndarray:
    """Returns `(MAX_TOWERS,)` boolean legality mask for tower selection on one env."""
    if atype == ActionType.UPGRADE:
        return masks["upgrade_targets"][env_idx].any(axis=-1)
    if atype == ActionType.SELL:
        return masks["sell_towers"][env_idx]
    if atype == ActionType.DOWNGRADE:
        return masks["downgrade_towers"][env_idx]
    if atype == ActionType.USE_TOWER_ABILITY:
        return masks["tower_abilities"][env_idx].any(axis=-1)
    if atype == ActionType.PLACE_CHAMPION:
        return masks["champion_towers"][env_idx]
    raise ValueError(f"ActionType {atype} does not target a tower")


def validate_actions_against_masks(
    action_types: np.ndarray,
    arg0: np.ndarray,
    arg1: np.ndarray,
    masks: dict[str, np.ndarray],
) -> None:
    """Asserts every action in a batch is legal under the provided environment masks."""
    n = len(action_types)
    for i in range(n):
        at = int(action_types[i])
        a0 = int(arg0[i])
        a1 = int(arg1[i])
        if not bool(masks["action_types"][i, at]):
            raise AssertionError(f"env {i}: illegal action_type={at}")
        if at in (ActionType.PASS, ActionType.TRAIN_WORKER, ActionType.MONEYLENDER):
            continue
        if at == ActionType.CHOOSE_VARIANT:
            assert masks["variants"][i, a0], f"env {i}: illegal variant {a0}"
        elif at == ActionType.BUILD:
            assert masks["build_fighters"][i, a0], f"env {i}: illegal build_fighter {a0}"
            assert masks["build_cells"][i, a1], f"env {i}: illegal build_cell {a1}"
        elif at == ActionType.UPGRADE:
            assert masks["upgrade_targets"][i, a0, a1], f"env {i}: illegal upgrade ({a0}, {a1})"
        elif at == ActionType.SELL:
            assert masks["sell_towers"][i, a0], f"env {i}: illegal sell {a0}"
        elif at == ActionType.DOWNGRADE:
            assert masks["downgrade_towers"][i, a0], f"env {i}: illegal downgrade {a0}"
        elif at == ActionType.HIRE_MERC:
            assert masks["mercs"][i, a0], f"env {i}: illegal merc {a0}"
        elif at == ActionType.RESEARCH_KING:
            assert masks["king_researches"][i, a0], f"env {i}: illegal king_research {a0}"
        elif at == ActionType.USE_TOWER_ABILITY:
            assert masks["tower_abilities"][i, a0, a1], f"env {i}: illegal ability ({a0}, {a1})"
        elif at == ActionType.CHOOSE_SPELL:
            assert masks["spells"][i, a0], f"env {i}: illegal spell {a0}"
        elif at == ActionType.PLACE_CHAMPION:
            assert masks["champion_towers"][i, a0], f"env {i}: illegal champion {a0}"
        elif at == ActionType.REROLL:
            assert masks["reroll_modes"][i, a0], f"env {i}: illegal reroll mode {a0}"
        else:
            raise AssertionError(f"unknown action_type {at}")
