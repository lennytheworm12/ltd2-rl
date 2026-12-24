"""Tests for PolicyAdvisor and HumanArenaSession playable 2v2 arena."""

from __future__ import annotations

from pathlib import Path

import ltd2_env_rs
import pytest
import torch

from ltd2_rl.action_codec import ActionType
from ltd2_rl.arena import ArenaConfig, HumanArenaSession
from ltd2_rl.model import Ltd2ActorCritic, PolicyConfig, save_checkpoint

MAP_DIR = Path(__file__).resolve().parents[2] / "ltd2-rl-sim" / "extracted" / "legiontd2_2v2"


@pytest.mark.skipif(not MAP_DIR.exists(), reason="extracted legiontd2_2v2 map data not present")
def test_human_arena_2v2_flow_advisor_and_trace(tmp_path: Path) -> None:
    torch.manual_seed(0)
    bridge = ltd2_env_rs.EnvBridge(str(MAP_DIR))
    cfg = PolicyConfig.v2_from_bridge(
        bridge,
        hidden_dim=64,
        num_blocks=1,
        spatial_channels=16,
        spatial_blocks=1,
        unit_emb_dim=8,
        value_bins=11,
        aux_leak_head=True,
        entity_dim=32,
        entity_layers=1,
        entity_heads=2,
        max_entities=16,
    )
    model = Ltd2ActorCritic(cfg)
    ckpt = tmp_path / "tiny_v2.pt"
    save_checkpoint(ckpt, model, extra={"update": 1})

    session = HumanArenaSession(
        ArenaConfig(
            map_dir=str(MAP_DIR),
            ckpt_path=str(ckpt),
            mode="2v2",
            ally_bot="nn",
            enemy_bot="nn",
            seed=777,
            max_waves=3,
            device="cpu",
            record_dir=str(tmp_path / "human_games"),
        )
    )
    st0 = session.state_payload(include_advisor=True)
    assert st0["wave"] == 1
    assert st0["phase"] == "Build"
    assert len(st0["legal"]["variants"]) >= 1
    assert st0["advisor"] is not None
    assert 0.0 <= st0["advisor"]["win_prob"] <= 1.0

    # Illegal build before picking Mastermind must raise ValueError.
    with pytest.raises(ValueError):
        session.apply_human_action(int(ActionType.TRAIN_WORKER), 0, 0)

    # Pick Greed (or first legal variant), build a fighter, train a worker, and advance through Wave 1.
    greed = next((v for v in st0["legal"]["variants"] if v["name"] == "Greed"), st0["legal"]["variants"][0])
    st1 = session.apply_human_action(int(ActionType.CHOOSE_VARIANT), greed["variant_idx"], 0)
    assert st1["self"]["variant"] == greed["name"]
    roll = next(r for r in st1["self"]["rolls"] if r["legal"])
    cell = next(i for i, ok in enumerate(st1["legal"]["build_cells"]) if ok)
    st2 = session.apply_human_action(int(ActionType.BUILD), roll["fighter_idx"], cell)
    assert len(st2["self"]["towers"]) == 1
    # Human slot is exempt from RL anti-loop guard, so misclicks can be sold immediately same-wave!
    assert st2["self"]["towers"][0]["can_sell"] is True
    gold_before_build = st1["self"]["gold"]
    st2_sold = session.apply_human_action(int(ActionType.SELL), 0, 0)
    assert len(st2_sold["self"]["towers"]) == 0
    assert st2_sold["self"]["gold"] == gold_before_build
    # Rebuild the fighter so Wave 1 proceeds normally.
    st2 = session.apply_human_action(int(ActionType.BUILD), roll["fighter_idx"], cell)
    assert len(st2["self"]["towers"]) == 1

    # Step into Pre-Spawn then Wave 1 Combat (without skip_combat) to verify King upgrades are blocked mid-wave.
    st_pre = session.apply_human_action(int(ActionType.PASS), 0, 0, skip_combat=False)
    if not st_pre["done"] and st_pre["phase"] == "Build":
        st_cb = session.apply_human_action(int(ActionType.PASS), 0, 0, skip_combat=False)
    else:
        st_cb = st_pre
    if not st_cb["done"] and st_cb["phase"] == "Combat":
        assert all(not k["legal"] for k in st_cb["legal"]["king"])
        with pytest.raises(ValueError):
            session.apply_human_action(int(ActionType.RESEARCH_KING), 0, 0)

    # Skip remaining combat through to Wave 2 Build (or GameOver).
    st3 = session.skip_to_next_build()
    assert st3["wave"] >= 2 or st3["done"]
    if not st3["done"]:
        assert len(st3["wave_snapshots"]) >= 1
        assert st3["ally"] is not None
        assert len(st3["enemies"]) == 2

    # Toggle Auto-Income ON before finishing remaining waves and verify trace saved.
    cur = session.set_auto_income(True)
    assert cur["auto_income"] is True
    for _ in range(12):
        if cur["done"]:
            break
        cur = session.apply_human_action(int(ActionType.PASS), 0, 0, skip_combat=True)
    assert cur["done"] is True
    assert cur["trace_saved_path"] is not None
    assert Path(cur["trace_saved_path"]).exists()
