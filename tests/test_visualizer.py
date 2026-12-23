from pathlib import Path

import pytest
import torch

import ltd2_env_rs
from ltd2_rl.action_codec import ActionType
from ltd2_rl.model import Ltd2ActorCritic, PolicyConfig, save_checkpoint
from ltd2_rl.visualizer import VisualizerConfig, export_nn_visualizer

MAP_DIR = Path(__file__).resolve().parents[2] / "ltd2-rl-sim" / "extracted" / "legiontd2_2v2"
HAS_MAP = MAP_DIR.exists()


@pytest.mark.skipif(not HAS_MAP, reason="extracted map directory not present")
def test_export_nn_visualizer_v2_smoke(tmp_path: Path) -> None:
    torch.manual_seed(42)
    bridge = ltd2_env_rs.EnvBridge(str(MAP_DIR))
    cfg_m = PolicyConfig.v2_from_bridge(
        bridge,
        hidden_dim=64,
        num_blocks=1,
        spatial_channels=16,
        spatial_blocks=1,
        entity_dim=32,
        entity_layers=1,
        entity_heads=2,
        value_bins=11,
        aux_leak_head=True,
    )
    m = Ltd2ActorCritic(cfg_m)
    # Deterministic argmax on a random-init model has a 50% chance of picking Pass over ChooseVariant
    # on wave 1 and passing the entire 3-wave episode; bias non-pass actions for hermetic testing.
    with torch.no_grad():
        m.action_type_head.bias[int(ActionType.CHOOSE_VARIANT)] = 2.0
        m.action_type_head.bias[int(ActionType.BUILD)] = 2.0
    ckpt = tmp_path / "tiny_v2.pt"
    save_checkpoint(ckpt, m, extra={"update": 1})

    out_html = tmp_path / "viz.html"
    meta = export_nn_visualizer(
        VisualizerConfig(
            map_dir=str(MAP_DIR),
            ckpt_path=str(ckpt),
            out_html=str(out_html),
            opponent="heuristic",
            mode="2v2",
            seed=123,
            max_waves=3,
            prefer_win=False,
            device="cpu",
        )
    )
    assert out_html.exists()
    html = out_html.read_text(encoding="utf-8")
    assert "const TRACE =" in html
    assert meta["total_frames"] > 0
    assert meta["key_frames"] >= 1
