from pathlib import Path

import numpy as np
import pytest
import torch

import ltd2_env_rs
from ltd2_rl.action_codec import validate_actions_against_masks
from ltd2_rl.model import Ltd2ActorCritic, PolicyConfig, load_checkpoint, masks_np_to_torch, save_checkpoint

MAP_DIR = Path(__file__).resolve().parents[2] / "ltd2-rl-sim" / "extracted" / "legiontd2_2v2"
HAS_MAP = MAP_DIR.exists()


@pytest.mark.skipif(not HAS_MAP, reason="extracted map directory not present")
def test_actor_critic_sampling_eval_and_checkpoint_transfer(tmp_path: Path) -> None:
    bridge = ltd2_env_rs.EnvBridge(str(MAP_DIR))
    cfg = PolicyConfig.from_bridge(bridge, hidden_dim=128, num_blocks=2)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Ltd2ActorCritic(cfg).to(dev)

    vec = ltd2_env_rs.PyVecEnv(str(MAP_DIR), mode="1v1", num_envs=4, base_seed=42, max_waves=6)
    state = vec.reset_all()
    for _ in range(3):
        obs_t = torch.as_tensor(state["obs"], device=dev, dtype=torch.float32)
        masks_t = masks_np_to_torch(state, dev)
        at, a0, a1, lp, ent, val = model.act(obs_t, masks_t, deterministic=False)
        at_np, a0_np, a1_np = at.cpu().numpy(), a0.cpu().numpy(), a1.cpu().numpy()
        validate_actions_against_masks(at_np, a0_np, a1_np, state)

        lp_eval, ent_eval, val_eval = model.evaluate_actions(obs_t, masks_t, at, a0, a1)
        assert torch.allclose(lp, lp_eval, atol=1e-4)
        assert torch.allclose(ent, ent_eval, atol=1e-4)
        assert torch.allclose(val, val_eval, atol=1e-4)
        assert torch.isfinite(lp_eval).all()
        assert torch.isfinite(ent_eval).all()

        state = vec.step_all(at_np.astype(np.uint8).tolist(), a0_np.tolist(), a1_np.tolist())

    # Save 1v1 checkpoint and load directly into 2v2 PyVecEnv without edits.
    ckpt_path = tmp_path / "transfer.pt"
    save_checkpoint(ckpt_path, model, extra={"origin": "1v1"})
    loaded, extra = load_checkpoint(ckpt_path, device=dev)
    assert extra["origin"] == "1v1"

    vec2 = ltd2_env_rs.PyVecEnv(str(MAP_DIR), mode="2v2", num_envs=2, base_seed=99, max_waves=6)
    st2 = vec2.reset_all()
    obs2 = torch.as_tensor(st2["obs"], device=dev, dtype=torch.float32)
    m2 = masks_np_to_torch(st2, dev)
    at2, a0_2, a1_2, _, _, _ = loaded.act(obs2, m2, deterministic=True)
    validate_actions_against_masks(at2.cpu().numpy(), a0_2.cpu().numpy(), a1_2.cpu().numpy(), st2)
