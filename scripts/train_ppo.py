"""Run self-play masked factored PPO training in 1v1 or 2v2 mode."""

from __future__ import annotations

import argparse
import json

from ltd2_rl.ppo import PPOConfig, train_ppo


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map", required=True, help="Path to extracted legiontd2_2v2 map dir")
    p.add_argument("--mode", choices=["1v1", "2v2"], default="1v1")
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--rollout-steps", type=int, default=512)
    p.add_argument("--updates", type=int, default=10)
    p.add_argument("--max-waves", type=int, default=21)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--init", default=None, help="Optional initial BC/PPO checkpoint (.pt)")
    p.add_argument("--bc-kl", type=float, default=0.0, help="Optional KL penalty toward --init")
    p.add_argument("--out", required=True, help="Output PPO checkpoint (.pt)")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    cfg = PPOConfig(
        map_dir=args.map,
        mode=args.mode,
        num_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
        total_updates=args.updates,
        max_waves=args.max_waves,
        hidden_dim=args.hidden_dim,
        bc_kl_coef=args.bc_kl,
        init_ckpt=args.init,
        out_ckpt=args.out,
        device=args.device,
    )
    _model, hist = train_ppo(cfg)
    print(json.dumps(hist, indent=2))


if __name__ == "__main__":
    main()
