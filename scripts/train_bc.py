"""Train a Behavior Cloning warm-start policy checkpoint from an .npz dataset."""

from __future__ import annotations

import argparse
import json

import ltd2_env_rs

from ltd2_rl.bc import train_bc


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, help="Input BC .npz path")
    p.add_argument("--map", required=True, help="Path to extracted legiontd2_2v2 map dir")
    p.add_argument("--out", required=True, help="Output checkpoint .pt path")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    bridge = ltd2_env_rs.EnvBridge(args.map)
    stats = train_bc(
        dataset_npz=args.dataset,
        bridge=bridge,
        out_ckpt=args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        device=args.device,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
