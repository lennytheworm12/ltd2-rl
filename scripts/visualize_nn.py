"""Generate an interactive HTML neural-network activation & decision visualizer from a checkpoint."""

from __future__ import annotations

import argparse
import json

from ltd2_rl.visualizer import VisualizerConfig, export_nn_visualizer


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map", required=True, help="Path to extracted legiontd2_2v2 map dir")
    p.add_argument("--ckpt", required=True, help="Checkpoint (.pt) to visualize")
    p.add_argument("--out", default="runs/nn_visualizer.html", help="Output interactive HTML path")
    p.add_argument("--opponent", choices=["platinum", "gold", "heuristic", "self"], default="platinum")
    p.add_argument("--mode", choices=["1v1", "2v2"], default="2v2")
    p.add_argument("--seed", type=int, default=4242)
    p.add_argument("--max-waves", type=int, default=21)
    p.add_argument("--no-prefer-win", dest="prefer_win", action="store_false", default=True)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    meta = export_nn_visualizer(
        VisualizerConfig(
            map_dir=args.map,
            ckpt_path=args.ckpt,
            out_html=args.out,
            opponent=args.opponent,
            mode=args.mode,
            seed=args.seed,
            max_waves=args.max_waves,
            prefer_win=args.prefer_win,
            device=args.device,
        )
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
