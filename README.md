# ltd2-rl

Public Reinforcement Learning & Behavior Cloning framework for Legion TD 2 (`1v1` and `2v2`), built on top of the `ltd2_env_rs` simulation extension.

## Key Design Principles
- **Zero-Shot 1v1 → 2v2 Weight Transfer**: Fixed observation and factored action schemas across `1v1` and `2v2` (`ally` and `enemy_2` slices are zeroed/masked in `1v1`).
- **Strict Fair-Play Fog-of-War**: Agents observe only their own state, teammate state (in `2v2`), wave-start revealed opponent placements, and combat telemetry — never enemy gold, mythium, workers, rolls, or mid-build changes.
- **Anti-Reward-Hacking**: Pure zero-sum terminal win/loss rewards (`+1.0` / `-1.0`) without leak/clear shaping so Masterminds like `Fiesta` are never artificially penalized.
- **Mid-Wave Decision Checkpoints**: Supports `TrainWorker`, `HireMerc`, and `ResearchKing` both in `Build` phase and during periodic (`5s`) / `LaneEnded` combat checkpoints.

## Setup
1. Build and install `ltd2_env_rs` from the private simulator workspace (`ltd2-rl-sim/crates/ltd2-py`).
2. Install this package in editable mode:
   ```bash
   pip install -e . --no-build-isolation --no-deps
   ```

## Workflow
1. **Fetch High-Elo Ranked Replays (Resumable JSONL)**:
   ```bash
   python scripts/fetch_api_games.py --out data/high_elo_games.jsonl --target-games 500 --min-elo 2000
   ```
   Reads the key from `LTD2_API_KEY` or `--api-key-file`.
2. **Build Behavior Cloning Dataset from API Match History JSON/JSONL**:
   ```bash
   python scripts/build_bc_dataset.py --games data/high_elo_games.jsonl --map path/to/map_dir --out data/bc_high_elo.npz
   ```
3. **Pretrain Policy via Behavior Cloning (Spatial + Residual-MLP)**:
   ```bash
   python scripts/train_bc.py --dataset data/bc_high_elo.npz --map path/to/map_dir --epochs 15 --hidden-dim 384 --out runs/bc_spatial.pt
   ```
4. **Long-Run Resumable 1v1 Self-Play + PFSP League PPO → 2v2 Transfer**:
   ```bash
   python scripts/train_ppo.py --mode 1v1 --map path/to/map_dir --init runs/bc_spatial.pt --bc-kl 0.015 --run-dir runs/ppo_1v1 --updates 500 --eval-every 25 --snapshot-every 25
   # Resume later if interrupted:
   python scripts/train_ppo.py --mode 1v1 --map path/to/map_dir --run-dir runs/ppo_1v1 --resume --updates 1000
   # Inspect live Elo, eval win rate, and action distribution:
   python scripts/inspect_run.py --run-dir runs/ppo_1v1
   # Transfer 1v1 best weights into 2v2 PFSP league training:
   python scripts/train_ppo.py --mode 2v2 --map path/to/map_dir --init runs/ppo_1v1/checkpoints/best.pt --run-dir runs/ppo_2v2 --updates 1000
   ```
5. **Evaluate vs Rust HeuristicBot**:
   ```bash
   python scripts/eval_arena.py --ckpt runs/ppo_1v1.pt --map path/to/map_dir --mode 1v1 --games 16
   ```
