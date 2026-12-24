# ltd2-rl

Public Reinforcement Learning, Behavior Cloning, and Self-Play League framework for **Legion TD 2** (`1v1` and `2v2`), built on top of the `ltd2_env_rs` Rust simulation extension.

> **Latest Published Champion (`v2+` Phase 2 Final, `u=300`):**
> **78.1%** deterministic win rate (25W–7L, 32 games) & **79.6%** rolling EMA across **14,499 games** vs official fair-play **`PlatinumBot`** (~1800 Elo) — estimated **~2,020–2,060 Diamond Elo** strictly fair-play.
> See [**RESULTS.md**](RESULTS.md) for full Elo curves, league tables, and [**GitHub Releases**](https://github.com/lennytheworm12/ltd2-rl/releases) for downloadable trained policy weights (`.pt`) and interactive neural-network replay viewers.

## Architecture Highlights
- **`v2+` Hybrid Policy-Value Network (`9.83M` params):**
  - 5-block residual trunk (`hidden_dim=640`) + per-lane shared 2D spatial ResNet with learned unit-ID & buff-bit embeddings and cross-lane attention.
  - AlphaStar-style **Placed-Tower Entity Transformer** attending over occupied fighters across all 4 lanes.
  - **12-Wave History Transformer** (leaks, mythium sends, save streaks) + causal mid-wave live combat snapshots.
  - **51-bin HL-Gauss Distributional Critic** + auxiliary wave-leak prediction head (`--aux-leak-head`) for dense board-physics gradients without distorting win/loss RL.
  - Auto-regressive factored masked policy heads across all 14 Legion TD 2 action types.
- **`v3` Ready (`27 × 17` Half-Tile Offset Grid + GM Spatial Prior + Exploiters):**
  - Opt-in `0.5`-tile grid (`459` legal centers vs `126` full tiles) unlocking 6-unit aura hex-packs (`Head Chef`, `Butcher`, `APS`/`MPS`, `Starcaller`, `Ocean Templar`, `Whitemane`) and half-tile melee-behind-ranged aggro splits.
  - Exact `v2+ → v3` bilinear weight transfer (`scripts/warmstart_v3.py`) + Grandmaster spatial placement prior (`src/ltd2_rl/gm_placement.py`, distilled from 1,500 GM replays / 186,860 placements).
  - AlphaStar-style **Main Exploiter** mode (`--exploiter-target`) to discover greedy econ and counter-styles against frozen champions.

## Key Engineering Principles
- **Zero-Shot `1v1 → 2v2` Weight Transfer:** Fixed observation & action schemas (`ally` and `enemy_2` slices zeroed/masked in `1v1`).
- **Strict Fair-Play Fog-of-War:** Agents observe only their own state, ally state (`2v2`), wave-start revealed enemy boards, and public combat telemetry — never hidden enemy gold, mythium, workers, rolls, or mid-build edits.
- **Pure Zero-Sum Win/Loss RL (`+1 / -1`, `gamma = 1.0`):** No proxy per-wave gold/leak shaping, so intentional-leak strategies (`Fiesta`), multi-wave build synergies, and 3+ wave mythium saves emerge naturally.
- **High-Throughput Single-GPU Pipeline:** Asynchronous ready-batch Rust stepping (`PyAsyncVecEnv`, `--async-rollout`) + CPU-RAM minibatch streaming keeps RTX 4060 Ti (8 GB) VRAM at `2.4–3.8 GB` at `850–1,040 steps/sec`.

## Headline Results (`2v2`, Fair-Play)

| Milestone | Steps | `eval_heur` (32g) | `eval_plat` (32g det) | Rolling `plat_ema` | `eval_vs_prev` (32g) | Est. Ladder Elo |
|---|---:|---:|---:|---:|---:|---:|
| `v2+` Soft-Distill Init | 0 | 56% | ~40% | — | — | ~1720 |
| `v2+` Phase 1 (`u=250`) | 18.4M | 93.8% | 56.2% | 56–64% | 93.8% vs BC | ~1850 |
| `v2+` Phase 2 (`u=260`) | 46.1M | 100.0% | 68.8% | 68–81% | 90.6% vs Phase 1 | ~1940–2020 |
| **`v2+` Phase 2 Final (`u=300`)** *(published)* | **55.9M** | **100.0%** | **78.1%** *(25W–7L)* | **79.6%** *(peak 90.1% @ u268)* | **84.4%** *(96.9% @ u280)* | **~2020–2060 (Diamond)** |

Full metrics, Elo staircase, emergent gameplay analysis, and throughput benchmarks are documented in [**RESULTS.md**](RESULTS.md).

## Setup
1. Build and install `ltd2_env_rs` from the companion simulator crate (`ltd2-rl-sim/crates/ltd2-py`).
2. Install this package in editable mode:
   ```bash
   pip install -e . --no-build-isolation --no-deps
   ```
3. Run the unit & integration test suite:
   ```bash
   python -m pytest -q
   ```

## Workflow

### 1. Train `v2+` Self-Play + PFSP League PPO (Async Rollouts + AMP)
```bash
python -u scripts/train_ppo.py \
  --map path/to/extracted/legiontd2_2v2 --mode 2v2 \
  --arch v2 --spatial-channels 64 --spatial-blocks 2 \
  --aux-leak-head --aux-leak-coef 0.1 \
  --init path/to/init.pt --run-dir runs/ppo_2v2_v2plus \
  --num-envs 192 --rollout-steps 1280 \
  --async-rollout --async-min-batch 96 --async-max-batch 128 --threads 12 \
  --drop-truncated --updates 300 --minibatch-size 512 --ppo-epochs 2 \
  --lr 1.2e-5 --lr-end 4e-6 --vf-coef 0.2 --gamma 1.0 --gae-lambda 0.99 \
  --bc-kl 0.010 --bc-kl-end 0.0 --bc-kl-decay-updates 120 \
  --dynamic-opponents --no-gold --heuristic-prob 0.0 \
  --eval-every 20 --eval-games 32 --snapshot-every 20 --amp
```

### 2. Warm-Start `v2+` Champion → `v3` (`27 × 17` Half-Tile) + GM Placement Prior
```bash
# Build 27x17 GM placement heatmap prior from high-Elo APIv2 replays & warm-start weights:
python -u scripts/warmstart_v3.py \
  --map path/to/extracted/legiontd2_2v2 \
  --games data/high_elo_games.jsonl \
  --out-prior data/gm_placement_prior_27x17.npz \
  --warmstart-src runs/v2_champion.pt \
  --warmstart-out runs/v3_init_from_v2.pt

# Train v3 with decaying build_cell GM placement KL:
python -u scripts/train_ppo.py \
  --map path/to/extracted/legiontd2_2v2 --mode 2v2 --half-tile \
  --init runs/v3_init_from_v2.pt --run-dir runs/ppo_2v2_v3 \
  --gm-placement-prior data/gm_placement_prior_27x17.npz \
  --gm-placement-kl 0.02 --gm-placement-kl-end 0.0 --gm-placement-kl-decay-updates 80 \
  --async-rollout --dynamic-opponents --no-gold --amp
```

### 3. Train an AlphaStar-Style Exploiter vs a Frozen Champion
```bash
python -u scripts/train_ppo.py \
  --map path/to/extracted/legiontd2_2v2 --mode 2v2 \
  --init runs/champion.pt --exploiter-target runs/champion.pt \
  --exploiter-self-play-prob 0.15 --ent-coef 0.0005 \
  --run-dir runs/exploiter_01 --async-rollout --amp
```

### 4. Interactive Neural-Network Replay Visualizer
```bash
python -u scripts/visualize_nn.py \
  --map path/to/extracted/legiontd2_2v2 \
  --ckpt runs/ppo_2v2_v2plus_diamond_push/checkpoints/best_vs_platinum.pt \
  --opponent platinum --mode 2v2 --out runs/nn_visualizer.html
```
