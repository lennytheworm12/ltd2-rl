# Training Results, Elo Progression & Published Policies

All results below are **strictly fair-play `2v2`** (no fog-of-war peeking, no income/gold handicaps, exact live-patch rules, pure terminal `+1 / -1` win/loss reward with `gamma = 1.0`).

---

## Published Policy Checkpoints

Trained weights and interactive replay viewers are published as GitHub Release assets (kept out of git history to avoid repository bloat):

| Release | Architecture | Checkpoint | `eval_plat` (32g det) | Rolling `plat_ema` | `eval_vs_p1` (32g) | Assets |
|---|---|---|---:|---:|---:|---|
| **`v2plus-phase2-u260`** | `v2+` (`9.83M` params, `14×9`) | `ltd2_v2plus_phase2_u260.pt` (`u=260`, `46.1M` steps) | **68.8%** (22W–10L) | **68–81%** *(peak 90.1% @ u268)* | **90.6%** (29W–3L) | [Release Downloads](https://github.com/lennytheworm12/ltd2-rl/releases/tag/v2plus-phase2-u260) |

---

## Estimated Real-Ladder Elo

The official Legion TD 2 `Hard` AI (`PlatinumBot`) is calibrated around **~1,775–1,824 Elo** (~1,800 midpoint) under fair-play rules. Using the standard Elo expectation formula $\Delta\text{Elo} = -400 \log_{10}(1/p - 1)$:

- **Deterministic 32-game eval vs `PlatinumBot`:** `68.8%` (`22W–10L` at `u=160`, `u=180`, `u=260`) → **`+137` Elo** above `PlatinumBot` (**~1,937 Elo**).
- **Large-sample rolling match play (`13,322` games vs `PlatinumBot` in Phase 2):** steady **`70–78%`** EMA (`u=275`: **`72.6%`**, peak **`90.1%`** at `u=268`) and **`+172` to `+252` internal Elo** above `PlatinumBot`'s league rating (`1399.2` vs `1227.2`, peak `1479.8` at `u=274`) → **~1,970–2,050 Elo (Diamond)**.

---

## Phase 1: `v2+` Full-Episode KL-Leashed Self-Play (`ppo_2v2_v2plus_fullep_kl`)

Initialized from soft-distilled `PlatinumBot` policy (`vf_coef=0.2`, `bc_kl: 0.02 → 0.004` floor, `gamma=1.0`, `drop_truncated=True`, dynamic PFSP league).

| Update | Env Steps | Mean Wave | `vf_loss` | `cur_bc_kl` | Internal Elo | `plat_ema` | `eval_heur` (32g) | `eval_plat` (32g) | `eval_bc` (32g) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 1.47M | 10.37 | 1.457 | 0.0188 | 1170.3 | 34.5% | 56.2% | 40.6% | 68.8% |
| 60 | 4.42M | 12.19 | 1.039 | 0.0134 | 1294.0 | 33.1% | 87.5% | 43.8% | 84.4% |
| 80 | 5.90M | 12.67 | 1.071 | 0.0107 | 1404.3 | 53.9% | 87.5% | 50.0% | 87.5% |
| 120 | 8.85M | 12.63 | 1.238 | 0.0053 | 1426.6 | 71.3% | 84.4% | 53.1% | 81.2% |
| 180 | 13.27M | 14.62 | 1.049 | 0.0040 | 1382.8 | 42.0% | 93.8% | **56.2%** | 96.9% |
| 220 | 16.22M | 14.14 | 1.105 | 0.0040 | **1513.1** | 64.0% | 84.4% | **56.2%** | 96.9% |
| 250 | 18.43M | 13.86 | 0.997 | 0.0040 | 1424.7 | 55.8% | 93.8% | **56.2%** | 93.8% |

---

## Phase 2: `v2+` Moving-Anchor Diamond Push (`ppo_2v2_v2plus_diamond_push`)

Initialized from Phase 1's `56.2%` champion (`best_vs_platinum.pt`), annealing `bc_kl: 0.010 → 0.0` by `u=120`, retiring `GoldBot` (`--no-gold`), expanding rollouts to `192 × 1280` async steps, and patching the reversible undo-ability toggle loop at `u=250`.

*(Note: Phase 2 reset internal league Elo to `1200` on start, so internal Elo values are relative to Phase 2's `PlatinumBot` rating of `1227.2`.)*

| Update | Env Steps | Mean Wave | `vf_loss` | `cur_bc_kl` | Internal Elo | `plat_ema` | `eval_heur` (32g) | `eval_plat` (32g) | `eval_vs_p1` (32g) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 1.47M | 14.82 | 0.984 | 0.0084 | 1092.5 | 49.1% | 90.6% | 50.0% | 50.0% |
| 40 | 2.95M | 14.43 | 0.991 | 0.0067 | 1182.4 | 56.1% | 90.6% | 56.2% | 50.0% |
| 80 | 5.28M | 15.24 | 1.004 | 0.0034 | 1097.7 | 45.0% | **100.0%** | 46.9% | 68.8% |
| 100 | 7.58M | 14.84 | 1.006 | 0.0017 | 1148.8 | 53.8% | **100.0%** | 62.5% | 59.4% |
| 120 | 11.67M | 15.10 | 0.963 | **0.0000** | 1259.0 | 56.3% | **100.0%** | 56.2% | 81.2% |
| 160 | 21.51M | 15.25 | 0.941 | 0.0000 | 1288.3 | 70.8% | **100.0%** | **68.8%** | 75.0% |
| 180 | 26.42M | 15.09 | 1.004 | 0.0000 | 1310.4 | 60.1% | **100.0%** | **68.8%** | 75.0% |
| 220 | 36.25M | 15.50 | 0.935 | 0.0000 | 1396.6 | **81.1%** | **100.0%** | 62.5% | 84.4% |
| 240 | 41.17M | 15.68 | 0.951 | 0.0000 | 1370.5 | 68.6% | **100.0%** | 65.6% | 84.4% |
| **260** | **46.09M** | **15.76** | 1.016 | 0.0000 | 1345.0 | 68.4% | **100.0%** | **68.8%** | **90.6%** |
| 275 *(live)* | 49.77M | 15.28 | 0.992 | 0.0000 | 1399.2 *(peak 1479.8 @ u274)* | 72.6% *(peak 90.1% @ u268)* | — | — | — |

### Monotonic PFSP League Staircase (Phase 2, `u=275`, `learner_elo = 1399.2`)

| Opponent | Games Played | Learner EMA Win Rate | Opponent Elo |
|---|---:|---:|---:|
| Phase 1 `snap_upd_00180` | 1,076 | **93.6%** | 1031.1 |
| Phase 1 `snap_upd_00220` | 626 | **81.3%** | 1076.5 |
| Phase 1 Champion (`init_anchor`) | 648 | **78.2%** *(90.6% det @ u260)* | 1074.7 |
| Phase 2 `snap_upd_00100` | 764 | **79.7%** | 1192.1 |
| Official `PlatinumBot` | 13,322 | **72.6%** | 1227.2 |
| Phase 2 `snap_upd_00160` | 624 | **73.6%** | 1288.1 |
| Phase 2 `snap_upd_00180` | 666 | **64.3%** | 1327.3 |
| Phase 2 `snap_upd_00260` | 86 | **60.0%** | 1365.5 |
| Phase 2 `snap_upd_00240` | 146 | **55.9%** | 1370.1 |

---

## Emergent Behavior & What Motivates `v3`

### Observed Post-`bc_kl = 0` Playstyle Evolution (`u=100 → u=240`, 16g det vs `PlatinumBot`)
- **Breaking `PlatinumBot`'s left-wall prior:** Lane column usage shifted from `77.0% L / 19.4% M / 3.6% R` (`u=100`) → **`49.6% L / 40.8% M / 9.6% R`** (`u=240`); front-row placements (`r0–3`) rose `6.0% → 19.6%`, and true left+right split-tanking lanes by Wave 10 doubled.
- **Quality over quantity:** Upgrades per game jumped **`10.7 → 23.6` (`2.2×`)** while raw unit spam dropped (`42.8 → 36.9`), extending average match length from Wave `11.5` (early Phase 1) → **`15.6–16.2`**.
- **Active tower abilities & merc selection:** Learned real `Adapt`, `Short Selling`, `Treasure Hunt`, `Spirit Offering`, `Stimpack`, and `Booster` usage; doubled `Robo` sends (`78 → 144`) and trimmed `Dragon Turtle` (`35 → 5`).

### Why `v3` (`27 × 17` Half-Tile Grid + GM Prior + Exploiters) Comes Next
Auditing **1,500 real Grandmaster replays** (`2,047–3,302` Elo, median `2,715`, `186,860` mapped fighter placements) revealed that **41.2%** of Grandmaster placements use `0.5`-tile offsets — impossible on `v2+`'s `14 × 9` grid:
- All **8 of the highest half-tile units** are aura cores using 6-neighbor hex-packing: `Head Chef` (**70.0%**), `MPS` (**69.2%**), `Starcaller` (**66.1%**), `Ocean Templar` (**65.4%**), `Whitemane` (**65.3%**), `Butcher` (**61.0%**), `APS` (**58.0%**), `Lioness` (**57.5%**).
- Grandmasters routinely place ranged units **2–3 tiles in front** of melee tanks for aggro splitting (e.g., `Masked Spirit` mean row `5.2` vs `Yozora` `7.2` and `Honeyflower` `8.2`).
- Pairing `v3`'s `27 × 17` half-tile grid + decaying GM spatial prior (`scripts/warmstart_v3.py`) with **AlphaStar-style Exploiters** (`--exploiter-target`) is designed to unlock both GM board geometry and 16–18 worker greedy econ counter-play.

---

## Single-GPU Throughput & Memory Benchmarks (RTX 4060 Ti 8 GB + 8-Core CPU)

| Optimization Stage | Simulator Bench (`2v2`, 12t) | End-to-End Training (`2v2`) | Peak GPU VRAM |
|---|---:|---:|---:|
| Baseline `v2+` (`160×1280` sync, full-batch GPU copy) | 4,930 sps (5.55 games/s) | 190–270 sps *(WDDM paging)* | 7,835 MiB |
| **Optimized (`3.4×` Rust + `PyAsyncVecEnv` + CPU-minibatch streaming)** | **16,900 sps (19.46 games/s)** | **850–1,042 sps** (~65k–75k games/day) | **2,400–3,834 MiB** |
