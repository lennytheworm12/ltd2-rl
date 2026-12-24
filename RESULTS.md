# Training Results, Elo Progression & Published Policies

All results below are **strictly fair-play `2v2`** (no fog-of-war peeking, no income/gold handicaps, exact live-patch rules, pure terminal `+1 / -1` win/loss reward with `gamma = 1.0`).

---

## Published Policy Checkpoints

Trained weights and interactive replay viewers are published as GitHub Release assets (kept out of git history to avoid repository bloat):

| Release | Architecture | Checkpoint | `eval_plat` (32g det) | Rolling `plat_ema` | `eval_vs_p1` (32g) | Assets |
|---|---|---|---:|---:|---:|---|
| **`v2plus-phase2-u300`** *(latest)* | `v2+` (`9.83M` params, `14×9`) | `ltd2_v2plus_phase2_u300.pt` (`u=300`, `55.9M` steps) | **78.1%** (25W–7L) | **79.6%** *(14,499g; peak 90.1%)* | **84.4%** *(96.9% @ u280)* | [Release Downloads](https://github.com/lennytheworm12/ltd2-rl/releases/tag/v2plus-phase2-u300) |
| `v2plus-phase2-u260` | `v2+` (`9.83M` params, `14×9`) | `ltd2_v2plus_phase2_u260.pt` (`u=260`, `46.1M` steps) | 68.8% (22W–10L) | 68–81% | 90.6% (29W–3L) | [Release Downloads](https://github.com/lennytheworm12/ltd2-rl/releases/tag/v2plus-phase2-u260) |

---

## Official Bot Boss Rush Exhibition & Human Exploitability Audit

In official Legion TD 2 (`SetupBots.cs`), AI tiers above Hard (`PlatinumBot`) run the identical `BotDifficulty.Hard` brain with a flat Wave-1 starting income handicap (`Diamond +10`, `Expert +20`, `Master +30`, `Senior Master +40`, `Grandmaster +50`). Evaluating `u=300` (`snap_upd_00300.pt`, deterministic, fresh seeds `9000–11031`, 32 symmetric `2v2` games per tier, Build-only King upgrades enforced) via `scripts/eval_boss_rush.py`:

| Opponent Tier | Wave-1 Income Handicap | `u=300` Win Rate (32g sym) | West / East Split | Avg End Wave |
|---|---:|---:|---:|---:|
| **PlatinumBot** (`Hard`) | `+0` | **62.5%** (20W–11L–1D) | W: 7/16 · E: 13/16 | 13.9 |
| **DiamondBot** (`Insane`) | `+10` | **65.6%** (21W–10L–1D) | W: 10/16 · E: 11/16 | 12.3 |
| **ExpertBot** (`Expert`) | `+20` | **50.0%** (16W–16L–0D) | W: 7/16 · E: 9/16 | 13.5 |

> [!NOTE]
> **Bot Elo vs. Human Exploitability:** Against scripted game bots, `u=300` legitimately beats `DiamondBot (+10)` and goes even with `ExpertBot (+20)` (extrapolated ~2,000+ vs. `PlatinumBot`'s ~1,800 anchor). However, interactive human-vs-bot `2v2` playtesting (`You + NN Ally vs 2x NN`) proved that **`u=300` is NOT yet unexploitable 2,000 human Elo** — a ~1,600+ Elo human beat it by exploiting two clear blind spots:
> 1. **Hard ~9-worker ceiling:** The NN stops pushing workers around Wave 8 (`9.0` workers flat W8→W17, dumping all gold into overbuilding to ~4,855 value), allowing a human going greedy econ (`17` workers by W10, `29.2` by W15) to massively outscale it.
> 2. **Snail/Brute spam instead of T3 power sends:** Even at `280–320` mythium on W15–W17, `u=300` spams Brutes and hits the 8-Snail stock cap rather than saving for `Mimic / Pack Leader / Safety Mole / Witch / Four Eyes / Needler / Siege Ram`.
>
> Closing this bot-vs-human exploitability gap is the primary goal of **`v3`** (AlphaStar Exploiters + `27×17` half-tile grid + GM placement prior).

---

## Estimated Real-Ladder Elo (vs. `PlatinumBot` Anchor)

The official Legion TD 2 `Hard` AI (`PlatinumBot`) is calibrated around **~1,775–1,824 Elo** (~1,800 midpoint) under fair-play rules. Using the standard Elo expectation formula $\Delta\text{Elo} = -400 \log_{10}(1/p - 1)$:

- **Deterministic 32-game eval vs `PlatinumBot` (Phase 2 Final, `u=300`):** **`78.1%`** (`25W–7L`, up from `68.8%` @ `u=260` and `71.9%` @ `u=280`) → **`+221` Elo** above `PlatinumBot` (**~2,021 Elo**).
- **Large-sample rolling match play (`14,499` games vs `PlatinumBot` in Phase 2):** **`79.6%`** final EMA (`u=299`: `84.9%`, peak **`90.1%`** @ `u=268`) and **`+201` to `+265` internal Elo** above `PlatinumBot`'s league rating (`1436.8` vs `1235.7`, peak **`1501.3`** @ `u=290`) → **~2,020–2,060 Elo (Diamond)**.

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
| 260 | 46.09M | 15.76 | 1.016 | 0.0000 | 1345.0 | 68.4% | **100.0%** | 68.8% | 90.6% |
| **280** | **51.00M** | 15.29 | **0.905** | 0.0000 | 1435.2 | 72.0% | **100.0%** | 71.9% | **96.9%** *(31W–1L)* |
| **300 *(final)*** | **55.92M** | **15.19** | 0.959 | 0.0000 | **1436.8** *(peak 1501.3 @ u290)* | **79.6%** *(peak 90.1% @ u268)* | **100.0%** | **78.1%** *(25W–7L)* | 84.4% |

### Monotonic PFSP League Staircase (Phase 2 Final, `u=300`, `learner_elo = 1436.8`)

| Opponent | Games Played | Learner EMA Win Rate | Opponent Elo |
|---|---:|---:|---:|
| Phase 1 `snap_upd_00180` | 1,138 | **93.1%** | 1025.8 |
| Phase 1 `snap_upd_00220` | 737 | **85.6%** | 1082.8 |
| Official `PlatinumBot` | 14,499 | **79.6%** *(78.1% det)* | 1235.7 |
| Phase 2 `snap_upd_00120` | 794 | **64.3%** | 1256.2 |
| Phase 2 `snap_upd_00160` | 710 | **66.8%** | 1284.4 |
| Phase 2 `snap_upd_00180` | 927 | **80.7%** | 1285.4 |
| Phase 2 `snap_upd_00140` | 887 | **75.7%** | 1301.7 |
| Phase 2 `snap_upd_00200` | 394 | **65.9%** | 1332.2 |
| Phase 2 `snap_upd_00220` | 481 | **65.7%** | 1332.5 |
| Phase 2 `snap_upd_00240` | 296 | **70.1%** | 1335.0 |
| Phase 2 `snap_upd_00260` | 282 | 42.3% | 1405.3 |
| Phase 2 `snap_upd_00280` | 92 | 44.2% | 1467.4 |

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
