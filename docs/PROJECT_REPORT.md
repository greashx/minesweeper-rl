# Minesweeper RL & Universal Neural Solver — Project Report

> **Date:** December 20, 2026  
> **Repository:** `Minesweeper` (`src/`, `configs/`, `checkpoints/`, `logs/`, `docs/`)  
> **Scope:** End-to-end engineering summary, empirical comparison across all model generations (Baselines, v1–v5, Standard vs. Batched $D_4$ TTA), training dynamics analysis, and overall conclusions.

---

## 1. Executive Summary

This project set out to build a **board-size-invariant neural Minesweeper agent** that learns to play Minesweeper from scratch and generalizes zero-shot across board sizes (`6×6`, `9×9`, `16×16`, `16×30`, and arbitrary unseen dimensions), paired with a decoupled **Windows 95-styled FastAPI live web debugger** for interactive Q-value / safety-probability inspection and pre-fatal failure analysis.

Over five iterative model generations (`v1` → `v2` → `v3` → `v3.1` → `v4`), our most significant discovery was **not** simply making the network deeper or wider, but changing the **learning paradigm**:

- **Baselines (`SinglePointSolver`):** Achieves **80.5%** on Beginner (`9×9`), **45.5%** on Intermediate (`16×16`), and only **2.0%** on Expert (`16×30`), because deterministic single-cell deduction stalls on coupled multi-tile constraints and forced guesses.
- **v1 (`MinesweeperFCN`, 603K params, Masked Double DQN):** With stabilized scheduling, a 500k `int8` replay buffer, 15% O(1) mine-hit oversampling, and `0.999` EMA evaluation weights, v1 reached **94.8%** on `9×9` (100% on 50-game `seed=42` after curriculum), **76.0%** on `16×16`, and peaked at **21.0%** on Expert `16×30` — proving a small 5-layer FCN can surpass single-point heuristics by >10× on Expert, but hitting a hard ceiling from its `11×11` receptive field and sparse single-tile TD bootstrapping.
- **v2 (`MinesweeperResNetFCN`, 8 blocks, 35×35 RF, 12-ch + $D_4$ TTA):** Addressed v1's architectural bottlenecks by adding residual connections (`35×35` RF), a leakage-free 12th global mine-density channel, and batched $D_4$ Test-Time Augmentation (`--tta`), while exposing the deeper bottleneck: sparse DDQN bootstrapping scales poorly to 480-cell Expert boards.
- **v3 (`MinesweeperGNResNet`, 1.82M params, Multi-Size Dense Self-Play BCE):** Replacing sparse 1-tile TD targets with **strictly proper weighted Binary Cross-Entropy over all unrevealed cells** (`P(safe | obs)`), paired with GroupNorm + SiLU + KataGo-style global context pooling and simultaneous multi-size self-play, produced a dramatic breakthrough: **95.5%** on `9×9`, **85.5%** on `16×16`, **45.0–45.5%** on Expert `16×30` (**88.5%** safe tiles cleared), and **78.5%** zero-shot on unseen `12×20` boards — achieved in just **34 minutes** (2.41M env steps) with **99.88%** top-1 safe-click accuracy.
- **v3.1 (`MinesweeperLNResNet`, 1.82M params):** Replaced `GroupNorm` and full-board pooling with per-pixel `LayerNorm2d` and frontier-masked context pooling (mathematically invariant to blank interior area) across 6 buckets. Hit `score=68.38` (`9×9` **95.5%**, `16×16` **86.0%**, `16×30` **45.5%**, `24×24` **51.5%**) and set the highest single-model Expert peak of **46.5%** (`16×30`, step 54k).
- **v4 (`GNResNet-XL`, 5.43M params, C=192, L=8, 35×35 RF, 6-bucket 2× buffer):** Scaling v3 by **3× parameters** and **2× environment steps** pushed `9×9` to **96.0%** (peak **98.0%**), `16×16` to **87.7%** (peak **89.0%**), and generalized zero-shot to unseen `24×24` (576 cells, 20% density) at **53.3%** (peak **56.0%**, >13× heuristic), while plateauing at **45.3%** on Expert `16×30`.
- **Batched $D_4$ TTA (`v3` @ `N=500`, `seed=42`):** Delivered a **+3.20 percentage point** Expert boost on `v3_gn_resnet_universal_best.pt` (`41.80% → 45.00%`) and pushed mean safe tiles cleared past **90%** (**90.60%**) at only ~10% GPU throughput overhead (`310 → 281 steps/s`).
- **v5 Dual-Head (`GNResNet` + Gated Monte Carlo `win_head`, 1.83M params, `eps_end=0.05`, `rollout_temp=0.35`):** Training from scratch achieved the **highest 5-board composite score (`69.25`)**, **90.3%** safe tiles cleared on `16×30` without TTA, and a new **84.5%** record on unseen `12×20` (`9×9` **97.0%**, `16×16` **88.0%**, `16×30` **43.0%**, peak **45.5%**). Warm-starting from `v3` at full `lr=1e-3` hit **98.00%** on `9×9` (`490/500`) and **54.20%** on unseen `24×24` (`271/500`, TTA), while confirming that noisy whole-episode MC outcomes on `16×30` cannot by themselves break past the ~45–46.5% Expert ceiling.

**Headline Takeaway:** Dense per-cell Bayesian safety supervision (`v3`–`v5`) more than **doubled** Expert `16×30` win rate over tuned DDQN (`21.0% → 45.0–46.5%`) and outperformed the deterministic single-point solver by **>22×** (`2.0% → 45.0–46.5%`), with **Batched $D_4$ TTA** providing the cleanest free Expert boost (`+3.2%` at `N=500`, **90.6%** safe cleared). Across four distinct neural designs (`v3`, `v3.1`, `v4`, `v5`), Expert `16×30` converges tightly to **~45%**, proving that neither parameter scaling (`3×`) nor episode-outcome value heads alone overcome the final ~5–8% gap to exact lookahead / CSP solvers.

---

## 2. System & Experimental Architecture

The project enforces **strict process decoupling** between headless training (`src/train.py`, `src/train_v3.py`) and interactive inspection (`src/web/server.py`), communicating exclusively through atomic `.pt` checkpoints on disk:

```mermaid
flowchart LR
    subgraph Env["Environment & Evaluation"]
        E["MinesweeperEnv\n(11/12-ch tensor, 3x3 safe open,\nBFS cascade, action mask)"]
        S["Baselines\nRandomValidSolver\nSinglePointSolver"]
        EV["src/evaluate.py\nFixed-Seed Multi-Board & TTA"]
        E --> EV
        S --> EV
    end

    subgraph Train["Headless Training Paradigms"]
        V12["v1 / v2: DDQN\nsrc/train.py\nint8 Ring Buffer + D4 + EMA"]
        V34["v3 / v3.1 / v4: Dense Self-Play\nsrc/train_v3.py\nMulti-Size Buckets + Weighted BCE"]
        E --> V12
        E --> V34
        V12 --> CKPT[("checkpoints/*.pt")]
        V34 --> CKPT
    end

    subgraph Debug["Live Win95 Web Debugger"]
        GS["GameSession\nHot-Reload CPU Inference\nUndo & Pre-Fatal Find-Loss"]
        API["FastAPI (:8000)\nVanilla HTML/CSS/JS UI"]
        CKPT --> GS --> API
    end
```

### Environment & Evaluation Protocol
- **First-Click Rule:** Guaranteed **3×3 mine-free zone** around the first click (classic zero-cascade opening; falls back to single-tile exclusion only if $H \cdot W - 9 < \text{num\_mines}$).
- **Observation Representation:**
  - **11-channel (v1):** Channel `0` unrevealed mask, Channels `1–9` one-hot clues `0..8`, Channel `10` frontier mask (unrevealed cells adjacent to ≥1 revealed clue).
  - **12-channel (v2–v4):** Adds Channel `11` = $\text{clip}(\text{num\_mines} / \max(1, \text{unrevealed}), 0, 1)$, providing board-wide mine density with zero hidden-state leakage.
- **Symmetry Exploitation:** $D_4$ dihedral symmetry augmentation (8 transforms on square boards, 4 on rectangular boards) during training and optional batched Test-Time Augmentation (`--tta`) at inference.
- **Deterministic Benchmarking:** Fixed-seed evaluation (`seed=42`) across canonical boards (`6×6` 5 mines, `9×9` 10 mines, `16×16` 40 mines, `16×30` 99 mines) plus unseen generalization boards (`12×20` 42 mines [17.5% density], `24×24` 115 mines [20.0% density]).

---

## 3. Model Generations & Architectural Comparison

| Generation | Architecture (`arch`) | Params | Depth / RF | Channels | Normalization & Context | Training Objective | Multi-Size Strategy |
|---|---|---:|---|---|---|---|---|
| **Baseline A** | `RandomValidSolver` | 0 | — | — | Uniform over valid mask | None | Any `(H, W)` |
| **Baseline B** | `SinglePointSolver` | 0 | 3×3 local | — | Exact 1-clue constraint propagation | None | Any `(H, W)` |
| **v1** | `MinesweeperFCN` (`fcn`) | 603,265 | 5 convs / `11×11` | 11 | None (ReLU only) | Masked Double DQN (Huber TD, $\gamma=0.15$) | Sequential curriculum (`9×9 → 16×16 → 16×30`) |
| **v2** | `MinesweeperResNetFCN` (`resnet`) | ~2.38M | 8 blocks (17 convs) / `35×35` | 12 | None (ReLU + skip) | Masked Double DQN (Huber TD, $\gamma=0.30$) | Sequential curriculum + batched $D_4$ TTA |
| **v3** | `MinesweeperGNResNet` (`gn_resnet`) | 1,820,001 | 6 blocks (13 convs) / `27×27` | 12 | `GroupNorm(8)` + SiLU + spatial mean global context (odd blocks) | Dense Weighted BCE (`frontier=1.0`, `interior=0.15`) | 4-bucket simultaneous self-play (`9×9`, `16×16`, `16×30`, 1 random) |
| **v3.1** | `MinesweeperLNResNet` (`ln_resnet`) | 1,820,001 | 6 blocks (13 convs) / `27×27` | 12 | Per-pixel `LayerNorm2d` + SiLU + frontier-masked context | Dense Weighted BCE (`frontier=1.0`, `interior=0.15`) | 6-bucket simultaneous self-play (3 canonical + 3 random) |
| **v4 (XL)** | `MinesweeperGNResNet` (`gn_resnet`) | 5,428,993 | 8 blocks (17 convs) / `35×35` | 12 | `GroupNorm(8)` + SiLU + spatial mean global context (odd blocks) | Dense Weighted BCE (`frontier=1.0`, `interior=0.15`) | 6-bucket simultaneous self-play, `2×` buffer, batch 96 |
| **v5 (Dual-Head)** | `MinesweeperGNResNet` (`dual_head=True`) | 1,828,322 | 6 blocks (13 convs) / `27×27` | 12 | `GroupNorm(8)` + SiLU + global context + gated `win_head` ($\tau=0.99, \alpha=0.35$) | Dense Safety BCE + `0.25 × MC Win BCE` (`eps_end=0.05`, `rollout_temp=0.35`) | 6-bucket simultaneous self-play (warm-start 25k or scratch 60k) |

---

## 4. Quantitative Benchmark Results

### 4.1 Cross-Board Win Rate Summary

All numbers below are from fixed-seed (`seed=42`) greedy evaluations (`epsilon=0.0`, no TTA). Evaluation game counts are noted explicitly (`N`) so comparisons remain transparent.

| Model / Checkpoint | `6×6` (5m) | `9×9` (10m) | `16×16` (40m) | `16×30` (99m) | `12×20` (42m, unseen) | `24×24` (115m, unseen) | Eval Source |
|---|---:|---:|---:|---:|---:|---:|---|
| `RandomValidSolver` | 4.00% | 0.00% | 0.00% | 0.00% | — | — | `N=200`, `seed=42` |
| `SinglePointSolver` (Heuristic) | 68.00% | 80.50% | 45.50% | 2.00% | 25.50% | 4.00% | `N=200`, `seed=42` |
| **v1** `ddqn_6x6` (20k eps) | 86.50% | — | — | — | — | — | Checkpoint meta (`best_win_rate`) |
| **v1** `ddqn_9x9` (94k eps, Stage 2) | — | 82.80% | — | — | — | — | Checkpoint meta (`N=500`) |
| **v1** `finetune_9x9` (220k eps, Stage 3) | — | 87.60% | — | — | — | — | Checkpoint meta (`N=500`) |
| **v1** `best_9x9.pt` (`polish_9x9`, 315k eps) | 92.00% | **94.80%** *(96.0% @ N=50)* | 52.00% | 0.00% *(19.6% safe)* | — | — | `N=500` (9×9) / `N=50` cross-board |
| **v1** `best_16x30.pt` (Curriculum, 45k eps) | **94.00%** | **100.00%** *(N=50)* | 76.00% | **21.00%** peak *(12.0% @ N=50, 69.8% safe)* | — | — | `N=200` peak / `N=50` cross-board |
| **v3** `v3_gn_resnet_universal_best.pt` (36k steps) | — | **96.00%** | **87.00%** | **41.80%** *(87.3% safe)* | **78.50%** *(N=200)* | — | `N=500`, `seed=42` (Colab GPU) |
| **v3 [TTA]** `v3_gn_resnet_universal_best.pt --tta` | — | **95.80%** | **86.60%** | **45.00%** *(90.6% safe)* | — | — | `N=500`, `seed=42` (Colab GPU) |
| **v3.1** `v3_1_ln_resnet_universal_best.pt` (24k best / 60k) | — | **95.50%** *(peak 98.5%)* | **86.00%** *(peak 88.5%)* | **45.50%** *(peak 46.5%)* | **74.50%** *(peak 78.0%)* | **51.50%** *(peak 52.0%)* | `N=200`, `seed=42` (Colab GPU) |
| **v4** `v4_gn_resnet_xl_best.pt` (70k steps) | — | **96.00%** *(peak 98.0%)* | **87.67%** *(peak 89.0%)* | **45.33%** *(85.9% safe)* | **77.67%** *(peak 80.7%)* | **53.33%** *(peak 56.0%)* | `N=300`, `seed=42` (`logs/v4_*.csv`) |
| **v5** `v5_dual_head_warmstart_best.pt` (25k from v3) | — | **98.00%** | **85.00%** | **40.40%** *(82.6% safe)* | — | — | `N=500`, `seed=42` (Colab GPU) |
| **v5 [TTA]** `v5_dual_head_warmstart_best.pt --tta` | — | **96.20%** | **84.60%** | **42.60%** *(86.3% safe)* | **78.20%** *(97.4% safe)* | **54.20%** *(88.2% safe)* | `N=500`, `seed=42` (Colab GPU) |
| **v5** `v5_dual_head_universal_best.pt` (52k scratch, **69.25**) | — | **97.00%** *(peak 98.0%)* | **88.00%** | **43.00%** *(peak 45.5%, 90.3% safe)* | **84.50%** | **47.50%** *(peak 54.5%)* | `N=200`, `seed=42` (Colab GPU) |

### 4.2 Safe-Tile Clearing Efficiency on Expert (`16×30`, 99 Mines)

Win rate on `16×30` is unforgiving: clearing 380 of 381 safe tiles and hitting the final 50/50 mine counts as 0% win rate. Looking at **mean safe tiles cleared** reveals how cleanly the neural models navigate Expert boards:

| Agent | Expert `16×30` Win Rate | Mean Safe Tiles Cleared | Frontier Click Ratio |
|---|---:|---:|---:|
| `RandomValidSolver` | 0.00% | 14.57% | 12.96% |
| `SinglePointSolver` | 2.00% | 40.67% | 100.00% |
| **v1** `best_9x9.pt` (zero-shot) | 0.00% | 19.57% | 80.77% |
| **v1** `best_16x30.pt` (curriculum) | 12.00–21.00% | 69.83% | 99.59% |
| **v3** `v3_gn_resnet_universal_best.pt` (`N=500`) | 41.80% | 87.27% | 99.96% |
| **v3 [TTA]** `v3_gn_resnet_universal_best.pt --tta` (`N=500`) | **45.00%** | **90.60%** | 99.88% |
| **v3.1** `v3_1_ln_resnet_universal_best.pt` (`N=200`) | **45.50%** *(peak 46.5%)* | 77.90% *(peak 83.0%)* | ~99.8% |
| **v4** `v4_gn_resnet_xl_best.pt` (`N=300`) | **45.33%** | 85.94% *(peak 87.02%)* | ~99.9% |
| **v5** `v5_dual_head_universal_best.pt` (`N=200`, no TTA) | 43.00% *(peak 45.5%)* | **90.30%** | ~99.8% |
| **v5 [TTA]** `v5_dual_head_warmstart_best.pt --tta` (`N=500`) | 42.60% | 86.28% | 99.42% |

---

## 5. Deep-Dive Findings by Model Generation

### 5.1 v1 (`MinesweeperFCN` + Double DQN): Stabilization Lessons & Architectural Limits
Training a pure RL agent from scratch on Minesweeper exposed four concrete failure modes and their fixes (documented in `docs/DECISION_PROCESS.md` ADRs 012–014):

1. **Premature LR Collapse under Exploration Noise:** In the initial 100k-episode `9×9` run (`82.8%`), `ReduceLROnPlateau` decayed LR to `1e-4` by episode 40k while $\epsilon \approx 0.47$, starving low-$\epsilon$ policy refinement. Gating plateau decay on `eps_end` and introducing monotonic `CosineAnnealingLR` resolved this (`87.6%` in Stage 3).
2. **Catastrophic Forgetting of Lethal Edge Cases:** At low $\epsilon$ (`0.01`), a 100k replay buffer gradually flushed out rare terminal mine-hit transitions, causing late-stage argmax oscillations (`87.6% → ~80%`). Expanding the `int8` buffer to **500k** (~40 MB RAM), adding **O(1) 15% mine-hit oversampling**, raising $\epsilon$ floor to `0.03`, and evaluating with **EMA weights (`ema_decay=0.999`)** drove `9×9` from `87.6%` to **94.8%** (`best_9x9.pt`).
3. **Zero-Shot Density & Border-Padding Shift:** `best_9x9.pt` transferred well to `6×6` (`92.0%`) and moderately to `16×16` (`52.0%`), but collapsed to **0.0%** on `16×30`. Because `9×9` has only 12.3% mine density and every tile sits within 4 steps of a zero-padded border, the network never encountered interior padding-free regions or high-density `4–6` clues.
4. **Curriculum Bridges Density Shift, But Hits an RF Ceiling:** Stepping `9×9 → 16×16 → 16×30` with `train_every=4` and `float32`-guarded CUDA AMP lifted `16×30` from `0%` to **21.0% peak** while *improving* `9×9` (`100%` on 50 games) and `16×16` (`76%`). However, v1's 5-layer trunk (`11×11` receptive field = 5-tile radius) physically cannot propagate coupled constraint chains spanning >5 tiles, nor can its 11-channel input observe global remaining mine density.

### 5.2 v2 (`MinesweeperResNetFCN` + 12-ch + $D_4$ TTA): Diagnosing the RL Sample-Efficiency Bottleneck
v2 directly targeted v1's architectural limits with 8 residual blocks (`35×35` RF), a leakage-free 12th mine-density channel, higher $\gamma$ (`0.30`), and batched $D_4$ Test-Time Augmentation (`--tta`). While these ingredients were sound (and the 12th channel + `35×35` RF + TTA carried directly into v3/v4), v2 revealed a deeper structural issue with **Double DQN on large Minesweeper boards**:
- On `16×30` (480 tiles), each environment step yields a noisy bootstrapped TD target for **1 single tile** out of up to ~470 unrevealed cells.
- Unnormalized deep residual stacks (`17` conv layers without normalization) are sensitive to learning rate and activation drift when warm-started across changing board densities (requiring `gamma=0.30` and tiny LRs `3e-5 / 2e-5` in commit `3219d6b`).

### 5.3 v3 (`MinesweeperGNResNet` + Multi-Size Dense Self-Play): The Paradigm Breakthrough
v3 reframed training from sparse single-tile Q-learning to **dense Bayesian safety estimation** (`src/train_v3.py`):
- **Dense Proper-Scoring Supervision:** During training only, the true mine layout supervises *every* unrevealed cell simultaneously via weighted BCE (`frontier_weight=1.0`, `interior_weight=0.15`). Because the weighting depends only on the visible observation (`frontier` vs `interior`), the unique Bayes-optimal solution is exact calibrated safety probability $\sigma(\text{logit}) = P(\text{safe} \mid \text{obs})$ — providing **~100–300× more gradient signal per board state** than DDQN with zero target bootstrapping instability.
- **Architectural Synergy:** `GroupNorm(8)` + `SiLU` + zero-initialized residual tail (`gn2.weight = 0`) stabilized deep residual training from step 1 at `lr=1e-3`, while KataGo-style spatial mean-pooling global context on odd blocks enabled board-wide mine-count awareness while preserving exact $D_4$ equivariance.
- **Rapid Convergence & Universal Generalization:** From `logs/v3_gn_resnet_universal.csv`:
  - By **step 2,000** (1.9 minutes, 139k env steps), v3 already hit `95.0%` (`9×9`), `80.0%` (`16×16`), and `29.0%` (`16×30`) — **beating v1's entire 4-hour Expert curriculum in under 2 minutes**.
  - By **step 8,000** (7.6 minutes), it crossed **41.0%** on `16×30` and **98.5%** on `9×9`.
  - At **step 36,000** (34.3 minutes, `v3_gn_resnet_universal_best.pt`), it achieved its best composite score (**72.28**): **95.5%** (`9×9`), **85.5%** (`16×16`), **45.0%** (`16×30`, **88.5%** safe cleared), **78.5%** (`12×20` unseen), and **99.88%** top-1 safe accuracy.

### 5.4 v3.1 (`MinesweeperLNResNet`): True Spatial Scale-Invariance
Analysis of `GroupNorm` and full-board spatial mean-pooling identified a subtle scale-dependence on very large or sparsely opened boards: when 90% of a `30×30` board is unrevealed interior, `GroupNorm` statistics and global mean-pooling become dominated by blank unrevealed tiles, shifting the effective normalization of active frontier clues.
- `MinesweeperLNResNet` (`arch="ln_resnet"`) solved this mathematically via **per-pixel `LayerNorm2d`** (normalizing strictly across `C`, zero `(H, W)` dependence) and **frontier-masked context pooling** (averaging strictly over channel 10), paired with **6-bucket training** (3 canonical + 3 independent random buckets).

### 5.5 v4 (`GNResNet-XL`, 5.43M Params): Scaling Behavior & Diminishing Returns
v4 tested whether scaling `GNResNet` by **3× parameters** (`C=128 → 192`, `L=6 → 8`, `27×27 → 35×35` RF), **2× buffer capacity**, **batch 96**, and **6 buckets** for 80,000 steps (~114 min total, best at step 70k) would break past the ~45% Expert ceiling.

Comparing `logs/v3_gn_resnet_universal.csv` and `logs/v4_gn_resnet_xl.csv` reveals three critical findings:
1. **Stronger Medium/Large Square Generalization:** v4 improved `16×16` (`85.5% → 87.7%`), `9×9` (`95.5% → 96.0%`), and demonstrated impressive zero-shot generalization on unseen `24×24` (576 cells, 20.0% density) at **53.3%** (peak **56.0%** vs **4.0%** heuristic).
2. **Flat Expert `16×30` Ceiling (`45.0–45.5%` vs `45.3%`):** Tripling parameter count and expanding the receptive field from `27×27` to `35×35` yielded **no statistically significant gain on `16×30`** (`45.33%` vs `45.00%` best / `45.50%` peak).
3. **Late-Stage Calibration Drift (Overfitting to Narrow Low-$\epsilon$ Rollouts):** Both v3 and v4 exhibited an identical late-training pattern:
   - **v3:** `frontier_bce` hit its minimum of **`0.0807`** at step `24k` ($\epsilon=0.056$), then drifted upward to **`0.1164`** by step `58k` ($\epsilon=0.022$).
   - **v4:** `frontier_bce` hit its minimum of **`0.0772`** at step `40k` ($\epsilon=0.050$), then drifted upward to **`0.1122`** by step `72.5k` ($\epsilon=0.026$).
   - As $\epsilon$ decays toward `0.02`, the self-play policy becomes highly deterministic and generates less diverse frontier configurations, causing the replay buffer to skew toward late-game/hard states and degrading probability calibration even while top-1 accuracy stays >99.7%.

### 5.6 Post-Report Colab Experiments: Batched $D_4$ TTA, v3.1 (`LNResNet`), and v5 (Dual-Head)
Running [train_v5_colab.ipynb](file:///c:/Users/4mine/Documents/Projects/Minesweeper/notebooks/train_v5_colab.ipynb) on Colab GPU produced four decisive empirical takeaways:

1. **Batched $D_4$ TTA is a Clear, Zero-Retraining Winner on Expert (`+3.20%` @ `N=500`):**
   - On `v3_gn_resnet_universal_best.pt` (`500` games/board), `--tta` boosted `16×30` win rate from **41.80% → 45.00%** (+16 extra wins out of 500) and raised mean safe tiles cleared from **87.27% → 90.60%** with only a ~10% throughput drop (`310 → 281 steps/s`). A similar **+2.20%** Expert gain (`40.40% → 42.60%`) appeared on `v5_dual_head_warmstart_best.pt`.
2. **v3.1 (`MinesweeperLNResNet`) Validates Scale-Invariant Normalization:**
   - Despite using zero spatial pooling in its normalization (`LayerNorm2d`) and frontier-masked context, `v3.1` reached `score=68.38` (`16×30` **45.5%**, `24×24` **51.5%**) and recorded the **highest single-checkpoint Expert peak of 46.5%** at step 54k (and **98.5%** on `9×9`).
3. **v5 Dual-Head From-Scratch Sets New Overall Composite Record (`69.25`), While Warm-Start Revealed LR Shock:**
   - Training `v5` from scratch (`60k` steps, `eps_end=0.05`, `rollout_temp=0.35`) achieved the **highest 5-board composite score (`69.25`)**, **90.3% safe cleared on `16×30` without TTA**, and **84.5% on unseen `12×20`**, while keeping final `FBCE` at `0.1116` (preventing late-stage collapse).
   - Warm-starting `v5` from `v3` at full `lr=1e-3` temporarily disrupted the converged `v3` trunk (`16×30` dipped to `30.5%` at step 2k before recovering to `39.5%`), though it still achieved **98.00%** on `9×9` (`490/500`) and **54.20%** on unseen `24×24` (`271/500` with TTA).
4. **Why Episode-Outcome MC `win_head` Still Plateaus Around ~45% on Expert:**
   - On `16×30`, an episode lasts ~100–200 moves and often involves multiple independent forced guesses; assigning the binary final outcome (`0` or `1`) to every move creates high credit-assignment variance for `win_head`. Breaking cleanly past ~46% into the ~50–54% exact-solver regime requires **exact local CSP/belief-state solver hybridizing** (zero-error forced-deduction overlay + 1-step expected-frontier-reduction lookahead during forced guesses).

---

## 6. Overall Conclusion

### What We Proved
1. **Supervision Structure Dominates Raw Model Scale:** Moving from sparse 1-tile DDQN (`v1`) to dense per-cell Bayesian safety supervision (`v3`) yielded a **+24 percentage point jump** on Expert `16×30` (`21% → 45%`) while cutting wall-clock training time by **~7×** (`4 hours → 34 minutes`). In contrast, tripling model size from `v3` (`1.82M`) to `v4` (`5.43M`) moved Expert win rate by `< 0.5%`.
2. **A Single Universal Network Beats Specialized Curricula:** Multi-size vectorized self-play with domain-randomized board buckets produces one universal checkpoint (`v3` or `v4`) that simultaneously matches or beats specialized `9×9` models (**95.5–96.0%**), dominates `16×16` (**85.5–87.7%**), reaches **~45%** on Expert `16×30`, and transfers zero-shot to unseen geometries (`12×20`: **78.5%**, `24×24`: **53.3%**) without retraining.
3. **Engineering Hygiene Enables Fast Iteration:** Strict process decoupling, compact `int8` ring buffers, vectorized $D_4$ symmetry, `float32`-guarded AMP, atomic checkpoints, and the interactive Win95 web debugger (`find-loss`, Q-value heatmaps, X-Ray overlay) made it possible to diagnose failure modes (premature LR decay, density shift, interior dilation) directly from behavior rather than guessing.

### Why Expert `16×30` Plateaus Around ~45% — And What Would Push Past It
With **99.88% top-1 safe-click accuracy** and **88.5% mean safe tiles cleared**, `v3` and `v4` are already solving virtually all local and medium-range deterministic deductions. The remaining ~55% of Expert losses stem from two structural ceilings inherent to myopic per-cell safety maximization ($\arg\max_a P(\text{safe}_a \mid \text{obs})$):

1. **Information Gain Under Forced Guesses:** When no 100%-safe tile exists (e.g., two candidate tiles both have $P(\text{safe}) = 0.67$), a myopic safety classifier cannot distinguish a tile that *resolves* the frontier (opening a cascade or disambiguating adjacent clues) from a tile that leaves a subsequent 50/50 guess. Bridging ~45% toward the ~50–54% exact-solver ceiling on 3×3-safe-opening Expert boards requires valuing **expected future solvability / information gain**, not just immediate single-step survival.
2. **Exact Global Mine-Count Combinatorics:** In disconnected endgame pockets where total remaining mines constrain multiple separated frontiers simultaneously, exact CSP/component enumeration outperforms approximate spatial mean-pooling.

### Production Recommendations & Future Hybrid Direction
1. **Best Production Setup Today:** Use **`v3_gn_resnet_universal_best.pt` + `--tta`** (`45.00%` Expert win rate and **90.60%** safe cleared over 500 games at 1.82M params) or **`v5_dual_head_universal_best.pt` + `--tta`** (highest 5-board composite `69.25`, **84.5%** on unseen `12×20`, **90.3%** safe cleared on `16×30` even before TTA).
2. **If Pushing Past 50% on Expert (`16×30`) in the Future:** Rather than larger pure neural networks, pair `v3`/`v5` with a **fast coupled-subset CSP solver** (exact deterministic deductions + exact global mine-count endgame enumeration) and use the neural network strictly as the **probabilistic / information-gain oracle** when the CSP solver must guess.
