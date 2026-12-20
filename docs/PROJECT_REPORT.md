# Minesweeper RL & Universal Neural Solver — Project Report

> **Date:** December 18, 2026  
> **Repository:** `Minesweeper` (`src/`, `configs/`, `checkpoints/`, `logs/`, `docs/`)  
> **Scope:** End-to-end engineering summary, empirical comparison across all model generations (Baselines, v1–v4), training dynamics analysis, and overall conclusions.

---

## 1. Executive Summary

This project set out to build a **board-size-invariant neural Minesweeper agent** that learns to play Minesweeper from scratch and generalizes zero-shot across board sizes (`6×6`, `9×9`, `16×16`, `16×30`, and arbitrary unseen dimensions), paired with a decoupled **Windows 95-styled FastAPI live web debugger** for interactive Q-value / safety-probability inspection and pre-fatal failure analysis.

Over five iterative model generations (`v1` → `v2` → `v3` → `v3.1` → `v4`), our most significant discovery was **not** simply making the network deeper or wider, but changing the **learning paradigm**:

- **Baselines (`SinglePointSolver`):** Achieves **80.5%** on Beginner (`9×9`), **45.5%** on Intermediate (`16×16`), and only **2.0%** on Expert (`16×30`), because deterministic single-cell deduction stalls on coupled multi-tile constraints and forced guesses.
- **v1 (`MinesweeperFCN`, 603K params, Masked Double DQN):** With stabilized scheduling, a 500k `int8` replay buffer, 15% O(1) mine-hit oversampling, and `0.999` EMA evaluation weights, v1 reached **94.8%** on `9×9` (100% on 50-game `seed=42` after curriculum), **76.0%** on `16×16`, and peaked at **21.0%** on Expert `16×30` — proving a small 5-layer FCN can surpass single-point heuristics by >10× on Expert, but hitting a hard ceiling from its `11×11` receptive field and sparse single-tile TD bootstrapping.
- **v2 (`MinesweeperResNetFCN`, 8 blocks, 35×35 RF, 12-ch + $D_4$ TTA):** Addressed v1's architectural bottlenecks by adding residual connections (`35×35` RF), a leakage-free 12th global mine-density channel, and batched $D_4$ Test-Time Augmentation (`--tta`), while exposing the deeper bottleneck: sparse DDQN bootstrapping scales poorly to 480-cell Expert boards.
- **v3 (`MinesweeperGNResNet`, 1.82M params, Multi-Size Dense Self-Play BCE):** Replacing sparse 1-tile TD targets with **strictly proper weighted Binary Cross-Entropy over all unrevealed cells** (`P(safe | obs)`), paired with GroupNorm + SiLU + KataGo-style global context pooling and simultaneous multi-size self-play, produced a dramatic breakthrough: **95.5%** on `9×9`, **85.5%** on `16×16`, **45.0–45.5%** on Expert `16×30` (**88.5%** safe tiles cleared), and **78.5%** zero-shot on unseen `12×20` boards — achieved in just **34 minutes** (2.41M env steps) with **99.88%** top-1 safe-click accuracy.
- **v3.1 (`MinesweeperLNResNet`, 1.82M params):** Introduced per-pixel `LayerNorm2d` and frontier-masked context pooling to make feature statistics mathematically invariant to arbitrary board area and unrevealed interior ratio, along with 6-bucket multi-random training.
- **v4 (`GNResNet-XL`, 5.43M params, C=192, L=8, 35×35 RF, 6-bucket 2× buffer):** Scaling v3 by **3× parameters** and **2× environment steps** pushed `9×9` to **96.0%** (peak **98.0%**), `16×16` to **87.7%** (peak **89.0%**), and generalized zero-shot to unseen `24×24` (576 cells, 20% density) at **53.3%** (peak **56.0%**, >13× heuristic), while plateauing at **45.3%** on Expert `16×30`.

**Headline Takeaway:** Dense per-cell Bayesian safety supervision (`v3`/`v4`) more than **doubled** Expert `16×30` win rate over tuned DDQN (`21.0% → 45.5%`) and outperformed the deterministic single-point solver by **>22×** (`2.0% → 45.5%`). Meanwhile, the near-identical Expert ceiling between 1.82M-param `v3` (`45.0–45.5%`) and 5.43M-param `v4` (`45.3%`) indicates that **model capacity is no longer the primary bottleneck** — remaining losses are dominated by forced guesses requiring multi-step information gain and exact global mine-count combinatorics.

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
| **v3.1** | `MinesweeperLNResNet` (`ln_resnet`) | ~1.82M | 6 blocks (13 convs) / `27×27` | 12 | Per-pixel `LayerNorm2d` + SiLU + frontier-masked context | Dense Weighted BCE (`frontier=1.0`, `interior=0.15`) | 6-bucket simultaneous self-play (3 canonical + 3 random) |
| **v4 (XL)** | `MinesweeperGNResNet` (`gn_resnet`) | 5,428,993 | 8 blocks (17 convs) / `35×35` | 12 | `GroupNorm(8)` + SiLU + spatial mean global context (odd blocks) | Dense Weighted BCE (`frontier=1.0`, `interior=0.15`) | 6-bucket simultaneous self-play, `2×` buffer, batch 96 |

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
| **v3** `v3_gn_resnet_universal_best.pt` (36k steps) | — | **95.50%** *(peak 99.0%)* | **85.50%** *(peak 90.0%)* | **45.00%** *(peak 45.5%, 88.5% safe)* | **78.50%** *(peak 79.5%)* | — | `N=200`, `seed=42` (`logs/v3_*.csv`) |
| **v4** `v4_gn_resnet_xl_best.pt` (70k steps) | — | **96.00%** *(peak 98.0%)* | **87.67%** *(peak 89.0%)* | **45.33%** *(85.9% safe)* | **77.67%** *(peak 80.7%)* | **53.33%** *(peak 56.0%)* | `N=300`, `seed=42` (`logs/v4_*.csv`) |

### 4.2 Safe-Tile Clearing Efficiency on Expert (`16×30`, 99 Mines)

Win rate on `16×30` is unforgiving: clearing 380 of 381 safe tiles and hitting the final 50/50 mine counts as 0% win rate. Looking at **mean safe tiles cleared** reveals how cleanly the neural models navigate Expert boards:

| Agent | Expert `16×30` Win Rate | Mean Safe Tiles Cleared | Frontier Click Ratio |
|---|---:|---:|---:|
| `RandomValidSolver` | 0.00% | 14.57% | 12.96% |
| `SinglePointSolver` | 2.00% | 40.67% | 100.00% |
| **v1** `best_9x9.pt` (zero-shot) | 0.00% | 19.57% | 80.77% |
| **v1** `best_16x30.pt` (curriculum) | 12.00–21.00% | 69.83% | 99.59% |
| **v3** `v3_gn_resnet_universal_best.pt` | **45.00–45.50%** | **88.52%** | ~99.9% |
| **v4** `v4_gn_resnet_xl_best.pt` | **45.33%** | **85.94%** *(peak 87.02%)* | ~99.9% |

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

### Implemented Next Steps (Ready for Colab GPU Execution)
1. **Production Default (`v3_gn_resnet_universal_best.pt`, 1.82M):** Matches `v4` (`5.43M`) on `16×30` (`45.0–45.5%` vs `45.3%`) and `12×20` (`78.5%` vs `77.7%`) at **3× lower memory and ~3× faster CPU/GPU inference**, making it the recommended default for local debugging and `--tta` inference.
2. **Calibration-Drift Fix (`src/train_v3.py`, `configs/v3_1_ln_resnet_universal.yaml`):** Raised `eps_end` from `0.02` → `0.05` and added temperature-scaled softmax rollout sampling (`rollout_temp: 0.35`) over top-k candidates so late-stage rollouts remain diverse and `frontier_bce` does not drift upward after step `30k–40k`.
3. **v5 Dual-Head Architecture (`src/agent/network.py`, `src/train_v3.py`, `configs/v5_dual_head_universal.yaml`):** Implemented `dual_head: true` on `MinesweeperGNResNet` and `MinesweeperLNResNet` with a zero-initialized Monte Carlo win-probability head (`win_head`) trained on completed episode outcomes (`win_loss_weight: 0.25`) with joint $D_4$ board/action augmentation, plus gated inference (`combine_safety_and_win_scores`: bypasses `win_head` whenever $\max P(\text{safe}) \ge 0.99$, activates $\log P(\text{safe}) + \alpha \log P(\text{win})$ only during forced guesses). Supports direct `--init-from checkpoints/v3_gn_resnet_universal_best.pt` warm-starting and is fully wired into `DDQNAgent`, `src/evaluate.py` (including `--tta`), and the Win95 Web Debugger (`src/web/game_session.py`).
4. **GPU Execution Notebook (`notebooks/train_v5_colab.ipynb`):** Added a ready-to-run Colab GPU notebook covering 500-game `v3`/`v4` Standard vs `--tta` benchmarks, `v3.1` (`ln_resnet`) training with the calibration-drift fix, and `v5` dual-head training (both fast 25k-step warm-start from `v3` and 60k-step from-scratch).
