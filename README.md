# Minesweeper Universal Neural Solver & Win95 Live Web Debugger

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Live%20Debugger-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-Custom%20Env-0081A5)](https://gymnasium.farama.org/)
[![Tests](https://img.shields.io/badge/Tests-61%20Passing-10b981)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A **board-size-invariant neural Minesweeper solver** that learns Minesweeper from scratch and generalizes zero-shot across arbitrary board geometries (`6×6`, `9×9`, `16×16`, `16×30` Expert, unseen `12×20` and `24×24`), paired with a strictly decoupled **retro Windows 95 FastAPI live web debugger** for interactive play, Q/safety heatmaps, Top-3 candidate inspection, and automated pre-fatal failure analysis.

Built and empirically benchmarked across **six model generations (`v1`–`v5`)**, demonstrating how shifting from sparse single-tile **Masked Double DQN** to **multi-size dense Bayesian safety supervision** with **Batched $D_4$ Test-Time Augmentation** more than doubles Expert `16×30` win rate (`21.0% → 45.0–46.5%`, **90.6%** safe tiles cleared) while cutting training time by **~7×**.

<p align="center">
  <img src="docs/assets/web_debugger.png" alt="Minesweeper RL — Classic Windows 95 Live Web Debugger" width="820"/>
</p>

---

## Benchmark Highlights (Fixed Seed `42`)

<p align="center">
  <img src="docs/assets/model_comparison.svg" alt="Cross-Board Win Rate Comparison across Baselines and v1–v5 Models" width="880"/>
</p>

| Model | Params | Objective | `9×9` (10m) | `16×16` (40m) | `16×30` Expert (99m) | `12×20` *(Unseen)* | `24×24` *(Unseen)* |
|---|---:|---|---:|---:|---:|---:|---:|
| `SinglePointSolver` *(Heuristic)* | 0 | Local constraint rules | 80.5% | 45.5% | 2.0% *(40.7% safe)* | 25.5% | 4.0% |
| **v1** `MinesweeperFCN` | 603K | Masked Double DQN (`11×11` RF) | 94.8% | 76.0% | 21.0% peak *(69.8% safe)* | — | — |
| **v2** `MinesweeperResNetFCN` | 2.38M | Masked Double DQN (`35×35` RF, 12-ch) | 95.6% peak | 68.5% | 5.0% peak *(48.1% safe)* | — | — |
| **v3** `MinesweeperGNResNet` *(Standard)* | 1.82M | Multi-Size Dense Safety BCE | **96.0%** | **87.0%** | 41.8% *(87.3% safe)* | 78.5% | — |
| **v3** `MinesweeperGNResNet` **`+ D4 TTA`** | 1.82M | Batched $D_4$ Symmetry TTA (`N=500`) | 95.8% | 86.6% | **45.0%** *(**90.6% safe**)* | — | — |
| **v3.1** `MinesweeperLNResNet` | 1.82M | Per-pixel `LayerNorm2d` + Frontier Context | 95.5% *(pk 98.5%)* | 86.0% | **45.5%** *(**pk 46.5%**)* | 74.5% | 51.5% |
| **v4** `GNResNet-XL` | 5.43M | Scaled `C=192, L=8` (`35×35` RF) | 96.0% | 87.7% | **45.3%** *(85.9% safe)* | 77.7% | **53.3%** *(pk 56.0%)* |
| **v5** `Dual-Head` *(From Scratch)* | 1.83M | Dense BCE + Gated MC `win_head` | **97.0%** | **88.0%** | 43.0% *(pk 45.5%, **90.3% safe**)* | **84.5%** | 47.5% *(pk 54.5%)* |
| **v5** `Dual-Head` *(Warm-Start + TTA)* | 1.83M | Warm-start from `v3` (`N=500`) | **98.0%** *(std)* | 84.6% | 42.6% *(86.3% safe)* | 78.2% | **54.2%** |

> Full methodology, learning-curve analysis, and conclusions are documented in **[docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md)**.

<p align="center">
  <img src="docs/assets/training_curves.svg" alt="Universal Self-Play Training Dynamics and Frontier BCE Calibration" width="880"/>
</p>

---

## Key Engineering Highlights

- **Paradigm Shift — Dense Bayesian Safety Supervision (`src/train_v3.py`):** Replaced noisy single-tile DDQN TD-bootstrapping with strictly proper weighted Binary Cross-Entropy over every unrevealed cell (`frontier_weight=1.0`, `interior_weight=0.15`), delivering **~100–300× denser spatial gradient signal** per state and calibrated posterior probabilities $\sigma(\text{logit}) = P(\text{safe} \mid \text{obs})$ with zero inference-time leakage.
- **Board-Size-Invariant Architectures (`src/agent/network.py`):** Four fully convolutional backbones with zero pooling and zero BatchNorm — `MinesweeperFCN`, `MinesweeperResNetFCN`, `MinesweeperGNResNet` (GroupNorm + SiLU + KataGo-style spatial global context), and `MinesweeperLNResNet` (per-pixel `LayerNorm2d` + frontier-masked context for exact spatial area invariance) — plus optional **v5 Dual-Head** gated forced-guess tie-breaking (`win_head`).
- **Symmetry & Throughput Engineering (`src/agent/`, `src/train.py`):** Compact `int8` ring buffers (~44× RAM reduction), O(1) swap-remove mine-hit oversampling, EMA evaluation weights (`0.999`), `float32`-guarded CUDA AMP (`bfloat16`/`float16`), vectorized $D_4$ dihedral training augmentation, and zero-retraining **Batched $D_4$ TTA** (`--tta`, **+3.20%** on 500-game Expert `16×30`).
- **Strictly Decoupled Win95 Live Web Debugger (`src/web/`):** Zero-build vanilla HTML5/CSS3/ES6 frontend served by FastAPI with thread-safe session state, `(mtime, size)` checkpoint hot-reloading, exact snapshot `Undo`, interactive Human + AI Hint mode, Q/safety heatmaps, Top-3 overlays, X-Ray mine view, and automated **Find Next Loss (`L`)** that stops 1 move before a fatal click.

---

## Repository Layout

```text
Minesweeper/
├── configs/                    # YAML configs for v1 (6x6–16x30), v2 ResNet, v3/v3.1/v4/v5 universal
├── docs/
│   ├── PROJECT_REPORT.md       # Full empirical report across Baselines & v1–v5
│   ├── ARCHITECTURE.md         # Living system architecture, module contracts & schemas
│   ├── DECISION_PROCESS.md     # Architecture Decision Records (ADR-001 through ADR-018)
│   ├── assets/                 # Benchmark charts (SVG) & Win95 debugger screenshot (PNG)
│   └── phases/                 # Modular engineering specifications (Phases 0–4)
├── notebooks/
│   ├── train_colab.ipynb       # v1 DDQN Colab GPU training & curriculum (Stages 1–5)
│   ├── train_v2_colab.ipynb    # v2 ResNet DDQN + TTA Colab GPU notebook
│   └── train_v5_colab.ipynb    # v3/v4 TTA benchmark, v3.1 LNResNet & v5 Dual-Head Colab notebook
├── src/
│   ├── env/                    # Headless Gymnasium MinesweeperEnv + Random/SinglePoint baselines
│   ├── agent/                  # FCN / ResNet / GNResNet / LNResNet / Dual-Head, D4 buffer, DDQNAgent
│   ├── web/                    # FastAPI server, GameSession hot-reload/undo, retro Win95 static UI
│   ├── train.py                # Headless DDQN trainer (v1 / v2) with CSV + TensorBoard logging
│   ├── train_v3.py             # Vectorized multi-size dense self-play trainer (v3 / v3.1 / v4 / v5)
│   └── evaluate.py             # Fixed-seed multi-board, custom-dimension, zero-shot & TTA harness
├── tests/                      # Pytest suites (env, web API, agent/D4/DDQN, train, v3/v3.1/v5)
├── pyproject.toml
└── SPEC.md
```

---

## Quickstart

### 1. Setup (Python 3.12)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# CPU-only PyTorch (local inference & web debugger)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install tensorboard
```
> For CUDA GPU training (local or Colab), install standard `pip install -e ".[rl,dev]"`. Training scripts auto-detect `cuda` with `bfloat16`/`float16` AMP.

### 2. Launch the Win95 Live Web Debugger
```powershell
python -m uvicorn src.web.server:app --reload --port 8000
```
Open **`http://localhost:8000`** to watch checkpoints play step-by-step, inspect Q/safety heatmaps (`H`), reveal mines with X-Ray (`X`), step backward (`←`), or jump 1 move before a fatal mistake with **Find Loss (`L`)**.

### 3. Evaluate Agents & Zero-Shot Transfer
```powershell
# Deterministic baseline evaluation
python -m src.evaluate --agent heuristic --boards 6x6 9x9 16x16 16x30 --games 500 --seed 42

# Evaluate a trained universal checkpoint with Batched D4 TTA
python -m src.evaluate --agent checkpoints/v3_gn_resnet_universal_best.pt --boards 9x9 16x16 16x30 --games 500 --tta

# Zero-shot evaluation on arbitrary unseen board dimensions (e.g., 24x24, 115 mines)
python -m src.evaluate --agent checkpoints/v5_dual_head_universal_best.pt --rows 24 --cols 24 --mines 115 --games 200 --tta
```

### 4. Train Models
```powershell
# Universal multi-size dense self-play (v3 GNResNet / v3.1 LNResNet / v5 Dual-Head)
python -m src.train_v3 --config configs/v3_gn_resnet_universal.yaml --run-name v3_gn_resnet_universal
python -m src.train_v3 --config configs/v3_1_ln_resnet_universal.yaml --run-name v3_1_ln_resnet_universal
python -m src.train_v3 --config configs/v5_dual_head_universal.yaml --run-name v5_dual_head_universal

# Classic Masked Double DQN (v1 / v2)
python -m src.train --config configs/board_9x9.yaml
```

### 5. Run the Test Suite
```powershell
python -m pytest -v
```

---

## Documentation

- **[Project Report (`docs/PROJECT_REPORT.md`)](docs/PROJECT_REPORT.md)** — Complete benchmark tables, failure-mode diagnostics across `v1`–`v5`, TTA ablations, and conclusions.
- **[System Architecture (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md)** — Module boundaries, observation/checkpoint schemas, and web API contracts.
- **[Decision Process (`docs/DECISION_PROCESS.md`)](docs/DECISION_PROCESS.md)** — Full Architecture Decision Records (ADRs) documenting trade-offs and engineering iterations.
- **[Technical Specification (`SPEC.md`)](SPEC.md)** — Original design specification and core invariants.
