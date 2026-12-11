# Minesweeper RL Agent & Win95 Live Web Debugger

A **Fully Convolutional Double DQN (DDQN)** agent that learns to play Minesweeper from scratch and transfers zero-shot across board sizes (`6×6`, `9×9`, `16×16`, `16×30`), paired with a decoupled **Windows 95-styled FastAPI live web debugger**.

## Documentation & Phased Development

Implementation is split into self-contained phase documents so each phase can be developed and verified independently:

- [SPEC.md](SPEC.md) — Confirmed technical specification & architecture
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Living system architecture, module contracts & data schemas
- [docs/DECISION_PROCESS.md](docs/DECISION_PROCESS.md) — Living Architecture Decision Records (ADRs) & trade-offs
- [docs/README.md](docs/README.md) — Phase roadmap, exit gates, and multi-chat workflow
  - [Phase 0 — Bootstrap & Repo Setup](docs/phases/phase-0-bootstrap.md)
  - [Phase 1 — Headless Environment & Baselines](docs/phases/phase-1-env-baselines.md)
  - [Phase 1.5 — Win95 Live Web Debugger](docs/phases/phase-1.5-web-debugger.md)
  - [Phase 2 — FCN & Masked Double DQN Core](docs/phases/phase-2-fcn-ddqn.md)
  - [Phase 3 — Headless Training Loop & Logging](docs/phases/phase-3-training-loop.md)
  - [Phase 4 — Checkpoint Debugger & Zero-Shot Transfer](docs/phases/phase-4-debugger-transfer.md)

## Local Setup (Windows / Python 3.12)

```powershell
# 1. Create and activate Python 3.12 virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install core + web + dev dependencies (Phase 1 & 1.5)
pip install -e ".[dev]"

# 3. Install CPU-only PyTorch + TensorBoard (Phase 2+)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install tensorboard
```

> For GPU training on Colab or a CUDA machine, install standard `pip install -e ".[rl,dev]"` (or CUDA-matched PyTorch wheels). `src/train.py` auto-detects `cuda` when available.

## Quick Commands (Once Implemented)

```powershell
# Run unit tests
.\.venv\Scripts\python.exe -m pytest -v

# Launch Win95 live web debugger on http://localhost:8000
.\.venv\Scripts\python.exe -m uvicorn src.web.server:app --reload --port 8000

# Run deterministic baseline/checkpoint evaluation
.\.venv\Scripts\python.exe -m src.evaluate --agent heuristic --board 9x9 --games 500

# Train headless DDQN agent
.\.venv\Scripts\python.exe -m src.train --config configs/board_6x6.yaml
```
