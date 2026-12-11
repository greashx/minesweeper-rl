# Phased Implementation Guide

This project is split into **6 self-contained phase documents** so you can execute each phase in a separate chat without carrying over stale context.

## Living Documentation (Maintained Every Phase)
- [ARCHITECTURE.md](ARCHITECTURE.md) — Current system architecture, implemented modules, interfaces, and data contracts.
- [DECISION_PROCESS.md](DECISION_PROCESS.md) — Architecture Decision Records (ADRs) capturing why key choices were made and alternatives considered.

Every phase chat **must** read both files for context and update both files as part of its Exit Gate before committing.

## How to Use in a New Chat

In a fresh chat, simply reference the phase file you want to execute:
```text
@docs/phases/phase-1.5-web-debugger.md implement this phase and verify the exit gate
```

Each phase document includes:
- Prerequisites & confirmed architectural decisions
- Exact file paths, interfaces, and data contracts
- Edge cases to guard against
- Exact verification commands & exit gate criteria

## Phase Roadmap & Status

| Phase | Document | Scope | Exit Gate | Status |
|---|---|---|---|---|
| **Phase 0** | [phase-0-bootstrap.md](phases/phase-0-bootstrap.md) | Docs, `.gitignore`, `pyproject.toml`, Python 3.12 `.venv`, private GitHub repo | Repo pushed to `greashx/minesweeper-rl` | `[x]` Docs & repo setup |
| **Phase 1** | [phase-1-env-baselines.md](phases/phase-1-env-baselines.md) | `MinesweeperEnv`, `solvers.py`, `evaluate.py`, YAML configs, `test_env.py` | 100% `pytest tests/test_env.py` + `check_env` pass | `[x]` Complete |
| **Phase 1.5** | [phase-1.5-web-debugger.md](phases/phase-1.5-web-debugger.md) | FastAPI server, `GameSession`, Win95 retro UI, `test_web.py` | `pytest tests/test_web.py` + live UI verified on `:8000` | `[x]` Complete |
| **Phase 2** | [phase-2-fcn-ddqn.md](phases/phase-2-fcn-ddqn.md) | CPU PyTorch + TensorBoard, `MinesweeperFCN`, `ReplayBuffer` ($D_4$), `DDQNAgent`, `test_agent.py` | `pytest tests/test_agent.py` + masked TD & overfit pass | `[x]` Complete |
| **Phase 3** | [phase-3-training-loop.md](phases/phase-3-training-loop.md) | `src/train.py`, CSV + TensorBoard logging, `--init-from` / `--resume`, `6×6` smoke test | Smoke run saves valid `.pt`, CSV & TB logs; resume works | `[x]` Complete |
| **Phase 4** | [phase-4-debugger-transfer.md](phases/phase-4-debugger-transfer.md) | `.pt` checkpoint loading in web debugger & `evaluate.py`, zero-shot `16×16`/`16×30` eval | Full `pytest` + live Q-heatmap & Find-Loss verified | `[x]` Complete |

> **At the end of every phase:** update `docs/ARCHITECTURE.md`, record any new ADRs in `docs/DECISION_PROCESS.md`, and check off `[x]` in the table above before committing and pushing.
