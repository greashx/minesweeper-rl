# Documentation Index

This directory contains the project's empirical report, architecture reference, decision log, and modular phase specifications.

## Core Documentation
- **[PROJECT_REPORT.md](PROJECT_REPORT.md)** — Full empirical evaluation across Baselines and model generations `v1`–`v5`, Standard vs. Batched $D_4$ TTA benchmarks, learning-curve analysis, and overall conclusions.
- **[ARCHITECTURE.md](ARCHITECTURE.md)** — System architecture, module contracts, network backbones, checkpoint formats, and web API data schemas.
- **[DECISION_PROCESS.md](DECISION_PROCESS.md)** — Architecture Decision Records (`ADR-001` through `ADR-018`) capturing engineering trade-offs, failure modes, and rationale.

## Implementation Roadmap (Completed)

| Phase | Specification | Scope | Status |
|---|---|---|---|
| **Phase 0** | [phase-0-bootstrap.md](phases/phase-0-bootstrap.md) | Repo layout, `.gitignore`, `pyproject.toml`, Python 3.12 setup | Complete |
| **Phase 1** | [phase-1-env-baselines.md](phases/phase-1-env-baselines.md) | `MinesweeperEnv`, `RandomValidSolver`, `SinglePointSolver`, evaluation harness | Complete |
| **Phase 1.5** | [phase-1.5-web-debugger.md](phases/phase-1.5-web-debugger.md) | FastAPI server, `GameSession` (Undo & Find-Loss), retro Win95 web UI | Complete |
| **Phase 2** | [phase-2-fcn-ddqn.md](phases/phase-2-fcn-ddqn.md) | Board-size-invariant FCN, compact `int8` $D_4$ `ReplayBuffer`, Masked `DDQNAgent` | Complete |
| **Phase 3** | [phase-3-training-loop.md](phases/phase-3-training-loop.md) | Headless training loop, CSV + TensorBoard logging, `--init-from` / `--resume` | Complete |
| **Phase 4** | [phase-4-debugger-transfer.md](phases/phase-4-debugger-transfer.md) | Live `.pt` checkpoint hot-reloading in web debugger & zero-shot transfer suite | Complete |
| **v2–v5** | [PROJECT_REPORT.md](PROJECT_REPORT.md) | ResNet + 12-ch mine density, Batched $D_4$ TTA, Multi-size Dense BCE (`GNResNet`, `LNResNet`, `XL`, `Dual-Head`) | Complete |
