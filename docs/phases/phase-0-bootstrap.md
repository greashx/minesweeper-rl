# Phase 0 — Repository Bootstrap, Documentation & Private GitHub Repo

**Prerequisites:** None  
**Goal:** Establish the repository root, confirmed specification, per-phase markdown plans, Python 3.12 virtual environment, and private GitHub remote (`greashx/minesweeper-rl`).

---

## Deliverables

- [x] `.gitignore` (excludes `.venv/`, `__pycache__/`, `checkpoints/*.pt`, `logs/`, `runs/`, `.pytest_cache/`)
- [x] `pyproject.toml` (Python `>=3.11`, core + web deps, `[rl]` and `[dev]` extras, pytest config)
- [x] `checkpoints/.gitkeep`
- [x] `SPEC.md` (confirmed architecture & interview decisions)
- [x] `README.md` (local setup and quick commands)
- [x] `docs/README.md` and `docs/phases/phase-*.md` (self-contained phase guides)
- [x] Private GitHub repository `greashx/minesweeper-rl` with initial push
- [ ] Local Python 3.12 `.venv` created and core/dev dependencies installed (can be run at the start of Phase 1 if not already done)

## Local Environment Bootstrap Commands

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\pip.exe install -e ".[dev]"
```

## Exit Gate

- `git status` is clean on `main`
- `git remote -v` points to `https://github.com/greashx/minesweeper-rl.git` (private)
- All 6 phase markdown files exist under `docs/phases/`
