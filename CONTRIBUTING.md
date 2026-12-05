# Contributing to Autonomous Clash Royale Agent (`coc_vit`)

## Local Development Setup

```powershell
python -m venv .venv
.venv\Scripts\pip.exe install -r requirements.txt -r requirements-dev.txt
.venv\Scripts\pre-commit.exe install
```

## Quality & Architecture Standards

Every pull request must satisfy the repository's automated quality gates:

- **Function & Module Size:** Functions `<= 30` statements, cyclomatic complexity `<= 8`, `<= 5` arguments, modules `<= 300` lines.
- **Typing & Cleanliness:** `mypy src --ignore-missing-imports` clean, zero `print()` calls in `src/` (use `logging`), zero `global` statements, zero `# type: ignore` in `src/`, and zero `assert` statements for runtime validation.
- **Formatting & Linting:** `ruff check src tests` and `ruff format --check src tests` must pass with zero warnings.
- **Frontend JS Checks:** `npm run typecheck` (`tsc --checkJs`), `npm run lint` (`eslint`), and `npm run format:check` (`prettier`) must pass on `src/dashboard/static/`.
- **Behavioral Preservation:** `pytest tests/test_golden_master.py -v` verifies simulator, encoder, heuristic, and PPO stability; `ClashPolicyNet().count_parameters()` must remain `< 10_000_000` (currently `690,183`).

## Pre-Push Verification Commands

```powershell
ruff check src tests
ruff format --check src tests
python -m mypy src --ignore-missing-imports
radon cc src -n C
xenon --max-absolute B --max-modules A --max-average A src
pytest tests/ -v --cov=src --cov-branch --cov-report=term-missing --cov-fail-under=95
bandit -r src -ll
npm run typecheck
npm run lint
npm run format:check
```
