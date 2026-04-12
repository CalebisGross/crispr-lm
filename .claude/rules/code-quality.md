# Code Quality & Scope Discipline

## Finish the Work First

- The goal is working, tested code -- not a PR.
- Do NOT rush to commit, push, or open a PR until the actual work is done and verified.
- A task is not done when the code runs. It's done when it runs correctly and is tested.
- Only create a PR when explicitly asked, or when the work is genuinely complete and tested.

## Scope

- Only change what was asked for
- If you spot something worth fixing but it wasn't requested, call it out instead of silently doing it
- No drive-by refactors
- One logical change per task

## Research Code Standards

- Research code must be reproducible. Scripts must produce the same output given the same input and random seed.
- Set random seeds explicitly: `torch.manual_seed(seed)`, `numpy.random.seed(seed)`
- Log all hyperparameters and configuration at the top of every experiment script
- No magic numbers -- define constants with descriptive names
- Fail loud: if something is wrong, crash with a clear error message. A silent wrong number is worse than a traceback.

## Python Style

- ruff for linting and formatting (`ruff check .`, `ruff format .`)
- Line length 100
- Type hints on public function signatures
- Docstrings on public functions (numpy style)
- No `from module import *` -- explicit imports only

## Review Mindset

- Don't add comments, docstrings, or type annotations to untouched code
- Keep PRs reviewable -- small, focused diffs
- If a change is getting large, pause and check in with the user
