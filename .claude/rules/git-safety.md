# Git Safety

## Branches

- Work on feature branches -- never commit to `main` directly unless it's a simple fix or doc task.
- Naming: `feat/`, `fix/`, `study/`, etc.
- All changes go through PRs via `gh pr create`
- Before committing: `git branch --show-current` to verify branch

## Forbidden (enforced by hooks)

- `git push --force`, `git reset --hard`, `git clean -f`, `git checkout .`, `git restore .`
- Staging `.env`, `credentials`, `*.secret`, `settings.local.json`

## Commits

Conventional: `feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `study:`

No API tokens in code or commit messages. Model weights are gitignored.
