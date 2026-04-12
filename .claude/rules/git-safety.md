# Git Safety

## Branch Workflow

- Primary branch: `main`
- **All new work starts on a feature branch** -- never commit directly to `main`
- Branch naming: `feat/<description>`, `fix/<description>`, `study/<description>`
- Before branching: `git stash` (if dirty), `git pull origin main`, then `git checkout -b <branch>`
- **Before committing:** Run `git branch --show-current` to verify you're on the intended branch.
- **All changes go through a PR** -- push the branch, open a PR with `gh pr create`
- No blind commits to main, no YOLO pushes

## Forbidden Operations

Enforced by `.claude/hooks/protect-git.sh` and `.claude/hooks/no-secrets.sh`:

- `git push --force` / `git push -f`
- `git reset --hard`
- `git clean -f`
- `git checkout .` / `git restore .`
- Staging `.env`, `credentials`, `*.secret`, `settings.local.json`

## Commit Messages (Conventional Commits)

- `feat: add causal tracing implementation` -- new feature
- `fix: correct CCI normalization` -- bug fix
- `docs: update experiment registry` -- documentation only
- `refactor: simplify hook utilities` -- code change, no behavior change
- `test: add CCI computation coverage` -- tests only
- `study: Phase 0 pilot results for factual hallucination` -- experiment results

## Secrets

- Never include API tokens in commit messages or code
- Model weights are gitignored (large files)
