# Code Quality

## Scope

- Only change what was asked for. Call out tangential fixes, don't silently do them.
- No drive-by refactors. One logical change per task.
- Don't add comments, docstrings, or annotations to untouched code.

## Finish First

- Task is done when it runs correctly AND is tested -- not when the code compiles.
- Don't rush to commit/push/PR until work is verified.
- Only create a PR when asked or when work is genuinely complete.

## Standards

- No magic numbers -- define constants with descriptive names
- Research code must be reproducible given same inputs and seed
- Keep PRs reviewable -- small, focused diffs
- If a change is growing large, pause and check in
