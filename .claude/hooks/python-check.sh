#!/bin/bash
# PostToolUse hook (Edit/Write): remind to run tests after Python file changes.
# Hook input is JSON on stdin.

INPUT=$(cat)
FILE_PATH=$(echo "$INPUT" | jq -r '.tool_input.file_path // empty')

if ! echo "$FILE_PATH" | grep -qE '\.py$'; then
  exit 0
fi

jq -n '{
  hookSpecificOutput: {
    additionalContext: "Python file modified. Run `pytest tests/ -v` to verify. Run `ruff check .` for lint."
  }
}'
exit 0
