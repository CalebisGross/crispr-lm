#!/bin/bash
# SessionStart hook: Inject project context at session start.
# Hook input is JSON on stdin.

cat > /dev/null  # consume stdin

jq -n '{
  hookSpecificOutput: {
    hookEventName: "SessionStart",
    additionalContext: "CRISPR-LM SESSION START: You MUST call recall_project and recall (with relevant keywords) before doing any work. This is a research project — follow the scientific method rules. Check experiments/registry.md for current experiment status."
  }
}'
exit 0
