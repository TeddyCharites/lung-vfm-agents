---
name: check
description: Run tests and lint, then have the reviewer subagent check the current changes against CLAUDE.md rules.
disable-model-invocation: true
allowed-tools: Bash(uv run pytest *) Bash(uv run ruff *) Bash(git status *) Bash(git diff *)
---

1. Use the test-runner subagent to run tests and lint and fix only small safe issues.
2. Use the reviewer subagent on the current `git diff`.
3. Summarize in Vietnamese: tests (pass/fail), lint, reviewer verdict, and the list of things I must decide or fix.
