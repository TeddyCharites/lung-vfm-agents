---
name: done
description: Close a step (e.g. /done W1-1) - verify "Xong khi" criteria, update CLAUDE.md progress, propose and make a commit after approval.
argument-hint: "[step code, e.g. W1-1]"
disable-model-invocation: true
---

Step: $ARGUMENTS

1. Read the "Xong khi" criteria for this step in PROMPTS.md and check each one; say which are met and which still need me (e.g. results I must run in tmux).
2. Run /check behaviour: tests, lint, reviewer subagent.
3. If everything required is met: tick the step in CLAUDE.md "Tiến độ", add any important decision to "Ghi chú quyết định" with today's date.
4. Show `git status` and a proposed commit message (`feat: …` / `test: …` / `docs: …`). Commit only after I say OK. Never push.
