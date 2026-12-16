---
name: next-step
description: Find the next unfinished step (W1-1 … W6-3) and start it in plan mode.
disable-model-invocation: true
---

1. Read the "Tiến độ" checklist in CLAUDE.md and find the first unchecked step (or use $ARGUMENTS if a step code is given).
2. Open PROMPTS.md, find that step's section, and show me (in Vietnamese): the step goal, "Bạn tự làm" items, and "Xong khi" criteria.
3. Read the docs/design.md sections that step references (grep for the section numbers).
4. Propose an implementation plan for that step's prompt. Do not create or edit files until I approve.
