---
name: tn-report
description: Audit one experiment (e.g. /tn-report TN1) and turn its results into report-ready Vietnamese text and tables.
argument-hint: "[TN1 … TN6]"
disable-model-invocation: true
---

Experiment: $ARGUMENTS

1. Use the eval-auditor subagent on this experiment's code and eval/results files. If it finds leakage or metric errors, stop and list the fixes.
2. If clean, use the doc-writer subagent to update eval/results/summary.md with the matching table (Bảng 6.x) and 1–2 paragraphs of Vietnamese commentary, including number of cases, seeds and model versions.
3. Remind me which figures (hinh_6_x.png) to insert into the Word report.
