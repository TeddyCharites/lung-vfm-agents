"""Count preprocessed cases: clean / hu_suspect / error, plus lobe-mask QC groups.

    python -m lungvfm.preprocess.summary <output dir of preprocess.run>

"clean" = status ok and not hu_suspect (usable in experiments); hu_suspect cases are excluded from
every experiment (design.md 4.4.1). "error" counts distinct failed cases, from meta.json with
status error and from errors.jsonl (a case that failed early has no meta.json).
Among clean cases:
- "clean_for_tn3": lung mask ok (TN3 uses only the lung mask, so lobe problems do not matter).
- "clean_for_lobe_analysis": lobes ok and not lobe_lung_mismatch (needed where lobes are used).
- "lobe_lung_mismatch": more than 5% of the lobe labels lie outside the R231 lung mask, so the lobe
  mask is suspect.
- "lobe_mismatch_not_checked": no lobes, so that check could not run.
- "clean_but_lobes_timeout" and "clean_but_lungs_or_lobes_not_ok": lobe step killed / failed.
"""

import argparse
import json
import sys
from pathlib import Path

from lungvfm.safelog import SafeError


def summarize(output: Path) -> dict:
    clean, suspect, lung_failed, timeouts = [], [], [], []
    mismatch, unchecked, for_tn3, for_lobes = [], [], 0, 0
    metas = sorted(output.glob("case-*/meta.json")) if output.is_dir() else []
    errors_file = output / "errors.jsonl"
    if not metas and not errors_file.exists():
        raise SafeError("the output directory does not exist or holds no preprocessed case")
    failed, finished = set(), set()
    for meta_file in metas:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if meta.get("status") != "ok":
            failed.add(meta["case_id"])
            continue
        finished.add(meta["case_id"])
        if meta.get("hu_suspect"):
            suspect.append(meta["case_id"])
        else:
            clean.append(meta["case_id"])
            for_tn3 += meta.get("lung_status") == "ok"
            for_lobes += meta.get("lobes_status") == "ok" and not meta.get("lobe_lung_mismatch")
            if meta.get("lobe_lung_mismatch"):
                mismatch.append(meta["case_id"])
            if meta.get("lobes_outside_lung_fraction") is None:
                unchecked.append(meta["case_id"])  # no lobes, so the check could not run
            if meta.get("lobes_status") == "timeout":
                timeouts.append(meta["case_id"])
            elif meta.get("lung_status") != "ok" or meta.get("lobes_status") != "ok":
                lung_failed.append(meta["case_id"])
    if errors_file.exists():  # each case counts once, however often it was retried
        lines = errors_file.read_text(encoding="utf-8").splitlines()
        failed |= {json.loads(line)["case"] for line in lines if line}
    return {
        "clean": len(clean),
        "hu_suspect": len(suspect),
        "error": len(failed - finished),
        "clean_for_tn3": for_tn3,
        "clean_for_lobe_analysis": for_lobes,
        "lobe_lung_mismatch": len(mismatch),
        "lobe_mismatch_not_checked": len(unchecked),
        "clean_but_lobes_timeout": len(timeouts),
        "clean_but_lungs_or_lobes_not_ok": len(lung_failed),
        "hu_suspect_cases": suspect,
        "lobe_lung_mismatch_cases": mismatch,
        "lobes_timeout_cases": timeouts,
        "lung_failed_cases": lung_failed,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(summarize(args.output), indent=2))
    except SafeError as exc:
        print(f"Error: {exc}. Check the path you passed.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
