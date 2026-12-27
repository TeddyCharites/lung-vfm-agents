"""Choose the 20 OSIC cases of TN3 and split them 10 train / 10 test (by patient: one CT each).

Reads the preprocessed cases (meta.json). Excludes failed and hu_suspect cases, then takes the 20
with the thinnest slices (ties by case id). Writes configs/splits/osic_selected.json and
osic_tn3.json, and never overwrites them: the split must exist before any labelling.

  uv run python data/osic_select.py
"""

import argparse
import json
from pathlib import Path

import numpy as np

from lungvfm.config import load_settings
from lungvfm.fibrosis import SELECTED_FILE, SPLIT_FILE

N_CASES = 20
SEED = 0


def select(metas: list[dict], n: int = N_CASES) -> tuple[list[str], dict]:
    usable = [
        m for m in metas if m["status"] == "ok" and m["lung_status"] == "ok" and not m["hu_suspect"]
    ]
    counts = {
        "preprocessed": len(metas),
        "excluded_hu_suspect": sum(bool(m["hu_suspect"]) for m in metas),
        "excluded_failed": sum(m["status"] != "ok" or m["lung_status"] != "ok" for m in metas),
        "usable": len(usable),
    }
    if len(usable) < n:
        raise ValueError(f"only {len(usable)} usable cases, {n} needed")
    usable.sort(key=lambda m: (round(m["spacing_mm"][2], 2), m["case_id"]))
    return [m["case_id"] for m in usable[:n]], counts


def split_cases(cases: list[str], seed: int = SEED) -> dict[str, list[str]]:
    order = np.random.default_rng(seed).permutation(len(cases))
    names = [sorted(cases)[i] for i in order]
    half = len(names) // 2
    return {"train": sorted(names[:half]), "test": sorted(names[half:])}


def main(argv=None) -> int:
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--preprocessed", type=Path, default=settings.storage_dir / "preprocessed")
    args = parser.parse_args(argv)
    if SPLIT_FILE.exists() or SELECTED_FILE.exists():
        print(f"{SPLIT_FILE.name} already exists: not overwritten.")
        return 1
    metas = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(args.preprocessed.glob("case-*/meta.json"))
    ]
    cases, counts = select(metas)
    selected = {"rule": "20 thinnest-slice usable cases", "counts": counts, "cases": sorted(cases)}
    SELECTED_FILE.write_text(json.dumps(selected, indent=1), encoding="utf-8")
    split = {"seed": SEED, "unit": "patient (one CT per patient)", **split_cases(cases)}
    SPLIT_FILE.write_text(json.dumps(split, indent=1), encoding="utf-8")
    print(counts)
    print(f"train {len(split['train'])}, test {len(split['test'])}: {SPLIT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
