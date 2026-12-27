"""Run cases on this machine and export them for DEMO_MODE (demo_cases/, never committed).

Only give it anonymised NIfTI volumes: the image itself is copied into demo_cases/.

  uv run python scripts/export_demo.py --name lidc_01 /path/to/image.nii.gz
"""

import argparse
import re
from pathlib import Path

from lungvfm.config import REPO_ROOT, load_settings
from lungvfm.safelog import setup_safe_logging
from lungvfm.service import persistent_runner


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("image", type=Path)
    parser.add_argument("--name", required=True, help="folder name: letters, digits, _ and -")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        parser.error("--name may contain only letters, digits, _ and -")
    setup_safe_logging()
    runner = persistent_runner(load_settings())
    state = runner.start(args.image)
    target = REPO_ROOT / "demo_cases" / args.name
    runner.export_demo(state["study_id"], target)
    for tool, output in state["model_outputs"].items():
        print(f"{tool}: {output['status']}")
    print(f"exported to {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
