"""Generate a synthetic CT case with known nodules."""

import argparse
from pathlib import Path

from lungvfm.config import load_settings
from lungvfm.synthetic import make_synthetic_ct


def main() -> None:
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=settings.synthetic_seed)
    parser.add_argument("--out", type=Path, default=settings.storage_dir / "demo")
    args = parser.parse_args()
    print(make_synthetic_ct(args.out, args.seed))


if __name__ == "__main__":
    main()
