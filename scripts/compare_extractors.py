"""Load each candidate extractor and measure feature dimension, time and VRAM of one patch.

No labels are used, so this says nothing about Dice.

  uv run python scripts/compare_extractors.py
"""

import time

import torch

from lungvfm.config import load_settings
from lungvfm.models import fewshot
from lungvfm.safelog import describe_error


def main() -> int:
    settings = load_settings()
    device = settings.device
    cuda = device.startswith("cuda")
    print("| extractor | version | channels | grid | forward s | head train step s | VRAM MB |")
    print("|---|---|---|---|---|---|---|")
    for name in fewshot.BUILDERS:
        try:
            if cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            extractor = fewshot.load_extractor(name, settings.data_dir / "models", device)
            x = torch.full((1, 1) + (fewshot.PATCH,) * 3, -700.0, device=device)
            for _ in range(2):  # the second pass is the one timed
                start = time.perf_counter()
                with fewshot.autocast(device):
                    features = extractor.features(x)
                if cuda:
                    torch.cuda.synchronize()
                forward = time.perf_counter() - start
            head = fewshot.Head(extractor.channels).to(device)
            labels = torch.zeros((1,) + x.shape[2:], dtype=torch.long, device=device)
            start = time.perf_counter()
            with fewshot.autocast(device):
                logits = head(features.float(), x.shape[2:])
            fewshot.loss_on_labelled(logits.float(), labels).backward()
            step = time.perf_counter() - start
            vram = torch.cuda.max_memory_allocated() // 2**20 if cuda else "-"
            grid = "x".join(map(str, features.shape[2:]))
            print(f"| {name} | {extractor.info.version} | {extractor.channels} | {grid} | "
                  f"{forward:.2f} | {step:.2f} | {vram} |")  # fmt: skip
            del extractor, head
        except Exception as error:  # noqa: BLE001  report the other candidate too
            print(f"| {name} | failed: {describe_error(error)} | | | | | |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
