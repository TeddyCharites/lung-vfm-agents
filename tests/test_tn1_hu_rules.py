import sys

from lungvfm.config import REPO_ROOT, VerifierThresholds
from lungvfm.schemas import Nodule

sys.path.insert(0, str(REPO_ROOT / "eval"))

import tn1_hu_rules  # noqa: E402


def detection(correct, elongation):
    nodule = Nodule(
        id=1, box_source="retinanet3d", diameter_mm=8, mean_diameter_mm=8, volume_mm3=260,
        mean_hu=0, lobe="RUL", mask_box_iou=1, mask_outside_box_fraction=0,
        hu_box_fill=0.5, hu_elongation=elongation, hu_outside_fraction=0.0,
    )  # fmt: skip
    return {"nodule": nodule, "correct": correct}


def test_choice_separates_and_prefers_the_loosest_tie():
    data = [detection(True, 1.2)] * 10 + [detection(False, 2.2)] * 10
    choice = tn1_hu_rules.choose(data, VerifierThresholds())
    assert choice["changed"] and choice["max_hu_elongation"] == 2.0
    assert (choice["min_hu_box_fill"], choice["max_hu_outside_fraction"]) == (0.05, 0.7)


def test_choice_keeps_the_default_with_too_few_or_no_signal():
    defaults = VerifierThresholds()
    few = tn1_hu_rules.choose([detection(True, 1.2)] * 20, defaults)
    flat = [detection(True, 1.2)] * 10 + [detection(False, 1.2)] * 10
    for choice in (few, tn1_hu_rules.choose(flat, defaults)):
        assert not choice["changed"] and choice["max_hu_elongation"] == 2.5


def test_precision_gap():
    cases = [[("high", True), ("medium", False)]] * 5
    assert tn1_hu_rules.precision_gap(cases)[:3] == (1.0, 1.0, 1.0)
