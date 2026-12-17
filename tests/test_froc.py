import numpy as np
import pytest
from nodule_froc import cpm, froc_curve, match_case, read_annotations


def test_matching_follows_the_luna16_rules():
    nodules = [(np.array([0.0, 0, 0]), 10.0), (np.array([50.0, 0, 0]), 6.0)]
    excluded = [(np.array([0.0, 50, 0]), -1.0)]  # unknown size counts as 10 mm
    candidates = [
        ([1.0, 0, 0], 0.7),  # hit
        ([2.0, 0, 0], 0.9),  # second hit on the same nodule: not a false positive
        ([0.0, 54, 0], 0.8),  # on an excluded finding: ignored
        ([53.5, 0, 0], 0.6),  # just outside the 3 mm radius: false positive
    ]
    hits, false_positives = match_case(candidates, nodules, excluded)
    assert hits == [0.9, None] and false_positives == [0.6]


def test_froc_and_cpm_by_hand():
    # 2 scans, 4 nodules; 0.9 hit, 0.8 false, 0.7 hit, 0.6 false, one nodule never found
    fps, sens = froc_curve([0.9, 0.7, None, 0.5], [0.8, 0.6], n_scans=2)
    assert fps.tolist() == [0, 0, 0.5, 0.5, 1, 1]
    assert sens.tolist() == [0, 0.25, 0.25, 0.5, 0.5, 0.75]
    values, score = cpm(fps, sens)
    assert values == pytest.approx([0.25, 0.25, 0.5, 0.75, 0.75, 0.75, 0.75])
    assert score == pytest.approx(np.mean(values))


def test_read_annotations(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("seriesuid,coordX,coordY,coordZ,diameter_mm\nu,1,2,3,4.5\n", encoding="utf-8")
    (centre, diameter), = read_annotations(path)["u"]  # fmt: skip
    assert centre.tolist() == [1, 2, 3] and diameter == 4.5
