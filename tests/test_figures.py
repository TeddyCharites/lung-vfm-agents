import sys

from lungvfm.config import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import make_figures  # noqa: E402


def test_figures_are_drawn_from_files_and_missing_ones_skipped(tmp_path, capsys):
    results = tmp_path / "results"
    results.mkdir()
    (results / "tn1_val.csv").write_text(
        "method,dice_mean,dice_sd,err_mm_mean,err_mm_sd,n_matched,n_cases\n"
        "box,0.4,0.1,1.3,0.7,5,3\nhu,0.7,0.1,1.5,1.8,5,3\nmedsam2,0.8,0.1,0.9,0.8,5,3\n"
    )
    make_figures.main(results, tmp_path / "figures")
    drawn = sorted(p.name for p in (tmp_path / "figures").iterdir())
    assert drawn == ["tn1_val_diameter_error.png", "tn1_val_dice.png"]
    assert "tn2: skipped" in capsys.readouterr().out
