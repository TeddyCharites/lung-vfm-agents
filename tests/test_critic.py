import pytest

from lungvfm.agents import report

CONTEXT = {"nodule_1": {"id": 1, "diameter_mm": 8.2}, "summary": {"nodule_count": 1}}


def test_placeholders_pass():
    assert report.check_numbers("Nốt {nodule_1.id}: {nodule_1.diameter_mm} mm", CONTEXT) == []


def test_hand_written_and_wrong_numbers_are_caught():
    issues = report.check_numbers("Nốt {nodule_1.id}: 12.5 mm", CONTEXT)
    assert any("Số viết tay" in i for i in issues)
    assert any("không khớp" in i for i in issues)


def test_tolerance():
    assert report.unsupported_numbers("8,3 mm", CONTEXT) == []
    assert report.unsupported_numbers("8.4 mm", CONTEXT) == [8.4]


def test_unknown_placeholder_and_missing_disclaimer():
    assert report.check_numbers("{nodule_9.diameter_mm}", CONTEXT)
    issues = report.check_required("## Giới hạn", [], simulated=True)
    assert f"Thiếu dòng: {report.DISCLAIMER}" in issues
    assert any(report.SIMULATED_LABEL in i for i in issues)


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("12,5 mm", 12.5), ("12,5mm", 12.5), ("12.5mm", 12.5), ("99mm", 99), ("99 mm", 99),
        ("99mm³", 99), ("99 mm³", 99), ("99mm3", 99), ("99 mm^3", 99), ("99%", 99), ("99 %", 99),
        ("-650 HU", -650), ("-650HU", -650), ("\u2212650 HU", -650), ("(-650HU)", -650),
    ],
)  # fmt: skip
def test_every_number_form_is_read(text, value):
    assert report.unsupported_numbers(text, CONTEXT) == [value]
    # and the same form passes when a tool really produced the value
    assert report.unsupported_numbers(text, {"g": {"v": value}}) == []
    assert any("Số viết tay" in i for i in report.check_numbers(text, CONTEXT))


def test_dimensions_and_non_measurements():
    assert report.unsupported_numbers("3x4 mm", CONTEXT) == [3, 4]
    assert report.unsupported_numbers("Ca CT-4a12bf46, ảnh 3D, nodule_2, mm3", CONTEXT) == []


def test_flags_are_checked_per_nodule():
    flags = [{"code": "c", "message": "Cờ.", "finding_id": f"nodule_{i}"} for i in (1, 2)]
    assert report.missing_flags("- Nốt 1: Cờ.", flags) == [flags[1]]
    assert report.missing_flags("- Nốt 1: Cờ.\n- Nốt 2: Cờ.", flags) == []
