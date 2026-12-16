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


@pytest.mark.parametrize(
    "text",
    ["Ø99mm", "φ99 mm", "d99mm", "x99 mm", "_99 mm_", "__99mm__", "Kích thước,99 mm", "dài.99 mm",
     "nodule_99mm"],
)  # fmt: skip
def test_numbers_are_read_whatever_precedes_them(text):
    assert report.unsupported_numbers(text, CONTEXT) == [99]


def test_ranges_and_names():
    assert report.unsupported_numbers("6-8 mm", CONTEXT) == [6, 8]
    names = "medsam2, vista3d, retinanet3d, 99 mm^3"
    assert report.unsupported_numbers(names, CONTEXT) == [99]


@pytest.mark.parametrize("token", ["1.436,8", "1,436.8", "1.436.800"])
def test_thousands_separator_is_reported_not_parsed(token):
    text = f"thể tích {token} mm³"
    assert report.thousands_separated(text) == [token]
    assert report.unsupported_numbers(text, CONTEXT) == []
    issues = report.check_numbers(text, CONTEXT)
    assert report.thousands_warning(token) in issues
    assert "không dùng dấu phân cách hàng nghìn" in report.thousands_warning(token)


@pytest.mark.parametrize("text", ["1436,8", "1436.8", "0.123", "12,5 mm", "6,10 mm"])
def test_plain_numbers_are_not_thousands(text):
    assert report.thousands_separated(text) == []


@pytest.mark.parametrize("dash", ["\u2013", "-"])
def test_disclaimer_accepts_both_dashes(dash):
    text = report.DISCLAIMER.replace("\u2013", dash)
    assert report.missing_lines(text, simulated=False) == []
