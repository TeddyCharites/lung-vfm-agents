"""Placeholder rendering and code-level report checks (Critic layer 1)."""

import re
import unicodedata

DISCLAIMER = "Báo cáo do AI soạn nháp – cần bác sĩ duyệt"
SIMULATED_LABEL = "DỮ LIỆU MÔ PHỎNG"
SECTIONS = [
    "Kỹ thuật",
    "Kết quả nốt phổi",
    "Kết quả xơ phổi",
    "Nhận định",
    "Khuyến nghị",
    "Cờ không chắc chắn",
    "Giới hạn",
]
PLACEHOLDER = re.compile(r"\{([A-Za-z_][\w.]*)\}")
# Every digit run is a measurement, whatever precedes it ("Ø99mm", "dài.99"). A "-" is a
# sign unless it follows a digit, as in the range "6-8".
NUMBER = re.compile(r"(?:(?<!\d)-)?\d+(?:[.,]\d+)?")
# The only tokens whose digits are not measurements
NOT_MEASUREMENTS = re.compile(
    r"\bCT-[0-9a-f]+\b|\b[23]D\b|\bnodule_\d+\b|\b(?:medsam2|vista3d|retinanet3d)\b"
)
CUBIC_MM = re.compile(r"mm\^?3(?!\d)")
# Reports use no thousands separators: "1.436,8" or "1,436.8" cannot be read safely
THOUSANDS = re.compile(
    r"\d{1,3}(?:\.\d{3})+,\d+|\d{1,3}(?:,\d{3})+\.\d+|\d{1,3}(?:([.,])\d{3})(?:\1\d{3})+"
)
TOLERANCE = 0.1


def render(template: str, context: dict) -> str:
    """Replace {group.key} with tool values; unknown names stay visible."""

    def replace(match: re.Match) -> str:
        group, _, key = match.group(1).partition(".")
        value = context.get(group, {}).get(key)
        return "[thiếu dữ liệu]" if value is None else str(value)

    return PLACEHOLDER.sub(replace, template)


def _clean(text: str) -> str:
    text = text.replace("\u2212", "-")  # unicode minus
    return CUBIC_MM.sub("mm", NOT_MEASUREMENTS.sub(" ", text))


def thousands_separated(text: str) -> list[str]:
    """Numbers written with a thousands separator, as they appear in the text."""
    return [match.group(0) for match in THOUSANDS.finditer(_clean(text))]


def thousands_warning(token: str) -> str:
    return f"Viết lại không dùng dấu phân cách hàng nghìn: {token}"


def _numbers(text: str) -> list[float]:
    # Separated numbers are reported by thousands_separated, not parsed in pieces
    text = THOUSANDS.sub(" ", _clean(text))
    return [float(n.replace(",", ".")) for n in NUMBER.findall(text)]


def unsupported_numbers(text: str, context: dict) -> list[float]:
    """Numbers in the text that match no tool value within the tolerance."""
    allowed = [
        float(v)
        for group in context.values()
        for v in group.values()
        if isinstance(v, int | float) and not isinstance(v, bool)
    ]
    return [n for n in _numbers(text) if not any(abs(n - a) <= TOLERANCE + 1e-9 for a in allowed)]


def check_numbers(template: str, context: dict) -> list[str]:
    issues = []
    for name in PLACEHOLDER.findall(template):
        group, _, key = name.partition(".")
        if context.get(group, {}).get(key) is None:
            issues.append(f"Placeholder không có dữ liệu: {name}")
    for number in _numbers(PLACEHOLDER.sub(" ", template)):
        issues.append(f"Số viết tay, phải dùng placeholder: {number:g}")
    issues += [thousands_warning(t) for t in thousands_separated(template)]
    for number in unsupported_numbers(render(template, context), context):
        issues.append(f"Số không khớp kết quả công cụ: {number:g}")
    return issues


def _plain_dashes(text: str) -> str:
    """NFC text with "–" written as "-", since doctors type the short one."""
    return unicodedata.normalize("NFC", text).replace("\u2013", "-")


def missing_lines(text: str, simulated: bool) -> list[str]:
    """Lines a report must never lose; approval is refused without them."""
    required = [DISCLAIMER] + ([SIMULATED_LABEL] if simulated else [])
    text = _plain_dashes(text)
    return [line for line in required if _plain_dashes(line) not in text]


def missing_flags(text: str, flags: list[dict]) -> list[dict]:
    """Flags absent from the text. A nodule flag must be on the line of that nodule."""
    text = unicodedata.normalize("NFC", text)
    lines = text.splitlines()

    def present(flag: dict) -> bool:
        if not flag["finding_id"]:
            return flag["message"] in text
        label = re.compile(rf"Nốt {flag['finding_id'].rsplit('_', 1)[-1]}\b")
        return any(label.search(line) and flag["message"] in line for line in lines)

    return [f for f in flags if not present(f)]


def check_required(text: str, flags: list[dict], simulated: bool) -> list[str]:
    issues = [f"Thiếu dòng: {line}" for line in missing_lines(text, simulated)]
    issues += [f"Thiếu mục: {s}" for s in SECTIONS if s not in text]
    issues += [
        f"Thiếu cờ: {f['code']} ({f['finding_id'] or 'cả ca'})" for f in missing_flags(text, flags)
    ]
    return issues
