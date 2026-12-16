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
# A number, with or without a unit glued to it ("12,5mm"). Digits preceded by a letter or
# underscore belong to a name or unit ("nodule_1", "mm3", "mm^3") and are skipped.
NUMBER = re.compile(r"(?<![\w.,^])-?\d+(?:[.,]\d+)?")
# Tokens whose digits are not measurements
NOT_MEASUREMENTS = re.compile(r"\bCT-[0-9a-f]+\b|\b[23]D\b")
DIMENSION_SIGN = re.compile(r"(?<=\d)\s*[x×]\s*(?=\d)")
TOLERANCE = 0.1


def render(template: str, context: dict) -> str:
    """Replace {group.key} with tool values; unknown names stay visible."""

    def replace(match: re.Match) -> str:
        group, _, key = match.group(1).partition(".")
        value = context.get(group, {}).get(key)
        return "[thiếu dữ liệu]" if value is None else str(value)

    return PLACEHOLDER.sub(replace, template)


def _numbers(text: str) -> list[float]:
    text = NOT_MEASUREMENTS.sub(" ", text.replace("\u2212", "-"))  # unicode minus
    text = DIMENSION_SIGN.sub(" ", text)  # "3x4 mm" holds two numbers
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
    for number in unsupported_numbers(render(template, context), context):
        issues.append(f"Số không khớp kết quả công cụ: {number:g}")
    return issues


def missing_lines(text: str, simulated: bool) -> list[str]:
    """Lines a report must never lose; approval is refused without them."""
    required = [DISCLAIMER] + ([SIMULATED_LABEL] if simulated else [])
    text = unicodedata.normalize("NFC", text)
    return [line for line in required if line not in text]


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
