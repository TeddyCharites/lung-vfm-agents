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
    rendered = render(template, context)
    if PLACEHOLDER.search(rendered) is None and re.search(r"[{}]", rendered):
        issues.append("Placeholder viết sai cú pháp: còn dấu ngoặc nhọn trong báo cáo")
    for text in citations_in(context):  # page numbers of real citations are not measurements
        rendered = rendered.replace(text, " ")
    for number in unsupported_numbers(rendered, context):
        issues.append(f"Số không khớp kết quả công cụ: {number:g}")
    return issues


def citations_in(context: dict) -> list[str]:
    """Citation strings built by code from the RAG hits (context groups guideline_N)."""
    return [g["citation"] for g in context.values() if isinstance(g.get("citation"), str)]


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


def missing_sections(text: str) -> list[str]:
    """Sections with no heading line; a mention inside a sentence does not count."""
    text = unicodedata.normalize("NFC", text)
    prefix = r"^[#*\s-]*(?:(?:\d+|[IVX]+)[.)]\s*)?[#*\s]*"  # "## I. ", "**1) "
    flags = re.MULTILINE | re.IGNORECASE
    return [s for s in SECTIONS if not re.search(rf"{prefix}{s}\b", text, flags)]


def normalise(text: str) -> str:
    """Lowercase, without Vietnamese diacritics, single spaces."""
    text = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    text = "".join(c for c in text if not unicodedata.combining(c) and c not in "*_`")
    return " ".join(text.split())


# A sentence ends at punctuation or a line break, but not inside a [citation]
SENTENCE_END = re.compile(r"(?:(?<=[.!?;])\s+(?![^\[\]]*\])|\n)")
# [Document, mục section, trang page], on normalised text
CITATION = re.compile(r"\[[^\[\]]+, ?muc [^\[\],]+, ?trang [^\[\]]+\]")
CITATION_AS_WRITTEN = re.compile(r"\[[^\[\]]*\b(?:muc|trang)\b[^\[\]]*\]")  # normalised text


def unknown_citations(text: str, valid: list[str]) -> list[str]:
    """Bracketed citations in the text that no RAG hit of this case produced. Anything that looks
    like a citation counts, also one without accents or without a page."""
    known = {normalise(c) for c in valid}
    return [c for c in CITATION_AS_WRITTEN.findall(normalise(text)) if c not in known]


def forbidden_claims(
    text: str, patterns: list[str], hedges: list[str], citations: list[str] | None = None
) -> list[str]:
    """Sentences asserting a diagnosis. A sentence is exempt only if every citation in it is one
    of `citations`, the ones the guideline search really returned for this case: a made-up
    citation does not make a diagnosis acceptable."""
    known = {normalise(c) for c in citations or []}
    # Only the mandatory wording is exempt, not whatever else shares its line
    fixed = [normalise(line) for line in (DISCLAIMER, SIMULATED_LABEL)]
    found = []
    for sentence in SENTENCE_END.split(unicodedata.normalize("NFC", text)):
        plain = normalise(_plain_dashes(sentence))
        cited = CITATION.findall(plain)
        exempt = bool(cited) and all(c in known for c in cited)
        for line in fixed:
            plain = plain.replace(line.replace("\u2013", "-"), " ")
        for hedge in hedges:
            plain = re.sub(hedge, " ", plain)
        plain = " ".join(plain.split())
        if not exempt and any(re.search(p, plain) for p in patterns):
            found.append(sentence.strip())
    return found


def kept_sentences(final: list[str], drafted: list[str]) -> list[str]:
    """Sentences of `final` that are still the drafted ones.

    Case, spacing, markdown, list bullets and end punctuation do not count as a rewrite.
    """

    def key(sentence: str) -> str:
        return normalise(sentence).strip(" -+#>|•.!?;:,")

    keys = {key(sentence) for sentence in drafted}
    return [sentence for sentence in final if key(sentence) in keys]


# Unit that must follow a placeholder of each field; other fields take no unit
FIELD_UNITS = {
    "diameter_mm": "mm",
    "mean_diameter_mm": "mm",
    "volume_mm3": "mm³",
    "mean_hu": "HU",
    "percent": "%",
}
PLACED = re.compile(r"\{([A-Za-z_]\w*)\.(\w+)\}[ \t]*(mm\^?[23]|mm[²³]|mm|cm³?|HU\b|%)?")


def check_placement(template: str) -> list[str]:
    """Each nodule value sits on that nodule's line and carries the unit of its field."""
    issues = []
    # Markdown emphasis and the Unicode form of "Nốt" must not change the verdict
    template = unicodedata.normalize("NFC", template).replace("**", "")
    for line in template.splitlines():
        placed = PLACED.findall(line)
        for group, key, unit in placed:
            unit = "mm³" if unit in ("mm3", "mm^3") else unit
            expected = FIELD_UNITS.get(key, "")
            if unit != expected:
                wanted = expected or "không có đơn vị"
                issues.append(f"Sai đơn vị sau {{{group}.{key}}}: cần {wanted}")
        nodules = sorted({group for group, _, _ in placed if group.startswith("nodule_")})
        if len(nodules) > 1:
            issues.append(f"Một dòng trộn số của nhiều nốt: {', '.join(nodules)}")
        elif nodules and not re.search(rf"Nốt[\s*]*\{{{nodules[0]}\.id\}}", line):
            issues.append(f"Dòng có số của {nodules[0]} phải ghi nhãn Nốt {{{nodules[0]}.id}}")
    return issues


MISSING_VALUE = "[thiếu dữ liệu]"


def unsafe_lines(template: str, text: str, context: dict, citations: list[str]) -> list[str]:
    """Rendered lines the AI may not have signed off as they are: a hand-typed number, a value on
    the wrong line or with the wrong unit, a missing value or an unknown citation."""
    bad = []
    # Placeholder values never contain line breaks, so template and text lines correspond
    for source, line in zip(template.splitlines(), text.splitlines(), strict=False):
        typed = PLACEHOLDER.sub(" ", source)
        for citation in citations_in(context):
            typed = typed.replace(citation, " ")
        if (
            _numbers(typed)
            or thousands_separated(typed)
            or re.search(r"[{}]", typed)
            or check_placement(source)
            or MISSING_VALUE in line
            or unknown_citations(line, citations)
        ):
            bad.append(line.strip())
    return bad


def check_required(text: str, flags: list[dict], simulated: bool) -> list[str]:
    issues = [f"Thiếu dòng: {line}" for line in missing_lines(text, simulated)]
    issues += [f"Thiếu mục: {s}" for s in missing_sections(text)]
    issues += [
        f"Thiếu cờ: {f['code']} ({f['finding_id'] or 'cả ca'})" for f in missing_flags(text, flags)
    ]
    return issues
