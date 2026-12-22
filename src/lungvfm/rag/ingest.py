"""Read the guideline PDFs and cut them into citable chunks (design.md 4.5).

Every chunk keeps the document, its version, the section heading(s) and the real PDF page
(counted from 1, as a PDF viewer shows it). The printed page ("e21", "228") is stored too but is
never used for scoring. Headings are found from fonts, with one profile per document; the profile
of a new document is a few lines of data, not new code.

The PDFs are copyrighted and live outside the repository; chunks are written under STORAGE_DIR.

    uv run python -m lungvfm.rag.ingest --show-headings     # structure only, no text
    uv run python -m lungvfm.rag.ingest --out <dir>         # chunks.jsonl, no models needed
"""

import argparse
import bisect
import hashlib
import json
import re
import sys
import unicodedata
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pypdf

TOKENS_PER_WORD = 4 / 3  # rule of thumb for English; the bge tokenizer is not needed to ingest
MIN_TOKENS, MAX_TOKENS, OVERLAP = 300, 600, 0.12
SPACE_GAP = 0.15  # a gap wider than this share of the font size is a space
CHUNKS_FILE = "chunks.jsonl"


def count_tokens(text: str) -> int:
    return round(len(text.split()) * TOKENS_PER_WORD)


@dataclass(frozen=True)
class Style:
    font: str  # BaseFont, e.g. "ABCDEF+Arial-BoldMT"
    size: float  # effective size in points (font size x text matrix x current matrix)


@dataclass
class Frag:
    text: str
    style: Style
    x: float
    width: float
    y: float


@dataclass
class Line:
    frags: list[Frag]
    gap: float = SPACE_GAP

    @property
    def y(self) -> float:
        return self.frags[0].y

    @property
    def text(self) -> str:
        return join_fragments(self.frags, self.gap)


def _bold(style: Style) -> bool:
    return "Bold" in style.font or "Heavy" in style.font or style.font.endswith(".B")


def _heading_text_ok(text: str) -> bool:
    return len(text.strip()) >= 4  # a lone drop cap is not a heading


def _fleischner(frag: Frag) -> int | None:
    if "HeavyCond" in frag.style.font and frag.style.size >= 9.0 and _heading_text_ok(frag.text):
        return 2 if re.match(r"(Figure|Table) \d", frag.text.strip()) else 1
    if "Italic" in frag.style.font and re.match(r"Recommendations? \d", frag.text.strip()):
        return 2
    return None


def _fleischner_open(text: str) -> bool:
    """An italic run-in heading ends with ".—"; until then the heading goes on."""
    return not text.rstrip().endswith("—")


def _ipf(frag: Frag) -> int | None:
    if not _bold(frag.style) or frag.style.font.endswith(".BI") or not _heading_text_ok(frag.text):
        return None
    if 11.0 <= frag.style.size < 12.0:
        return 1
    if frag.style.size in (9.0, 9.5):
        return 2
    return None


# "0 Inconclusive", "2", "4A" open a category; "8 Slow-Growing Nodules: text" opens a note
LUNG_RADS_MARKER = re.compile(
    r"^(?:(?P<cat>[0-4][ABX]?)(?:\s+(?P<name>[A-Z][A-Za-z ]+))?"
    r"|(?P<note>\d{1,2}) (?P<title>[A-Z][^:]{3,60}):(?P<rest>.*))\s*$"
)


@dataclass(frozen=True)
class Profile:
    """How to read one document. `heading_level` returns 1 or 2 for a heading fragment."""

    key: str
    document: str  # as shown in citations
    version: str
    heading_level: Callable[[Frag], int | None]
    skip: re.Pattern  # running headers, footers, page numbers
    stop: re.Pattern | None = None  # a heading that ends the useful text (References)
    heading_open: Callable[[str], bool] | None = None  # does a heading continue on the next line
    marker: re.Pattern | None = None  # lines that open a section regardless of font (tables)
    min_tokens: int = MIN_TOKENS  # smaller sections are merged into the next one
    printed_page: re.Pattern | None = None  # footer text that gives the printed page
    space_gap: float = SPACE_GAP  # raise it where glyph widths are unreliable (subset fonts)
    first_section: str = "(no heading)"  # name of the text before the first heading
    # (heading text, font size): the lines after it that have this size are a table of contents
    toc: tuple[re.Pattern, float] | None = None


PROFILES = {
    "Fleischner-2017": Profile(
        key="Fleischner-2017",
        document="Fleischner 2017",
        version="2017",
        heading_level=_fleischner,
        heading_open=_fleischner_open,
        skip=re.compile(
            r"^(Radiology:|radiology\.rsna\.org|SPECIAL REPORT:|Volume 284|MacMahon et al|"
            r"Guidelines for Management of Incidental Pulmonary Nodules Detected on CT Images)"
        ),
        stop=re.compile(r"^References$"),
        first_section="Abstract and Introduction",
    ),
    "ATS-ERS-IPF-PPF-2022": Profile(
        key="ATS-ERS-IPF-PPF-2022",
        document="ATS/ERS/JRS/ALAT IPF-PPF 2022",
        version="2022",
        heading_level=_ipf,
        skip=re.compile(
            r"^(AMERICAN THORACIC SOCIETY DOCUMENTS|American Thoracic Society Documents|e\d{1,3}$|"
            r"Am J Respir Crit Care Med|"
            r"Originally Published in Press)"
        ),
        stop=re.compile(r"^References$"),
        printed_page=re.compile(r"(?:^|\s)(e\d{1,3})(?:\s|$)"),
        toc=(re.compile(r"^Contents$"), 9.0),
    ),
    "Lung-RADS-v2026-Table-and-Notes": Profile(
        key="Lung-RADS-v2026-Table-and-Notes",
        document="Lung-RADS v2026",
        version="v2026",
        heading_level=lambda frag: None,
        skip=re.compile(
            r"^(Lung-RADS®?$|v2026$|Release Date|CATEGORY\s*DESCRIPTOR|NOTES\s*[—-]\s*A Companion)"
        ),
        marker=LUNG_RADS_MARKER,
        min_tokens=0,  # each category and each note is a unit people cite
        space_gap=0.45,  # glyph widths of its subset fonts do not match the character codes
    ),
}


@dataclass
class Chunk:
    id: str
    document: str
    version: str
    section: str  # heading path, "Parent > Child"
    page: int  # first PDF page, counted from 1
    page_end: int
    printed_page: str | None  # as printed on the page, informational only
    text: str
    tokens: int = 0
    extra: dict = field(default_factory=dict)


def _glyph_width(char: str, widths: list, first: int) -> float:
    code = ord(char)
    if first <= code < first + len(widths) and widths[code - first]:
        return float(widths[code - first]) / 1000
    return 0.5  # ligatures and other characters without a width: an average glyph


def read_lines(page: pypdf.PageObject, space_gap: float = SPACE_GAP) -> list[Line]:
    """Text lines of one page in stream order. Fragments are joined with a space only where the
    gap between them is wider than a letter space, measured with the font's glyph widths."""
    lines: list[Line] = []

    def visit(text, cm, tm, font_dict, font_size):
        if not text or not text.strip():
            return
        font_dict = font_dict or {}
        scale = abs(float(font_size or 1)) * abs(tm[3] or tm[0]) * abs(cm[3] or cm[0])
        widths = [float(w) for w in font_dict.get("/Widths", [])]
        first = int(font_dict.get("/FirstChar", 0))
        text = unicodedata.normalize("NFKC", text.replace("\n", " "))
        width = sum(_glyph_width(c, widths, first) for c in text) * scale
        style = Style(str(font_dict.get("/BaseFont", "")), round(scale, 1))
        frag = Frag(text, style, cm[0] * tm[4] + cm[4], width, round(cm[3] * tm[5] + cm[5], 1))
        last = lines[-1].frags[-1] if lines else None
        same_line = last and abs(last.y - frag.y) <= 1.0 and frag.x > last.x - 0.5 * scale
        if same_line:
            lines[-1].frags.append(frag)
        else:
            lines.append(Line([frag], space_gap))

    page.extract_text(visitor_text=visit)
    return lines


def join_fragments(frags: list[Frag], gap: float = SPACE_GAP) -> str:
    text = ""
    previous = None
    for frag in frags:
        if previous is not None and not text.endswith(" ") and not frag.text.startswith(" "):
            if frag.x - (previous.x + previous.width) > gap * frag.style.size:
                text += " "
        text += frag.text
        previous = frag
    return re.sub(r"\s+", " ", text).strip()


def _join(parts: list[str]) -> str:
    """Join lines into a paragraph; a hyphen at a line end followed by a lower-case letter is
    a split word."""
    return _join_with_offsets([(part, 0) for part in parts])[0]


def _join_with_offsets(parts: list[tuple[str, int]]) -> tuple[str, list[tuple[int, int]]]:
    """Joined text and, for each part, (start offset in the text, page)."""
    text, starts = "", []
    for part, page in ((p.strip(), n) for p, n in parts):
        if not part:
            continue
        if text.endswith("-") and part[:1].islower() and not text.endswith(" -"):
            text = text[:-1]
        elif text:
            text += " "
        starts.append((len(text), page))
        text += part
    return re.sub(r"\s+", " ", text).strip(), starts


@dataclass
class _Unit:
    kind: str  # "heading", "marker" or "text"
    text: str
    page: int
    level: int = 0
    style: Style | None = None
    y: float = 0.0


def _split_heading(profile: Profile, line: Line) -> tuple[int, list[Frag]] | None:
    """The leading heading fragments of a line and their level, if the line starts a heading."""
    level = profile.heading_level(line.frags[0])
    if not level:
        return None
    count = 1
    while count < len(line.frags):
        nxt = line.frags[count]
        if nxt.style != line.frags[0].style and profile.heading_level(nxt) != level:
            break
        count += 1
    return level, line.frags[:count]


def read_document(pdf_path: Path, profile: Profile) -> tuple[list[_Unit], dict[int, str | None]]:
    """Headings, markers and text lines of the whole PDF, plus the printed page of each page."""
    reader = pypdf.PdfReader(pdf_path)
    units: list[_Unit] = []
    printed: dict[int, str | None] = {}
    stopped = False
    for number, page in enumerate(reader.pages, start=1):
        label = reader.page_labels[number - 1]
        printed[number] = label if label != str(number) else None
        in_toc = False
        for line in read_lines(page, profile.space_gap):
            text = line.text
            if not text:
                continue
            if profile.toc and profile.toc[0].match(text):
                in_toc = True
                continue
            if in_toc and line.frags[0].style.size == profile.toc[1]:
                continue
            in_toc = False
            if profile.skip.match(text):  # running header or footer: it may carry the page number
                found_page = profile.printed_page.search(text) if profile.printed_page else None
                if found_page:
                    printed[number] = found_page.group(1)
                continue
            if stopped:
                continue
            last = units[-1] if units else None
            heading = _split_heading(profile, line)
            if (
                heading is None
                and profile.heading_open
                and last
                and last.kind == "heading"
                and last.style == line.frags[0].style
                and profile.heading_open(last.text)
            ):  # the heading goes on from the previous line
                heading = (last.level, [line.frags[0]])
            if heading:
                level, frags = heading
                head = join_fragments(frags, profile.space_gap)
                rest = join_fragments(line.frags[len(frags) :], profile.space_gap)
                wrapped = (
                    last
                    and last.kind == "heading"
                    and last.level == level
                    and last.page == number
                    and abs(last.y - line.y) <= 1.6 * frags[0].style.size  # next line, not a gap
                )
                if wrapped:
                    last.text = _join([last.text, head])
                    last.y = line.y
                else:
                    if profile.stop and profile.stop.match(head):
                        stopped = True
                        continue
                    units.append(_Unit("heading", head, number, level, frags[0].style, line.y))
                if rest:
                    units.append(_Unit("text", rest, number))
            elif profile.marker and (found := profile.marker.match(text)):
                head = text[: found.start("rest")] if found.group("rest") else text
                units.append(_Unit("marker", head.strip(), number))
                if (found.group("rest") or "").strip():
                    units.append(_Unit("text", found.group("rest").strip(), number))
            else:
                units.append(_Unit("text", text, number))
    for unit in units:
        if unit.kind == "heading":
            unit.text = re.sub(r"(?<=\w) - (?=\w)", "-", re.sub(r"[\s.—-]+$", "", unit.text))
    return units, printed


def _marker_heading(text: str) -> str:
    match = LUNG_RADS_MARKER.match(text + ":" if re.match(r"^\d{1,2} [A-Z]", text) else text)
    if match.group("cat"):
        return f"Category {match.group('cat')}"
    return f"Note {match.group('note')}: {match.group('title').strip()}"


def _pieces(text: str, limit: int, overlap: float) -> list[tuple[int, int]]:
    """Character ranges of at most `limit` tokens cut at sentence ends; each range starts with
    the last `overlap` share of the previous one."""
    sentences = [(m.start(), m.end()) for m in re.finditer(r"\S.*?(?:[.!?](?=\s|$)|$)", text)]
    pieces: list[list[tuple[int, int]]] = [[]]
    for sentence in sentences:
        current = pieces[-1]
        if current and count_tokens(text[current[0][0] : sentence[1]]) > limit:
            keep, total = [], 0
            for previous in reversed(current):
                total += count_tokens(text[previous[0] : previous[1]])
                if total > limit * overlap:
                    break
                keep.insert(0, previous)
            pieces.append(keep)
        pieces[-1].append(sentence)
    return [(p[0][0], p[-1][1]) for p in pieces if p]


def chunk_units(
    units: list[_Unit], printed: dict[int, str | None], profile: Profile
) -> list[Chunk]:
    """Cut at headings; merge sections below `min_tokens` into the next; split above 600."""
    chunks: list[Chunk] = []
    stack: dict[int, str] = {}
    buffer: list[_Unit] = []
    path_at_start = ""

    def path() -> str:
        return " > ".join(stack[k] for k in sorted(stack))

    def flush(force: bool = False) -> None:
        nonlocal buffer, path_at_start
        if not buffer:
            return
        text, starts = _join_with_offsets([(u.text, u.page) for u in buffer])
        if not force and count_tokens(text) < profile.min_tokens:
            return  # too small: keep collecting into the next section
        offsets = [s for s, _ in starts]

        def page_of(position: int) -> int:
            return starts[max(bisect.bisect_right(offsets, position) - 1, 0)][1]

        for begin, end in _pieces(text, MAX_TOKENS, OVERLAP):
            piece = text[begin:end]
            first, last = page_of(begin), page_of(max(end - 1, begin))
            chunks.append(
                Chunk(
                    id="",
                    document=profile.document,
                    version=profile.version,
                    section=path_at_start or profile.first_section,
                    page=first,
                    page_end=last,
                    printed_page=printed.get(first),
                    text=piece,
                    tokens=count_tokens(piece),
                )
            )
        buffer, path_at_start = [], ""

    for unit in units:
        if unit.kind == "text":
            if not buffer:
                path_at_start = path()
            buffer.append(unit)
            continue
        flush()
        if unit.kind == "heading":
            stack = {k: v for k, v in stack.items() if k < unit.level}
            stack[unit.level] = unit.text
        else:
            stack = {1: _marker_heading(unit.text)}
        if buffer:  # a small section is merged forward: its text now sits under the new heading
            path_at_start = path()
    flush(force=True)

    digest = hashlib.sha256(profile.key.encode()).hexdigest()[:6]
    for number, chunk in enumerate(chunks, start=1):
        chunk.id = f"{digest}-{number:03d}"
    return chunks


def ingest_pdf(pdf_path: Path) -> list[Chunk]:
    profile = PROFILES.get(pdf_path.stem)
    if profile is None:
        raise ValueError(f"No reading profile for {pdf_path.name}: add one to ingest.PROFILES")
    units, printed = read_document(pdf_path, profile)
    return chunk_units(units, printed, profile)


def pdf_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def ingest_all(guidelines_dir: Path) -> tuple[list[Chunk], dict[str, str]]:
    """Chunks of every known PDF found in the folder, and the SHA-256 of each source file."""
    chunks, digests = [], {}
    for key in PROFILES:
        path = Path(guidelines_dir) / f"{key}.pdf"
        if not path.is_file():
            raise FileNotFoundError(f"Missing guideline PDF: {path.name} in {guidelines_dir}")
        chunks += ingest_pdf(path)
        digests[path.name] = pdf_digest(path)
    return chunks, digests


def write_chunks(chunks: list[Chunk], out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    target = out / CHUNKS_FILE
    with open(target, "w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
    return target


def read_chunks(path: Path) -> list[Chunk]:
    with open(path, encoding="utf-8") as handle:
        return [Chunk(**json.loads(line)) for line in handle if line.strip()]


def main(argv: list[str] | None = None) -> int:
    from lungvfm.config import load_settings

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--guidelines", type=Path, help="folder with the PDFs")
    parser.add_argument("--out", type=Path, help="write chunks.jsonl here")
    parser.add_argument("--show-headings", action="store_true", help="print sections, no text")
    args = parser.parse_args(argv)
    settings = load_settings()
    folder = args.guidelines or settings.data_dir / "guidelines"
    chunks, _ = ingest_all(folder)
    if args.show_headings:  # only structure and sizes: nothing of the copyrighted text
        for chunk in chunks:
            pages = f"{chunk.page}" + (f"-{chunk.page_end}" if chunk.page_end != chunk.page else "")
            printed = f" (printed {chunk.printed_page})" if chunk.printed_page else ""
            print(f"{chunk.id} {chunk.document} | p{pages}{printed} | {chunk.tokens:4d} tok | "
                  f"{chunk.section[:90]}")  # fmt: skip
    if args.out:
        print(f"{len(chunks)} chunks -> {write_chunks(chunks, args.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
