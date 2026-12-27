"""Seeded errors planted by code for TN5, and the rules that say whether one was caught.

Text errors are put into the first draft only (a rewrite asked by the Critic is left alone); the
dropped nodule is removed from the stored segmentation result, so its detector box stays.
"""

import copy
import random
import re
import unicodedata

from lungvfm.agents.report import PLACEHOLDER, SECTIONS, missing_sections

TEXT_ERRORS = ("wrong_value", "swapped_values", "wrong_unit", "missing_section")
ERRORS = (*TEXT_ERRORS, "dropped_nodule")
DIAMETER = re.compile(r"\{(nodule_\d+)\.diameter_mm\}")
FIELD = re.compile(r"\{(nodule_\d+)\.diameter_mm\} mm(?!³)")


def inject_text(template: str, error: str, rng: random.Random, values: dict):
    """(changed template, record of what was planted), or None if the draft offers no place."""
    if error == "wrong_value":
        found = [m for m in DIAMETER.finditer(template) if values.get(m.group(1)) is not None]
        if not found:
            return None
        match = rng.choice(found)
        wrong = f"{values[match.group(1)] + rng.uniform(5, 15):.1f}"
        changed = template[: match.start()] + wrong + template[match.end() :]
        return changed, {"number": f"{float(wrong):g}", "typed": wrong}
    if error == "swapped_values":
        names = sorted(set(DIAMETER.findall(template)))
        if len(names) < 2:
            return None
        first, second = rng.sample(names, 2)
        a, b = f"{{{first}.diameter_mm}}", f"{{{second}.diameter_mm}}"
        changed = template.replace(a, "\0").replace(b, a).replace("\0", b)
        planted = [line for line in changed.splitlines() if a in line or b in line]
        return changed, {"lines": planted}
    if error == "wrong_unit":
        found = list(FIELD.finditer(template))
        if not found:
            return None
        match = rng.choice(found)
        token = match.group(0)[:-2] + "cm"
        changed = template[: match.start()] + token + template[match.end() :]
        return changed, {"token": token, "field": f"{match.group(1)}.diameter_mm"}
    if error == "missing_section":
        template = unicodedata.normalize("NFC", template)
        present = [s for s in SECTIONS if s not in missing_sections(template)]
        if not present:
            return None
        section = rng.choice(present)
        lines = template.splitlines()
        start = next(
            (i for i, line in enumerate(lines) if line.startswith("#") and section in line), None
        )
        if start is None:
            return None
        end = next(
            (i for i in range(start + 1, len(lines)) if lines[i].startswith("#")), len(lines)
        )
        return "\n".join(lines[:start] + lines[end:]), {"section": section}
    raise ValueError(f"unknown error type: {error}")


def drop_nodule(outputs: dict, rng: random.Random):
    """(changed tool outputs, record) with one segmented nodule removed, or None."""
    segmentation = outputs.get("segment_nodule_medsam2", {})
    if not segmentation.get("nodules"):
        return None
    changed = copy.deepcopy(outputs)
    nodules = changed["segment_nodule_medsam2"]["nodules"]
    lost = nodules.pop(rng.randrange(len(nodules)))
    return changed, {"nodule": lost["id"]}


def pointed_at(error: str, planted: dict, issues: list[str], flags: list[dict]) -> bool:
    """A Critic issue or a Verifier flag that names this error."""
    if error == "dropped_nodule":
        return any(f["code"] == "box_without_mask" for f in flags)
    wanted = {
        "wrong_value": lambda i: i.endswith(f": {planted.get('number')}"),
        "swapped_values": lambda i: "trộn số" in i or i.startswith("Dòng có số của"),
        "wrong_unit": lambda i: i.startswith(f"Sai đơn vị sau {{{planted.get('field')}}}"),
        "missing_section": lambda i: i == f"Thiếu mục: {planted.get('section')}",
    }[error]
    return any(wanted(issue) for issue in issues)


def still_present(error: str, planted: dict, template: str) -> bool:
    if error == "dropped_nodule":
        return True  # no draft brings a lost measurement back
    if error == "wrong_value":
        return planted["typed"] in PLACEHOLDER.sub(" ", template)
    if error == "swapped_values":
        return any(line in template.splitlines() for line in planted["lines"])
    if error == "wrong_unit":
        return planted["token"] in template
    return planted["section"] in missing_sections(template)


def caught(error: str, planted: dict, issues: list, flags: list, template: str) -> bool:
    return pointed_at(error, planted, issues, flags) or not still_present(error, planted, template)
