"""Error and log text that cannot leak patient data (CLAUDE.md rule 4).

Third-party exception messages often quote a path, a UID or a tag value (a patient name), and no
pattern can reliably cut a name with spaces out of them. So the rule is a whitelist: only messages
we wrote ourselves (`SafeError`) are printed; any other exception is reported by its type and the
line of our code where it surfaced. `redact` is a second line of defence for log records.
"""

import logging
import re
import traceback
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
_UID = re.compile(r"\b\d+(?:\.\d+){4,}\b")
# from the first token that contains a slash or backslash to the end of that line
_PATH = re.compile(r"[^\s'\"(]*[/\\][^\n]*")


class SafeError(ValueError):
    """An error whose message we wrote and know to hold no path, UID or patient value."""


def redact(text: str) -> str:
    return _PATH.sub("<path>", _UID.sub("<uid>", text))


def describe_error(exc: BaseException) -> str:
    """Exception type, our own message if it is a SafeError, and where in lungvfm it happened."""
    text = type(exc).__name__
    if isinstance(exc, SafeError):
        text += f": {redact(str(exc))}"
    ours = [
        frame
        for frame in traceback.extract_tb(exc.__traceback__)
        if Path(frame.filename).resolve().is_relative_to(PACKAGE_DIR)
    ]
    if ours:
        text += f" (at {Path(ours[-1].filename).name}:{ours[-1].lineno})"
    return text


class RedactingFilter(logging.Filter):
    """Our records are redacted and lose tracebacks; third-party records lose their text."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.name.split(".")[0] == "lungvfm":
            message = redact(record.getMessage())
            if record.exc_info and record.exc_info[0]:
                message += f" [{record.exc_info[0].__name__}]"
        elif record.levelno >= logging.WARNING:
            message = f"message from '{record.name}' hidden (may quote patient data)"
        else:
            return False
        record.msg, record.args = message, ()
        record.exc_info = record.exc_text = record.stack_info = None
        return True


def setup_safe_logging(level: int = logging.INFO) -> None:
    """Configure logging for command-line tools that touch patient data."""
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(message)s", force=True)
    for handler in logging.getLogger().handlers:
        handler.addFilter(RedactingFilter())
    logging.captureWarnings(True)  # pydicom warnings quote tag values
