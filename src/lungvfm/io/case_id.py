"""Case ids that cannot be traced back to a patient without the secret salt."""

import hashlib
import hmac

from pydantic import SecretStr

SALT_HELP = (
    "CASE_ID_SALT is empty. Case ids are salted hashes so they cannot be reversed to a patient.\n"
    "Create a salt once and keep it (changing it changes every case_id):\n"
    '  python -c "import secrets; print(secrets.token_hex(32))"\n'
    "then add the output to .env as CASE_ID_SALT=<value>."
)


class MissingSaltError(ValueError):
    """CASE_ID_SALT is not set."""


def make_case_id(source_key: str, salt: SecretStr | str | None) -> str:
    """HMAC-SHA256 of a stable source key (e.g. original StudyInstanceUID + SeriesInstanceUID).

    HMAC with a secret salt, not a bare hash: UIDs and file names are guessable, so an unsalted
    hash could be checked against a candidate list.
    """
    secret = salt.get_secret_value() if isinstance(salt, SecretStr) else (salt or "")
    if not secret.strip():
        raise MissingSaltError(SALT_HELP)
    digest = hmac.new(secret.encode(), source_key.encode(), hashlib.sha256).hexdigest()
    return f"case-{digest[:12]}"
