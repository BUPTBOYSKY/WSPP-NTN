"""Read optional local settings for the weight-generation endpoint."""

import re
import shlex
from pathlib import Path


def load_dotenv(path: Path, environ: dict[str, str]) -> dict[str, str]:
    """Read literal KEY=value entries; existing environment values take priority.

    Quotes and comments are supported. Values are never executed or expanded,
    and malformed-line errors do not include the line's potentially secret value.
    """
    result = environ.copy()
    if not path.exists():
        return result
    for number, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, separator, value = line.partition("=")
        key = key.strip()
        if not separator or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise ValueError(f"Invalid .env entry at {path}:{number}")
        try:
            parts = shlex.split(value, comments=True, posix=True)
        except ValueError:
            raise ValueError(f"Invalid quoting in .env at {path}:{number}") from None
        if len(parts) > 1:
            raise ValueError(f"Quote values containing spaces in .env at {path}:{number}")
        result.setdefault(key, parts[0] if parts else "")
    return result
