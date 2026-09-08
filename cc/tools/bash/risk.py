"""Heuristic bash command security risk classification.

Inspired by OpenHands action security_risk tiers. This is advisory metadata
for audit/UI — not a hard execution gate. Guard policy remains authoritative.
"""

from __future__ import annotations

import re
import shlex
import sys
from typing import Literal

SecurityRisk = Literal["low", "medium", "high"]

_HIGH_PATTERNS = (
    r"\brm\s+-[a-z]*f",
    r"\brm\s+-rf\b",
    r"\bmkfs\b",
    r"\bdd\s+if=",
    r"\bchmod\s+777\b",
    r"\bchown\s+-R\s+root\b",
    r"\bsudo\b",
    r"\bsu\s+-",
    r":\(\)\s*\{",
    r"\|\s*sh\b",
    r"\|\s*bash\b",
    r"curl\s+[^\n|]+\|\s*(sh|bash)",
    r"wget\s+[^\n|]+\|\s*(sh|bash)",
    r">\s*/etc/",
    r"\bshutdown\b",
    r"\breboot\b",
    r"\bformat\b",
    r"\bdel\s+/[fs]\b",
)

_MEDIUM_PATTERNS = (
    r"\bcurl\b",
    r"\bwget\b",
    r"\bscp\b",
    r"\bsftp\b",
    r"\bssh\b",
    r"\bgit\s+push\b",
    r"\bgit\s+reset\s+--hard\b",
    r"\bpip\s+install\b",
    r"\bpnpm\s+install\b",
    r"\bnpm\s+install\b",
    r"\bdocker\b",
    r"\bkubectl\b",
    r"\bapt(-get)?\s+install\b",
    r"\byum\s+install\b",
    r"\bbrew\s+install\b",
    r"\bchmod\b",
    r"\bchown\b",
    r"\bmv\b",
    r"\bcp\s+-r\b",
    r"\btar\s+-x",
    r"\bunzip\b",
    r"\bkill\b",
    r"\bpkill\b",
)

_READ_ONLY_SINGLE = frozenset({
    "ls", "cat", "head", "tail", "wc", "du", "df", "file", "stat",
    "which", "whereis", "type", "echo", "printf", "date", "uname",
    "whoami", "id", "env", "printenv", "pwd", "hostname", "grep",
    "find", "rg", "git",
})


def assess_bash_security_risk(command: str) -> SecurityRisk:
    """Classify a bash command into low/medium/high advisory risk tiers."""
    text = command.strip()
    if not text:
        return "low"

    lower = text.lower()
    for pattern in _HIGH_PATTERNS:
        if re.search(pattern, lower):
            return "high"

    for pattern in _MEDIUM_PATTERNS:
        if re.search(pattern, lower):
            return "medium"

    executable = _first_command_word(text)
    if executable in _READ_ONLY_SINGLE:
        return "low"
    if executable == "git" and any(
        token in lower for token in (" status", " log", " diff", " show", " branch")
    ):
        return "low"

    return "medium" if executable else "low"


def _first_command_word(command: str) -> str:
    try:
        parts = shlex.split(command, posix=sys.platform != "win32")
    except ValueError:
        parts = command.split()
    if not parts:
        return ""
    import os
    return os.path.basename(parts[0].strip("\"'")).lower()
