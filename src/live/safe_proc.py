"""Audited subprocess wrapper enforcing shell=False and strict argument validation."""

from __future__ import annotations

import re
import subprocess  # nosec B404 - single audited subprocess boundary
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

_SAFE_ARG_RE = re.compile(r"^[A-Za-z0-9_./:\\=?:-]{1,260}$")
SubprocessError = subprocess.SubprocessError
PopenProcess = subprocess.Popen[bytes]


def _validate_argv(argv: Sequence[str]) -> list[str]:
    """Validate that argv is a non-empty list of safe, bounded tokens."""
    if not argv:
        raise ValueError("Subprocess argv must not be empty")
    args = [str(a) for a in argv]
    for token in args:
        if not _SAFE_ARG_RE.match(token) or any(ch in token for ch in (";", "|", "&", "`", "$", "\n", "\r")):
            raise ValueError(f"Unsafe subprocess argument rejected: {token!r}")
    return args


def run_fixed(
    argv: Sequence[str],
    timeout: float = 4.0,
    text: bool = False,
) -> subprocess.CompletedProcess[str] | subprocess.CompletedProcess[bytes]:
    """Run a validated fixed-argv subprocess with shell=False and timeout."""
    args = _validate_argv(argv)
    return subprocess.run(  # nosec B603 - validated argv tokens and shell=False  # noqa: S603
        args,
        capture_output=True,
        text=text,
        timeout=timeout,
        check=False,
        shell=False,
    )


def popen_fixed(
    argv: Sequence[str],
    cwd: str | None = None,
    stdout: int | None = None,
    stderr: int | None = None,
) -> subprocess.Popen[bytes]:
    """Launch a validated fixed-argv background process with shell=False."""
    args = _validate_argv(argv)
    return subprocess.Popen(  # nosec B603 - validated argv tokens and shell=False  # noqa: S603
        args,
        cwd=cwd,
        stdout=stdout,
        stderr=stderr,
        shell=False,
    )
