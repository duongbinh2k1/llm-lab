"""Verify the content tree. Exits non-zero when any error is found.

python -m app.tools.verify_content [--content-dir DIR] [--no-run]
"""

from __future__ import annotations

import argparse
import shutil
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from app.container import build_content_tools, build_evaluator
from app.settings import Settings
from app.tools.verifier import ContentVerifier, Issue, VerifyOptions

_LEVEL_ORDER = {"error": 0, "warning": 1, "note": 2}


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    settings = Settings.from_env()
    if args.content_dir is not None:
        settings = replace(settings, content_dir=args.content_dir.resolve())
    content, graders, runners = build_content_tools(settings)
    options = VerifyOptions(
        run_exercises=not args.no_run,
        gpu_available=shutil.which("nvidia-smi") is not None,
        known_widgets=_widget_names(settings.widgets_dir),
        runner_names=frozenset(runners.names()),
        gpu_runner_names=frozenset(runners.gpu_names()),
    )
    verifier = ContentVerifier(content, graders, build_evaluator(settings, content, runners), options)
    issues = verifier.verify()
    _report(settings.content_dir, issues)
    return 1 if any(issue.level == "error" for issue in issues) else 0


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="verify_content", description=__doc__.splitlines()[0])
    parser.add_argument("--content-dir", type=Path, help="content tree to verify (default: LAB_CONTENT_DIR)")
    parser.add_argument("--no-run", action="store_true", help="skip executing exercises (structure checks only)")
    return parser.parse_args(argv)


def _widget_names(widgets_dir: Path) -> frozenset[str] | None:
    if not widgets_dir.is_dir():
        return None
    return frozenset(child.name for child in widgets_dir.iterdir() if child.is_dir())


def _report(content_dir: Path, issues: Sequence[Issue]) -> None:
    for issue in sorted(issues, key=lambda i: (_LEVEL_ORDER[i.level], i.where)):
        print(f"{issue.level.upper():8} {issue.where}: {issue.message}")
    counts = {level: sum(i.level == level for i in issues) for level in _LEVEL_ORDER}
    status = "FAILED" if counts["error"] else "OK"
    print(f"\n{status}: {content_dir} - {counts['error']} error(s), {counts['warning']} warning(s)")


if __name__ == "__main__":
    sys.exit(main())
