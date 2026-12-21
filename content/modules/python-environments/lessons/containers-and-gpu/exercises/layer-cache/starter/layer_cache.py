"""A model of a container build cache: build context filtering and per-step cache keys."""

from __future__ import annotations

from collections.abc import Mapping, Sequence


def is_ignored(path: str, patterns: Sequence[str]) -> bool:
    """Whether .containerignore patterns exclude a context path such as 'src/app/main.py'.

    A pattern is relative to the context root (a leading or trailing '/' changes nothing); '*' matches
    within one path segment, '**' across any number of directories, '?' one character other than '/'.
    A pattern that matches a directory excludes everything inside it. '!' re-includes. The last pattern
    that matches the path (or one of its parent directories) decides.
    """
    raise NotImplementedError


def build_context(files: Mapping[str, bytes], ignore_text: str = "") -> dict[str, bytes]:
    """The files the builder receives: `files` minus what the .containerignore text excludes.

    One pattern per line; blank lines and lines starting with '#' are skipped.
    """
    raise NotImplementedError


def cache_keys(
    steps: Sequence[str], context: Mapping[str, bytes], build_args: Mapping[str, str] | None = None
) -> list[str]:
    """One cache key (a string of at least 16 lowercase hex digits) per Containerfile step.

    Keywords are case-insensitive. steps[0] is FROM, and no other step is. Each key hashes the previous
    key, the instruction text and:
    - COPY/ADD SRC... DEST: at least one source and a destination, else ValueError. Flags starting with
      -- are skipped, and --from=... copies nothing from the context. Otherwise: the path and content hash
      of every context file selected by the sources ('.', a file, a directory, or a glob with the same
      rules as is_ignored); a source that selects nothing raises ValueError.
    - ARG NAME[=default] (one name per ARG): the name and its value from build_args, else the default,
      else "".
    - RUN ENV WORKDIR USER CMD ENTRYPOINT EXPOSE LABEL: nothing more.
    Any other instruction raises ValueError.
    """
    raise NotImplementedError
