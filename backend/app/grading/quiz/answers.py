"""Coercion of raw learner answers. A wrong shape is an InvalidInput (HTTP 422), not a wrong answer."""

from __future__ import annotations

from collections.abc import Mapping

from app.domain.errors import InvalidInput


def as_int(answer: object) -> int:
    # bool is a subclass of int; `true` is never a valid option index.
    if isinstance(answer, int) and not isinstance(answer, bool):
        return answer
    raise InvalidInput("answer must be an integer")


def as_int_list(answer: object) -> list[int]:
    if not isinstance(answer, list):
        raise InvalidInput("answer must be a list of integers")
    return [as_int(item) for item in answer]


def as_str(answer: object) -> str:
    if isinstance(answer, str):
        return answer
    raise InvalidInput("answer must be a string")


def as_str_list(answer: object) -> list[str]:
    if not isinstance(answer, list):
        raise InvalidInput("answer must be a list of strings")
    return [as_str(item) for item in answer]


def as_str_mapping(answer: object) -> dict[str, str]:
    if not isinstance(answer, Mapping):
        raise InvalidInput("answer must be an object mapping ids to ids")
    return {as_str(key): as_str(value) for key, value in answer.items()}
