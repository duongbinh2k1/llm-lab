"""Tool calling as text: tool definitions in the prompt, calls and results rendered to token ids with the mask of what
the model writes, a strict parser, argument validation, execution that answers every call, and the masked loss.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from tokenizer import CALL, CALL_END, IM_END, decode, encode

Schema = Mapping[str, object]
Arguments = Mapping[str, object]
ParseError = Literal["unopened", "unclosed", "bad_json", "bad_shape"]
ProblemKind = Literal["type", "enum", "minimum", "maximum", "missing", "unknown"]
Status = Literal["ok", "invalid_call", "unknown_tool", "invalid_arguments", "tool_error", "internal_error"]

SCHEMA_KEYWORDS: Mapping[str, type | tuple[type, ...]] = {  # what is supported, and the type each value must have
    "type": str,
    "description": str,
    "enum": (list, tuple),
    "minimum": (int, float),
    "maximum": (int, float),
    "properties": Mapping,
    "required": (list, tuple),
    "additionalProperties": bool,
    "items": Mapping,
}
SCHEMA_TYPES = frozenset({"object", "array", "string", "integer", "number", "boolean"})


class ToolError(Exception):
    """Raised by a tool to say something the model may read, such as "no such order"."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: Schema  # an object schema, checked by check_schema
    run: Callable[[Arguments], object]  # returns a str, or a value json.dumps accepts

    def __post_init__(self) -> None:
        check_schema(self.parameters)
        if self.parameters.get("type") != "object":
            raise ValueError("the parameters of a tool must be an object schema")


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: Arguments


@dataclass(frozen=True)
class InvalidCall:
    id: str
    error: ParseError
    raw: str  # what the model wrote, for the transcript


Call = ToolCall | InvalidCall


@dataclass(frozen=True)
class Turn:
    content: str
    calls: tuple[Call, ...]


@dataclass(frozen=True)
class Message:
    role: str  # system, user, assistant or tool
    content: str = ""
    calls: tuple[Call, ...] = ()  # assistant only
    call_id: str | None = None  # tool only: the call this result answers


@dataclass(frozen=True)
class Rendered:
    ids: tuple[int, ...]
    mask: tuple[bool, ...]  # True for the tokens the model must learn to produce


@dataclass(frozen=True)
class Problem:
    path: str  # "" for the arguments themselves, then "a", "a.b", "a[0]"
    kind: ProblemKind


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    status: Status
    content: str


def check_schema(schema: Schema) -> None:
    """Provided. ValueError for a keyword, a form of a keyword or a type outside the supported subset, such as a list of
    types or a schema under additionalProperties: a constraint that nobody enforces must not go unnoticed."""
    for keyword, value in schema.items():
        if keyword not in SCHEMA_KEYWORDS or not isinstance(value, SCHEMA_KEYWORDS[keyword]):
            raise ValueError(f"unsupported in a schema: {keyword} = {value!r}")
    if "type" in schema and schema["type"] not in SCHEMA_TYPES:
        raise ValueError(f"unsupported type: {schema['type']!r}")
    properties = schema.get("properties", {})
    assert isinstance(properties, Mapping)
    for child in properties.values():
        if not isinstance(child, Mapping):
            raise ValueError(f"unsupported in a schema: a property described by {child!r}")  # noqa: TRY004
        check_schema(child)
    if "items" in schema:
        items = schema["items"]
        assert isinstance(items, Mapping)
        check_schema(items)


def check_roles(messages: Sequence[Message]) -> None:
    """Provided. ValueError unless the roles follow each other as in a chat: an optional system message, then user,
    assistant, and after an assistant message its tool results when it made calls, or the user when it made none. Only
    an assistant message has calls."""
    allowed = {"system", "user"}
    for message in messages:
        if message.role not in allowed:
            raise ValueError(f"role {message.role!r} cannot come here, expected one of {sorted(allowed)}")
        if message.calls and message.role != "assistant":
            raise ValueError(f"a {message.role} message cannot make calls")
        if message.role == "system":
            allowed = {"user"}
        elif message.role == "user":
            allowed = {"assistant"}
        elif message.role == "assistant":
            allowed = {"tool"} if message.calls else {"user"}
        else:
            allowed = {"tool", "assistant"}


def tools_prompt(tools: Sequence[Tool]) -> str:
    """The text that describes the tools: "# Tools", then for each tool, in the given order, one line with
    json.dumps({"name": ..., "description": ..., "parameters": ...}, ensure_ascii=False). Lines are joined by "\\n",
    with none at the end. ValueError when tools is empty or two tools share a name.
    """
    raise NotImplementedError


def order_results(calls: Sequence[Call], results: Sequence[Message]) -> list[Message]:
    """The results in the order of the calls they answer: the rendered text carries no ids, so position is the only link
    the model sees. ValueError unless every call has exactly one result and every result answers one of the calls.
    """
    raise NotImplementedError


def render_conversation(messages: Sequence[Message], add_generation_prompt: bool = False) -> Rendered:
    """Token ids of a conversation and the mask of what the model learns to write.

    A message is IM_START, encode(role + "\\n"), its body, IM_END, encode("\\n"). The body is encode(content); an
    assistant message adds, for each call in order, CALL, encode(text), CALL_END, where text is
    json.dumps({"name": ..., "arguments": ...}, ensure_ascii=False) for a ToolCall and raw for an InvalidCall. The tool
    messages after an assistant message are rendered in the order of order_results.

    The mask is True on the content, the ToolCall blocks (CALL and CALL_END included) and the IM_END of assistant
    messages. It is False everywhere else: headers, the newline after IM_END, other roles, tool results, and InvalidCall
    blocks, which are kept as context but must not be imitated. A ToolCall is learned even when its arguments did not
    pass validate: correct such conversations, or leave them out of the training set. With add_generation_prompt,
    IM_START and encode("assistant\\n") follow, mask False. ValueError when check_roles or order_results raises, or when
    add_generation_prompt is set and the last message is neither a user's nor a tool's. A conversation may end with an
    assistant message whose calls have no results yet.
    """
    raise NotImplementedError


def parse_turn(ids: Sequence[int], first_number: int = 0) -> Turn:
    """Split what the model generated in one assistant turn into text and calls. A final IM_END is dropped.

    Only the token CALL opens a call and only CALL_END closes it; the same characters as ordinary text mean nothing.
    Each CALL or stray CALL_END gives one entry of calls, in order, with the id f"call_{first_number + position}":

    - "unopened": a CALL_END while no call is open (raw "");
    - "unclosed": another CALL, or the end of the turn, comes before CALL_END;
    - "bad_json": decode_text or parse_json rejects the block;
    - "bad_shape": the value is not an object with exactly the keys "name" (a string) and "arguments" (an object).

    raw is decode of the tokens between CALL and the point where the call ended. Nothing is repaired. content is decode
    of every token outside the calls.
    """
    raise NotImplementedError


def parse_json(text: str) -> object:
    """json.loads, but ValueError also for a key that appears twice in one object (json.loads keeps the last one), for
    NaN, Infinity and -Infinity (not JSON), for nesting too deep to parse (json.loads raises RecursionError), and for a
    value that cannot be written back as JSON in UTF-8: 1e400 is read as inf, and "\\ud800" is half of a surrogate pair,
    which encode refuses."""

    raise NotImplementedError


def validate(schema: Schema, value: object, path: str = "") -> list[Problem]:
    """Everything wrong with value, [] when nothing is. schema has passed check_schema.

    At one value, in this order:
    1. "type": bool is not a number, an integer is an int (2.0 is not), a number is an int or a finite float. After a
       type problem nothing else is checked at this value or below it.
    2. "enum": no entry has the same Python type and is equal.
    3. "minimum", "maximum" (both inclusive), only for numbers.
    4. For an object: "missing" for each name of required that is absent, in that order; then "unknown" for each key, in
       the order of value, that is not in properties, unless additionalProperties is True; then the problems of the
       properties that are present, in the order of properties. (JSON Schema itself allows unknown keys by default.)
    5. For an array with items: the problems of each element.

    Paths: a key is appended with "." unless the path is empty, an index as "[i]".
    """
    raise NotImplementedError


def execute_calls(calls: Sequence[Call], tools: Sequence[Tool]) -> list[ToolResult]:
    """Run the calls one after the other and answer each with exactly one result, in the order of the calls. A tool
    runs only when its call is valid, and a call that fails does not stop the next ones. The names of the tools are
    distinct. run gets its own copy of the arguments, so that it cannot change the recorded call.

    | status | when | content |
    | "invalid_call" | the call is an InvalidCall | "error: " + its error |
    | "unknown_tool" | no tool has this name | "error: unknown tool; available: " + sorted names joined by ", " |
    | "invalid_arguments" | validate finds problems | "error: " + "kind at path" of each, joined by "; " |
    | "tool_error" | run raises ToolError | "error: " + str(exception) |
    | "internal_error" | run raises another Exception, or gives no text (see below) | "error: internal error" |
    | "ok" | otherwise | the value when it is a str, else json.dumps(value, ensure_ascii=False, allow_nan=False) |

    The problem at the empty path is written "kind at arguments". A tool gives no text when json.dumps rejects its value
    (inf included), or when the text, that of a ToolError included, cannot be encoded as UTF-8. The text of an
    unexpected exception stays out of the result: it may hold paths or secrets.
    """
    raise NotImplementedError


def collate(examples: Sequence[Rendered]) -> tuple[torch.Tensor, torch.Tensor]:
    """(ids, mask), both (len(examples), longest), padded on the right with PAD and False; dtypes long and bool.
    ValueError when examples is empty."""
    raise NotImplementedError


def masked_loss(logits: torch.Tensor, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of -log p(ids[:, t + 1]) under logits[:, t] over the positions t where mask[:, t + 1] is True. ids and mask
    are not shifted yet: mask marks the token itself. ValueError when no position counts.
    """
    raise NotImplementedError


if __name__ == "__main__":
    INTEGER = {"type": "integer"}
    PAIR = {"type": "object", "properties": {"a": INTEGER, "b": INTEGER}, "required": ["a", "b"]}

    def add_numbers(arguments: Arguments) -> object:
        a, b = arguments["a"], arguments["b"]
        assert isinstance(a, int) and isinstance(b, int)
        return a + b

    add_tool = Tool("add", "Add two integers.", PAIR, add_numbers)
    good = '{"name": "add", "arguments": {"a": 12, "b": 30}}'
    bad = '{"name": "add", "arguments": {"a": "12"}}'
    generated = [CALL, *encode(good), CALL_END, CALL, *encode(bad), CALL_END, IM_END]
    turn = parse_turn(generated)
    results = execute_calls(turn.calls, [add_tool])
    for result in results:
        print(result)
    history = [
        Message("system", tools_prompt([add_tool])),
        Message("user", "12 plus 30"),
        Message("assistant", turn.content, turn.calls),
        *(Message("tool", r.content, call_id=r.call_id) for r in results),
        Message("assistant", "42"),
    ]
    rendered = render_conversation(history)
    print(decode(rendered.ids))
    print("learned:", decode([i for i, learned in zip(rendered.ids, rendered.mask, strict=True) if learned]))
