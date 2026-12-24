"""Tool calling as text: tool definitions in the prompt, calls and results rendered to token ids with the mask of what
the model writes, a strict parser, argument validation, execution that answers every call, and the masked loss.
"""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from tokenizer import CALL, CALL_END, IM_END, IM_START, PAD, decode, decode_text, encode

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
    names = [tool.name for tool in tools]
    if not names or len(set(names)) != len(names):
        raise ValueError("need at least one tool, and distinct names")
    lines = [
        json.dumps({"name": t.name, "description": t.description, "parameters": t.parameters}, ensure_ascii=False)
        for t in tools
    ]
    return "\n".join(["# Tools", *lines])


def order_results(calls: Sequence[Call], results: Sequence[Message]) -> list[Message]:
    """The results in the order of the calls they answer: the rendered text carries no ids, so position is the only link
    the model sees. ValueError unless every call has exactly one result and every result answers one of the calls.
    """
    by_id = {result.call_id: result for result in results}
    ids = [call.id for call in calls]
    if len(by_id) != len(results) or len(set(ids)) != len(ids) or set(ids) != set(by_id):
        raise ValueError(f"calls {ids} need exactly one result each, got {[r.call_id for r in results]}")
    return [by_id[i] for i in ids]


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
    check_roles(messages)
    if add_generation_prompt and (not messages or messages[-1].role not in ("user", "tool")):
        raise ValueError("a generation prompt must follow a user or a tool message")
    ids: list[int] = []
    mask: list[bool] = []

    def add(tokens: Sequence[int], learned: bool) -> None:
        ids.extend(tokens)
        mask.extend([learned] * len(tokens))

    for message in _with_ordered_results(messages):
        own = message.role == "assistant"
        add([IM_START, *encode(message.role + "\n")], False)
        add(encode(message.content), own)
        for call in message.calls:
            add([CALL, *encode(_call_text(call)), CALL_END], isinstance(call, ToolCall))
        add([IM_END], own)
        add(encode("\n"), False)
    if add_generation_prompt:
        add([IM_START, *encode("assistant\n")], False)
    return Rendered(tuple(ids), tuple(mask))


def _call_text(call: Call) -> str:
    if isinstance(call, InvalidCall):
        return call.raw
    return json.dumps({"name": call.name, "arguments": call.arguments}, ensure_ascii=False)


def _with_ordered_results(messages: Sequence[Message]) -> list[Message]:
    """The messages, each group of tool results put in the order of the calls before it."""
    ordered: list[Message] = []
    start = 0
    while start < len(messages):
        message = messages[start]
        end = start + 1
        while end < len(messages) and messages[end].role == "tool":
            end += 1
        ordered.append(message)
        if end > start + 1:
            ordered.extend(order_results(message.calls, messages[start + 1 : end]))
        start = end
    return ordered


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
    if ids and ids[-1] == IM_END:
        ids = ids[:-1]
    content: list[int] = []
    calls: list[Call] = []
    block: list[int] | None = None

    def close(error: ParseError | None) -> None:
        call_id = f"call_{first_number + len(calls)}"
        inside = block or []
        calls.append(InvalidCall(call_id, error, decode(inside)) if error else _parse_block(call_id, inside))

    for token in ids:
        if token == CALL:
            if block is not None:
                close("unclosed")
            block = []
        elif token == CALL_END:
            close(None if block is not None else "unopened")
            block = None
        else:
            (content if block is None else block).append(token)
    if block is not None:
        close("unclosed")
    return Turn(decode(content), tuple(calls))


def _parse_block(call_id: str, block: Sequence[int]) -> Call:
    raw = decode(block)
    try:
        value = parse_json(decode_text(block))
    except ValueError:
        return InvalidCall(call_id, "bad_json", raw)
    if not isinstance(value, dict) or set(value) != {"name", "arguments"}:
        return InvalidCall(call_id, "bad_shape", raw)
    name, arguments = value["name"], value["arguments"]
    if not isinstance(name, str) or not isinstance(arguments, dict):
        return InvalidCall(call_id, "bad_shape", raw)
    return ToolCall(call_id, name, arguments)


def parse_json(text: str) -> object:
    """json.loads, but ValueError also for a key that appears twice in one object (json.loads keeps the last one), for
    NaN, Infinity and -Infinity (not JSON), for nesting too deep to parse (json.loads raises RecursionError), and for a
    value that cannot be written back as JSON in UTF-8: 1e400 is read as inf, and "\\ud800" is half of a surrogate pair,
    which encode refuses."""

    def unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate key")
        return result

    try:
        value: object = json.loads(text, object_pairs_hook=unique)
        json.dumps(value, ensure_ascii=False, allow_nan=False).encode()  # ValueError for NaN, inf, half pairs
    except RecursionError as error:
        raise ValueError("nested too deeply") from error
    return value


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
    expected = schema.get("type")
    if isinstance(expected, str) and not _has_type(value, expected):
        return [Problem(path, "type")]
    problems: list[Problem] = []
    options = schema.get("enum")
    if isinstance(options, Sequence) and not any(type(o) is type(value) and o == value for o in options):
        problems.append(Problem(path, "enum"))
    if isinstance(value, int | float) and not isinstance(value, bool):
        low, high = schema.get("minimum", -math.inf), schema.get("maximum", math.inf)
        assert isinstance(low, int | float) and isinstance(high, int | float)
        problems += [Problem(path, "minimum")] if value < low else []
        problems += [Problem(path, "maximum")] if value > high else []
    if isinstance(value, Mapping):
        problems += _validate_object(schema, value, path)
    items = schema.get("items")
    if isinstance(value, list) and isinstance(items, Mapping):
        for i, element in enumerate(value):
            problems += validate(items, element, f"{path}[{i}]")
    return problems


def _has_type(value: object, expected: str) -> bool:
    if isinstance(value, bool):
        return expected == "boolean"
    if isinstance(value, float):
        return expected == "number" and math.isfinite(value)
    python_types: dict[str, type | tuple[type, ...]] = {
        "object": Mapping,
        "array": list,
        "string": str,
        "integer": int,
        "number": int,
        "boolean": bool,
    }
    return isinstance(value, python_types[expected])


def _validate_object(schema: Schema, value: Arguments, path: str) -> list[Problem]:
    properties, required = schema.get("properties", {}), schema.get("required", ())
    assert isinstance(properties, Mapping) and isinstance(required, Sequence)
    prefix = f"{path}." if path else ""
    problems = [Problem(prefix + name, "missing") for name in required if name not in value]
    if schema.get("additionalProperties") is not True:
        problems += [Problem(prefix + name, "unknown") for name in value if name not in properties]
    for name, child in properties.items():
        if name in value:
            problems += validate(child, value[name], prefix + name)
    return problems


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
    by_name = {tool.name: tool for tool in tools}
    return [_execute(call, by_name) for call in calls]


def _execute(call: Call, tools: Mapping[str, Tool]) -> ToolResult:
    if isinstance(call, InvalidCall):
        return ToolResult(call.id, "invalid_call", f"error: {call.error}")
    tool = tools.get(call.name)
    if tool is None:
        return ToolResult(call.id, "unknown_tool", f"error: unknown tool; available: {', '.join(sorted(tools))}")
    problems = validate(tool.parameters, call.arguments)
    if problems:
        text = "; ".join(f"{p.kind} at {p.path or 'arguments'}" for p in problems)
        return ToolResult(call.id, "invalid_arguments", f"error: {text}")
    try:
        status, content = _run(tool, call.arguments)
        content.encode()  # half of a surrogate pair cannot become tokens
    except Exception:  # noqa: BLE001 - whatever a tool does, the model gets a result and the loop goes on
        return ToolResult(call.id, "internal_error", "error: internal error")
    return ToolResult(call.id, status, content)


def _run(tool: Tool, arguments: Arguments) -> tuple[Status, str]:
    try:
        value = tool.run(copy.deepcopy(arguments))
    except ToolError as error:
        return "tool_error", f"error: {error}"
    return "ok", value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, allow_nan=False)


def collate(examples: Sequence[Rendered]) -> tuple[torch.Tensor, torch.Tensor]:
    """(ids, mask), both (len(examples), longest), padded on the right with PAD and False; dtypes long and bool.
    ValueError when examples is empty."""
    if not examples:
        raise ValueError("no examples")
    n = max(len(e.ids) for e in examples)
    ids = torch.full((len(examples), n), PAD)
    mask = torch.zeros(len(examples), n, dtype=torch.bool)
    for row, example in enumerate(examples):
        ids[row, : len(example.ids)] = torch.tensor(example.ids)
        mask[row, : len(example.mask)] = torch.tensor(example.mask)
    return ids, mask


def masked_loss(logits: torch.Tensor, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of -log p(ids[:, t + 1]) under logits[:, t] over the positions t where mask[:, t + 1] is True. ids and mask
    are not shifted yet: mask marks the token itself. ValueError when no position counts.
    """
    learned = mask[:, 1:]
    if not learned.any():
        raise ValueError("no token to learn")
    return F.cross_entropy(logits[:, :-1][learned], ids[:, 1:][learned])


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
