"""JSON prefix automata and schema checks."""

import json
import re
from typing import List, Sequence, Tuple

from .models import ParameterSchema


NUMBER_PREFIX = re.compile(
    r"-?(?:0|[1-9][0-9]*)?(?:\.[0-9]*)?(?:[eE][+-]?[0-9]*)?$"
)
STOP_PIECES = {"", " ", "\n", "\r", "\t", ",", "}", "]"}


def literal_ids(
    pieces: Sequence[str],
    prefix: str,
    choices: Sequence[str],
) -> List[int]:
    """Return IDs that keep a literal trie viable."""
    return [
        index
        for index, piece in enumerate(pieces)
        if piece
        and any(choice.startswith(prefix + piece) for choice in choices)
    ]


def string_status(value: str) -> Tuple[bool, bool]:
    """Validate JSON string prefix and completion."""
    escaped = False
    unicode_left = 0
    for index, character in enumerate(value):
        if unicode_left:
            if character not in "0123456789abcdefABCDEF":
                return False, False
            unicode_left -= 1
            continue
        if escaped:
            if character == "u":
                unicode_left = 4
            elif character not in '"\\/bfnrt':
                return False, False
            escaped = False
            continue
        if character == "\\":
            escaped = True
        elif character == '"':
            complete = index == len(value) - 1
            return complete, complete
        elif ord(character) < 0x20:
            return False, False
    return True, False


def number_status(value: str) -> Tuple[bool, bool]:
    """Validate JSON number prefix and completion."""
    if not NUMBER_PREFIX.fullmatch(value):
        return False, False
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        partials = {"-", "0.", ".", "1e", "1e+", "1e-"}
        return value in partials, False
    return (
        True,
        isinstance(parsed, (int, float))
        and not isinstance(parsed, bool),
    )


def number_ids(pieces: Sequence[str], value: str) -> List[int]:
    """Return IDs that extend a number prefix."""
    result: List[int] = []
    for index, piece in enumerate(pieces):
        if piece and not any(character.isspace() for character in piece):
            valid, _ = number_status(value + piece)
            if valid:
                result.append(index)
    return result


def stop_ids(pieces: Sequence[str]) -> List[int]:
    """Return IDs usable as a scalar boundary."""
    return [
        index
        for index, piece in enumerate(pieces)
        if piece in STOP_PIECES
    ]


def valid_value(value: object, schema: ParameterSchema) -> bool:
    """Validate one generated value."""
    if schema.enum is not None and value not in schema.enum:
        return False
    if schema.type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if schema.type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if schema.type == "string":
        return isinstance(value, str)
    if schema.type == "boolean":
        return isinstance(value, bool)
    if schema.type == "null":
        return value is None
    if schema.type == "array":
        return isinstance(value, list)
    if schema.type == "object":
        return isinstance(value, dict)
    return False
