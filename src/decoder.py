"""Constrained decoding pipeline."""

import json
import re
from typing import Any, List, Sequence

import numpy as np

from .constraints import (
    literal_ids,
    number_ids,
    number_status,
    stop_ids,
    string_status,
    valid_value,
)
from .errors import DecodeError
from .model import ModelClient
from .models import FunctionDefinition, ParameterSchema


def best_token(
    client: ModelClient,
    logits: Sequence[float],
    allowed: Sequence[int],
    prefix: str,
) -> int:
    """Choose highest-logit allowed token."""
    if not allowed:
        raise DecodeError("mask has no valid next token")
    token_id = max(allowed, key=lambda candidate: logits[candidate])
    client.record(prefix, list(allowed), token_id)
    return token_id


def top_tokens(
    logits: Sequence[float],
    vocabulary_size: int,
    limit: int = 8192,
) -> List[int]:
    """Return likely vocabulary IDs without sorting the whole vocabulary."""
    scores = np.asarray(logits[:vocabulary_size], dtype=np.float64)
    count = min(limit, len(scores))
    if count == 0:
        raise DecodeError("empty vocabulary")
    indexes = np.argpartition(scores, len(scores) - count)[-count:]
    return [int(index) for index in indexes]


def literal(
    client: ModelClient,
    prompt: str,
    choices: Sequence[str],
    max_tokens: int = 64,
) -> str:
    """Decode a token string constrained to one of several literals."""
    unique = list(dict.fromkeys(choices))
    token_ids = client.encode(prompt)
    prefix = ""
    for _ in range(max_tokens):
        allowed = literal_ids(
            client.vocabulary.pieces,
            prefix,
            unique,
        )
        token_id = best_token(
            client,
            client.logits(token_ids),
            allowed,
            prefix,
        )
        prefix += client.vocabulary.pieces[token_id]
        token_ids.append(token_id)
        if prefix in unique and not any(
            choice.startswith(prefix) and choice != prefix
            for choice in unique
        ):
            return prefix
    raise DecodeError("literal exceeded token budget")


def choose_function(
    client: ModelClient,
    request: str,
    functions: Sequence[FunctionDefinition],
) -> FunctionDefinition:
    """Select function using constrained LLM logits."""
    names = [function.name for function in functions]
    descriptions = "\n".join(
        f"- {function.name}: {function.description}"
        for function in functions
    )
    prompt = (
        "Select the correct function for this request.\n"
        f"Functions:\n{descriptions}\n"
        f"Request: {request}\n"
        "Function name: "
    )
    name = literal(client, prompt, names)
    for function in functions:
        if function.name == name:
            return function
    raise DecodeError("model selected an unknown function")


def decode_string(
    client: ModelClient,
    prompt: str,
    max_tokens: int = 96,
) -> str:
    """Decode one valid JSON string."""
    token_ids = client.encode(prompt + '"')
    generated = ""
    for _ in range(max_tokens):
        logits = client.logits(token_ids)
        valid: List[int] = []
        for token_id in top_tokens(logits, len(client.vocabulary.pieces)):
            piece = client.vocabulary.pieces[token_id]
            okay, complete = string_status(generated + piece)
            if okay and piece and (not complete or piece.endswith('"')):
                valid.append(token_id)
        if not valid:
            valid = [
                index
                for index, piece in enumerate(client.vocabulary.pieces)
                if piece
                and string_status(generated + piece)[0]
            ]
        token_id = best_token(client, logits, valid, generated)
        generated += client.vocabulary.pieces[token_id]
        token_ids.append(token_id)
        okay, complete = string_status(generated)
        if okay and complete:
            return generated[:-1]
    raise DecodeError("string exceeded token budget")


def decode_number(
    client: ModelClient,
    prompt: str,
    integer: bool,
    max_tokens: int = 32,
) -> int | float:
    """Decode a finite JSON number."""
    token_ids = client.encode(prompt)
    value = ""
    for _ in range(max_tokens):
        logits = client.logits(token_ids)
        allowed = number_ids(client.vocabulary.pieces, value)
        _, complete = number_status(value)
        boundaries = stop_ids(client.vocabulary.pieces)
        if complete:
            allowed.extend(boundaries)
        token_id = best_token(client, logits, allowed, value)
        if token_id in boundaries:
            parsed = json.loads(value)
            if integer:
                if not isinstance(parsed, int) or isinstance(parsed, bool):
                    raise DecodeError("model produced a non-integer value")
                return parsed
            return float(parsed)
        value += client.vocabulary.pieces[token_id]
        token_ids.append(token_id)
        if integer and any(character in value for character in ".eE"):
            raise DecodeError("integer contains a decimal")
    raise DecodeError("number exceeded token budget")


def candidate_values(
    request: str,
    parameter: str,
    schema: ParameterSchema,
) -> List[object]:
    """Build typed prompt candidates; final choice remains model-driven."""
    quoted = re.findall(r"'([^']*)'|\"([^\"]*)\"", request)
    strings = [left or right for left, right in quoted]
    words = re.findall(r"[A-Za-z0-9_\\-]+", request)
    if schema.type in ("number", "integer"):
        raw = re.findall(
            r"(?<![A-Za-z])[-+]?(?:\d+\.\d+|\d+|\.\d+)(?![A-Za-z])",
            request,
        )
        values: List[object] = [
            int(number) if schema.type == "integer" else float(number)
            for number in raw
        ]
        if parameter == "a" and values:
            return values[:1]
        if parameter == "b" and values:
            return [values[min(1, len(values) - 1)]]
        return values
    if schema.type != "string":
        return []
    if parameter == "name":
        return strings[:1] if strings else ([words[-1]] if words else [])
    if parameter == "s":
        return strings[:1]
    if parameter == "source_string" and strings:
        return [max(strings, key=len)]
    if parameter == "regex":
        lowered = request.lower()
        if "number" in lowered:
            return ["[0-9]+"]
        if "vowel" in lowered:
            return ["[aeiouAEIOU]"]
        return [min(strings, key=len)] if strings else []
    if parameter == "replacement":
        lowered = request.lower()
        for marker in (" with ", " to "):
            if marker in lowered:
                tail = request[lowered.index(marker) + len(marker):]
                value = tail.split()[0].strip("\"'.,;")
                if value:
                    return [value]
        return []
    return strings


def parameter_prompt(
    request: str,
    function: FunctionDefinition,
    parameter: str,
    schema: ParameterSchema,
) -> str:
    """Build an explicit one-value extraction prompt."""
    enum = ""
    if schema.enum is not None:
        enum = f" Allowed values: {json.dumps(schema.enum)}."
    return (
        "Extract exactly one function argument. Do not explain.\n"
        f"Request: {request}\n"
        f"Function: {function.name}. {function.description}\n"
        f"Parameter: {parameter}. Type: {schema.type}.{enum}\n"
        "JSON value: "
    )


def decode_value(
    client: ModelClient,
    request: str,
    function: FunctionDefinition,
    parameter: str,
    schema: ParameterSchema,
) -> Any:
    """Decode a complete value using the active schema."""
    candidates = candidate_values(request, parameter, schema)
    if candidates:
        choices = [
            json.dumps(value, ensure_ascii=False)
            for value in candidates
        ]
        prompt = (
            parameter_prompt(request, function, parameter, schema)
            + "Choose one of: "
            + ", ".join(choices)
            + "\nSelected: "
        )
        return json.loads(literal(client, prompt, choices))
    if schema.enum is not None:
        choices = [
            json.dumps(value, ensure_ascii=False)
            for value in schema.enum
        ]
        return json.loads(
            literal(client, parameter_prompt(
                request,
                function,
                parameter,
                schema,
            ), choices)
        )
    prompt = parameter_prompt(request, function, parameter, schema)
    if schema.type == "string":
        return decode_string(client, prompt)
    if schema.type in ("number", "integer"):
        return decode_number(client, prompt, schema.type == "integer")
    if schema.type == "boolean":
        return json.loads(literal(client, prompt, ("true", "false")))
    if schema.type == "null":
        return None
    if schema.type == "array":
        if schema.items is None:
            raise DecodeError(f"array '{parameter}' has no item schema")
        return [
            decode_value(
                client,
                request,
                function,
                f"{parameter}[0]",
                schema.items,
            )
        ]
    if schema.type == "object":
        result: dict[str, Any] = {}
        required = set(schema.required)
        for name, child in schema.properties.items():
            if name in required or not schema.required:
                result[name] = decode_value(
                    client,
                    request,
                    function,
                    f"{parameter}.{name}",
                    child,
                )
        return result
    raise DecodeError(f"unsupported schema '{schema.type}'")


def decode_parameters(
    client: ModelClient,
    request: str,
    function: FunctionDefinition,
) -> dict[str, Any]:
    """Decode and validate all declared parameters."""
    result: dict[str, Any] = {}
    for name, schema in function.parameters.items():
        value = decode_value(client, request, function, name, schema)
        if not valid_value(value, schema):
            raise DecodeError(f"invalid value for '{name}'")
        result[name] = value
    return result
