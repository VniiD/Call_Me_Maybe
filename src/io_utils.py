"""JSON loading and output."""

import json
from pathlib import Path
from typing import List, TypeVar

from pydantic import TypeAdapter, ValidationError

from .errors import InputError
from .models import FunctionCall, FunctionDefinition, PromptItem


T = TypeVar("T")


def load_array(path: Path, adapter: TypeAdapter[List[T]]) -> List[T]:
    """Read and validate a JSON array."""
    try:
        with path.open("r", encoding="utf-8") as stream:
            data = json.load(stream)
    except OSError as error:
        raise InputError(f"cannot read '{path}': {error}") from error
    except json.JSONDecodeError as error:
        raise InputError(
            f"invalid JSON '{path}' line {error.lineno}: {error.msg}"
        ) from error
    if not isinstance(data, list):
        raise InputError(f"'{path}' must contain a JSON array")
    try:
        return adapter.validate_python(data)
    except ValidationError as error:
        raise InputError(f"invalid schema in '{path}': {error}") from error


def load_prompts(path: Path) -> List[PromptItem]:
    """Load requests."""
    return load_array(path, TypeAdapter(List[PromptItem]))


def load_functions(path: Path) -> List[FunctionDefinition]:
    """Load unique function definitions."""
    functions = load_array(
        path,
        TypeAdapter(List[FunctionDefinition]),
    )
    if not functions:
        raise InputError("function definitions cannot be empty")
    names = [function.name for function in functions]
    if len(names) != len(set(names)):
        raise InputError("function definitions contain duplicate names")
    return functions


def write_calls(path: Path, calls: List[FunctionCall]) -> None:
    """Write only the exact output schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [call.model_dump(mode="json") for call in calls]
    try:
        with path.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    except OSError as error:
        raise InputError(f"cannot write '{path}': {error}") from error
