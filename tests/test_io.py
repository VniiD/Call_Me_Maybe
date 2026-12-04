"""Input/output robustness tests."""

import json
from pathlib import Path

import pytest

from src.errors import InputError
from src.io_utils import load_functions, load_prompts, write_calls
from src.models import FunctionCall


def test_malformed_input(tmp_path: Path) -> None:
    """Malformed JSON is handled."""
    path = tmp_path / "bad.json"
    path.write_text("{bad", encoding="utf-8")
    with pytest.raises(InputError):
        load_prompts(path)


def test_output_exact_schema(tmp_path: Path) -> None:
    """Output contains exactly the requested keys."""
    path = tmp_path / "answer.json"
    write_calls(path, [
        FunctionCall(
            prompt="sum 2 and 3",
            name="fn_add_numbers",
            parameters={"a": 2.0, "b": 3.0},
        )
    ])
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert set(payload[0]) == {"prompt", "name", "parameters"}


def test_official_inputs() -> None:
    """Bundled official input validates."""
    functions = load_functions(
        Path("data/input/functions_definition.json")
    )
    prompts = load_prompts(
        Path("data/input/function_calling_tests.json")
    )
    assert len(functions) == 5
    assert len(prompts) == 11
