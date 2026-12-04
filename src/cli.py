"""Command line interface."""

import argparse
from pathlib import Path
from typing import Sequence

from .engine import process_files
from .errors import CallMeMaybeError
from .io_utils import write_calls
from .trace import TraceRecorder


def parser() -> argparse.ArgumentParser:
    """Create CLI parser."""
    result = argparse.ArgumentParser(
        description="Schema-constrained LLM function calling."
    )
    result.add_argument(
        "--functions_definition",
        type=Path,
        default=Path("data/input/functions_definition.json"),
    )
    result.add_argument(
        "--input",
        type=Path,
        default=Path("data/input/function_calling_tests.json"),
    )
    result.add_argument(
        "--output",
        type=Path,
        default=Path("data/output/function_calls.json"),
    )
    result.add_argument("--model", default="Qwen/Qwen3-0.6B")
    result.add_argument("--use-own-tokenizer", action="store_true")
    result.add_argument("--trace", action="store_true")
    result.add_argument("--trace-html", type=Path)
    return result


def main(arguments: Sequence[str] | None = None) -> int:
    """Run CLI with handled errors."""
    cli = parser()
    options = cli.parse_args(arguments)
    trace = TraceRecorder() if options.trace or options.trace_html else None
    try:
        calls = process_files(
            options.functions_definition,
            options.input,
            options.model,
            not options.use_own_tokenizer,
            trace,
        )
        write_calls(options.output, calls)
        if trace is not None and options.trace:
            print(trace.terminal())
        if trace is not None and options.trace_html is not None:
            trace.write_html(options.trace_html)
    except CallMeMaybeError as error:
        cli.exit(1, f"Error: {error}\n")
    return 0
