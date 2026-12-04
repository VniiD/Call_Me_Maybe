"""Batch request engine."""

from pathlib import Path
from typing import List

from .decoder import choose_function, decode_parameters
from .errors import CallMeMaybeError
from .io_utils import load_functions, load_prompts
from .model import ModelClient
from .models import FunctionCall, FunctionDefinition, PromptItem
from .trace import TraceRecorder


def build_call(
    client: ModelClient,
    prompt: PromptItem,
    functions: List[FunctionDefinition],
) -> FunctionCall:
    """Build one exact output object."""
    function = choose_function(client, prompt.prompt, functions)
    parameters = decode_parameters(client, prompt.prompt, function)
    return FunctionCall(
        prompt=prompt.prompt,
        name=function.name,
        parameters=parameters,
    )


def process_files(
    functions_path: Path,
    prompts_path: Path,
    model_name: str,
    use_sdk_tokenizer: bool = True,
    trace: TraceRecorder | None = None,
) -> List[FunctionCall]:
    """Load, decode and validate every request."""
    functions = load_functions(functions_path)
    prompts = load_prompts(prompts_path)
    client = ModelClient.create(
        model_name,
        use_sdk_tokenizer,
        trace,
    )
    calls: List[FunctionCall] = []
    errors: List[str] = []
    for index, prompt in enumerate(prompts, start=1):
        try:
            calls.append(build_call(client, prompt, functions))
        except CallMeMaybeError as error:
            errors.append(f"prompt {index}: {error}")
    if errors:
        raise CallMeMaybeError(
            f"could not process {len(errors)} request(s): "
            + "; ".join(errors)
        )
    return calls
