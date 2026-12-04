*This project has been created as part of the 42 curriculum by vde-alme.*

# Description

Call Me Maybe converts natural-language requests into structured function
calls with Qwen/Qwen3-0.6B. The LLM chooses the function and typed values
while constrained token masks enforce the declared schema.

# Instructions

Requirements: Python 3.10+ and `uv`.

```bash
make install
make run
make run ARGS="--functions_definition F --input I --output O"
make debug
make lint
make lint-strict
make test
make clean
```

Direct execution:

```bash
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calls.json
```

# Resources

- 42 *Call Me Maybe* subject.
- Pydantic: https://docs.pydantic.dev/
- Dijkstra-style trie and JSON grammar references.
- JSON RFC 8259.
- Qwen3 model documentation.

AI was used for implementation planning, test design, code review, and
documentation. The generated components were reviewed and adapted.

# Algorithm explanation

At every generated token, `literal` restricts the score selection to token
IDs whose decoded text keeps at least one declared function or value alive.
String and number prefix automata reject tokens that would make invalid JSON.
The schema—not the model—writes object keys and surrounding punctuation.

Function selection, argument extraction, and constrained token selection all
use logits from the public `get_logits_from_input_ids` SDK method. Encoded
prompt IDs come only from the public `encode` method.

# Design decisions

- Pydantic validates prompts, functions, recursive parameter schemas, and output.
- No private `llm_sdk` member is read or modified.
- The default model is Qwen/Qwen3-0.6B.
- PyTorch is used only inside the provided SDK.
- A cache stores logits for identical contexts.
- All file/model/decode errors become handled messages and exit code 1.

# Performance analysis

Forced structure removes invalid JSON choices and avoids repeatedly retrying
the whole answer. Vocabulary masking is O(log V) for the top-token step and
guarantees retrievable output. The program targets processing in under five
minutes on the provided sample.

# Challenges faced

Tokenizer pieces may contain multiple characters or partial UTF-8 bytes.
The project decodes the public byte-level vocabulary, handles JSON string
escapes, and separates structural punctuation from model-selected values.

# Testing strategy

Tests cover official files, malformed JSON, duplicate schemas, exact output
keys, string constraints, number constraints, and masked function selection
with a deterministic fake SDK.

# Example output

```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {"a": 2.0, "b": 3.0}
  }
]
```

# Bonus features

- Multiple models through `--model`.
- Cached inference logits.
- Public BPE vocabulary decoding.
- Recursive array/object support.
- Comprehensive model-free tests.
- Public byte-level BPE tokenizer with optional SDK-tokenizer comparison.
- Terminal and HTML trace visualization.

Trace constrained token selection:

```bash
uv run python -m src --trace
uv run python -m src --trace-html data/output/trace.html
```

Exercise the bonus tokenizer implementation:

```bash
uv run python -m src --use-own-tokenizer
```

