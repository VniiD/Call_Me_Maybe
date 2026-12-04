"""Vocabulary loading for byte-level BPE."""

import json
from pathlib import Path
from typing import Dict, List

from pydantic import BaseModel, ConfigDict

from .errors import ModelError


class Vocabulary(BaseModel):
    """Token ID to decoded text mapping."""

    model_config = ConfigDict(frozen=True)
    pieces: List[str]

    @classmethod
    def load(cls, path: str) -> "Vocabulary":
        """Load a public tokenizer vocabulary."""
        try:
            with Path(path).open("r", encoding="utf-8") as stream:
                raw = json.load(stream)
        except (OSError, json.JSONDecodeError) as error:
            raise ModelError(f"cannot load vocabulary: {error}") from error
        if not isinstance(raw, dict):
            raise ModelError("vocabulary must be a JSON object")
        token_map = {int(value): str(key) for key, value in raw.items()}
        size = max(token_map) + 1
        inverse = byte_decoder()
        return cls(
            pieces=[
                decode_piece(token_map.get(index, ""), inverse)
                for index in range(size)
            ]
        )


def byte_decoder() -> Dict[str, int]:
    """Build GPT byte-unicode inverse mapping."""
    used = list(range(33, 127)) + list(range(161, 173))
    used += list(range(174, 256))
    chars = list(used)
    extra = 0
    for value in range(256):
        if value not in used:
            used.append(value)
            chars.append(256 + extra)
            extra += 1
    return {
        chr(unicode_value): byte_value
        for byte_value, unicode_value in zip(used, chars)
    }


def decode_piece(piece: str, inverse: Dict[str, int]) -> str:
    """Decode a byte-BPE token."""
    try:
        value = bytes(inverse[character] for character in piece)
        return value.decode("utf-8")
    except (KeyError, UnicodeDecodeError):
        return ""
