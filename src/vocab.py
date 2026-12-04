"""Vocabulary loading for byte-level BPE."""

import json
import regex as re
from pathlib import Path
from typing import Dict, List

from pydantic import BaseModel, ConfigDict

from .errors import ModelError


class Vocabulary(BaseModel):
    """Token ID to decoded text mapping."""

    model_config = ConfigDict(frozen=True)
    pieces: List[str]
    token_ids: Dict[str, int]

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
        pieces = [
            decode_piece(token_map.get(index, ""), inverse)
            for index in range(size)
        ]
        return cls(pieces=pieces, token_ids=raw)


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


class BytePairTokenizer(BaseModel):
    """Public byte-level BPE tokenizer compatible with the SDK."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)
    vocabulary: Vocabulary
    merge_ranks: Dict[tuple[str, str], int]

    @classmethod
    def load(
        cls,
        vocabulary: Vocabulary,
        merges_path: str,
    ) -> "BytePairTokenizer":
        """Load merge ranks from the SDK-provided public path."""
        ranks: Dict[tuple[str, str], int] = {}
        try:
            with Path(merges_path).open("r", encoding="utf-8") as stream:
                lines = stream.readlines()
        except OSError as error:
            raise ModelError(f"cannot load merges: {error}") from error
        for index, line in enumerate(lines):
            parts = line.strip().split()
            if not parts or parts[0].startswith("#"):
                continue
            if len(parts) == 2:
                ranks[(parts[0], parts[1])] = index
        return cls(vocabulary=vocabulary, merge_ranks=ranks)

    def encode(self, text: str) -> List[int]:
        """Encode text with greedy byte-level BPE."""
        encoded: List[int] = []
        for match in re.finditer(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
            r"|[^\r\n\p{L}\p{N}]?\p{L}+"
            r"|\p{N}"
            r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
            r"|\s*[\r\n]+"
            r"|\s+(?!\S)"
            r"|\s+",
            text,
        ):
            token = "".join(byte_encoder()[value] for value in
                            match.group(0).encode("utf-8"))
            merged = self._bpe(token)
            for piece in merged:
                token_id = self.vocabulary.token_ids.get(piece)
                if token_id is None:
                    raise ModelError(f"tokenizer cannot encode {piece!r}")
                encoded.append(int(token_id))
        return encoded

    def decode(self, token_ids: List[int]) -> str:
        """Decode token IDs back to UTF-8 text."""
        text = "".join(
            self.vocabulary.pieces[token_id]
            for token_id in token_ids
            if 0 <= token_id < len(self.vocabulary.pieces)
        )
        return text

    def _bpe(self, token: str) -> List[str]:
        """Apply ranked BPE merges to one byte-unicode token."""
        word = list(token)
        while len(word) > 1:
            pairs = {
                (word[index], word[index + 1])
                for index in range(len(word) - 1)
            }
            best = min(
                pairs,
                key=lambda pair: self.merge_ranks.get(pair, 10**12),
            )
            if best not in self.merge_ranks:
                break
            merged: List[str] = []
            index = 0
            while index < len(word):
                if (
                    index + 1 < len(word)
                    and word[index] == best[0]
                    and word[index + 1] == best[1]
                ):
                    merged.append(best[0] + best[1])
                    index += 2
                else:
                    merged.append(word[index])
                    index += 1
            word = merged
        return word


def byte_encoder() -> List[str]:
    """Build byte-to-unicode encoder matching GPT-2."""
    used = list(range(33, 127)) + list(range(161, 173))
    used += list(range(174, 256))
    chars = list(used)
    extra = 0
    for value in range(256):
        if value not in used:
            used.append(value)
            chars.append(256 + extra)
            extra += 1
    result = [""] * 256
    for byte_value, unicode_value in zip(used, chars):
        result[byte_value] = chr(unicode_value)
    return result
