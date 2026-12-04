"""Constrained function-name decoder test."""

from typing import List

from src.decoder import choose_function
from src.model import ModelClient
from src.models import FunctionDefinition, ParameterSchema
from src.vocab import Vocabulary


class FakeTensor:
    """Minimal SDK tensor interface."""

    def tolist(self) -> List[List[int]]:
        """Return an empty context."""
        return [[0]]


class FakeModel:
    """Deterministic public SDK mock."""

    def __init__(self, pieces: List[str], target: str) -> None:
        """Store wanted literal."""
        self.pieces = pieces
        self.target = target
        self.index = 0

    def encode(self, text: str) -> FakeTensor:
        """Return fake IDs."""
        del text
        return FakeTensor()

    def get_logits_from_input_ids(self, ids: List[int]) -> List[float]:
        """Prefer next character in wanted string."""
        del ids
        logits = [-100.0] * len(self.pieces)
        wanted = self.target[self.index]
        for index, piece in enumerate(self.pieces):
            if piece == wanted:
                logits[index] = 100.0
        self.index += 1
        return logits


def test_function_name_is_masked() -> None:
    """Only a valid function literal is generated."""
    functions = [
        FunctionDefinition(
            name="fn_alpha",
            description="alpha",
            parameters={},
            returns=ParameterSchema(type="boolean"),
        ),
        FunctionDefinition(
            name="fn_beta",
            description="beta",
            parameters={},
            returns=ParameterSchema(type="boolean"),
        ),
    ]
    pieces = [""] + list(dict.fromkeys("fn_alpha"))
    client = ModelClient(
        model=FakeModel(pieces, "fn_alpha"),
        vocabulary=Vocabulary(
            pieces=pieces,
            token_ids={piece: index for index, piece in enumerate(pieces)},
        ),
    )
    selected = choose_function(client, "use alpha", functions)
    assert selected.name == "fn_alpha"
