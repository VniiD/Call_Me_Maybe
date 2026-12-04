"""Public-only LLM SDK adapter."""

from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

from llm_sdk import Small_LLM_Model

from .errors import ModelError
from .vocab import Vocabulary


class ModelClient(BaseModel):
    """SDK model, vocabulary and logit cache."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    model: Any
    vocabulary: Vocabulary
    cache: Dict[Tuple[int, ...], Tuple[float, ...]] = Field(
        default_factory=dict
    )

    @classmethod
    def create(cls, model_name: str) -> "ModelClient":
        """Initialize through public SDK methods only."""
        try:
            model = Small_LLM_Model(model_name=model_name)
            vocabulary = Vocabulary.load(
                model.get_path_to_vocab_file()
            )
        except Exception as error:
            raise ModelError(f"cannot initialize model: {error}") from error
        return cls(model=model, vocabulary=vocabulary)

    def encode(self, text: str) -> List[int]:
        """Tokenize through the public SDK encoder."""
        try:
            values = self.model.encode(text).tolist()[0]
            return [int(value) for value in values]
        except Exception as error:
            raise ModelError(f"tokenization failed: {error}") from error

    def logits(self, token_ids: List[int]) -> List[float]:
        """Get cached next-token logits."""
        key = tuple(token_ids)
        cached: Optional[Tuple[float, ...]] = self.cache.get(key)
        if cached is not None:
            return list(cached)
        try:
            values = [
                float(value)
                for value in self.model.get_logits_from_input_ids(token_ids)
            ]
        except Exception as error:
            raise ModelError(f"inference failed: {error}") from error
        self.cache[key] = tuple(values)
        return values
