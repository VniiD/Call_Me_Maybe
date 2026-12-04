"""Public-only LLM SDK adapter."""

from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

from llm_sdk import Small_LLM_Model

from .errors import ModelError
from .trace import TraceRecorder
from .vocab import BytePairTokenizer, Vocabulary


class ModelClient(BaseModel):
    """SDK model, vocabulary and logit cache."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    model: Any
    vocabulary: Vocabulary
    cache: Dict[Tuple[int, ...], Tuple[float, ...]] = Field(
        default_factory=dict
    )
    own_tokenizer: Optional[BytePairTokenizer] = None
    trace: Optional[TraceRecorder] = None

    @classmethod
    def create(
        cls,
        model_name: str,
        use_sdk_tokenizer: bool = True,
        trace: Optional[TraceRecorder] = None,
    ) -> "ModelClient":
        """Initialize through public SDK methods only."""
        try:
            model = Small_LLM_Model(model_name=model_name)
            vocabulary = Vocabulary.load(
                model.get_path_to_vocab_file()
            )
            tokenizer = None
            if not use_sdk_tokenizer:
                tokenizer = BytePairTokenizer.load(
                    vocabulary,
                    model.get_path_to_merges_file(),
                )
        except Exception as error:
            raise ModelError(f"cannot initialize model: {error}") from error
        return cls(
            model=model,
            vocabulary=vocabulary,
            own_tokenizer=tokenizer,
            trace=trace,
        )

    def encode(self, text: str) -> List[int]:
        """Tokenize through the public SDK encoder."""
        try:
            if self.own_tokenizer is not None:
                return self.own_tokenizer.encode(text)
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

    def record(
        self,
        prefix: str,
        allowed: List[int],
        token_id: int,
    ) -> None:
        """Record one constrained token selection."""
        if self.trace is None:
            return
        self.trace.record(
            prefix,
            len(allowed),
            self.vocabulary.pieces[token_id],
            token_id,
        )
