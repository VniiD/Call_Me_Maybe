"""Pydantic schemas for files and output."""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class PromptItem(BaseModel):
    """One natural-language request."""

    model_config = ConfigDict(extra="forbid")
    prompt: str


class ParameterSchema(BaseModel):
    """Supported recursive parameter schema."""

    model_config = ConfigDict(extra="forbid")
    type: Literal[
        "number",
        "integer",
        "string",
        "boolean",
        "null",
        "array",
        "object",
    ]
    description: Optional[str] = None
    enum: Optional[List[Any]] = None
    items: Optional["ParameterSchema"] = None
    properties: Dict[str, "ParameterSchema"] = Field(default_factory=dict)
    required: List[str] = Field(default_factory=list)


class FunctionDefinition(BaseModel):
    """Available function metadata."""

    model_config = ConfigDict(extra="forbid")
    name: str
    description: str
    parameters: Dict[str, ParameterSchema]
    returns: ParameterSchema


class FunctionCall(BaseModel):
    """Exact output item."""

    model_config = ConfigDict(extra="forbid")
    prompt: str
    name: str
    parameters: Dict[str, Any]


ParameterSchema.model_rebuild()
