"""Public request and response schemas."""

from typing import Literal
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=100_000)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=100)
    model: str | None = None


class ChatResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    model: str
    provider: str
    content: str
    finish_reason: Literal["stop"] = "stop"


class HealthResponse(BaseModel):
    status: Literal["ok"]
    service: str
    version: str
    provider: str
    model: str



class ImageRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2048)
    model: str | None = Field(default=None, max_length=100)
    steps: int = Field(default=32, ge=2, le=64)
    guidance: float = Field(default=1.5, ge=0, le=4)
    seed: int = Field(default=17, ge=0, le=4294967295)
