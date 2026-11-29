from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    user_id: str = Field(min_length=1, max_length=128)
    session_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=8_000)

    @field_validator("user_id", "session_id", "message")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        if not value:
            raise ValueError("value must not be blank")
        return value


class ExampleItem(BaseModel):
    question: str
    answer: str


class ChatResponse(BaseModel):
    user_id: str
    session_id: str
    reply: str
    used_examples: list[ExampleItem]
    history_messages_used: int


class MessageItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    created_at: str


class HistoryResponse(BaseModel):
    user_id: str
    session_id: str
    messages: list[MessageItem]


class ClearHistoryResponse(BaseModel):
    user_id: str
    session_id: str
    deleted_messages: int

