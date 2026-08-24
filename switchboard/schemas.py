"""Wire format.

Switchboard speaks the OpenAI Chat Completions schema on the front door because
that is what almost every client library already emits. Provider adapters
translate to and from this shape, so swapping Anthropic in for OpenAI is a
config change rather than a client change.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Role = Literal["system", "user", "assistant", "tool"]


class Message(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: Role
    content: str | None = None
    name: str | None = None


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[Message] = Field(min_length=1)
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    stop: str | list[str] | None = None
    stream: bool = False
    user: str | None = None

    def prompt_text(self) -> str:
        """Flatten the conversation into the string used for cache lookups."""
        parts = []
        for m in self.messages:
            if m.content:
                parts.append(f"{m.role}: {m.content.strip()}")
        return "\n".join(parts)

    def estimated_prompt_tokens(self) -> int:
        """Cheap pre-flight estimate (~4 chars/token) used by routing rules.

        Rules sometimes need to branch on request size *before* a provider is
        chosen, and we are not going to pay for a tokenizer round-trip to do it.
        """
        return max(1, len(self.prompt_text()) // 4)


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class Choice(BaseModel):
    index: int = 0
    message: Message
    finish_reason: str | None = "stop"


class ChatResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[Choice]
    usage: Usage = Field(default_factory=Usage)

    def text(self) -> str:
        return self.choices[0].message.content or "" if self.choices else ""


class RouteDecision(BaseModel):
    """What the router decided, echoed back in `x-switchboard-*` headers."""

    route: str
    provider: str
    model: str
    attempts: list[dict[str, Any]] = Field(default_factory=list)
    cache: Literal["hit", "miss", "bypass"] = "miss"
    similarity: float | None = None
    latency_ms: float = 0.0
    cost_usd: float = 0.0


class CompletionResult(BaseModel):
    response: ChatResponse
    decision: RouteDecision
