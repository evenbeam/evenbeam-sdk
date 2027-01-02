"""Counts the model calls that one request to a lab makes."""

import json
from contextvars import ContextVar
from typing import Any, ClassVar

from pydantic import BaseModel, Field
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send


class CallCount(BaseModel):
    calls: int = 0
    tokens: int = 0
    # Model name -> [calls, tokens].
    models: dict[str, list[int]] = Field(default_factory=dict)


class CallMeter:
    """The model clients add each call here. Threads that work for the same
    request share its count."""

    _current: ClassVar[ContextVar[CallCount | None]] = ContextVar(
        "evenbeam_calls", default=None
    )

    @classmethod
    def begin(cls) -> CallCount:
        count = CallCount()
        cls._current.set(count)
        return count

    @classmethod
    def add(
        cls,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        model: str = "",
    ) -> None:
        count = cls._current.get()
        if count is None:
            return
        tokens = (prompt_tokens or 0) + (completion_tokens or 0)
        count.calls += 1
        count.tokens += tokens
        if model:
            own = count.models.setdefault(model, [0, 0])
            own[0] += 1
            own[1] += tokens


class CallCountMiddleware:
    """Tells the caller in the answer how many model calls it cost."""

    CALLS: ClassVar[str] = "X-Evenbeam-Model-Calls"
    TOKENS: ClassVar[str] = "X-Evenbeam-Model-Tokens"
    # The same for each model, as JSON: {"llama3.2:3b": [calls, tokens]}.
    MODELS: ClassVar[str] = "X-Evenbeam-Models"

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        count = CallMeter.begin()

        async def send_with_count(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers[self.CALLS] = str(count.calls)
                headers[self.TOKENS] = str(count.tokens)
                # JSON without other letters than ASCII: a header has no others.
                headers[self.MODELS] = json.dumps(count.models)
            await send(message)

        await self._app(scope, receive, send_with_count)


class LangChainMeter:
    """The callback for the LangChain chat models. LangChain is a dependency
    of the labs that use it, not of this package."""

    @staticmethod
    def callbacks() -> list[Any]:
        try:
            from evenbeam_sdk.observability.langchain_calls import LangChainCalls
        except ImportError:
            return []
        return [LangChainCalls()]
