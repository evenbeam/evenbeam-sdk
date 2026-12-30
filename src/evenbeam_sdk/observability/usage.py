"""Counts the model calls that one request to a lab makes."""

from contextvars import ContextVar
from typing import Any, ClassVar

from pydantic import BaseModel
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send


class CallCount(BaseModel):
    calls: int = 0
    tokens: int = 0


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
    def add(cls, prompt_tokens: int | None, completion_tokens: int | None) -> None:
        count = cls._current.get()
        if count is not None:
            count.calls += 1
            count.tokens += (prompt_tokens or 0) + (completion_tokens or 0)


class CallCountMiddleware:
    """Tells the caller in the answer how many model calls it cost."""

    CALLS: ClassVar[str] = "X-Evenbeam-Model-Calls"
    TOKENS: ClassVar[str] = "X-Evenbeam-Model-Tokens"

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
