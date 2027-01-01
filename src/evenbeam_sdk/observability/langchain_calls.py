"""Adds the calls of LangChain chat models to the count of the request."""

from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from .usage import CallMeter


class LangChainCalls(BaseCallbackHandler):
    # Without a thread of its own the handler sees the count of the request.
    run_inline = True

    def __init__(self) -> None:
        # The name that the caller asked for. An answer has the name of the
        # provider, which can be another one.
        self._models: dict[UUID, str] = {}

    def on_chat_model_start(
        self, serialized: Any, messages: Any, *, run_id: UUID, **kwargs: Any
    ) -> None:
        told = kwargs.get("metadata") or {}
        self._models[run_id] = str(told.get("ls_model_name") or "")

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **_: Any) -> None:
        self._models.pop(run_id, None)

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        model = self._models.pop(run_id, "")
        for generations in response.generations:
            for generation in generations:
                message = getattr(generation, "message", None)
                usage = getattr(message, "usage_metadata", None) or {}
                CallMeter.add(
                    usage.get("input_tokens"), usage.get("output_tokens"), model
                )
