"""Adds the calls of LangChain chat models to the count of the request."""

from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from .usage import CallMeter


class LangChainCalls(BaseCallbackHandler):
    # Without a thread of its own the handler sees the count of the request.
    run_inline = True

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        for generations in response.generations:
            for generation in generations:
                message = getattr(generation, "message", None)
                usage = getattr(message, "usage_metadata", None) or {}
                CallMeter.add(usage.get("input_tokens"), usage.get("output_tokens"))
