import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context

import httpx
import pytest

from evenbeam_sdk.observability.failures import FailureText
from evenbeam_sdk.observability.usage import CallCountMiddleware, CallMeter


class TestCallCount:
    async def app(self, scope, receive, send):
        """Two model calls, one of them in a thread."""
        CallMeter.add(10, 5, "small")
        with ThreadPoolExecutor(1) as pool:
            pool.submit(copy_context().run, CallMeter.add, 1, None, "ç:1").result()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    def test_the_answer_says_what_it_cost(self):
        asyncio.run(self.ask_twice())

    async def ask_twice(self):
        transport = httpx.ASGITransport(app=CallCountMiddleware(self.app))
        async with httpx.AsyncClient(transport=transport, base_url="http://lab") as c:
            for _ in range(2):  # the count of one request is not in the next
                answer = await c.get("/")
                assert answer.headers["X-Evenbeam-Model-Calls"] == "2"
                assert answer.headers["X-Evenbeam-Model-Tokens"] == "16"
                models = json.loads(answer.headers["X-Evenbeam-Models"])
                assert models == {"small": [1, 15], "ç:1": [1, 1]}

    def test_a_call_outside_a_request_counts_nothing(self):
        CallMeter.add(1, 1)


class TestLangChain:
    def test_the_name_that_the_caller_asked_for(self, monkeypatch):
        ollama = pytest.importorskip("langchain_ollama")
        from evenbeam_sdk.observability.langchain_calls import LangChainCalls

        def answer(request: httpx.Request) -> httpx.Response:
            line = {
                "model": "another-name",
                "message": {"role": "assistant", "content": "hi"},
                "done": True,
                "prompt_eval_count": 7,
                "eval_count": 2,
            }
            return httpx.Response(200, text=json.dumps(line) + "\n")

        model = ollama.ChatOllama(
            model="my-model",
            callbacks=[LangChainCalls()],
            client_kwargs={"transport": httpx.MockTransport(answer)},
        )
        count = CallMeter.begin()
        model.invoke("hello")
        assert count.models == {"my-model": [1, 9]}


class TestFailureText:
    @staticmethod
    def refused(status: int) -> httpx.HTTPStatusError:
        request = httpx.Request("POST", "http://gateway:4000/secret")
        response = httpx.Response(status, request=request)
        return httpx.HTTPStatusError("x", request=request, response=response)

    @pytest.mark.parametrize(
        ("error", "part"),
        [
            (httpx.ReadTimeout("x"), "in time"),
            (httpx.ConnectError("[Errno 111] ollama:11434"), "does not answer"),
            (ValueError("/app/src/lab.py line 3"), "could not finish"),
        ],
    )
    def test_one_sentence_without_addresses(self, error, part):
        assert part in FailureText.say(error)

    def test_reads_the_cause(self):
        try:
            raise RuntimeError("wrapped") from self.refused(429)
        except RuntimeError as error:
            assert "limit of the provider" in FailureText.say(error)
