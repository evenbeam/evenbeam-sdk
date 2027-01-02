import re
import time
from typing import ClassVar

from evenbeam_sdk.client.ollama_client import OllamaClient
from evenbeam_sdk.config.settings import settings
from evenbeam_sdk.untrusted import UntrustedText

from .models import JudgeUsage


class LLMEvaluator:
    """
    LLM-as-a-Judge evaluator to compute RAG and Prompt metrics locally.
    Measures Faithfulness and Relevance using the shared OllamaClient.
    """

    # The same answer gets the same score each time.
    OPTIONS: ClassVar[dict[str, float]] = {"temperature": 0.0}

    def __init__(self, client: OllamaClient, judge_model: str | None = None):
        self.client = client
        # Fallback to global model setting if specialized judge model is omitted
        self.judge_model = judge_model or settings.OLLAMA_DEFAULT_MODEL
        self.usage = JudgeUsage(model=self.judge_model)

    def reset_usage(self) -> JudgeUsage:
        """Returns the usage so far and starts a new count."""
        usage, self.usage = self.usage, JudgeUsage(model=self.judge_model)
        return usage

    def _judge(self, prompt: str) -> str:
        started = time.perf_counter()
        text = self.client.generate(
            prompt=prompt, model=self.judge_model, options=self.OPTIONS
        )
        self.usage.calls += 1
        self.usage.latencies_s.append(time.perf_counter() - started)
        tokens = getattr(self.client, "last_usage", None)
        if tokens is not None:
            self.usage.prompt_tokens += tokens.prompt_tokens or 0
            self.usage.completion_tokens += tokens.completion_tokens or 0
        return text

    @staticmethod
    def _prompt(task: str, best: str, worst: str, **texts: str) -> str:
        blocks = "\n\n".join(
            UntrustedText.block(label, text) for label, text in texts.items()
        )
        return (
            f"You are an expert MLOps auditor. {task}\n{UntrustedText.RULE}\n\n"
            f"{blocks}\n\n"
            f"The score is from 0.0 to 1.0. 1.0: {best}. 0.0: {worst}.\n"
            "Respond STRICTLY in this JSON format, without any other sentence:\n"
            '{"reasoning": "a brief explanation", "score": 0.0 to 1.0}'
        )

    def _parse_score(self, response_text: str) -> float:
        """Extracts a numeric score between 0.0 and 1.0 from the judge's text output."""
        try:
            scores = re.findall(r'"score"\s*:\s*([0-1](?:\.\d+)?)', response_text)
            if scores:
                # The last one: the judge can quote a score of the answer.
                return float(scores[-1])
            numbers = re.findall(r"0\.\d+|1\.0|0", response_text)
            if numbers:
                return min(max(float(numbers[0]), 0.0), 1.0)
            return 0.0
        # Judge output is unstructured text; any parse failure should degrade to
        # 0.0, not crash the caller.
        except Exception:  # noqa: BLE001
            return 0.0

    def evaluate_faithfulness(self, context: str, response: str) -> float:
        """Evaluates if the response is grounded strictly within the provided context."""
        prompt = self._prompt(
            "Evaluate if the answer is fully grounded in the context. Look for "
            "contradictions and invented facts.",
            best="the context supports every statement of the answer",
            worst="the answer contradicts the context or invents facts",
            context=context,
            answer=response,
        )
        judge_response = self._judge(prompt)
        return self._parse_score(judge_response)

    def evaluate_relevance(self, query: str, response: str) -> float:
        """Evaluates if the response directly addresses the user's query."""
        prompt = self._prompt(
            "Evaluate if the answer directly and effectively addresses the query.",
            best="the answer fully addresses the query",
            worst="the answer does not address the query",
            query=query,
            answer=response,
        )
        judge_response = self._judge(prompt)
        return self._parse_score(judge_response)
