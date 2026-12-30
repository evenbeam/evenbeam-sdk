"""Pass/fail scoring of one model answer against one expected output.

The scorer is chosen per suite, so the same code serves extraction,
classification and free-text QA datasets.
"""

import json
from typing import Any, ClassVar

import regex

from .answer_text import AnswerText
from .errors import ScorerError
from .scorer_models import ScorerConfig


class AnswerScorer:
    # A pattern can need years on a short text, for example (a+)+$.
    PATTERN_TIMEOUT_S: ClassVar[float] = 1.0
    NOT_BEFORE: ClassVar[frozenset[str]] = frozenset({"not", "never", "isn", "isnt"})
    NOT_AFTER: ClassVar[frozenset[str]] = frozenset({"degil", "değil"})

    def __init__(self, config: ScorerConfig) -> None:
        self.config = config

    def passes(self, answer: str, expected: str) -> bool:
        name = self.config.name
        if name == "regex":
            return self._regex(answer, expected)
        if not expected.strip():
            raise ScorerError("the expected output is empty")
        if name == "contains":
            return self._contains(answer, expected)
        if name == "exact":
            return AnswerText(answer).equals(AnswerText(expected))
        if name == "label_set":
            return self._label_set(answer, expected)
        return self._json_field(answer, expected)

    def _contains(self, answer: str, expected: str) -> bool:
        text, wanted = AnswerText(answer), AnswerText(expected)
        start = text.find(wanted, endings=True)
        if start < 0:
            return False
        end = start + len(wanted.words)
        if self.NOT_BEFORE & set(wanted.words) or self.NOT_AFTER & set(wanted.words):
            return True
        before, after = text.words[max(0, start - 1) : start], text.words[end : end + 1]
        # "not Ankara" and "Ankara değil" name the answer to refuse it.
        return not (self.NOT_BEFORE & set(before) or self.NOT_AFTER & set(after))

    def _label_set(self, answer: str, expected: str) -> bool:
        wanted = AnswerText(expected)
        labels = [AnswerText(label) for label in self.config.labels]
        if not any(label.equals(wanted) for label in labels):
            raise ScorerError(
                f"the expected output '{expected.strip()}' is not one of the labels:"
                f" {', '.join(self.config.labels)}"
            )
        found = self._labels_in(answer, labels)
        if len(found) > 1 and ":" in answer:
            # "No doubt: yes" gives its answer after the colon.
            found = self._labels_in(answer.rpartition(":")[2], labels)
        return len(found) == 1 and found[0].equals(wanted)

    @staticmethod
    def _labels_in(answer: str, labels: list[AnswerText]) -> list[AnswerText]:
        """The labels that the answer names. "no refund" is not also "refund"."""
        rest, found = AnswerText(answer), []
        for label in sorted(labels, key=lambda item: -len(item.words)):
            start = rest.find(label)
            if start >= 0:
                found.append(label)
            while start >= 0:
                rest.words[start : start + len(label.words)] = [""]
                start = rest.find(label)
        return found

    def _regex(self, answer: str, expected: str) -> bool:
        pattern = self.config.pattern or expected
        if not pattern.strip():
            raise ScorerError("the pattern is empty")
        try:
            found = regex.search(pattern, answer, timeout=self.PATTERN_TIMEOUT_S)
        except TimeoutError:
            raise ScorerError(
                f"the pattern '{pattern}' needs too much time. Make it simpler"
            ) from None
        except regex.error as error:
            raise ScorerError(
                f"the pattern '{pattern}' is not valid: {error}"
            ) from None
        return found is not None

    def _json_field(self, answer: str, expected: str) -> bool:
        value = self.first_json_object(answer)
        if value is None or self.config.field not in value:
            return False
        found = value[self.config.field]
        text = (
            found if isinstance(found, str) else json.dumps(found, ensure_ascii=False)
        )
        return AnswerText(text).equals(AnswerText(expected))

    @staticmethod
    def first_json_object(answer: str) -> dict[str, Any] | None:
        """The JSON object in the answer, also inside a code fence or prose."""
        start, end = answer.find("{"), answer.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            value = json.loads(answer[start : end + 1])
        except json.JSONDecodeError:
            return None
        return value if isinstance(value, dict) else None
