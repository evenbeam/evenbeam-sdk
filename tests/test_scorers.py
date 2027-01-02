import pytest
from pydantic import ValidationError

from evenbeam_sdk.eval.errors import ScorerError
from evenbeam_sdk.eval.scorer_models import ScorerConfig
from evenbeam_sdk.eval.scorers import AnswerScorer


class TestAnswerScorer:
    @pytest.mark.parametrize(
        ("config", "answer", "expected", "passes"),
        [
            ({"name": "contains"}, "The answer is Paris.", "paris", True),
            ({"name": "contains"}, "Lyon", "Paris", False),
            ({"name": "exact"}, "  Paris \n", "paris", True),
            ({"name": "exact"}, "Paris, France", "Paris", False),
            (
                {"name": "label_set", "labels": ["refund", "no_refund"]},
                "refund",
                "refund",
                True,
            ),
            (
                {"name": "label_set", "labels": ["refund", "no_refund"]},
                "refund or no_refund",
                "refund",
                False,
            ),
            # "refund" inside "no_refund" is not a whole word.
            (
                {"name": "label_set", "labels": ["refund", "no_refund"]},
                "no_refund",
                "refund",
                False,
            ),
            ({"name": "regex", "pattern": r"^\d{4}-\d{2}$"}, "2026-12", "", True),
            ({"name": "regex"}, "order 42 shipped", r"\b42\b", True),
            (
                {"name": "json_field", "field": "label"},
                '```json\n{"label": "Refund"}\n```',
                "refund",
                True,
            ),
            ({"name": "json_field", "field": "label"}, '{"other": 1}', "refund", False),
            ({"name": "json_field", "field": "label"}, "not json", "refund", False),
        ],
    )
    def test_scorers(self, config, answer, expected, passes):
        assert AnswerScorer(ScorerConfig(**config)).passes(answer, expected) is passes

    @pytest.mark.parametrize(
        ("answer", "expected", "passes"),
        [
            # A part of a number or of a word is not the answer.
            ("It opens at 18:00", "8:00", False),
            ("It opens at 8:00.", "8:00", True),
            # The answer names the word to refuse it.
            ("Ankara değil", "Ankara", False),
            ("It is not Ankara", "Ankara", False),
            ("Ankara", "Ankara", True),
            # Turkish letters and endings.
            ("İADE edilir", "iade", True),
            ("14 günde gelir", "14 gün", True),
            # Numbers by value, codes as they are.
            ("The price is 1.250 TL", "1,250", True),
            ("5.0", "5", True),
            ("-5", "5", False),
            ("agent 007", "7", False),
            ("I like C", "C++", False),
        ],
    )
    def test_contains_reads_words_and_numbers(self, answer, expected, passes):
        assert AnswerScorer(ScorerConfig(name="contains")).passes(answer, expected) is (
            passes
        )

    def test_a_label_after_a_colon(self):
        scorer = AnswerScorer(ScorerConfig(name="label_set", labels=["yes", "no"]))
        assert scorer.passes("No doubt: yes", "yes")
        assert not scorer.passes("yes and no", "yes")

    @pytest.mark.parametrize(
        ("config", "expected"),
        [
            ({"name": "contains"}, " "),
            ({"name": "regex"}, "("),
            ({"name": "regex"}, ""),
            ({"name": "label_set", "labels": ["yes", "no"]}, "maybe"),
        ],
    )
    def test_a_broken_question_is_not_a_wrong_answer(self, config, expected):
        with pytest.raises(ScorerError):
            AnswerScorer(ScorerConfig(**config)).passes("yes", expected)

    def test_a_pattern_without_an_end_stops(self, monkeypatch):
        monkeypatch.setattr(AnswerScorer, "PATTERN_TIMEOUT_S", 0.05)
        scorer = AnswerScorer(ScorerConfig(name="regex", pattern="(a|aa)+$"))
        with pytest.raises(ScorerError, match="too much time"):
            scorer.passes("a" * 60 + "b", "x")

    @pytest.mark.parametrize(
        "config",
        [
            {"name": "label_set"},
            {"name": "json_field"},
            {"name": "regex", "pattern": "("},
        ],
    )
    def test_config_rejects_missing_options(self, config):
        with pytest.raises(ValidationError):
            ScorerConfig(**config)
