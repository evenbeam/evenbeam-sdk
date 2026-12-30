"""Errors of the answer scorers."""


class ScorerError(ValueError):
    """The scorer cannot say good or bad: its settings or the expected
    output do not work. It is not a wrong answer of the model."""
