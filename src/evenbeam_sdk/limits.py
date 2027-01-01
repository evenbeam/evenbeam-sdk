"""The largest requests that a lab takes. A larger one gets a 422.

The numbers are those of studio-core (an upload of 10 MB, a dataset of
20,000 rows, a prompt of 20,000 characters), so what it accepts also passes
in the lab.
"""

from typing import Annotated, ClassVar

from pydantic import Field, StringConstraints

Name = Annotated[str, StringConstraints(max_length=300)]
Line = Annotated[str, StringConstraints(max_length=2_000)]
PromptText = Annotated[str, StringConstraints(max_length=50_000)]
# One message, question, answer or piece of code.
Text = Annotated[str, StringConstraints(max_length=200_000)]
DocumentText = Annotated[str, StringConstraints(max_length=10_000_000)]
Models = Annotated[list[Name], Field(min_length=1, max_length=20)]


class WorkLimit:
    """How much one request may start: each answer is a model call."""

    ANSWERS: ClassVar[int] = 50_000

    @classmethod
    def check(cls, *sizes: int) -> None:
        """Raises ValueError, which pydantic turns into a 422."""
        answers = 1
        for size in sizes:
            answers *= size
        if answers > cls.ANSWERS:
            raise ValueError(
                f"this request asks for {answers:,} answers; "
                f"the most is {cls.ANSWERS:,}. Make the lists shorter."
            )
