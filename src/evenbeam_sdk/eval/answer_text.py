"""Answer text as comparable words."""

import re
import unicodedata
from typing import ClassVar


class AnswerText:
    """The words, numbers and signs of a text, without case and punctuation.

    - Turkish and English case: ``İADE`` = ``iade`` and ``HAYIR`` = ``hayır``.
      All i letters become one, so no language setting is necessary.
    - Numbers by value: ``5.0`` = ``5`` and ``1.250`` = ``1,250`` = ``1250``.
      One separator with three digits after it groups thousands.
    - Signs with a meaning stay: ``C++`` is not ``C``, and ``-5`` is not ``5``.
    """

    TOKEN: ClassVar[re.Pattern[str]] = re.compile(
        r"(?<![\w.,])-?\d+(?:[.,:/]\d+)*|\w+|[^\w\s]"
    )
    PUNCTUATION: ClassVar[frozenset[str]] = frozenset(".,;:!?'\"()[]{}*_`’‘“”…-")
    GROUPED: ClassVar[re.Pattern[str]] = re.compile(
        r"-?[1-9]\d{0,2}([.,])\d{3}(\1\d{3})*"
    )
    SAME: ClassVar[dict[int, str]] = str.maketrans({"İ": "i", "I": "i", "ı": "i"})

    def __init__(self, text: str) -> None:
        folded = unicodedata.normalize("NFKC", text).translate(self.SAME).casefold()
        self.words = [
            self._number(token) if token.lstrip("-")[:1].isdigit() else token
            for token in self.TOKEN.findall(folded)
            if token not in self.PUNCTUATION
        ]

    def equals(self, other: "AnswerText") -> bool:
        return self.words == other.words

    def find(self, part: "AnswerText", endings: bool = False) -> int:
        """Where ``part`` starts as whole words; -1 when it does not occur.
        ``endings``: the last word may go on (``gün`` in ``günde``)."""
        size = len(part.words)
        if size == 0:
            return -1
        for start in range(len(self.words) - size + 1):
            *head, last = self.words[start : start + size]
            if head == part.words[:-1] and self._same(last, part.words[-1], endings):
                return start
        return -1

    @staticmethod
    def _same(word: str, wanted: str, endings: bool) -> bool:
        if word == wanted:
            return True
        return (
            endings and len(wanted) > 2 and wanted.isalpha() and word.startswith(wanted)
        )

    @classmethod
    def _number(cls, token: str) -> str:
        if ":" in token or "/" in token:
            return token  # a time or a date
        if cls.GROUPED.fullmatch(token):
            return re.sub(r"[.,]", "", token)
        signs = [sign for sign in token if sign in ".,"]
        if len(signs) > 1 and signs[-1] in signs[:-1]:
            return token  # a version or an address, like 10.0.2
        if signs:
            whole, _, rest = token.rpartition(signs[-1])
            rest = rest.rstrip("0")
            whole = re.sub(r"[.,]", "", whole)
            token = f"{whole}.{rest}" if rest else whole
        # A code keeps its zeros: 007 is not 7.
        return "0" if token == "-0" else token
