"""Tells a person why a lab could not finish."""

import logging
from typing import ClassVar

logger = logging.getLogger(__name__)


class FailureText:
    """The text of an exception has addresses and class names of the server.
    The log gets them. The person gets one sentence that says what to do."""

    BY_STATUS: ClassVar[dict[int, str]] = {
        401: "the provider refused the key of this model",
        403: "the provider refused the key of this model",
        404: "the model does not exist. Choose another model",
        429: "the limit of the provider is used up. Try again later",
    }
    BY_NAME: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Timeout", "the model did not answer in time. Try a smaller model"),
        ("Connect", "the model service does not answer. Try again in a minute"),
        ("Chroma", "the document search does not answer. Try again in a minute"),
    )
    OTHER: ClassVar[str] = "the model could not finish the work. Try again"

    @classmethod
    def say(cls, error: BaseException) -> str:
        logger.error("the work of a lab failed", exc_info=error)
        cause: BaseException | None = error
        while cause is not None:
            if text := cls._known(cause):
                return text
            cause = cause.__cause__ or cause.__context__
        return cls.OTHER

    @classmethod
    def _known(cls, error: BaseException) -> str | None:
        response = getattr(error, "response", None)
        status = getattr(response, "status_code", None) or getattr(
            error, "status_code", None
        )
        if text := cls.BY_STATUS.get(status or 0):
            return text
        names = [kind.__name__ for kind in type(error).__mro__]
        for part, text in cls.BY_NAME:
            if any(part in name for name in names):
                return text
        return None
