"""Keeps what a person typed out of the access log."""

import logging


class PathOnly(logging.Filter):
    """The log of uvicorn has the whole address of each request. What follows
    "?" can be a search text or a name, so only the path stays."""

    LOGGER = "uvicorn.access"
    # uvicorn logs: client, method, address, HTTP version, status.
    ADDRESS = 2

    @classmethod
    def install(cls) -> None:
        log = logging.getLogger(cls.LOGGER)
        if not any(isinstance(known, cls) for known in log.filters):
            log.addFilter(cls())

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple) and len(record.args) > self.ADDRESS:
            parts = list(record.args)
            parts[self.ADDRESS] = str(parts[self.ADDRESS]).split("?", 1)[0]
            record.args = tuple(parts)
        return True
