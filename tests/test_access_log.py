"""The access log has the path of a request and not its query."""

import logging

from fastapi import FastAPI

from evenbeam_sdk.observability.access_log import PathOnly
from evenbeam_sdk.observability.instrumentation import instrument_app


class TestAccessLog:
    def test_the_query_is_not_in_the_log(self, caplog):
        instrument_app(FastAPI())
        instrument_app(FastAPI())
        log = logging.getLogger(PathOnly.LOGGER)
        assert sum(isinstance(known, PathOnly) for known in log.filters) == 1
        with caplog.at_level(logging.INFO, logger=PathOnly.LOGGER):
            log.info(
                '%s - "%s %s HTTP/%s" %d',
                "10.0.0.1:5",
                "GET",
                "/api/v1/users?search=Ayse",
                "1.1",
                200,
            )
        assert '"GET /api/v1/users HTTP/1.1" 200' in caplog.text
        assert "Ayse" not in caplog.text
