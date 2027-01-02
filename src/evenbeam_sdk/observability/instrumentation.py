from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator

from .access_log import PathOnly
from .usage import CallCountMiddleware


def instrument_app(app: FastAPI) -> Instrumentator:
    """
    Attach standard HTTP metrics (request count, latency, in-progress
    requests) to a FastAPI app and expose them at /metrics. Each answer says
    in its headers how many model calls and tokens it cost. The access log
    has no queries.

    Usage:
        from evenbeam_sdk.observability.instrumentation import instrument_app

        app = FastAPI()
        instrument_app(app)
    """
    PathOnly.install()
    app.add_middleware(CallCountMiddleware)
    instrumentator = Instrumentator()
    instrumentator.instrument(app).expose(app)
    return instrumentator
