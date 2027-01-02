"""Real MLflow runs in a folder."""

import mlflow
import pytest

from evenbeam_sdk.config.settings import settings
from evenbeam_sdk.logging.mlflow_logger import MLflowLogger


class TestMLflowLogger:
    @pytest.fixture
    def logged(self, tmp_path):
        logger = MLflowLogger(f"file://{tmp_path}/runs", "x")

        def log() -> tuple[mlflow.entities.Run, list[str]]:
            run_id = logger.start_trace("r").info.run_id
            logger.log_llm_call("m", "My name is Elif.", "Hello Elif", {"top_k": 2})
            logger.end_trace()
            client = mlflow.MlflowClient()
            files = [item.path for item in client.list_artifacts(run_id)]
            return client.get_run(run_id), files

        yield log
        mlflow.set_tracking_uri("")

    def test_sizes_and_no_text(self, logged):
        run, files = logged()
        assert run.data.params == {"model_name": "m", "top_k": "2"}
        assert run.data.metrics["prompt_chars"] == 16
        assert "latency_seconds" in run.data.metrics
        assert files == []

    def test_text_when_the_owner_turns_it_on(self, logged, monkeypatch):
        monkeypatch.setattr(settings, "MLFLOW_LOG_TEXT", True)
        _, files = logged()
        assert files == ["prompt.txt", "response.txt"]
