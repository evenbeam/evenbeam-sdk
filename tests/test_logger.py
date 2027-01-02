from unittest.mock import MagicMock, patch

import pytest

from evenbeam_sdk.logging.mlflow_logger import MLflowLogger


@pytest.fixture
def mlflow_logger():
    """Fixture to initialize MLflowLogger with custom test configurations."""
    with patch("mlflow.set_tracking_uri"), patch("mlflow.set_experiment"):
        logger = MLflowLogger(
            tracking_uri="http://localhost:5000", experiment_name="test_experiment"
        )
        return logger


def test_logger_initialization(mlflow_logger):
    """Test if the logger properties are correctly mapped on init."""
    assert mlflow_logger.tracking_uri == "http://localhost:5000"
    assert mlflow_logger.experiment_name == "test_experiment"
    assert mlflow_logger.active_run is None
    assert mlflow_logger.start_time is None


@patch("mlflow.start_run")
def test_start_trace(mock_start_run, mlflow_logger):
    """Test if a trace/run session starts correctly and initializes the timer."""
    mock_run = MagicMock()
    mock_start_run.return_value = mock_run

    run = mlflow_logger.start_trace(run_name="unit_test_run")

    assert run is not None
    assert mlflow_logger.active_run == mock_run
    assert mlflow_logger.start_time is not None
    mock_start_run.assert_called_once_with(run_name="unit_test_run")


@patch("mlflow.end_run")
def test_end_trace(mock_end_run, mlflow_logger):
    """Test if active traces are terminated and states reset cleanly."""
    mlflow_logger.active_run = MagicMock()
    mlflow_logger.start_time = 12345.6

    mlflow_logger.end_trace()

    assert mlflow_logger.active_run is None
    assert mlflow_logger.start_time is None
    mock_end_run.assert_called_once()
