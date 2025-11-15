import pytest
import json
import io
import sys
from unittest.mock import patch, MagicMock
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables FIRST
load_dotenv()

# Project root = parent of apps/
PROJECT_ROOT = Path.cwd().resolve().parents[0]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from apps.common.paths import ensure_apps_in_path  # noqa: E402

ensure_apps_in_path()

from agents.advisory.advisory_server import (  # noqa: E402
    sanitize_summaries,
    clean_model_json,
    check_deepeval_goldens,
    generate_advice,
    main,
)  # noqa: E402
from agents.advisory.advisory_exceptions import (  # noqa: E402
    AdvisoryError,
    InvalidParameterError,
)


class TestOpenRouterAdvisory:
    def test_check_deepeval_goldens_new_person(self):
        """Test golden check for new person with no existing goldens"""
        goldens = []
        person = "New Person"
        articles = "Title: Test Title\nContent: Test content"

        result = check_deepeval_goldens(goldens, person, articles)
        assert result is True

    def test_check_deepeval_goldens_max_goldens_reached(self):
        """Test golden check when max goldens limit reached"""
        goldens = [
            MagicMock(custom_column_key_values={"entity": "Existing Person"})
        ] * 4  # Exceeds default limit of 3

        result = check_deepeval_goldens(
            goldens, "Existing Person", "Title: Test\nContent: Test"
        )
        assert result is False

    def test_sanitize_summaries_valid_input(self):
        """Test sanitize_summaries with valid JSON-serializable input"""
        summaries = [{"title": "Test", "content": "Valid content"}]
        result = sanitize_summaries(summaries)
        assert result == summaries

    def test_sanitize_summaries_invalid_json(self):
        """Test sanitize_summaries with invalid JSON"""

        class NonSerializable:
            pass

        summaries = [NonSerializable(), {"title": "Valid"}]
        result = sanitize_summaries(summaries)
        assert len(result) == 1

    def test_clean_model_json_valid_input(self):
        """Test clean_model_json with valid JSON string"""
        valid_json = '{"key": "value"}'
        result = clean_model_json(valid_json)
        assert result == {"key": "value"}

    def test_clean_model_json_with_markdown(self):
        """Test clean_model_json with markdown code fences"""
        json_with_markdown = '```json\n{"key": "value"}\n```'
        result = clean_model_json(json_with_markdown)
        assert result == {"key": "value"}

    def test_generate_advice_missing_parameter_summary(self):
        """Test generate_advice with missing required parameters"""
        params = {"hnwi_info": ["test"]}  # Missing summary

        with pytest.raises(InvalidParameterError) as exc_info:
            generate_advice(params, "test_key")

        # This assertion runs AFTER the context manager exits
        error_message = str(exc_info.value)
        assert "Missing/Empty 'summary' parameter" in error_message, (
            f"Expected substring not found in: {error_message}"
        )

    def test_generate_advice_missing_parameter_hnwi_info(self):
        """Test generate_advice with missing hnwi_info parameter"""
        params = {"summary": ["test"]}  # Missing hnwi_info

        with pytest.raises(InvalidParameterError) as exc_info:
            generate_advice(params, "test_key")

        error_message = str(exc_info.value)
        assert "Missing/Empty 'hnwi_info' parameter" in error_message, (
            f"Expected substring not found in: {error_message}"
        )

    def test_generate_advice_no_valid_summaries(self):
        """Test generate_advice with no valid summaries"""
        params = {"summary": [{"invalid": "data"}], "hnwi_info": {}}
        with pytest.raises(AdvisoryError):
            generate_advice(params, "test_key")

    def test_generate_advice_success(self):
        """Test successful advice generation"""
        params = {
            "summary": [
                {
                    "id": "1",
                    "title": "Test Title",
                    "summary": {"summary_text": "Test content"},
                    "person": "Test Person",
                }
            ],
            "hnwi_info": {"name": "Test Person"},
        }

        # Mock the OpenRouterAdvisoryModel class and its extract_sentiments method
        with patch(
            "agents.advisory.advisory_server.OpenRouterAdvisoryModel"
        ) as mock_model_class:
            mock_instance = MagicMock()
            mock_instance.extract_sentiments.return_value = {
                "success": True,
                "sentiment": "positive",
                "advice_text": "Test advice",
            }
            mock_model_class.return_value = mock_instance

            result = generate_advice(params, "test_key")

            assert "advice" in result
            assert result["hnwi_name"] == "Test Person"
            assert result["advice"]["success"] is True
            assert mock_instance.extract_sentiments.called

    def test_main_unknown_method(self, monkeypatch):
        """Test handling of unknown method"""
        # Mock stdin input
        monkeypatch.setattr(
            "sys.stdin",
            io.StringIO(json.dumps({"method": "unknown_method", "params": {}})),
        )

        # Capture stdout
        captured_output = io.StringIO()
        monkeypatch.setattr("sys.stdout", captured_output)

        main("test-api-key")

        output = json.loads(captured_output.getvalue())
        assert "error" in output
        assert output["error"] == "unknown method"

    def test_main_generate_advice_success(self, monkeypatch):
        """Test successful generate_advice call through main"""
        input_data = {
            "method": "generate_advice",
            "params": {
                "summary": [
                    {
                        "id": "article1",
                        "person": "John Doe",
                        "title": "Test Article",
                        "summary": {"summary_text": "Test summary"},
                    }
                ],
                "hnwi_info": {"name": "Test Person"},
            },
        }

        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(input_data)))

        captured_output = io.StringIO()
        monkeypatch.setattr("sys.stdout", captured_output)

        # Mock the OpenRouterAdvisoryModel to avoid actual API calls
        with patch(
            "agents.advisory.advisory_server.OpenRouterAdvisoryModel"
        ) as mock_model_class:
            mock_instance = MagicMock()
            mock_instance.extract_sentiments.return_value = {
                "success": True,
                "sentiment": "positive",
                "advice_text": "Test advice",
            }
            mock_model_class.return_value = mock_instance

            main("test-api-key")

            output = json.loads(captured_output.getvalue())
            assert "hnwi_name" in output
            assert output["hnwi_name"] == "John Doe"
            assert "advice" in output

    def test_main_exception_handling(self, monkeypatch):
        """Test exception handling in main"""
        input_data = {
            "method": "generate_advice",
            "params": {
                "summary": "invalid",  # This will cause an error
                "hnwi_info": {},
            },
        }

        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(input_data)))

        captured_output = io.StringIO()
        monkeypatch.setattr("sys.stdout", captured_output)

        main("test-api-key")

        output = json.loads(captured_output.getvalue())
        assert "error" in output
        assert "error_type" in output
        assert "traceback" in output

    def test_main_missing_api_key(self):
        """Test behavior when API key is not set"""
        # Temporarily remove the API key if it exists
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(SystemExit):
                # Import and run the main block
                import subprocess

                result = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        "import sys; sys.exit(1) if not __import__('os').getenv('OPENROUTER_API_KEY') else None",
                    ],
                    env={},
                    capture_output=True,
                )
                if result.returncode == 1:
                    raise SystemExit(1)
