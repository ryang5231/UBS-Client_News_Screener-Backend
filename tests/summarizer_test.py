import json
import yaml
from pathlib import Path
import sys
from unittest.mock import patch, MagicMock
from datetime import datetime, timezone
from dotenv import load_dotenv

# Load environment variables FIRST
load_dotenv()

# Project root = parent of apps/
PROJECT_ROOT = Path.cwd().resolve().parents[0]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from apps.common.paths import ensure_apps_in_path  # noqa: E402

ensure_apps_in_path()

from agents.summarizer.summarizer_server import (  # noqa: E402
    extract_json_from_text,
    summarize_article,
    clean_summary_text,
    is_valid_summary,
    summarize,
)


# -------------------------
# extract_json_from_text
# -------------------------
def test_extract_json_from_text_valid():
    text = '{"a": 1, "b": 2}'
    assert extract_json_from_text(text) == text


def test_extract_json_from_text_with_fence():
    text = '```json\n{"a": 1}\n```'
    result = extract_json_from_text(text)
    assert json.loads(result) == {"a": 1}


def test_extract_json_from_text_with_escape():
    text = '{\\"a\\": 1}'
    result = extract_json_from_text(text)
    assert json.loads(result) == {"a": 1}


def test_extract_json_from_text_invalid():
    text = "this is not json"
    assert extract_json_from_text(text) is None


# -------------------------
# summarize_article
# -------------------------
@patch("agents.summarizer.summarizer_server.requests.post")
@patch("agents.summarizer.summarizer_server.get_config_path")
def test_summarize_article_success(mock_get_config_path, mock_post, tmp_path):
    # Mock config file path and content
    yaml_content = {"tools": {"summarizer": {"model": "test-model"}}}
    prompt_content = {"summarizer_sys_prompt": "Summarize {title}: {article_text}"}
    mock_get_config_path.side_effect = lambda name: str(tmp_path / name)
    (tmp_path / "orchestrator.yaml").write_text(json.dumps(yaml_content))
    (tmp_path / "prompts.yaml").write_text(json.dumps(prompt_content))

    mock_response = MagicMock()
    mock_response.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "summary_text": "Summary here",
                            "model_type": "test-model",
                            "is_relevant": True,
                            "created_at": datetime.now(timezone.utc).isoformat(),
                            "business_area": "Finance",
                            "content_type": "fact",
                            "sentiment": {"overall": "neutral", "confidence": 0.9},
                            "key_entities": [
                                {
                                    "name": "Company A",
                                    "type": "organization",
                                    "relevance": 0.8,
                                    "sentiment": "neutral",
                                    "mentions": 2,
                                }
                            ],
                            "topics": ["earnings"],
                            "financial_impact": {
                                "has_impact": True,
                                "affected_companies": ["Company A"],
                                "impact_type": "positive",
                            },
                        }
                    )
                }
            }
        ]
    }
    mock_response.raise_for_status = lambda: None
    mock_post.return_value = mock_response

    with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"}):
        result = summarize_article("Some article", "Title")
        assert "summary" in result
        summary = result["summary"]
        assert summary["summary_text"].startswith("Summary")
        assert summary["financial_impact"]["has_impact"] is True


@patch(
    "agents.summarizer.summarizer_server.requests.post",
    side_effect=Exception("Network fail"),
)
@patch("agents.summarizer.summarizer_server.get_config_path")
def test_summarize_article_network_error(mock_get_config_path, mock_post, tmp_path):
    # Create fake config file to prevent decoding YAML from disk
    orchestrator_yaml = tmp_path / "orchestrator.yaml"
    orchestrator_yaml.write_text(
        yaml.dump({"tools": {"summarizer": {"model": "mock-model"}}}), encoding="utf-8"
    )

    prompts_yaml = tmp_path / "prompts.yaml"
    prompts_yaml.write_text(
        yaml.dump({"summarizer_sys_prompt": "Summarize {title}: {article_text}"}),
        encoding="utf-8",
    )

    def fake_get_config_path(name):
        return str(tmp_path / name)

    mock_get_config_path.side_effect = fake_get_config_path

    # Now the env var and request are both patched
    with patch.dict("os.environ", {"OPENROUTER_API_KEY": "key"}):
        result = summarize_article("text", "title")
        assert "[Error generating summary" in result["summary"]["summary_text"]


# -------------------------
# clean_summary_text
# -------------------------
def test_clean_summary_text_plain():
    summary_wrapper = {"summary": {"summary_text": "Simple summary"}}
    assert clean_summary_text(summary_wrapper) == "Simple summary"


def test_clean_summary_text_double_encoded():
    inner_json = json.dumps({"summary_text": "Decoded summary"})
    summary_wrapper = {"summary": {"summary_text": inner_json}}
    assert clean_summary_text(summary_wrapper) == "Decoded summary"


def test_clean_summary_text_empty_fields():
    summary_wrapper = {"summary": {"summary_text": ""}}
    text = clean_summary_text(summary_wrapper)
    assert "Article about" in text


# -------------------------
# is_valid_summary
# -------------------------
def test_is_valid_summary_complete():
    valid_summary = {
        "summary": {
            "summary_text": "Full valid summary",
            "model_type": "m",
            "is_relevant": True,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "business_area": "Finance",
            "content_type": "fact",
            "sentiment": {"overall": "neutral", "confidence": 0.9},
            "key_entities": [
                {
                    "name": "A",
                    "type": "org",
                    "relevance": 0.5,
                    "sentiment": "neutral",
                    "mentions": 1,
                }
            ],
            "topics": ["topic1"],
            "financial_impact": {"has_impact": False},
        }
    }
    assert is_valid_summary(valid_summary) is True


def test_is_valid_summary_incomplete():
    invalid_summary = {"summary": {"summary_text": "short"}}
    assert is_valid_summary(invalid_summary) is False


def test_is_valid_summary_error_text():
    summary = {"summary": {"summary_text": "Error generating summary"}}
    assert is_valid_summary(summary) is False


# -------------------------
# summarize (batch processor)
# -------------------------
@patch("agents.summarizer.summarizer_server.summarize_article")
def test_summarize_batch(mock_sum_article):
    mock_sum_article.return_value = {
        "summary": {
            "summary_text": "summary text",
            "model_type": "m",
            "is_relevant": True,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "business_area": "Finance",
            "content_type": "fact",
            "sentiment": {"overall": "neutral", "confidence": 0.9},
            "key_entities": [
                {
                    "name": "A",
                    "type": "org",
                    "relevance": 0.5,
                    "sentiment": "neutral",
                    "mentions": 1,
                }
            ],
            "topics": ["topic1"],
            "financial_impact": {"has_impact": False},
        }
    }

    params = {"docs": [{"title": "Article 1", "content": "Text"}]}
    result = summarize(params)
    assert "result" in result
    assert len(result["result"]) == 1
    assert "summary" in result["result"][0]


def test_summarize_existing_summary():
    doc = {
        "title": "T",
        "content": "C",
        "summary": {"summary_text": "Existing summary", "is_relevant": True},
    }
    result = summarize({"docs": [doc]})
    assert result["result"][0]["summary"]["summary_text"] == "Existing summary"
