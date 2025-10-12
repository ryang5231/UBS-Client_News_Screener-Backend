import certifi
from common.paths import get_config_path
from datetime import datetime, timezone
from dotenv import load_dotenv
import json
import logging
import os
import re
import requests
import ssl
import sys
import traceback
import time
from typing import Any, Dict
import uuid
import yaml

certifi.where()
ssl_context = ssl.create_default_context(cafile=certifi.where())

# Load environment variables
load_dotenv()


class AdvisoryError(Exception):
    """Base exception for advisory operations"""

    pass


class InvalidParameterError(AdvisoryError):
    """Raised when parameters are invalid or missing"""

    pass


class InvalidArticleFormatError(AdvisoryError):
    """Raised when article format is invalid"""

    pass


def clean_model_json(raw_output: str) -> dict:
    """
    Clean and parse JSON output from LLM models.
    Handles common formatting issues like markdown fences, trailing tokens, etc.

    Args:
        raw_output: Raw string output from the model

    Returns:
        Parsed JSON as a dictionary

    Raises:
        json.JSONDecodeError: If the cleaned string is still not valid JSON
    """
    s = raw_output.strip()

    # Remove markdown code fences (```json, ```, etc.)
    s = re.sub(r"^```(?:json)?\s*\n?", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\n?```\s*$", "", s)

    # Remove trailing special tokens (common in various models)
    # This pattern catches tokens like <|begin_of_sentence|>, <\uff5c...>, etc.
    s = re.sub(r"<[^>]*>$", "", s)
    s = re.sub(r"<\\[^>]*>$", "", s)

    # Remove any leading/trailing whitespace again after cleaning
    s = s.strip()

    # Find the last closing brace - this helps handle cases where
    # there's extra text after the JSON
    last_brace = s.rfind("}")
    if last_brace != -1 and last_brace < len(s) - 1:
        # There's content after the last brace, truncate it
        s = s[: last_brace + 1]

    # Find the first opening brace - handles cases with text before JSON
    first_brace = s.find("{")
    if first_brace > 0:
        s = s[first_brace:]

    # Final cleanup of any remaining whitespace
    s = s.strip()

    # Attempt to parse
    try:
        return json.loads(s)
    except json.JSONDecodeError as e:
        # If it still fails, try to identify the issue
        # Look for common problems like trailing commas
        s = re.sub(r",(\s*[}\]])", r"\1", s)  # Remove trailing commas

        # Try parsing again
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            # Re-raise the original error with the cleaned string for debugging
            raise json.JSONDecodeError(
                f"Failed to parse JSON even after cleaning. Original error: {str(e)}",
                s,
                e.pos,
            )


# -------------------------
# OpenRouter advisor
# -------------------------
class OpenRouterAdvisoryModel:
    def __init__(self, api_key: str, model: str = "deepseek/deepseek-chat-v3.1:free"):
        self.api_key = api_key
        self.model = model
        self.base_url = "https://openrouter.ai/api/v1/chat/completions"
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        self.logger = logging.getLogger("LoggerMCP")

    def extract_sentiments(self, articles: str, person: str, hnwi_info: dict) -> Dict:
        with open(get_config_path("prompts.yaml")) as f:
            prompts = yaml.safe_load(f)
            prompt_template = prompts["advisory_sys_prompt"]
            prompt = prompt_template.format(
                person=person, text=articles, hnwi_info=hnwi_info
            )

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
            "top_p": 0.9,
            "max_tokens": 8192,
        }

        try:
            resp = requests.post(
                self.base_url,
                headers=self.headers,
                json=payload,
                timeout=60,
                verify=True,
            )
            if resp.status_code != 200:
                return {
                    "model_type": self.model,
                    "success": False,
                    "error": f"HTTP {resp.status_code}: {resp.text}",
                }

            data = resp.json()
            content = data["choices"][0]["message"]["content"].strip()

            try:
                # result_json = json.loads(cleaned)
                result_json = clean_model_json(content)
            except json.JSONDecodeError:
                # logger.error(f"[Advi. MCP] Invalid JSON returned: {content}")
                return {
                    "model_type": self.model,
                    "success": False,
                    "error": "Invalid JSON from model",
                    "raw_output": content,
                }

            return {
                **result_json,
                "model_type": self.model,
                "success": True,
            }

        except requests.Timeout:
            # logger.error("[Advi. MCP] OpenRouter API request timed out")
            return {"model_type": self.model, "success": False, "error": "Timeout"}
        except Exception as e:
            # logger.error("[Advi. MCP] OpenRouter summarization failed: %s", e, exc_info=True)
            return {"model_type": self.model, "success": False, "error": str(e)}


def generate_advice(
    params: dict,
    openrouter_api_key: str,
) -> Dict:
    """Generate advice from news articles about a person."""
    results = None
    # logger.debug("[Advi. MCP] Processing articles...")
    expected_params = ["summary", "hnwi_info"]
    for param in expected_params:
        if not params.get(param):
            # logger.error("[Advi. MCP] Invalid parameter format: %s", params)
            raise InvalidParameterError(
                f"Missing/Empty '{param}' parameter in request. "
                "Expected format: {'summary': [...], 'hnwi_info': [...]}"
            )

    news_articles = params.get("summary")

    # Tell mypy that news_articles is a list of dicts
    if not isinstance(news_articles, list):
        raise InvalidArticleFormatError(
            f"Expected 'summary' to be a list, got {type(news_articles).__name__}"
        )

    hnwi_name = (
        news_articles[0].get("person", "Unknown") if news_articles else "Unknown"
    )

    combined_text = "\n\n".join(
        [
            f"Title: {a.get('title', 'Untitled')}\nContent: {a.get('content')}"
            if a.get("content")
            else f"Title: {a.get('title', 'Untitled')}\n\
                    Summary: {a.get('summary', {}).get('summary_text')}"
            for a in news_articles
            if a.get("content")
            or (a.get("summary") and a.get("summary", {}).get("summary_text"))
        ]
    )

    # logger.debug("[Advi. MCP] Using %d articles on %s for advice...",
    # len(news_articles), hnwi_name)

    hnwi_info: Dict[str, Any] = params.get("hnwi_info") or {}

    model = OpenRouterAdvisoryModel(openrouter_api_key)
    summary_result = model.extract_sentiments(combined_text, hnwi_name, hnwi_info)

    if summary_result["success"]:
        results = {
            "id": hnwi_name + "-" + str(uuid.uuid4()),
            "hnwi_name": hnwi_name,
            "articles_considered": [a.get("id") for a in news_articles],
            "advice": summary_result,
            "updated_at": datetime.now(timezone.utc).isoformat() + "Z",
        }
    else:
        # logger.warning("[Advi. MCP] Failed to use articles to advise on"
        # " %s: %s",
        # hnwi_name, summary_result.get('error'))
        raise AdvisoryError(
            f"Failed to generate advice for {hnwi_name}: {summary_result.get('error')}"
        )

    # logger.debug("[Advi. MCP] Finished processing articles.")
    return results


# -------------------------
# Main execution
# -------------------------
DISPATCH = {"generate_advice": generate_advice}


def main(openrouter_api_key):
    for line in sys.stdin:
        # logger.debug("[Advi. MCP] Received raw line: %r", line)
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
            fn = DISPATCH.get(msg.get("method"))
            if not fn:
                # logger.error("[Advi. MCP] Failed: unknown/missing method")
                sys.stdout.write(json.dumps({"error": "unknown method"}) + "\n")
            else:
                result = fn(msg.get("params", {}), openrouter_api_key)
                sys.stdout.write(json.dumps(result) + "\n")
            sys.stdout.flush()
        except (InvalidParameterError, InvalidArticleFormatError, AdvisoryError) as e:
            # logger.error("[Advi. MCP] Failed to run: %s", e, exc_info=True)
            err_response = {
                "error": str(e),
                "error_type": type(e).__name__,
                "traceback": traceback.format_exc(),
                "raw_input": line.strip(),
            }
            sys.stdout.write(json.dumps(err_response) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    # logger.setLevel(logging.DEBUG)
    # logger.debug("[Advi. MCP] Starting advisory process...")
    openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
    if not openrouter_api_key:
        # logger.error("[Advi. MCP] OPENROUTER_API_KEY not set in environment.")
        sys.exit(1)
    # logger.debug("[Advi. MCP] Running main...")
    start_time = time.perf_counter()
    main(openrouter_api_key)
    end_time = time.perf_counter()
