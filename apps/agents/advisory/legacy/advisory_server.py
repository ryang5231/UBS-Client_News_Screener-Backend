import certifi
import contextlib
import deepeval
import io
import json
import logging
import os
import re
import requests
import ssl
import sys
import time
import traceback
import uuid
import yaml

from agents.advisory.advisory_exceptions import (
    AdvisoryError,
    InvalidParameterError,
    InvalidArticleFormatError,
)
from common.paths import get_config_path
from datetime import datetime, timezone
from deepeval.dataset import EvaluationDataset, Golden
from deepeval.tracing import observe, update_llm_span
from deepeval.confident.types import ConfidentApiError
from dotenv import load_dotenv
from typing import Any, Dict

# from common.yaml_config import prompt_cfg

# ensure_apps_in_path()


logging.basicConfig(
    level=logging.CRITICAL,  # Only show CRITICAL errors
    format="%(message)s",
    stream=sys.stderr,
    force=True,  # Override any existing configuration
)
for logger_name in ["deepeval", "confident", "httpx", "httpcore", "urllib3"]:
    logging.getLogger(logger_name).setLevel(logging.CRITICAL)
    logging.getLogger(logger_name).propagate = False


certifi.where()
ssl_context = ssl.create_default_context(cafile=certifi.where())
load_dotenv()

logging.basicConfig(stream=sys.stderr)
confidentEnabled = False

# Required to suppress deepeval logging which messess up subprocess comms.
# Any deepeval operation that produces logs must have this
with contextlib.redirect_stdout(io.StringIO()):
    with contextlib.redirect_stderr(io.StringIO()):
        deepeval.login(os.environ.get("CONFIDENT_API_KEY_ADVISORY"))

dataset_alias = os.environ.get("DEEPEVAL_DATASET_ADVISORY")
try:
    with contextlib.redirect_stdout(io.StringIO()):
        with contextlib.redirect_stderr(io.StringIO()):
            dataset = EvaluationDataset()
            dataset.pull(alias=dataset_alias)
except ConfidentApiError:
    dataset = None
    # Use stderr for critical errors only
    print("no goldens found, no pulling...", file=sys.stderr)


def check_deepeval_goldens(dataset_goldens: list, person: str, articles: str) -> bool:
    """
    Ensures variety of goldens in DeepEval by checking if the current HNWI has:
    1. Enough goldens in the dataset (below NUM_ALLOWED_GOLDENS limit)
    2. Prompts that use different article summaries

    Args:
        dataset_goldens: List of existing golden examples from DeepEval dataset
        person: HNWI name/identifier
        articles: String containing articles in "Title: ... Content: ..." format

    Returns:
        bool: True if current output should be pushed to dataset, False otherwise
    """
    # Filter goldens for the specific person
    person_goldens = [
        g
        for g in dataset_goldens
        if g.custom_column_key_values
        and g.custom_column_key_values.get("entity") == person
    ]

    num_existing_goldens = len(person_goldens)
    max_allowed_goldens = int(os.environ.get("NUM_ALLOWED_GOLDENS", 3))

    # Check if we've reached the limit for this person
    if num_existing_goldens >= max_allowed_goldens:
        return False

    # Extract current article titles AND content
    current_articles = []
    article_pattern = r"Title:\s*(.*?)\s*Content:\s*(.*?)(?=\n\nTitle:|\n*$)"
    matches = re.findall(article_pattern, articles, re.DOTALL)

    for title, content in matches:
        current_articles.append({"title": title.strip(), "content": content.strip()})

    # If no valid articles, allow pushing
    if not current_articles:
        return True

    # Check if any existing golden uses the exact same articles (title + content)
    for golden in person_goldens:
        prev_input_prompt = golden.input

        # Check if all current articles (title AND content) exist in previous prompt
        all_articles_match = True

        for article in current_articles:
            title_in_prev = article["title"] in prev_input_prompt
            content_in_prev = article["content"] in prev_input_prompt

            if not (title_in_prev and content_in_prev):
                all_articles_match = False
                break

        if all_articles_match:
            return False

    return True


def sanitize_summaries(summaries):
    """
    Keep only items with sane text in summary/content.
    Stop scanning the entire JSON for 'garbage' markers (it hits _etag etc.).
    """
    clean = []
    for s in summaries:
        if not isinstance(s, dict):
            continue

        # ensure JSON-serializable (debug safety)
        try:
            json.dumps(s)
        except Exception:
            continue

        # pull candidate text only from human text fields
        summary = s.get("summary")
        if isinstance(summary, dict):
            s_text = (summary.get("summary_text") or "").strip()
        elif isinstance(summary, str):
            s_text = summary.strip()
        else:
            s_text = ""

        c_text = (s.get("content") or "").strip()

        candidate = (s_text + "\n" + c_text).lower()

        # reject only on known LLM token garbage in the TEXT (not on json/etag)
        if re.search(
            r"<\|begin_of_sentence\|>|<\|end_of_text\|>|<\|endoftext\|>", candidate
        ):
            continue
        if re.search(r"<\\uff5cbegin\\u2581of\\u2581sentence\\uff5c>", candidate):
            continue
        # (removed: r"000000+" — it falsely trips on Cosmos _etag)

        clean.append(s)

    return clean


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
    def __init__(self, api_key: str, model: str = "deepseek/deepseek-chat-v3.1"):
        self.api_key = api_key
        self.model = model
        self.base_url = "https://openrouter.ai/api/v1/chat/completions"
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    @observe(
        type="agent",
        model="deepseek/deepseek-chat-v3.1",
        cost_per_input_token=0.00000027,
        cost_per_output_token=0.000001,
        metric_collection="Advisory",
    )
    def extract_sentiments(
        self, articles: str, person: str, hnwi_info: dict, hitl_instructions: str
    ) -> Dict:
        with open(get_config_path("prompts.yaml"), encoding="utf-8") as f:
            prompts = yaml.safe_load(f)
            prompt_template = prompts["advisory_sys_prompt"]
            prompt = prompt_template.format(
                person=person,
                text=articles,
                hnwi_info=hnwi_info,
                hitl_instructions=hitl_instructions,
            )

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "reasoning": {
                "effort": "medium",
                "exclude": True,
            },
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
            choice = data["choices"][0]
            finish_reason = choice.get("finish_reason")
            # fallback in case status code is 200 but response is malformed
            # Check if generation was incomplete
            if finish_reason == "length":
                return {
                    "model_type": self.model,
                    "success": False,
                    "error": f"Generation truncated: hit max_tokens limit ({payload['max_tokens']})",
                    "error_type": "TRUNCATED_GENERATION",
                    "content": content,  # Include partial content for debugging
                    "finish_reason": finish_reason,
                    "suggested_action": "Increase max_tokens or reduce input length",
                }
            elif finish_reason == "content_filter":
                return {
                    "model_type": self.model,
                    "success": False,
                    "error": "Content filtered by safety systems",
                    "error_type": "CONTENT_FILTERED",
                    "finish_reason": finish_reason,
                }

            try:
                result_json = clean_model_json(content)
            except json.JSONDecodeError:
                # logger.error(f"[Advi. MCP] Invalid JSON returned: {content}")
                return {
                    "model_type": self.model,
                    "success": False,
                    "error": "Invalid JSON from model",
                    "raw_output": resp,
                    "data": data,
                    "content": content,
                }

            return {
                **result_json,
                "model_type": self.model,
                "success": True,
            }

        except requests.Timeout:
            return {"model_type": self.model, "success": False, "error": "Timeout"}
        except Exception as e:
            return {"model_type": self.model, "success": False, "error": str(e)}
        finally:
            if confidentEnabled:
                is_valid_golden = False
                if dataset:
                    dataset_goldens = dataset.goldens
                    is_valid_golden = check_deepeval_goldens(
                        dataset_goldens, person, articles
                    )
                else:
                    is_valid_golden = True
                if resp is not None and is_valid_golden:
                    try:
                        # Get the response content for actual_output
                        actual_output = ""
                        if data and "choices" in data and len(data["choices"]) > 0:
                            actual_output = data["choices"][0]["message"][
                                "content"
                            ].strip()

                        # record payload as example test input for use later
                        # populate expected output later during output evaluation
                        golden_to_add = []
                        current_gold = Golden(
                            input=prompt,
                            actual_output=actual_output,
                            custom_column_key_values={"entity": person},
                        )

                        golden_to_add.append(current_gold)
                        new_dataset = EvaluationDataset(goldens=golden_to_add)
                        with contextlib.redirect_stdout(io.StringIO()):
                            with contextlib.redirect_stderr(io.StringIO()):
                                new_dataset.push(alias=dataset_alias)

                        # Get token counts from DeepSeek's response
                        input_token_count = 0
                        output_token_count = 0
                        if data and "usage" in data:
                            usage = data["usage"]
                            input_token_count = usage.get("prompt_tokens", 0)
                            output_token_count = usage.get("completion_tokens", 0)

                        with contextlib.redirect_stdout(io.StringIO()):
                            with contextlib.redirect_stderr(io.StringIO()):
                                update_llm_span(
                                    input_token_count=input_token_count,
                                    output_token_count=output_token_count,
                                )
                    except Exception as e:
                        # Log tracing error but don't break the main function
                        print(f"Tracing error: {e}", file=sys.stderr)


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

    raw_articles = params.get("summary")
    cleaned_articles = sanitize_summaries(raw_articles)
    if not cleaned_articles:
        raise AdvisoryError("No valid summaries available for advisory generation")

    # Tell mypy that cleaned_articles is a list of dicts
    if not isinstance(cleaned_articles, list):
        raise InvalidArticleFormatError(
            f"Expected 'summary' to be a list, got {type(cleaned_articles).__name__}"
        )

    hnwi_name = (
        cleaned_articles[0].get("person", "Unknown") if cleaned_articles else "Unknown"
    )

    hitl_instructions = params.get("hitl_rerun_details", "")

    combined_chunks = []
    for a in cleaned_articles:
        title = a.get("title", "Untitled")
        content = ""

        summ = a.get("summary")
        if isinstance(summ, dict):
            content = summ.get("summary_text") or ""
        elif isinstance(summ, str):
            content = summ
        if not content:
            content = a.get("content", "")

        if content:
            combined_chunks.append(f"Title: {title}\nContent: {content}")

    combined_text = "\n\n".join(combined_chunks)

    hnwi_info: Dict[str, Any] = params.get("hnwi_info") or {}

    model = OpenRouterAdvisoryModel(openrouter_api_key)
    summary_result = model.extract_sentiments(
        combined_text, hnwi_name, hnwi_info, hitl_instructions
    )

    if summary_result["success"]:
        results = {
            "id": hnwi_name + "-" + str(uuid.uuid4()),
            "hnwi_name": hnwi_name,
            "articles_considered": [
                {
                    "id": a.get("id"),
                    "title": a.get("title", "No title"),
                    "url": a.get("url", ""),
                    "source": a.get("source", {}),
                }
                for a in cleaned_articles
            ],
            "advice": summary_result,
            "updated_at": datetime.now(timezone.utc).isoformat() + "Z",
        }
    else:
        # logger.warning("[Advi. MCP] Failed to use articles to advise on"
        # " %s: %s",
        # hnwi_name, summary_result.get('error'))
        raise AdvisoryError(
            f"Failed to generate advice for {hnwi_name}: {summary_result}"
        )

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
