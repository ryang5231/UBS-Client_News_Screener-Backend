import json
import os
import sys
from datetime import datetime, timezone
import logging
import requests
import yaml
import re

# Import our path utilities
from common.paths import get_config_path

# -------------------------
# Logging
# -------------------------
logging.basicConfig(level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

with open(get_config_path("orchestrator.yaml")) as f:
    cfg = yaml.safe_load(f)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_MODEL = cfg["tools"]["summarizer"]["model"]

# -------------------------
# Utility Functions
# -------------------------


def extract_json_from_text(text: str) -> str | None:
    """
    Try to extract the first valid JSON object from a messy model response.
    Supports outputs that include markdown fences, extra commentary, or escaped JSON.
    """
    if not text or not isinstance(text, str):
        return None

    cleaned = text.strip().strip("`").strip()
    cleaned = re.sub(r"^json", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"^```json|```$", "", cleaned, flags=re.MULTILINE).strip()

    # Unescape if doubly escaped
    if '\\"' in cleaned and cleaned.count("{") <= 1:
        try:
            cleaned = json.loads(f'"{cleaned}"')
        except Exception:
            pass

    # Try direct parse first
    try:
        json.loads(cleaned)
        return cleaned
    except Exception:
        pass

    # Fallback: extract first {...} block using regex
    match = re.search(r"\{[\s\S]*\}", cleaned)
    if match:
        candidate = match.group(0)
        try:
            json.loads(candidate)
            return candidate
        except Exception:
            candidate = re.sub(r",\s*}", "}", candidate)
            candidate = candidate.replace("“", '"').replace("”", '"')
            try:
                json.loads(candidate)
                return candidate
            except Exception:
                return None
    return None


def summarize_article(article_text: str, title: str, hitl_instructions: str) -> dict:
    """
    Call OpenRouter API to summarize a single article in a structured JSON format.
    Returns: {"summary": {summary object with all required fields}}
    """
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }

    with open(get_config_path("prompts.yaml"), encoding="utf-8") as f:
        prompts = yaml.safe_load(f)
        prompt_template = prompts["summarizer_sys_prompt"]
        prompt = prompt_template.format(
            title=title, article_text=article_text, hitl_instructions=hitl_instructions
        )

    payload = {
        "model": OPENROUTER_MODEL,
        "messages": [
            {
                "role": "system",
                "content": "You are a helpful summarizer that returns structured JSON.",
            },
            {"role": "user", "content": prompt},
        ],
        "response_format": {"type": "json_object"},
    }

    def create_error_summary(error_msg: str) -> dict:
        """Helper to create a properly formatted error response."""
        return {
            "summary": {
                "summary_text": f"[Error generating summary: {error_msg}]",
                "model_type": OPENROUTER_MODEL,
                "is_relevant": True,
                "created_at": datetime.now(timezone.utc).isoformat() + "Z",
                "business_area": "Other",
                "content_type": "fact",
                "sentiment": {"overall": "neutral", "confidence": 0.0},
                "key_entities": [],
                "topics": [],
                "financial_impact": {
                    "has_impact": False,
                    "affected_companies": [],
                    "impact_type": "",
                },
            }
        }

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=60)
        response.raise_for_status()

        try:
            result = response.json()
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse API response as JSON: {response.text}")
            return create_error_summary(f"Invalid API response: {str(e)}")

        # Debug log the raw response
        logger.debug(f"Raw API response: {json.dumps(result, indent=2)}")

        # Extract the content safely
        choices = result.get("choices", [])
        if not choices or not isinstance(choices, list):
            return create_error_summary("No choices in API response")

        message = choices[0].get("message", {}) if choices else {}
        content = message.get("content", "{}")

        # Try to parse the content as JSON
        try:
            if isinstance(content, str):
                summary_json = json.loads(content)
            elif isinstance(content, dict):
                summary_json = content
            else:
                return create_error_summary(f"Unexpected content type: {type(content)}")

            logger.debug(f"Parsed summary JSON: {json.dumps(summary_json, indent=2)}")

            # Ensure we have the expected structure
            if not isinstance(summary_json, dict):
                return create_error_summary(
                    f"Expected JSON object, got {type(summary_json).__name__}"
                )

            # Validate required fields
            required_fields = [
                "summary_text",
                "model_type",
                "is_relevant",
                "created_at",
                "business_area",
                "content_type",
                "sentiment",
                "key_entities",
                "topics",
                "financial_impact",
            ]

            missing_fields = [
                field for field in required_fields if field not in summary_json
            ]
            if missing_fields:
                return create_error_summary(
                    f"Missing required fields: {', '.join(missing_fields)}"
                )

            # Validate sentiment structure
            if (
                not isinstance(summary_json.get("sentiment", {}), dict)
                or "overall" not in summary_json["sentiment"]
            ):
                return create_error_summary("Invalid sentiment structure")

            # Validate key_entities structure
            key_entities = summary_json.get("key_entities", [])
            if not isinstance(key_entities, list) or not all(
                isinstance(e, dict)
                and "name" in e
                and "type" in e
                and "relevance" in e
                and "sentiment" in e
                and "mentions" in e
                for e in key_entities
            ):
                return create_error_summary("Invalid key_entities structure")

            # Validate financial_impact structure
            financial_impact = summary_json.get("financial_impact", {})
            if (
                not isinstance(financial_impact, dict)
                or "has_impact" not in financial_impact
            ):
                return create_error_summary("Invalid financial_impact structure")

            # If we get here, the response is valid
            return {"summary": summary_json}

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse content as JSON: {content}")
            # If parsing fails, try to extract JSON from the text
            try:
                extracted = extract_json_from_text(content)
                if extracted:
                    summary_json = json.loads(extracted)
                    if isinstance(summary_json, dict):
                        return {"summary": summary_json}
            except Exception as inner_e:
                logger.error(f"Failed to extract JSON from content: {inner_e}")

            return create_error_summary(f"Failed to parse summary content: {str(e)}")

    except requests.exceptions.RequestException as e:
        logger.error(f"API request failed: {str(e)}")
        return create_error_summary(f"API request failed: {str(e)}")
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        return create_error_summary(f"Unexpected error: {str(e)}")


def clean_summary_text(summary_wrapper: dict) -> str:
    """
    Ensures summary_text is plain text. If it's double-encoded JSON, unwrap it.
    Expects: {"summary": {"summary_text": "..."}}
    Returns: Plain text string
    """
    summary_obj = summary_wrapper.get("summary", {})
    text = summary_obj.get("summary_text", "")

    # If the text is empty, try to generate a basic summary from other fields
    if not text.strip() and isinstance(summary_obj, dict):
        entities = ", ".join(
            [e.get("name", "") for e in summary_obj.get("key_entities", [])[:3]]
        )
        topics = ", ".join(summary_obj.get("topics", [])[:3])
        text = f"Article about {topics}"
        if entities:
            text += f" mentioning {entities}"
        if summary_obj.get("financial_impact", {}).get("has_impact", False):
            text += ". Contains financial impact information."

    if (
        isinstance(text, str)
        and text.strip().startswith('{"')
        and '"summary_text"' in text
    ):
        json_text = extract_json_from_text(text)
        if json_text:
            try:
                parsed = json.loads(json_text)
                if isinstance(parsed, dict) and "summary_text" in parsed:
                    return parsed["summary_text"]
            except Exception:
                pass

    return text


def is_valid_summary(summary_wrapper: dict) -> bool:
    """
    Checks if the summary object contains valid, non-garbage content.
    Returns False if it contains corrupted or placeholder data.
    Expects: {"summary": {summary object with all required fields}}
    """
    if not summary_wrapper or not isinstance(summary_wrapper, dict):
        return False

    summary = summary_wrapper.get("summary", {})
    if not summary or not isinstance(summary, dict):
        return False

    # Check for error messages in the summary text
    text = str(summary.get("summary_text", "")).lower()
    error_indicators = ["error", "exception", "failed", "invalid", "try again"]
    if any(indicator in text for indicator in error_indicators):
        return False

    # Check for minimum content length
    if len(text.strip()) < 10:  # Very short summaries are likely incomplete
        return False

    # Validate required fields
    required_fields = [
        "summary_text",
        "model_type",
        "is_relevant",
        "created_at",
        "business_area",
        "content_type",
        "sentiment",
        "key_entities",
        "topics",
        "financial_impact",
    ]

    # Check if all required fields are present
    if not all(field in summary for field in required_fields):
        return False

    # Validate sentiment structure
    sentiment = summary.get("sentiment", {})
    if (
        not isinstance(sentiment, dict)
        or "overall" not in sentiment
        or "confidence" not in sentiment
    ):
        return False

    # Validate key_entities is a list of objects with required fields
    key_entities = summary.get("key_entities", [])
    if not isinstance(key_entities, list) or not all(
        isinstance(e, dict)
        and "name" in e
        and "type" in e
        and "relevance" in e
        and "sentiment" in e
        and "mentions" in e
        for e in key_entities
    ):
        return False

    # Validate financial_impact structure
    financial_impact = summary.get("financial_impact", {})
    if not isinstance(financial_impact, dict) or "has_impact" not in financial_impact:
        return False

    return True


def summarize(params):
    """
    Main summarize function that processes a batch of documents.
    Returns: {"result": [articles with summary field attached]}
    """
    docs = params.get("docs", [])
    hitl_instructions = params.get("hitl_instructions", "")
    model_type = OPENROUTER_MODEL

    # Default summary structure to ensure all required fields are present
    default_summary = {
        "summary_text": "",
        "model_type": model_type,
        "is_relevant": True,
        "created_at": datetime.now(timezone.utc).isoformat() + "Z",
        "business_area": "Other",
        "content_type": "fact",
        "sentiment": {"overall": "neutral", "confidence": 0.0},
        "key_entities": [],
        "topics": [],
        "financial_impact": {
            "has_impact": False,
            "affected_companies": [],
            "impact_type": "",
        },
    }

    new_docs = []
    alr_summarized_count = 0
    skipped_count = 0

    for doc in docs:
        # Skip if summary already exists and is valid
        if (
            "summary" in doc
            and isinstance(doc["summary"], dict)
            and doc["summary"].get("summary_text")
        ):
            logger.debug(
                "[Summ. MCP] Existing summary found for %s",
                doc.get("title", "(untitled)"),
            )
            alr_summarized_count += 1

            # Ensure existing summaries have all required fields
            if not all(field in doc["summary"] for field in default_summary.keys()):
                doc["summary"] = {**default_summary, **doc["summary"]}

            new_docs.append(doc)
            continue
        elif (
            "summary" in doc
            and isinstance(doc["summary"], list)
            and len(doc["summary"]) > 0
        ):
            # Take the first item if it's a list
            doc["summary"] = doc["summary"][0]
            if isinstance(doc["summary"], dict) and doc["summary"].get("summary_text"):
                # Re-run the logic above or just let it fall through to be re-summarized if invalid
                pass

        title = doc.get("title") or doc.get("person") or "(untitled)"
        content = doc.get("content") or ""

        # Generate summary
        try:
            summary_wrapper = summarize_article(content, title, hitl_instructions)

            # Ensure all required fields are present in the summary
            if "summary" in summary_wrapper:
                summary_wrapper["summary"] = {
                    **default_summary,
                    **summary_wrapper["summary"],
                }
            else:
                summary_wrapper = {"summary": default_summary.copy()}

        except Exception as e:
            logger.debug(
                "[Summ. MCP] Failed to generate summary for %s: %s",
                title,
                e,
                exc_info=True,
            )
            summary_wrapper = {"summary": default_summary.copy()}
            summary_wrapper["summary"]["summary_text"] = (
                f"[error generating summary: {e}]"
            )

        #  Clean summary_text to unwrap any double-encoded JSON
        cleaned_text = clean_summary_text(summary_wrapper)
        summary_wrapper["summary"]["summary_text"] = cleaned_text

        #  Validate summary before including
        if not is_valid_summary(summary_wrapper):
            skipped_count += 1
            logger.warning("[Summ. MCP] Skipping invalid summary for %s", title)
            continue

        #  Attach summary to article and add to results
        new_article = doc.copy()
        new_article["summary"] = summary_wrapper[
            "summary"
        ]  # Extract just the summary dict
        new_docs.append(new_article)

    logger.info(
        "[Summ. MCP] Summarized %d articles (%d existing, %d skipped invalid)",
        len(new_docs),
        alr_summarized_count,
        skipped_count,
    )

    return {"result": new_docs}


DISPATCH = {"summarize": summarize}


def main():
    """Main MCP loop that reads from stdin and writes to stdout."""
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
            fn = DISPATCH.get(msg.get("method"))
            if not fn:
                logger.error("[Summ. MCP] Failed: unknown/missing method")
                sys.stdout.write(json.dumps({"error": "unknown method"}) + "\n")
            else:
                sys.stdout.write(json.dumps(fn(msg.get("params", {}))) + "\n")
            sys.stdout.flush()
        except Exception as e:
            logger.error("[Summ. MCP] Failed to run: %s", e, exc_info=True)
            sys.stdout.write(json.dumps({"error": str(e)}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    if not OPENROUTER_API_KEY:
        logger.error("[Summ. MCP] OPENROUTER_API_KEY not set in environment.")
        sys.exit(1)
    main()
