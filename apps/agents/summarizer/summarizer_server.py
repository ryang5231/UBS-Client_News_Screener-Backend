import json
import os
import sys
from datetime import datetime, timezone
import logging
import requests
import yaml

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


def summarize_article(article_text: str, title: str) -> dict:
    """
    Call OpenRouter API to summarize a single article in a structured JSON format.
    """
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }

    prompt = f"""
    You are a helpful summarizer. Summarize the following article in a few sentences
    and return the result as a JSON object with the following fields exactly:

    - summary_text (String): short summary of the article
    - model_type (String): the model you are using
    - is_relevant (Boolean): true if the summary is relevant
    - created_at (Timestamp): current UTC time in ISO format
    - business_area (String): category of the article
    - is_fact (Boolean): true if the content is factual

    Title: {title}
    Content: {article_text}

    Return only valid JSON, no extra text.
    """

    payload = {
        "model": OPENROUTER_MODEL,
        "messages": [
            {"role": "system", "content": "You are a helpful summarizer."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 300,
    }

    response = requests.post(url, headers=headers, json=payload, timeout=30)
    response.raise_for_status()
    data = response.json()
    content = data["choices"][0]["message"]["content"].strip()

    # parse JSON returned by the model
    try:
        return json.loads(content)
    except json.JSONDecodeError as e:
        # fallback in case the model returns invalid JSON
        logger.debug("[Summ. MCP] JSON Decode Error: %s", e, exc_info=True)
        return {
            "summary_text": content,
            "model_type": OPENROUTER_MODEL,
            "is_relevant": True,
            "created_at": datetime.now(timezone.utc).isoformat() + "Z",
            "business_area": "news",
            "is_fact": True,
        }


def clean_summary_text(summary_obj):
    """
    Ensures summary_text is plain text. If it starts with ```json, parse it.
    """
    text = summary_obj.get("summary_text", "")
    if text.startswith("```json"):
        logger.debug("[Summ. MCP] JSON wrapper detected.")
        try:
            logger.debug("[Summ. MCP] Cleaning summary text...")
            # remove the ```json wrapper
            json_str = text.strip("```json\n").strip("```")
            parsed = json.loads(json_str)
            return parsed.get("summary_text", text)
        except Exception as e:
            logger.debug(
                "[Summ. MCP] Error cleaning summary text: %s", e, exc_info=True
            )
            return text
    return text


def summarize(params):
    docs = params.get("docs", [])
    model_type = OPENROUTER_MODEL
    business_area = "news"
    new_docs = []

    alr_summarized_count = 0

    for d in docs:
        # ✅ Skip if summary already exists
        if "summary" in d and d["summary"].get("summary_text"):
            # Already summarized, just pass through unchanged
            logger.debug(
                "[Summ. MCP] Existing summary found for %s. Continuing...",
                d.get("title", "(untitled)"),
            )
            alr_summarized_count += 1
            new_docs.append(d)
            continue

        title = d.get("title") or d.get("person") or "(untitled)"
        content = d.get("content") or ""

        try:
            summary_obj = summarize_article(
                content, title
            )  # directly use the returned dict
        except Exception as e:
            logger.debug(
                "[Summ. MCP] Failed to generate summary for %s: %s",
                title,
                e,
                exc_info=True,
            )
            summary_obj = {
                "summary_text": f"[error generating summary: {e}]",
                "model_type": model_type,
                "is_relevant": True,
                "created_at": datetime.now(timezone.utc).isoformat() + "Z",
                "business_area": business_area,
                "is_fact": True,
            }

        summary_obj["summary_text"] = clean_summary_text(summary_obj)
        new_article = d.copy()
        new_article["summary"] = summary_obj
        new_docs.append(new_article)

    logger.debug(
        "[Summ. MCP] Summarized %d articles, with %d having existing summaries.",
        len(new_docs),
        alr_summarized_count,
    )
    return {"result": new_docs}


DISPATCH = {"summarize": summarize}


def main():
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
