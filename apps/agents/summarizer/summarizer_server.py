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


def summarize_article(article_text: str, title: str) -> dict:
    """
    Call OpenRouter API to summarize a single article in a structured JSON format.
    """
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }

    with open(get_config_path("prompts.yaml")) as f:
        prompts = yaml.safe_load(f)
        prompt_template = prompts["summarizer_sys_prompt"]
        prompt = prompt_template.format(title=title, article_text=article_text)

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
    json_text = extract_json_from_text(text)
    if json_text:
        try:
            parsed = json.loads(json_text)
            if isinstance(parsed, dict):
                return parsed.get("summary_text", text)
            elif isinstance(parsed, str):
                return parsed
        except Exception:
            pass
    return text


def is_valid_summary(summary_obj) -> bool:
    """
    Checks if the summary object contains valid, non-garbage content.
    Returns False if it contains corrupted or placeholder data.
    """
    try:
        json.dumps(summary_obj)  # Ensure serializable
    except Exception:
        return False

    text = str(summary_obj.get("summary_text", "")).lower()
    if not text.strip():
        return False

    # Detect garbage or corrupted outputs (common from failed models)
    if re.search(r"000000+|<｜begin|<\|begin|<s>|<\/s>|█", text):
        return False

    return True


def summarize(params):
    docs = params.get("docs", [])
    model_type = OPENROUTER_MODEL
    business_area = "news"
    new_docs = []

    alr_summarized_count = 0
    skipped_count = 0

    for d in docs:
        # ✅ Skip if summary already exists
        if "summary" in d and d["summary"].get("summary_text"):
            logger.debug(
                "[Summ. MCP] Existing summary found for %s",
                d.get("title", "(untitled)"),
            )
            alr_summarized_count += 1
            new_docs.append(d)
            continue

        title = d.get("title") or d.get("person") or "(untitled)"
        content = d.get("content") or ""

        try:
            summary_obj = summarize_article(content, title)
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

        # Omit invalid summaries
        if not is_valid_summary(summary_obj):
            skipped_count += 1
            logger.warning("[Summ. MCP] Skipping invalid summary for %s", title)
            continue

        new_article = d.copy()
        new_article["summary"] = summary_obj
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
