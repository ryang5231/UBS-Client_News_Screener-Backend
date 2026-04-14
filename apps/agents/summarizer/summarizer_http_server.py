import json
import os
import sys
import re
import logging
import requests
import yaml
import uvicorn
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
import concurrent.futures

# Import our path utilities
from apps.common.paths import get_config_path

load_dotenv()

# -------------------------
# Logging & Config
# -------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S' # Optional: Customize the date format
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("summarizer_server")

# Load Configuration
try:
    with open(get_config_path("orchestrator.yaml")) as f:
        cfg = yaml.safe_load(f)
    OPENROUTER_MODEL = cfg["tools"]["summarizer"]["model"]
    
    # Load the prompt ONCE at startup
    with open(get_config_path("prompts.yaml"), encoding="utf-8") as f:
        prompts = yaml.safe_load(f)
        SUMMARIZER_PROMPT_TEMPLATE = prompts["summarizer_sys_prompt"]
except Exception as e:
    logger.error(f"Failed to load orchestrator.yaml: {e}")
    sys.exit(1)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

if not OPENROUTER_API_KEY:
    logger.error("OPENROUTER_API_KEY not set in environment.")
    sys.exit(1)

# -------------------------
# FastAPI Setup
# -------------------------
app = FastAPI(title="Summarizer Agent", version="1.0")


class SummarizeRequest(BaseModel):
    docs: List[Dict[str, Any]]
    hitl_instructions: Optional[str] = ""
    max_bullets: Optional[int] = 5


# -------------------------
# Utility Functions
# -------------------------


def extract_json_from_text(text: str) -> str | None:
    """
    Try to extract the first valid JSON object from a messy model response.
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
    """
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        # "HTTP-Referer": "http://localhost:8002", # Optional for OpenRouter
    }

    prompt = SUMMARIZER_PROMPT_TEMPLATE.format(
        title=title,
        article_text=article_text,
        hitl_instructions=hitl_instructions,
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

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=60)
        response.raise_for_status()

        try:
            result = response.json()
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse API response as JSON: {response.text}")
            return create_error_summary(f"Invalid API response: {str(e)}")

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

            # Validate structure (simplified for brevity, logic same as original)
            if not isinstance(summary_json, dict):
                return create_error_summary(
                    f"Expected JSON object, got {type(summary_json).__name__}"
                )

            if "summary_text" not in summary_json:
                return create_error_summary("Missing required field: summary_text")

            return {"summary": summary_json}

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse content as JSON: {content}")
            # Attempt extraction fallback
            extracted = extract_json_from_text(content)
            if extracted:
                try:
                    summary_json = json.loads(extracted)
                    return {"summary": summary_json}
                except Exception:
                    pass
            return create_error_summary(f"Failed to parse summary content: {str(e)}")

    except requests.exceptions.RequestException as e:
        logger.error(f"API request failed: {str(e)}")
        return create_error_summary(f"API request failed: {str(e)}")
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        return create_error_summary(f"Unexpected error: {str(e)}")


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


def clean_summary_text(summary_wrapper: dict) -> str:
    """Ensures summary_text is plain text."""
    summary_obj = summary_wrapper.get("summary", {})
    text = summary_obj.get("summary_text", "")

    if not text.strip() and isinstance(summary_obj, dict):
        # Fallback generation
        topics = ", ".join(summary_obj.get("topics", [])[:3])
        text = f"Article about {topics}" if topics else "Content analyzed."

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
    """Basic validation check."""
    if not summary_wrapper or not isinstance(summary_wrapper, dict):
        return False
    summary = summary_wrapper.get("summary", {})
    if not summary:
        return False

    text = str(summary.get("summary_text", "")).lower()
    if len(text.strip()) < 10 or "exception" in text:
        return False

    return True


def process_summarization(docs: list, hitl_instructions: str) -> dict:
    """
    Core Logic: Iterates through docs and calls OpenRouter concurrently.
    """
    model_type = OPENROUTER_MODEL

    # Default skeleton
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
    skipped_count = 0
    docs_to_process = []

    print(f"Received raw news count: {len(docs)}")

    # --- PHASE 1: PREPARE DOCUMENTS ---
    for doc in docs:
        # 1. Check if valid summary already exists
        if (
            "summary" in doc
            and isinstance(doc["summary"], dict)
            and doc["summary"].get("summary_text", "")
            and not doc["summary"].get("summary_text", "").startswith("[Error")
        ):
            # Ensure fields
            if not all(field in doc["summary"] for field in default_summary.keys()):
                doc["summary"] = {**default_summary, **doc["summary"]}
            new_docs.append(doc)
            continue

        # 2. Prepare for summarization
        title = doc.get("title") or doc.get("person") or "(untitled)"
        content = doc.get("content") or ""

        if not content:
            skipped_count += 1
            continue

        # Append to our batch list instead of calling the LLM immediately
        docs_to_process.append((doc, title, content))

    # --- PHASE 2: CONCURRENT EXECUTION ---
    if docs_to_process:
        max_workers = min(6, len(docs_to_process))
        logger.info(f"Firing {len(docs_to_process)} threads with {max_workers} workers...")
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_doc = {
                executor.submit(summarize_article, content, title, hitl_instructions): doc 
                for doc, title, content in docs_to_process
            }
            
            for future in concurrent.futures.as_completed(future_to_doc):
                doc = future_to_doc[future]
                title = doc.get("title") or "(untitled)"
                
                try:
                    summary_wrapper = future.result()
                    
                    # 4. Merge with default
                    if "summary" in summary_wrapper:
                        summary_wrapper["summary"] = {
                            **default_summary,
                            **summary_wrapper["summary"],
                        }
                    else:
                        summary_wrapper = {"summary": default_summary.copy()}

                    # 5. Clean and Validate
                    cleaned_text = clean_summary_text(summary_wrapper)
                    summary_wrapper["summary"]["summary_text"] = cleaned_text

                    if not is_valid_summary(summary_wrapper):
                        skipped_count += 1
                        logger.warning(f"Skipping invalid summary for {title}")
                        continue

                    # 6. Attach
                    new_article = doc.copy()
                    new_article["summary"] = summary_wrapper["summary"]
                    new_docs.append(new_article)
                    
                except Exception as e:
                    skipped_count += 1
                    logger.error(f"Thread execution failed for {title}: {e}")

    logger.info(f"Summarized {len(new_docs)} articles. Skipped {skipped_count}.")
    return {"result": new_docs}

# -------------------------
# API Endpoints
# -------------------------


@app.post("/summarize")
def api_summarize(req: SummarizeRequest):
    """
    Summarize a batch of documents.
    """
    try:
        if not req.hitl_instructions:
            logger.info(f"No HITL instructions specified. Proceeding...")
            hitl_instructions = ""
        else:
            logger.info(f"HITL instructions specified for summarization: {hitl_instructions}")
        result = process_summarization(req.docs, hitl_instructions)
        return result
    except Exception as e:
        logger.error(f"Summarization process failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# -------------------------
# Entry Point
# -------------------------
if __name__ == "__main__":
    logger.info("Starting Summarizer Agent on Port 8002...")
    uvicorn.run(app, host="0.0.0.0", port=8002)
    logger.info("Summarizer Agent has been shut down.")
