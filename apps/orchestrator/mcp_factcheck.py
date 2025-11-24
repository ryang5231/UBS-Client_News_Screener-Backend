from typing import List, Dict, Any, Optional, Union
import json
import os
import requests
from datetime import datetime
from dotenv import load_dotenv
import logging
from apps.common.paths import ensure_apps_in_path

ensure_apps_in_path()
load_dotenv()

from apps.common.yaml_config import prompt_cfg  # noqa: E402

# Configure logging
logging.basicConfig(level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


class FactCheckAgent:
    def __init__(
        self,
        llm_model: str = "openai/gpt-3.5-turbo",
        prompts_path: Optional[str] = None,
    ):
        """
        Initialize the FactCheckAgent with OpenRouter.

        Args:
            llm_model: The model to use for fact-checking. Defaults to "openai/gpt-3.5-turbo".
            prompts_path: Path to the prompts YAML file. If not provided, will look in default location.
        """
        self.llm_model = llm_model
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            logger.error("OPENROUTER_API_KEY not set in environment.")
            raise ValueError("OPENROUTER_API_KEY environment variable is required")

        # Load prompts from YAML
        self.prompts = prompt_cfg
        # log_cfg = mcp_log_cfg.get("mcp_factcheck", {})

        # level_str = log_cfg.get("level").upper() or "INFO"
        # logging_level = getattr(logging, level_str, logging.INFO)
        # ignored_loggers = log_cfg.get("ignored_loggers") or []
        # log_container = log_cfg.get("azure_container") or "logs"

        # self.logger = LoggerMCP(
        #     storage=None,
        #     container=log_container,
        #     level=logging_level,
        #     ignored_loggers=ignored_loggers,
        # )

        logger.info(f"Initialized FactCheckAgent with model: {self.llm_model}")

    def _call_openrouter_api(
        self, prompt: str, max_tokens: int = 400
    ) -> Dict[str, Any]:
        """
        Helper method to call OpenRouter API with proper error handling.
        """
        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": self.llm_model,
            "messages": [
                {"role": "system", "content": "You are a financial fact-checking AI."},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.2,
        }

        try:
            response = requests.post(url, headers=headers, json=payload, timeout=60)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"OpenRouter API request failed: {str(e)}")
            if hasattr(e, "response") and e.response is not None:
                error_detail = e.response.json()
                logger.error(f"API Error: {error_detail}")
            raise

    def call_llm(
        self,
        article: Dict[str, Any],
        evidence_articles: List[Dict[str, Any]],
        storage: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Call LLM through OpenRouter to generate fact-check JSON.
        Updates status of related articles when they're reclassified.

        Args:
            article: The article to fact-check
            evidence_articles: List of related articles (can be just IDs or full articles)
            storage: Optional storage instance to fetch full article contents
        """
        # If we have a storage instance and evidence_articles only contain IDs, fetch full articles
        if (
            storage
            and evidence_articles
            and all(
                isinstance(a, (str, dict)) and ("id" in a or "url" in a or "title" in a)
                for a in evidence_articles
            )
        ):
            try:
                full_articles = []
                for art in evidence_articles:
                    if isinstance(art, dict) and "content" in art:
                        # Already has content, use as is
                        full_articles.append(art)
                    else:
                        # Try to fetch full article
                        article_id = art.get("id") if isinstance(art, dict) else art
                        full_art = storage.get_article_by_id(article_id)
                        if full_art:
                            full_articles.append(full_art)
                        else:
                            # If we can't fetch the full article, use what we have
                            full_articles.append(
                                art if isinstance(art, dict) else {"id": art}
                            )
                evidence_articles = full_articles
            except Exception as e:
                logger.warning(f"Failed to fetch full articles: {str(e)}")
                # Continue with partial data rather than failing

        # Aggregate evidence text and track previous statuses
        evidence_texts = []
        previous_statuses = []
        for art in evidence_articles:
            # Skip if article is just an ID
            if isinstance(art, str):
                continue

            # Get the article content, preferring summary if available
            content = art.get("summary", {})
            if isinstance(content, dict):
                content = content.get("summary_text", art.get("content", ""))

            text = f"{art.get('title', 'Untitled')}: {content}"
            evidence_texts.append(text)

            # Get the current status of the evidence article
            prev_status = art.get("summary", {}).get("is_relevant", False)
            current_status = "Rumor" if not prev_status else "Fact"

            previous_statuses.append(
                {
                    "title": art.get("title", "Untitled"),
                    "status": current_status,
                    "id": art.get("id", ""),
                    "url": art.get("url", ""),
                    "current_status": current_status,
                }
            )

        # Get the prompt template from YAML and format it with the article data
        prompt_template = self.prompts.get("factcheck_sys_prompt", "")
        prompt = prompt_template.format(
            title=article.get("title", "N/A"),
            summary=article.get("summary", {}).get("summary_text", ""),
            content=article.get("content", ""),
            evidence_texts="\n".join(evidence_texts),
            previous_statuses=json.dumps(previous_statuses, indent=2),
        )

        try:
            # Call the OpenRouter API
            response = self._call_openrouter_api(prompt)
            content = response["choices"][0]["message"]["content"]

            # Try to parse the JSON response
            try:
                result = json.loads(content)
            except json.JSONDecodeError:
                # Try to extract JSON from the response if it's wrapped in markdown
                content = self._extract_json_from_text(content)
                if content:
                    result = json.loads(content)
                else:
                    result = {
                        "status": "Unknown",
                        "confidence": 0,
                        "evidence": "\n".join(evidence_texts[:3]),
                        "actionable_insight": "LLM output could not be parsed as JSON",
                    }

            # Process related articles status updates
            reclassified_articles = []
            if "related_articles" in result:
                for rel_art in result["related_articles"]:
                    # Find the original article in evidence_articles
                    original_article = next(
                        (
                            art
                            for art in evidence_articles
                            if art.get("id") == rel_art.get("id")
                            or art.get("title") == rel_art.get("title")
                        ),
                        None,
                    )

                    if original_article and rel_art.get(
                        "status"
                    ) != original_article.get("summary", {}).get("is_relevant"):
                        reclassified_articles.append(
                            {
                                "id": original_article.get("id"),
                                "title": original_article.get("title"),
                                "old_status": "Rumor"
                                if not original_article.get("summary", {}).get(
                                    "is_relevant"
                                )
                                else "Fact",
                                "new_status": rel_art["status"],
                                "confidence": rel_art.get("confidence", 0),
                            }
                        )

                        # Update the original article's status
                        if "summary" not in original_article:
                            original_article["summary"] = {}
                        original_article["summary"]["is_relevant"] = (
                            rel_art["status"] == "Fact"
                        )

                        # Add a note about the update
                        if "updates" not in original_article:
                            original_article["updates"] = []
                        original_article["updates"].append(
                            {
                                "timestamp": datetime.utcnow().isoformat(),
                                "action": "status_update",
                                "from": "Rumor"
                                if not original_article.get("summary", {}).get(
                                    "is_relevant"
                                )
                                else "Fact",
                                "to": rel_art["status"],
                                "confidence": rel_art.get("confidence", 0),
                                "triggered_by": article.get("id"),
                                "triggered_by_title": article.get("title"),
                            }
                        )

            # Add reclassification info to the result
            if reclassified_articles:
                result["reclassified_articles"] = reclassified_articles
                logger.info(
                    f"Reclassified {len(reclassified_articles)} related articles"
                )

            logger.info(
                f"Successfully fact-checked article: {article.get('title', 'Untitled')}"
            )
            return result

        except Exception as e:
            error_msg = f"Error during fact-checking: {str(e)}"
            logger.error(error_msg)
            return {
                "status": "Error",
                "confidence": 0,
                "evidence": error_msg,
                "actionable_insight": "Unable to process fact-check at this time",
                "error": str(e),
            }

    def _extract_json_from_text(self, text: str) -> Union[str, None]:
        """
        Try to extract a JSON object from the model's response text.
        Handles cases where the response might be wrapped in markdown or have extra text.
        """
        if not text or not isinstance(text, str):
            return None

        # Try direct JSON parse first
        try:
            json.loads(text)
            return text
        except json.JSONDecodeError:
            pass

        # Try to extract JSON from markdown code blocks
        import re

        pattern = r"```(?:json)?\n(.*?)\n```"
        matches = re.findall(pattern, text, re.DOTALL)
        if matches:
            return matches[0]

        # Try to find the first JSON object in the text
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            json_str = text[start:end]
            json.loads(json_str)  # Validate it's actually JSON
            return json_str
        pass

        return None

    def fact_check_article(self, article: Dict[str, Any]) -> Dict[str, Any]:
        """
        Fact check a single article using its pre-fetched similar articles.
        Sets status_change to True if a previous rumor is now marked as fact.
        """
        evidence_articles = article.get("similar_articles", [])
        fact_check_result = self.call_llm(article, evidence_articles)

        # Check if current article is a fact and has similar rumors
        current_content_type = article.get("content_type", "").lower()

        # Check if any of the evidence articles were previously rumors
        has_rumor = any(
            art.get("content_type", "").lower() in {"rumor", "rumour"}
            for art in evidence_articles
        )

        # Set status_change if current is a fact and previous rumor exists
        fact_check_result["status_change"] = (
            current_content_type == "fact" and has_rumor
        )

        if fact_check_result["status_change"]:
            logger.info(
                f"Status change detected: Rumor → Fact for article: {article.get('title', 'Untitled')}"
            )

        article_fact_checked = article.copy()
        article_fact_checked["fact_check"] = fact_check_result
        return article_fact_checked
