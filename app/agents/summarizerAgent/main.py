import asyncio
import json
import logging
import os
import ssl
from datetime import datetime
from typing import Dict, List

import aiohttp
import certifi
from azure.cosmos import CosmosClient
from dotenv import load_dotenv

certifi.where()
ssl_context = ssl.create_default_context(cafile=certifi.where())

# Load environment variables
load_dotenv()


# -------------------------
# Logging
# -------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# -------------------------
# Cosmos DB client wrapper
# -------------------------
class CosmosDBClient:
    def __init__(
        self, endpoint: str, key: str, database_name: str, container_name: str
    ):
        self.client = CosmosClient(endpoint, key)
        self.database = self.client.get_database_client(database_name)
        self.container = self.database.get_container_client(container_name)

    def get_documents(self, limit: int = 100) -> List[Dict]:
        """Read documents from the container"""
        items = list(self.container.read_all_items(max_item_count=limit))
        return items[:limit]

    def upsert_document(self, document: Dict):
        """Insert or update a document"""
        return self.container.upsert_item(document)


# -------------------------
# OpenRouter summarizer
# -------------------------
class OpenRouterSummarizationModel:
    def __init__(self, api_key: str, model: str = "deepseek/deepseek-chat-v3.1:free"):
        self.api_key = api_key
        self.model = model
        self.base_url = "https://openrouter.ai/api/v1/chat/completions"
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    async def summarize(self, text: str, author: str, max_words: int = 150) -> Dict:
        prompt = f"""
        You are an expert summarizer and fact-checker. Given the following article, do two things:

        1. Determine if the article is relevant to {author} (Answer "Yes" or "No").
        2. If relevant, provide a concise summary of about {max_words} words.

        Article:
        {text}

        Response format:
        Relevance: <Yes/No>
        Summary: <Summary text here>
        """

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
            "top_p": 0.9,
            "max_tokens": 1024,
        }

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    self.base_url,
                    headers=self.headers,
                    json=payload,
                    ssl=ssl_context,
                    timeout=aiohttp.ClientTimeout(total=60),
                ) as response:
                    if response.status == 200:
                        data = await response.json()
                        content = data["choices"][0]["message"]["content"].strip()

                        relevance = "No"
                        summary_text = None
                        for line in content.splitlines():
                            if line.lower().startswith("relevance:"):
                                relevance = line.split(":", 1)[1].strip()
                            elif line.lower().startswith("summary:"):
                                summary_text = line.split(":", 1)[1].strip()

                        return {
                            "summary_text": summary_text
                            if relevance.lower() == "yes"
                            else None,
                            "is_relevant": relevance.lower() == "yes",
                            "model_type": self.model,
                            "success": True,
                        }

                    # Non-200 response
                    error_text = await response.text()
                    return {
                        "summary_text": None,
                        "model_type": self.model,
                        "success": False,
                        "error": f"HTTP {response.status}: {error_text}",
                    }

        except asyncio.TimeoutError:
            logger.error("OpenRouter API request timed out")
            return {
                "summary_text": None,
                "model_type": self.model,
                "success": False,
                "error": "Timeout",
            }
        except Exception as e:
            logger.error(f"OpenRouter summarization failed: {e}")
            return {
                "summary_text": None,
                "model_type": self.model,
                "success": False,
                "error": str(e),
            }


# -------------------------
# Summarization Pipeline
# -------------------------
class SummarizationPipeline:
    def __init__(self, openrouter_api_key: str):
        endpoint = os.getenv("COSMOS_ENDPOINT") or "default_endpoint_here"
        key = os.getenv("COSMOS_KEY") or "default_key_here"
        database_name = os.getenv("COSMOSDB_NAME") or "default_db_here"

        self.articles_container = CosmosDBClient(
            endpoint, key, database_name, "articles"
        )
        self.summarizer = OpenRouterSummarizationModel(openrouter_api_key)

    async def process_articles(self, limit: int = 10, max_words: int = 150):
        raw_articles = self.articles_container.get_documents(limit=limit)
        results = []

        for article in raw_articles:
            content = article.get("content", "").strip()
            if not content or article.get("is_processed"):
                continue

            logger.info(f"Processing article: {article.get('title')}")
            summary_result = await self.summarizer.summarize(
                content, article.get("author", ""), max_words
            )

            if summary_result["success"]:
                # If irrelevant, give a default message
                summary_text = (
                    summary_result["summary_text"]
                    if summary_result["is_relevant"]
                    else "This article is not relevant to the author."
                )

                article["summary"] = {
                    "summary_text": summary_text,
                    "model_type": summary_result["model_type"],
                    "is_relevant": summary_result["is_relevant"],
                }

                article["is_processed"] = True
                article["updated_at"] = datetime.utcnow().isoformat() + "Z"

                self.articles_container.upsert_document(article)
                results.append({"id": article.get("id"), "summary": article["summary"]})
            else:
                logger.warning(
                    f"Failed to summarize article {article.get('id')}: {summary_result.get('error')}"
                )

        return results


# -------------------------
# Main execution
# -------------------------
async def main():
    openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
    if not openrouter_api_key:
        logger.error("Please set OPENROUTER_API_KEY in your .env file")
        return

    pipeline = SummarizationPipeline(openrouter_api_key)
    summarized_results = await pipeline.process_articles(limit=10, max_words=100)

    # Optionally export to JSON
    with open("summaries.json", "w", encoding="utf-8") as f:
        json.dump(summarized_results, f, indent=2, ensure_ascii=False)

    print(f"✅ Completed {len(summarized_results)} summaries.")


if __name__ == "__main__":
    asyncio.run(main())
