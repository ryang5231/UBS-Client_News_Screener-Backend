import asyncio
import json
import logging
import os
import ssl
from datetime import datetime, timezone
from typing import Dict, List, Optional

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
logging.getLogger("azure.core.pipeline.policies.http_logging_policy").setLevel(
    logging.WARNING
)
logger = logging.getLogger(__name__)


# -------------------------
# Cosmos DB client wrapper
# -------------------------
# class CosmosDBClient:
#     def __init__(
#         self, endpoint: str, key: str, database_name: str, container_name: str
#     ):
#         self.client = CosmosClient(endpoint, key)
#         self.database = self.client.get_database_client(database_name)
#         self.container = self.database.get_container_client(container_name)

#     def get_documents(self, limit: int = 100) -> List[Dict]:
#         """Read documents from the container"""
#         items = list(self.container.read_all_items(max_item_count=limit))
#         return items[:limit]

#     def upsert_document(self, document: Dict):
#         """Insert or update a document"""
#         return self.container.upsert_item(document)


# -------------------------
# OpenRouter summarizer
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

    async def extract_sentiments(
        self, text: str, author: str, max_words: int = 150
    ) -> Dict:
        prompt = f"""
        You are an experienced investment bank advisor tasked with doing background research on
        individuals for the bank to assess their suitability as a potential client for investment banking.

        Below is a collection of multiple news articles and summaries about {author}.
        Consider ALL of them together as a single body of evidence before answering.
        Make sure your answers reflect patterns, consistency, and overall sentiment across ALL articles.

        Articles about {author}:
        ---
        {text}
        ---

        Important: Every answer must be substantiated with references to the specific article(s)
        (e.g., by explicitly citing the article source or context).
        Sources must be cited in the following format:
        [<integer: article_id>, <string: cited portion of the article>]
        (e.g.: "net_worth_sgd_sources": [[1, "Article 1 states 'Musk’s net worth is $250B'"]])
        If no information is available from the articles, clearly state "Information not provided in articles".
        With reference to these combined summaries and your own knowledge, answer the following questions:

        1. What is {author}'s net worth? (Answer in terms of Singapore Dollars).
        2. Determine {author}'s current investment portfolio composition.
        3. List down all associations {author} has with any brand, company, or high net worth individual.
        4. List down all controversies and criminal involvements that have direct or indirect connections with {author}.
        5. Determine {author}'s activeness in making financial investments based on the number of investments made in past year.
        6. List down all financial-related decisions {author} has made in the past year.
        7. Determine the overall public sentiment on {author}.

        After answering the above, also provide:
        a. A rating between 1 (rarely) to 10 (very frequently) on {author}'s likelihood to use your bank's financial services.
        b. A rating between 1 (unlikely) to 10 (very likely) on {author}'s involvement in illegal activity.
        c. A rating between 1 (unlikely) to 10 (very likely) on whether working with {author} will result in reputational damage of your bank.
        d. Based on all the above, a rating between 1 (unsuitable) to 10 (very suitable) on {author}'s suitability as an investment client of your bank.

        Respond ONLY in valid JSON with the following keys:
        {{
            "net_worth_sgd": "string",
            "net_worth_sgd_sources": ["string"],
            "portfolio": "string",
            "portfolio_sources": ["string"],
            "associations": ["string"],
            "associations_sources": ["string"],
            "controversies": ["string"],
            "controversies_sources": ["string"],
            "investment_activeness": "string",
            "investment_activeness_sources": ["string"],
            "financial_decisions": ["string"],
            "financial_decisions_sources": ["string"],
            "public_sentiment": "string",
            "public_sentiment_sources": ["string"],
            "likelihood_to_use_services": number,
            "likelihood_to_use_services_justification": ["string"],
            "illegal_activity_risk": number,
            "illegal_activity_risk_justification": ["string"],
            "reputational_damage_risk": number,
            "reputational_damage_risk_justification": ["string"],
            "overall_suitability": number,
            "overall_suitability_justification": ["string"]
        }}

        Notes:
        - Each key's value must be supported with explicit evidence from the articles whenever available.
        - Use the "sources" array to list the relevant article titles, dates, or contexts that justify your answers.
        - If an answer is not supported by any article, explicitly say so and do not fabricate information.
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

                        cleaned = content.strip()
                        if cleaned.startswith("```"):
                            cleaned = cleaned.strip("`")
                            cleaned = cleaned.replace("json", "", 1).strip()

                        try:
                            result_json = json.loads(cleaned)
                        except json.JSONDecodeError:
                            logger.error(f"[Advisory] Invalid JSON returned: {content}")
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

                    error_text = await response.text()
                    return {
                        "model_type": self.model,
                        "success": False,
                        "error": f"HTTP {response.status}: {error_text}",
                    }

        except asyncio.TimeoutError:
            logger.error("[Advisory] OpenRouter API request timed out")
            return {
                "model_type": self.model,
                "success": False,
                "error": "Timeout",
            }
        except Exception as e:
            logger.error(f"[Advisory] OpenRouter summarization failed: {e}")
            return {
                "model_type": self.model,
                "success": False,
                "error": str(e),
            }


async def process_articles(
    advisor,
    news_articles: List[Dict] = [],
    file_path: Optional[str] = None,
    max_words: int = 200,
):
    results = []
    articles_by_hnwi: Dict[str, List[Dict]] = {}
    logger.debug("[Advisory] Processing articles...")
    if file_path is None and len(news_articles) == 0:
        logger.error(
            "[Advisory] Article source not provided (no file path/Azure source)"
        )
        return
    else:
        if file_path is not None:
            with open(file_path, "r", encoding="utf-8") as f:
                news_articles = json.load(f)
        # Group articles by high net worth individual
        for article in news_articles:
            hnwi_name = article.get("author", "Unknown")
            if hnwi_name not in articles_by_hnwi:
                articles_by_hnwi[hnwi_name] = []
            articles_by_hnwi[hnwi_name].append(article)

    for hnwi_name, articles in articles_by_hnwi.items():
        # Combine all article texts into one context
        combined_text = "\n\n".join(
            [
                f"Title: {a.get('title')}\nContent: {a.get('content')}"
                for a in articles
                if a.get("content")
            ]
        )

        logger.debug(
            "[Advisory] Using %d articles on %s for advice...", len(articles), hnwi_name
        )
        summary_result = await advisor.extract_sentiments(
            combined_text, hnwi_name, max_words
        )

        if summary_result["success"]:
            results.append(
                {
                    "hnwi_name": hnwi_name,
                    "articles_considered": [a.get("id") for a in articles],
                    "advisory": summary_result,
                    "updated_at": datetime.now(timezone.utc).isoformat() + "Z",
                }
            )
        else:
            logger.warning(
                "[Advisory] Failed to use articles to advise on %s: %s",
                hnwi_name,
                summary_result.get("error"),
            )

    logger.debug("[Advisory] Finished processing articles.")
    return results


# -------------------------
# Main execution
# -------------------------
DISPATCH = {"advise": OpenRouterAdvisoryModel.extract_sentiments}


async def main():
    openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
    if not openrouter_api_key:
        logger.error("[Advisory] Please set OPENROUTER_API_KEY in your .env file")
        return

    endpoint = os.getenv("COSMOS_ENDPOINT")
    key = os.getenv("COSMOS_KEY")
    db_name = os.getenv("COSMOSDB_NAME", "fyp-db")
    container_name = os.getenv("COSMOS_CONTAINER", "articles")

    client = CosmosClient(endpoint, key)
    database = client.get_database_client(db_name)
    container = database.get_container_client(container_name)

    # Example query: select all items
    query = "SELECT * FROM c"

    news_articles = list(
        container.query_items(query=query, enable_cross_partition_query=True)
    )

    pipeline = OpenRouterAdvisoryModel(openrouter_api_key)
    # advice = await process_articles(pipeline, file_path="sample_news_summaries.json", max_words=100)
    advice = await process_articles(
        pipeline, news_articles=news_articles, max_words=100
    )

    if advice:
        os.makedirs("results", exist_ok=True)
        with open("results/sentiments_and_advice.json", "w", encoding="utf-8") as f:
            json.dump(advice, f, indent=2, ensure_ascii=False)
        logger.info("[Advisory] Advised Successfully!")
    else:
        logger.warning("[Advisory] Advice generation faced several errors.")


if __name__ == "__main__":
    asyncio.run(main())
