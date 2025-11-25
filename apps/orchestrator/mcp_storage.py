import hashlib
import re
import sys
from typing import Any, Optional
from azure.cosmos import CosmosClient, exceptions
from datetime import datetime, timezone
import numpy as np
from dotenv import load_dotenv
import logging
from apps.common.paths import ensure_apps_in_path
import os
import requests

ensure_apps_in_path()
load_dotenv()

from orchestrator.mcp_logger import LoggerMCP  # noqa: E402
from apps.common.yaml_config import mcp_log_cfg  # noqa: E402

CONTAINER_CONFIG = {
    "articles": {
        "id_fields": ["title", "url"],
        "partition_key": "person",
    },
    "users": {
        "id_fields": ["username", "email"],
        "partition_key": "username",
    },
    "financials": {
        "id_fields": ["symbol"],
        "partition_key": "symbol",
    },
    "logs": {"id_fields": ["id"], "partition_key": "session_id"},
    "hnwi": {"id_fields": ["person"], "partition_key": "person"},
    "insights": {
        "id_fields": ["hnwi_name", "updated_at"],
        "partition_key": "hnwi_name",
    },
}


class StorageMCP:
    def __init__(self, cosmos_url: str, cosmos_key: str, db_name: str):
        """Initialize Cosmos DB client and database reference."""
        self.cosmos_client = CosmosClient(cosmos_url, cosmos_key)
        self.db = self.cosmos_client.get_database_client(db_name)

        orchestrator_url = os.getenv("ORCHESTRATOR_URL", "")
        self.notify_url = f"{orchestrator_url}/notify" if orchestrator_url else ""

        log_cfg = mcp_log_cfg.get("mcp_storage", {})

        level_str = log_cfg.get("level").upper() or "INFO"
        logging_level = getattr(logging, level_str, logging.INFO)
        ignored_loggers = log_cfg.get("ignored_loggers") or []
        log_container = log_cfg.get("azure_container") or "logs"

        self.logger = LoggerMCP(
            storage=None,
            container=log_container,
            level=logging_level,
            ignored_loggers=ignored_loggers,
        )
        # Set storage after logger is created
        self.logger._storage = self
        self._is_saving = False

    def generate_id(self, value: str) -> str:
        """
        Generate a deterministic ID based on the input string.
        Replaces illegal Cosmos DB characters (#, ?, /, \\) with '-'.
        """
        if not value:
            raise ValueError("Cannot generate ID from empty value")

        # Create a SHA256 hash of the input
        hash_object = hashlib.sha256(value.encode("utf-8"))
        id_str = hash_object.hexdigest()  # 64-character hex string

        # Sanitize for Cosmos DB
        id_str = re.sub(r"[#?/\\]", "-", id_str)
        return id_str

    def _prepare_cosmos_doc(self, item: dict, container_name: str) -> dict:
        config = CONTAINER_CONFIG.get(container_name, {})
        id_fields = config.get("id_fields", [])
        partition_key_field = config.get("partition_key", "person")

        # Ensure partition key exists
        if partition_key_field not in item or not item[partition_key_field]:
            item[partition_key_field] = "unknown"

        # Generate deterministic ID
        if "id" not in item or not item["id"]:
            id_base = "_".join(str(item.get(f, "")) for f in id_fields).strip()
            item["id"] = self.generate_id(id_base)

        # Sanitize ID
        item["id"] = re.sub(r"[#?/\\]", "-", str(item["id"]))

        return item

    def exists_in_cosmos(self, container_name: str, item: dict) -> bool:
        """
        Checks if an item already exists in Cosmos DB using the deterministic ID.
        """
        container = self.db.get_container_client(container_name)
        clean_item = self._prepare_cosmos_doc(item, container_name)
        # exists_in_cosmos
        return self._is_duplicate(container, clean_item, container_name)

    def get_existing_or_none(self, container_name: str, item: dict) -> dict | None:
        container = self.db.get_container_client(container_name)
        clean_item = self._prepare_cosmos_doc(item, container_name)

        # Determine partition key dynamically
        partition_key_field = CONTAINER_CONFIG.get(container_name, {}).get(
            "partition_key", "source"
        )
        partition_key_value = clean_item.get(partition_key_field, "unknown")

        try:
            stored_item = container.read_item(
                clean_item["id"], partition_key=partition_key_value
            )
            # print(
            #     f"[DEBUG] Found item in Cosmos DB: {stored_item.get('title', stored_item.get('id', 'unknown'))}"
            # )
            self.logger.log(
                level="DEBUG",
                event="existing_item_found",
                intent="[cosmos_get_existing_or_none]",
                message=f"Found item in Cosmos DB: {stored_item.get('title', stored_item.get('id', 'unknown'))}",
            )
            return stored_item
        except exceptions.CosmosResourceNotFoundError:
            # print(f"[DEBUG] Item not found in Cosmos DB for ID: {clean_item['id']}")
            self.logger.log(
                level="INFO",
                event="[cosmos_existing_item_not_found]",
                intent="[cosmos_get_existing_or_none]",
                message=f"Item not found in Cosmos DB for ID: {clean_item['id']}",
            )
            return None
        except exceptions.CosmosHttpResponseError as e:
            # print(f"[cosmos] Error reading item: {e}", file=sys.stderr)
            self.logger.log(
                level="ERROR",
                event="[cosmos_cannot_read_item]",
                intent="[cosmos_get_existing_or_none]",
                message=f"Error reading item: {e}",
                error=str(e),
                exc_info=True,
            )
            return None

    def _is_duplicate(self, container, item: dict, container_name: str) -> bool:
        """
        Check if an item with the same 'id' already exists in the container.
        Returns True if duplicate exists, False otherwise.
        """
        partition_key_field = CONTAINER_CONFIG.get(container_name, {}).get(
            "partition_key", "source"
        )
        partition_key_value = item.get(partition_key_field, "unknown")

        try:
            existing_item = container.read_item(
                item["id"], partition_key=partition_key_value
            )
            if existing_item:
                self.logger.log(
                    level="DEBUG",
                    event="[cosmos_duplicate_found]",
                    intent="[cosmos_is_duplicate]",
                    message=f"Duplicate id {item['id']} found in {container_name}",
                )
                return True
        except exceptions.CosmosResourceNotFoundError:
            self.logger.log(
                level="DEBUG",
                event="[cosmos_duplicate_not_found]",
                intent="[cosmos_is_duplicate]",
                message=f"Item id {item['id']} not found in {container_name}",
            )
            return False
        except exceptions.CosmosHttpResponseError as e:
            self.logger.log(
                level="ERROR",
                event="[cosmos_error_checking_duplicate]",
                intent="[cosmos_is_duplicate]",
                error=str(e),
                exc_info=True,
            )
            # print(f"[cosmos] Error checking duplicate: {e}", file=sys.stderr)
        return False

    def count_items(self, container_name: str) -> int:
        """
        Return the number of items in the given Cosmos DB container.
        Lightweight query for counting documents.
        """
        try:
            container = self.db.get_container_client(container_name)
            query = "SELECT VALUE COUNT(1) FROM c"
            result = list(
                container.query_items(query=query, enable_cross_partition_query=True)
            )
            return int(result[0]) if result else 0
        except exceptions.CosmosHttpResponseError as e:
            self.logger.log(
                level="ERROR",
                event=f"[cosmos_error_count_{container_name}]",
                intent="[cosmos_count_items]",
                error=str(e),
                exc_info=True,
            )
            return 0

    def save_to_container(
        self, data, container_name: str, check_duplicate: bool = True
    ) -> int:
        """
        Save a list of items (or a single item) to the specified Cosmos DB container.
        Skips duplicates based on 'id' if check_duplicate is True.
        Returns: number of new items saved.
        """
        if not data:
            self.logger.log(
                level="DEBUG",
                event="[cosmos_no_data_to_save]",
                intent="[cosmos_save_to_container]",
                message=f"No data to save to {container_name}",
                no_save=True,
            )
            return 0

        container = self.db.get_container_client(container_name)
        items = data if isinstance(data, list) else [data]
        saved = 0

        for item in items:
            clean_item = self._prepare_cosmos_doc(item, container_name)

            if check_duplicate and self._is_duplicate(
                container, clean_item, container_name
            ):
                self.logger.log(
                    level="DEBUG",
                    event="[cosmos_duplicate_skipped]",
                    intent="[cosmos_save_to_container]",
                    message=f"Skipping duplicate item with id: {clean_item['id']}",
                    no_save=True,
                )
                continue

            try:
                container.upsert_item(clean_item)
                saved += 1
            except exceptions.CosmosHttpResponseError as e:
                self.logger.log(
                    level="WARNING",
                    event=f"[cosmos_failed_save_to_{container_name}]",
                    intent="[cosmos_save_to_container]",
                    error=str(e),
                    exc_info=True,
                    no_save=True,
                )
        # Notify backend when a new article is saved

        if container_name == "articles" and self.notify_url and saved > 0:
            try:
                first_item = items[0]
                person = first_item.get("person", "unknown")

                notify_payload = {
                    "person": person,
                    "message": f"New articles available for {person}",
                    "timestamp": datetime.utcnow().isoformat(),
                }

                resp = requests.post(
                    self.notify_url,
                    json=notify_payload,
                    headers={"Content-Type": "application/json"},
                    timeout=10,
                )

                if resp.status_code == 200:
                    self.logger.log(
                        level="INFO",
                        event="[cosmos_notify_success]",
                        intent="[cosmos_save_to_container]",
                        message=f"Notification sent for {clean_item.get('person')}",
                    )
                else:
                    self.logger.log(
                        level="WARNING",
                        event="[cosmos_notify_failed]",
                        intent="[cosmos_save_to_container]",
                        message=f"Notify failed with status {resp.status_code}",
                    )

            except Exception as e:
                self.logger.log(
                    level="ERROR",
                    event="[cosmos_notify_exception]",
                    intent="[cosmos_save_to_container]",
                    error=str(e),
                    exc_info=True,
                )
        self.logger.log(
            level="DEBUG",
            event=f"[cosmos_success_save_to_{container_name}]",
            intent="[cosmos_save_to_container]",
            message=f"Saved {saved} new items to {container_name}",
            no_save=True,
        )

        return saved

    def get_all_articles(
        self,
        person: str,
        skip: int = 0,
        limit: int = 10,
        title_contains: Optional[str] = None,
    ) -> dict:
        """
        Retrieve paginated articles for a specific person from the articles container.

        :param person: Name of the person to retrieve articles for
        :param skip: Number of items to skip (for pagination)
        :param limit: Maximum number of items to return (for pagination)
        :param title_contains: Optional string to filter articles by title (case-insensitive)
        :return: Dictionary containing the list of articles and pagination metadata
        """
        container = self.db.get_container_client("articles")

        # Build the base WHERE clause
        where_clause = "c.person = @person"
        params = [{"name": "@person", "value": person}]

        # Add title filter if provided
        if title_contains:
            where_clause += " AND CONTAINS(LOWER(c.title), LOWER(@title_contains))"
            params.append({"name": "@title_contains", "value": title_contains})

        # Query total count of articles for the person with filters
        count_query = f"""
        SELECT VALUE COUNT(1) FROM c
        WHERE {where_clause}
        """

        # Query paginated articles with filters, ordered by publish_date descending
        # Using string interpolation for OFFSET and LIMIT as they must be literals
        articles_query = f"""
        SELECT * FROM c
        WHERE {where_clause}
        ORDER BY c.publish_date DESC
        OFFSET {int(skip)} LIMIT {int(limit)}
        """
        # No need to add skip/limit to params since they're in the query string

        try:
            # Get total count
            count = list(
                container.query_items(
                    query=count_query,
                    parameters=[{"name": "@person", "value": person}],
                    enable_cross_partition_query=True,
                )
            )[0]

            # Get paginated results
            items = list(
                container.query_items(
                    query=articles_query,
                    parameters=params,
                    enable_cross_partition_query=True,
                )
            )

            return {
                "items": items,
                "total": str(count),  # Convert count to string to match expected type
                "skip": skip,
                "limit": limit,
                "has_more": (skip + len(items)) < count,
            }

        except exceptions.CosmosHttpResponseError as e:
            self.logger.log(
                level="ERROR",
                event="[cosmos_error_container_query]",
                intent="[cosmos_get_all_articles]",
                error=str(e),
                exc_info=True,
            )
            return {
                "items": [],
                "total": 0,
                "skip": skip,
                "limit": limit,
                "has_more": False,
            }

    def get_recent_articles(
        self, person: str, recent_days: int = 7, last_scrape_hours: int = 24
    ) -> dict[str, Any]:
        """
        Retrieve articles for a person if the last scrape was within a given timeframe,
        filtering by UNIX timestamp. If no recent articles are found, returns the top 4 most recent articles.

        :param person: Name of the person
        :param recent_days: How many days back to return articles
        :param last_scrape_hours: How recent the last scrape should be to consider cached articles
        :return: List of articles or top 4 most recent articles if no recent ones found
        """
        container = self.db.get_container_client("articles")

        now_ts = int(datetime.now(timezone.utc).timestamp())
        threshold_ts = now_ts - (recent_days * 24 * 60 * 60)

        # First try to get recent articles
        query = """
        SELECT *
        FROM c
        WHERE c.person = @person
        AND c.publish_date >= @threshold
        ORDER BY c.publish_date DESC
        """
        params = [
            {"name": "@person", "value": person},
            {"name": "@threshold", "value": threshold_ts},
        ]

        try:
            items = list(
                container.query_items(
                    query=query, parameters=params, enable_cross_partition_query=True
                )
            )

            # If we found recent articles, return them
            if items:
                return {"items": items, "are_recent": True, "total": len(items)}

            # If no recent articles, get the top 4 most recent articles regardless of date
            all_time_query = """
            SELECT TOP 4 *
            FROM c
            WHERE c.person = @person
            ORDER BY c.publish_date DESC
            """
            all_time_params = [{"name": "@person", "value": person}]

            items = list(
                container.query_items(
                    query=all_time_query,
                    parameters=all_time_params,
                    enable_cross_partition_query=True,
                )
            )
            return {"items": items, "are_recent": False, "total": len(items)}

        except exceptions.CosmosHttpResponseError as e:
            self.logger.error(
                f"[cosmos_error_container_query] Failed to query articles: {e}"
            )
            return {"items": [], "are_recent": False, "total": 0}

    def get_hnwi_info(self, person: str) -> dict[str, Any]:
        """
        Retrieve background information on a person from Wikipedia.

        :param person: Name of the person
        :return: Dictonary of background information on the person
        """
        if person == "":
            return {}
        container = self.db.get_container_client("hnwi")

        # Query or the person
        query = """
        SELECT * FROM c
        WHERE c.person = @person
        """
        params = [{"name": "@person", "value": person}]

        result: dict[str, Any] = {}

        try:
            query_result = list(
                container.query_items(
                    query=query, parameters=params, enable_cross_partition_query=True
                )
            )
        except exceptions.CosmosHttpResponseError as e:
            print(f"[cosmos] Error finding hnwi: {e}", file=sys.stderr)
        if query_result:
            result = query_result[0]
        return result

    def get_all_hnwi_info(self) -> list[dict[str, Any]]:
        """
        Retrieve all HNWI entries from the 'hnwi' container.
        :return: List of dictionaries with HNWI info
        """
        container = self.db.get_container_client("hnwi")
        try:
            query_result = list(
                container.query_items(
                    query="SELECT * FROM c", enable_cross_partition_query=True
                )
            )
        except exceptions.CosmosHttpResponseError as e:
            self.logger.log(
                level="ERROR",
                event="[cosmos_error_hnwi_query]",
                intent="[cosmos_get_all_hnwi_info]",
                error=str(e),
                exc_info=True,
            )
            return []

        return query_result

    def get_financial_data(self, symbol: str) -> dict[str, Any]:
        """
        Retrieve financial data for a given symbol from the 'financials' container.
        :param symbol: Stock symbol, e.g., 'AAPL'
        :return: Dictionary with financial data or empty dict if not found
        """
        if not symbol:
            return {}

        container = self.db.get_container_client("financials")

        query = """
        SELECT * FROM c
        WHERE c.symbol = @symbol
        """
        params = [{"name": "@symbol", "value": symbol}]

        try:
            query_result = list(
                container.query_items(
                    query=query, parameters=params, enable_cross_partition_query=True
                )
            )
        except exceptions.CosmosHttpResponseError as e:
            # print(
            #     f"[cosmos] Error retrieving financial data for {symbol}: {e}",
            #     file=sys.stderr,
            # )
            self.logger.log(
                level="WARNING",
                event="[cosmos_error_findata_query]",
                intent="[cosmos_get_financial_data]",
                error=str(e),
                exc_info=True,
            )
            return {}

        return query_result[0] if query_result else {}

    def get_all_financials_symbol(self) -> list[str]:
        """
        Retrieve all distinct stock symbols from the 'financials' container.
        :return: List of unique symbols
        """
        container = self.db.get_container_client("financials")

        query = """
        SELECT DISTINCT c.symbol
        FROM c
        """

        try:
            query_result = list(
                container.query_items(query=query, enable_cross_partition_query=True)
            )
            symbols = [item["symbol"] for item in query_result if "symbol" in item]
            return symbols
        except exceptions.CosmosHttpResponseError as e:
            # print(f"[cosmos] Error retrieving all symbols: {e}", file=sys.stderr)
            self.logger.log(
                level="ERROR",
                event="[cosmos_error_finsymbol_query]",
                intent="[cosmos_get_all_financials_symbol]",
                error=str(e),
                exc_info=True,
            )
            return []

    def get_all_saved_advice(self, sid: str) -> list[dict]:
        container = self.db.get_container_client("insights")
        query = """
        SELECT *
        FROM c
        WHERE c.session_id = @sid
        """
        params = [{"name": "@sid", "value": sid}]
        try:
            result = list(
                container.query_items(
                    query=query, parameters=params, enable_cross_partition_query=True
                )
            )
        except exceptions.CosmosHttpResponseError as e:
            print(f"[cosmos] Error finding advice: {e}", file=sys.stderr)
        return result

    def get_all_insights(self) -> list[dict]:
        container = self.db.get_container_client("insights")
        query = "SELECT * FROM c"
        try:
            result = list(
                container.query_items(query=query, enable_cross_partition_query=True)
            )
            self.logger.log(
                level="INFO",
                event="[get_all_insights_executed]",
                message=f"Found {len(result)} insights",
                query=query,
            )
            return result
        except Exception as e:
            self.logger.log(
                level="ERROR",
                event="[get_all_insights_failed]",
                error=str(e),
                exc_info=True,
                query=query,
            )
            return []

    def vector_search_articles(
        self,
        query_embedding: list[float],
        person: str,
        top_k: int = 10,
        content_types: Optional[list[str]] = None,
        similarity_threshold: Optional[float] = None,
    ) -> list[dict]:
        """
        Perform a vector similarity search for articles related to a person,
        using local cosine similarity (no Cosmos DB vector search).

        Args:
            query_embedding: The embedding vector to compare against
            person: Name of the person to filter articles by
            top_k: Maximum number of results to return
            content_types: Optional list of content types to filter by (e.g., ["fact", "forecast"])
            similarity_threshold: Optional minimum similarity score (0-1) for results

        Returns:
            List of matching articles with their similarity scores
        """
        container = self.db.get_container_client("articles")

        # Build base SQL query for Cosmos DB
        query = "SELECT * FROM c WHERE c.person = @person"
        params = [{"name": "@person", "value": person}]

        try:
            # Fetch all candidate articles
            articles = list(
                container.query_items(
                    query=query,
                    parameters=params,
                    enable_cross_partition_query=False,
                )
            )

            if not articles:
                return []

            # Filter by content_type if specified
            if content_types:
                articles = [
                    art
                    for art in articles
                    if isinstance(art.get("summary"), dict)
                    and art["summary"].get("content_type") in content_types
                ]

            # Convert to numpy arrays for fast similarity computation
            query_vec = np.array(query_embedding, dtype=np.float32)
            results = []

            for art in articles:
                emb = np.array(art.get("embedding", []), dtype=np.float32)
                if emb.size == 0:
                    continue

                # Compute cosine similarity
                sim = float(
                    np.dot(query_vec, emb)
                    / (np.linalg.norm(query_vec) * np.linalg.norm(emb))
                )
                if similarity_threshold is None or sim >= similarity_threshold:
                    art["similarity"] = sim
                    results.append(art)

            # Sort by similarity descending
            results.sort(key=lambda x: x["similarity"], reverse=True)

            # Take top_k
            top_results = []
            for art in results[:top_k]:
                top_results.append(
                    {
                        "id": art["id"],
                        "publish_date": art.get("publish_date"),
                        "title": art["title"],
                        "similarity": art["similarity"],
                        "content_type": art.get("summary", {}).get("content_type"),
                    }
                )

            self.logger.log(
                level="INFO",
                event="[vector_search_results_local]",
                intent="[vector_search_articles]",
                num_results=len(top_results),
                results=top_results[:3],
                person=person,
            )

            return top_results

        except Exception as e:
            self.logger.log(
                level="ERROR",
                event="[cosmos_error_vector_search_local]",
                intent="[vector_search_articles]",
                error=str(e),
                exc_info=True,
                person=person,
                query_length=len(query_embedding) if query_embedding else 0,
            )
            raise Exception(f"Error performing local vector search: {str(e)}")

    def query_container(
        self,
        container_name: str,
        query: str | None = None,
        params: list[dict] | None = None,
    ) -> list[dict]:
        """
        Generic helper to run SQL-style queries against a Cosmos container.
        Defaults to returning all documents if no query is provided.
        """
        try:
            container = self.db.get_container_client(container_name)
            # Default query to select all documents
            final_query = query or "SELECT * FROM c"
            items = list(
                container.query_items(
                    query=final_query,
                    parameters=params or [],
                    enable_cross_partition_query=True,
                )
            )
            return items
        except exceptions.CosmosHttpResponseError as e:
            self.logger.log(
                level="ERROR",
                event=f"[cosmos_query_failed_{container_name}]",
                intent="[cosmos_query_container]",
                error=str(e),
                exc_info=True,
            )
            return []
