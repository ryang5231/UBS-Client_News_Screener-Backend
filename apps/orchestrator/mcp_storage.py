import re
import sys
from uuid import uuid4
import logging
from azure.cosmos import CosmosClient, exceptions

# -------------------------
# Logging
# -------------------------
logging.basicConfig(level=logging.INFO)
logging.getLogger("azure.core.pipeline.policies.http_logging_policy").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


class StorageMCP:
    def __init__(self, cosmos_url: str, cosmos_key: str, db_name: str):
        """Initialize Cosmos DB client and database reference."""
        self.cosmos_client = CosmosClient(cosmos_url, cosmos_key)
        self.db = self.cosmos_client.get_database_client(db_name)

    def _prepare_cosmos_doc(self, item: dict) -> dict:
        """
        Ensure the document has a valid 'id' and partition key before saving to CosmosDB.
        """
        # 1. Ensure an 'id' exists
        if "id" not in item or not item["id"]:
            item["id"] = str(uuid4())

        # 2. Sanitize 'id' to remove illegal characters (#, ?, /, \)
        item["id"] = re.sub(r"[#?/\\]", "-", str(item["id"]))

        # 3. Ensure partition key exists — Cosmos container likely uses `/source`
        if "source" not in item or not item["source"]:
            item["source"] = "unknown"

        return item

    def save_to_container(self, data, container_name: str):
        """
        Save a list of items (or a single item) to the specified Cosmos DB container.
        Uses upsert_item to avoid duplicates.
        Skips items whose 'summary_text' contains an error.
        """
        if not data:
            logger.warning(f"[MCP CosmosDB] No data to save to {container_name}", file=sys.stderr)
            return

        container = self.db.get_container_client(container_name)
        items = data if isinstance(data, list) else [data]
        saved = 0

        for item in items:
            summary_text = item.get("summary_text", "")

            # Skip invalid summaries
            if "[error" in summary_text.lower():
                logger.error(
                    "[MCP CosmosDB] Skipping item due to summarization error: %s", summary_text
                )
                continue

            # ✅ Prepare and clean document before saving
            clean_item = self._prepare_cosmos_doc(item)

            try:
                # print(f"[DEBUG] Saving item to Cosmos: {clean_item}", file=sys.stderr)
                container.upsert_item(clean_item)  # avoids duplicates
                saved += 1
            except exceptions.CosmosHttpResponseError as e:
                logger.error("[MCP CosmosDB] Failed to save item: %s", e, exc_info=True)

        logger.info("[MCP CosmosDB] Saved %d items to %s", saved, container_name)
