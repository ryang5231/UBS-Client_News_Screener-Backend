import sys

from azure.cosmos import CosmosClient, exceptions


class StorageMCP:
    def __init__(self, cosmos_url: str, cosmos_key: str, db_name: str):
        """Initialize Cosmos DB client and database reference."""
        self.cosmos_client = CosmosClient(cosmos_url, cosmos_key)
        self.db = self.cosmos_client.get_database_client(db_name)

    def save_to_container(self, data, container_name: str):
        """
        Save a list of items (or a single item) to the specified Cosmos DB container.
        Uses upsert_item to avoid duplicates.
        Skips items whose 'summary_text' contains an error.
        """
        if not data:
            print(f"[cosmos] No data to save to {container_name}", file=sys.stderr)
            return

        container = self.db.get_container_client(container_name)
        items = data if isinstance(data, list) else [data]
        saved = 0

        for item in items:
            summary_text = item.get("summary_text", "")
            if "[error" in summary_text.lower():  # skip items with errors
                print(
                    f"[cosmos] Skipping item due to summarization error: {summary_text}",
                    file=sys.stderr,
                )
                continue

            try:
                container.upsert_item(item)  # avoids duplicates
                saved += 1
            except exceptions.CosmosHttpResponseError as e:
                print(f"[cosmos] Failed to save item: {e}", file=sys.stderr)

        print(f"[cosmos] Saved {saved} items to {container_name}", file=sys.stderr)
