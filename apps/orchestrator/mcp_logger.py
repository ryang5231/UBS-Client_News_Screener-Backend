import logging
import time
import uuid
from datetime import datetime
from typing import Any, Dict, Optional


class LoggerMCP:
    """
    LoggerMCP is a simple structured logger for your MCP agent.
    It formats logs as JSON, prints to console, and saves them to Cosmos DB.
    """

    def __init__(self, storage, container: str = "logs", level: int = logging.INFO):
        """
        :param storage: Instance of StorageMCP for Cosmos DB writes.
        :param container: Cosmos DB container name for logs.
        :param level: Logging level for console output.
        """
        self.storage = storage
        self.container = container
        logging.basicConfig(
            level=level,
            format="%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        self.logger = logging.getLogger("LoggerMCP")

    def log(
        self,
        level: str,
        event: str,
        session_id: str,
        user_input: Optional[str] = None,
        intent: Optional[str] = None,
        entity: Optional[str] = None,
        latency_ms: Optional[int] = None,
        error: Optional[str] = None,
        meta: Optional[Dict[str, Any]] = None,
        **extra_fields,
    ):
        """
        Log an event to console and Cosmos DB.
        """
        log_item = {
            "id": str(uuid.uuid4()),
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": level.upper(),
            "event": event,
            "session_id": session_id,
            "user_input": user_input,
            "intent": intent,
            "entity": entity,
            "latency_ms": latency_ms,
            "error": error,
            "meta": meta or {},
            **extra_fields,
        }

        # Print to console
        self.logger.log(
            getattr(logging, level.upper(), logging.INFO),
            f"{event} | entity={entity} intent={intent} latency={latency_ms}ms error={error}",
        )

        # Save to Cosmos DB

        try:
            # Don't check duplicates for logs
            self.storage.save_to_container(
                [log_item], self.container, check_duplicate=False
            )
        except Exception as e:
            self.logger.error(f"Failed to save log to Cosmos DB: {e}")

    def time_block(self, event: str, session_id: str, **kwargs):
        """
        Context manager for timing a block of code.
        Usage:
            with logger.time_block("summarize", "session1", entity="Tesla"):
                # code block
        """

        class TimerContext:
            def __enter__(inner_self):
                inner_self.start = time.time()
                return inner_self

            def __exit__(inner_self, exc_type, exc_value, traceback):
                latency_ms = int((time.time() - inner_self.start) * 1000)
                error_msg = str(exc_value) if exc_value else None
                self.log(
                    "ERROR" if exc_type else "INFO",
                    event,
                    session_id,
                    latency_ms=latency_ms,
                    error=error_msg,
                    **kwargs,
                )

        return TimerContext()
