import logging
import time
import uuid
import queue
import threading
from datetime import datetime, timezone
from typing import Any, Dict, Optional


class LoggerMCP:
    """
    LoggerMCP is a simple structured logger for your MCP agent.
    It formats logs as JSON, prints to console, and saves them to Cosmos DB.
    """

    _queue: "queue.Queue[dict[str, Any]]" = queue.Queue()
    _worker_thread: Optional[threading.Thread] = None
    _stop_event = threading.Event()
    _storage = None

    def __init__(
        self,
        storage,
        container: str = "logs",
        level: int = logging.INFO,
        ignored_loggers: Optional[list[str]] = [],
    ):
        """
        :param storage: Instance of StorageMCP for Cosmos DB writes.
        :param container: Cosmos DB container name for logs.
        :param level: Logging level for console output.
        """
        self.container = container
        self.level = level
        if LoggerMCP._storage is None:
            LoggerMCP._storage = storage

        # Start worker thread once
        if LoggerMCP._worker_thread is None:
            LoggerMCP._worker_thread = threading.Thread(
                target=self._worker, daemon=True
            )
            LoggerMCP._worker_thread.start()
        logging.basicConfig(
            level=level,
            format="%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        if ignored_loggers:
            for logger in ignored_loggers:
                logging.getLogger(logger).setLevel(logging.WARNING)
        self.logger = logging.getLogger(f"LoggerMCP[{container}]")

    def log(
        self,
        level: str,
        event: str,
        session_id: Optional[str] = "default",
        user_input: Optional[str] = None,
        intent: Optional[str] = None,
        entity: Optional[str] = None,
        latency_ms: Optional[int] = None,
        error: Optional[str] = None,
        meta: Optional[Dict[str, Any]] = None,
        message: Optional[str] = None,
        no_save: bool = False,
        **extra_fields,
    ):
        """
        Log an event to console and Cosmos DB.
        """
        log_item = {
            "id": str(uuid.uuid4()),
            "timestamp": datetime.now(timezone.utc).isoformat() + "Z",
            "level": level.upper(),
            "event": event,
            "session_id": session_id,
            "user_input": user_input,
            "intent": intent,
            "entity": entity,
            "latency_ms": latency_ms,
            "error": error,
            "meta": meta or {},
            "message": message,
            "container": self.container,
            "no_save": no_save,
            **extra_fields,
        }

        # Print to console
        parts = [event]

        if session_id:
            parts.append(session_id[:10])
        if message:
            parts.append(message)
        parts.append(
            f"entity={entity} intent={intent} latency={latency_ms}ms error={error}"
        )

        if meta:
            parts.append(str(meta))
        console_message = " | ".join(parts)

        self.logger.log(
            getattr(logging, level.upper(), logging.INFO),
            console_message,
        )

        # Enqueue (container is inside log_item)
        # don't enqueue logs
        if not no_save:
            LoggerMCP._queue.put(log_item)

    @classmethod
    def _worker(cls):
        batch = []
        last_flush = time.time()
        while not cls._stop_event.is_set():
            try:
                item = cls._queue.get(timeout=1)
                batch.append(item)
            except queue.Empty:
                pass

            if batch and (len(batch) >= 20 or time.time() - last_flush > 5):
                try:
                    # Group logs by container
                    by_container: Dict[str, list] = {}
                    for log in batch:
                        if not log.get("no_save", False):
                            # Remove the no_save flag before saving
                            clean_log = {k: v for k, v in log.items() if k != "no_save"}
                            by_container.setdefault(log["container"], []).append(
                                clean_log
                            )

                    for container, logs in by_container.items():
                        cls._storage.save_to_container(
                            logs, container, check_duplicate=False
                        )
                except Exception as e:
                    print(f"Failed to save logs batch: {e}")
                batch.clear()
                last_flush = time.time()

    @classmethod
    def flush(cls):
        if cls._storage is None:
            print("[LoggerMCP] Cannot flush: storage not initialized")
            return

        cls._stop_event.set()
        remaining = list(cls._queue.queue)
        if remaining:
            print(f"[LoggerMCP] Flushing {len(remaining)} remaining logs...")
            try:
                by_container: Dict[str, list] = {"logs": []}
                for log in remaining:
                    container = log.get("container") or "logs"

                    # create list if key don't exist
                    by_container.setdefault(container, []).append(log)
                for container, logs in by_container.items():
                    cls._storage.save_to_container(
                        logs, container, check_duplicate=False
                    )
            except Exception as e:
                print(f"[LoggerMCP] {cls._storage} failed to flush remaining logs: {e}")
            finally:
                print("[LoggerMCP] Queue emptied.")
                remaining.clear()

    @classmethod
    def stop(cls):
        """Stop the worker thread after flushing remaining logs."""
        cls.flush()  # flush any remaining logs first
        cls._stop_event.set()
        if cls._worker_thread and cls._worker_thread.is_alive():
            cls._worker_thread.join(timeout=5)
            print("[LoggerMCP] Worker thread stopped.")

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
