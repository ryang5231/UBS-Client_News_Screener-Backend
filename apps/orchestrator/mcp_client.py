import json
import os
import subprocess
import logging
import threading  # ✅ NEW: Required for background reading
import queue  # ✅ NEW: Required for timeout management
from orchestrator.mcp_logger import LoggerMCP
from orchestrator.mcp_storage import StorageMCP
from typing import Any, Dict, Optional
from apps.common.paths import ensure_apps_in_path
from dotenv import load_dotenv
from apps.common.log_tools import truncate_log_payload

load_dotenv()
ensure_apps_in_path()

from apps.common.yaml_config import mcp_log_cfg  # noqa: E402


class MCPToolError(Exception):
    pass


class MCPProcess:
    def __init__(
        self,
        name: str,
        cmd: list[str],
        env: Optional[Dict[str, str]] = None,
        cwd: Optional[str] = None,
    ):
        self.name, self.cmd = name, cmd
        base_env = os.environ.copy()
        merged = {**base_env, **(env or {})}

        # Expand env vars in values
        self.env = {
            k: os.path.expandvars(v) if isinstance(v, str) else v
            for k, v in merged.items()
        }
        self.cwd = os.path.expandvars(cwd) if cwd else None
        self.p: Optional[subprocess.Popen[str]] = None  # subprocess handle

        # ✅ NEW: Queue for handling stdout lines asynchronously
        self._q: queue.Queue = queue.Queue()
        self._reader_thread: Optional[threading.Thread] = None

        # --- Logger setup ---
        cosmos_url = os.getenv("COSMOS_ENDPOINT", "")
        cosmos_key = os.getenv("COSMOS_KEY", "")
        cosmos_db_name = os.getenv("COSMOSDB_NAME", "")
        storage = StorageMCP(cosmos_url, cosmos_key, cosmos_db_name)

        log_cfg = mcp_log_cfg.get("mcp_client", {})

        level_str = log_cfg.get("level").upper() or "INFO"
        logging_level = getattr(logging, level_str, logging.INFO)
        ignored_loggers = log_cfg.get("ignored_loggers") or []
        log_container = log_cfg.get("azure_container") or "logs"

        self.logger = LoggerMCP(
            storage=storage,
            container=log_container,
            level=logging_level,
            ignored_loggers=ignored_loggers,
        )

    def start(self) -> None:
        if self.p:
            return

        # ✅ Debug: show exact launch info
        self.logger.log(
            level="DEBUG",
            event="startup",
            message=f"Launching MCP process '{self.name}' with: {self.cmd} CWD={self.cwd}",
            intent="mcp_startup",
            entity=None,
        )

        # Ensure unbuffered IO for Python agents
        if "PYTHONUNBUFFERED" not in self.env:
            self.env["PYTHONUNBUFFERED"] = "1"

        # Launch the subprocess
        self.p = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,  # ensures we get strings, not bytes
            bufsize=1,  # line-buffered
            cwd=self.cwd,
            env=self.env,
        )

        # ✅ NEW: Start background thread to read stdout
        # We must read stdout in a thread so the main thread doesn't block forever
        self._reader_thread = threading.Thread(target=self._read_loop, daemon=True)
        self._reader_thread.start()

    # ✅ NEW: Internal loop to feed the queue
    def _read_loop(self):
        """Reads stdout line-by-line and puts them in the queue."""
        try:
            if not self.p or not self.p.stdout:
                return

            # Iterate over stdout lines. This blocks until a line is received or process exits.
            for line in self.p.stdout:
                self._q.put(line)

            # If loop finishes, process has closed stdout (died/exited)
            self._q.put(None)  # Sentinel for EOF
        except Exception:
            # Log or handle stream crash
            pass

    def stop(self) -> None:
        if self.p:
            try:
                self.p.terminate()
                # self.p.wait(timeout=5) # Optional: wait for clean exit
            except Exception as e:
                self.logger.log(
                    level="WARNING",
                    event="stop",
                    intent="mcp_stop",
                    message=f"Could not terminate process '{self.name}': {e}",
                    entity=None,
                )
            finally:
                self.p = None

    def rpc(self, method: str, params: Dict[str, Any], timeout: float = 30.0) -> Any:
        """
        Send a JSON RPC request to the subprocess and wait for a single line response.
        """
        if not (self.p and self.p.stdin):
            self.logger.log(
                level="ERROR",
                event=f"mcp_client_{self.name}_not_started",
                intent="mcp_rpc",
                message=f"{self.name}: not started",
                entity=None,
            )
            raise MCPToolError(f"{self.name}: not started")

        # 1. Clean up queue from any previous garbage/logs to ensure we get the FRESH response
        # (Optional but recommended if the agent is chatty)
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break

        payload = json.dumps({"method": method, "params": params})
        self.logger.log(
            level="DEBUG",
            event=f"mcp_client_{self.name}_send",
            intent="mcp_rpc",
            message=f"MCPProcess.rpc SENDING to {self.name}: ",
            entity=None,
            meta=truncate_log_payload(
                {"payload": payload}, max_str_len=100, max_list_len=3
            ),
        )

        try:
            # Write to process
            self.p.stdin.write(payload + "\n")
            self.p.stdin.flush()

            # ✅ NEW: Read from Queue with Timeout
            try:
                line = self._q.get(block=True, timeout=timeout)
            except queue.Empty:
                # This captures the timeout logic!
                self.logger.log(
                    level="ERROR",
                    event=f"mcp_client_{self.name}_timeout",
                    intent="mcp_rpc",
                    message=f"MCPProcess.rpc timed out after {timeout}s",
                    entity=None,
                )
                raise MCPToolError(f"{self.name}: timed out after {timeout}s")

            # Check for EOF sentinel
            if line is None:
                raise MCPToolError(f"{self.name}: process ended unexpectedly")

            self.logger.log(
                level="DEBUG",
                event=f"mcp_client_{self.name}_output",
                intent="mcp_rpc",
                message=f"MCPProcess.rpc RAW STDOUT from {self.name}:",
                entity=None,
                meta=truncate_log_payload(
                    {"result": line}, max_str_len=100, max_list_len=3
                ),
            )

            if not line.strip():
                # Process returned empty string? check stderr
                err_output = ""
                if self.p.stderr is not None:
                    try:
                        err_output = self.p.stderr.read() or ""
                    except Exception:
                        pass

                self.logger.log(
                    level="ERROR",
                    event=f"mcp_client_{self.name}_empty_output",
                    intent="mcp_rpc",
                    message=f"MCPProcess.rpc no response: {err_output}",
                    entity=None,
                )
                raise MCPToolError(f"{self.name}: received empty line response")

            # Parse JSON
            data = json.loads(line)
        except json.JSONDecodeError as e:
            self.logger.log(
                level="ERROR",
                event=f"mcp_client_{self.name}_json_decode_error",
                intent="mcp_rpc",
                message=f"JSONDecodeError - Raw line: {line}",
                entity=None,
            )
            raise MCPToolError(f"{self.name}: bad JSON: {line}") from e
        except OSError as e:
            err_output = ""
            if self.p.stderr is not None:
                try:
                    err_output = self.p.stderr.read() or ""
                except Exception:
                    pass
            self.logger.log(
                level="ERROR",
                event=f"mcp_client_{self.name}_pipe_write_fail",
                intent="mcp_rpc",
                message=f"Pipe failure writing to {self.name}. STDERR:\n{err_output}",
                entity=None,
            )
            raise MCPToolError(
                f"{self.name}: pipe write failed: {e}\nStderr:\n{err_output}"
            )

        # Check if data is None or not a dict (could happen if JSON was "null" or non-object)
        if data is None:
            self.logger.log(
                level="ERROR",
                event=f"mcp_client_{self.name}_null_resp",
                intent="mcp_rpc",
                message=f"{self.name} returned null response",
                entity=None,
            )
            raise MCPToolError(f"{self.name}: returned null response")

        if not isinstance(data, dict):
            self.logger.log(
                level="ERROR",
                event=f"mcp_client_{self.name}_non_dict_resp",
                intent="mcp_rpc",
                message=f"{self.name} returned {type(data)} response: {data}",
                entity=None,
            )
            raise MCPToolError(
                f"{self.name}: expected JSON object, got {type(data).__name__}: {data}"
            )

        # Handle error response
        if "error" in data:
            self.logger.log(
                level="ERROR",
                event=f"mcp_client_{self.name}_err_resp",
                intent="mcp_rpc",
                message=f"{self.name} returned error: {data['error']}",
                entity=None,
            )
            raise MCPToolError(f"{self.name}: {data['error']}")

        return data.get("result", data)


class MCPRegistry:
    def __init__(self):
        self.procs: Dict[str, MCPProcess] = {}

        # --- Logger setup ---
        cosmos_url = os.getenv("COSMOS_ENDPOINT", "")
        cosmos_key = os.getenv("COSMOS_KEY", "")
        cosmos_db_name = os.getenv("COSMOSDB_NAME", "")
        storage = StorageMCP(cosmos_url, cosmos_key, cosmos_db_name)

        log_cfg = mcp_log_cfg.get("mcp_client", {})

        level_str = log_cfg.get("level").upper() or "INFO"
        logging_level = getattr(logging, level_str, logging.INFO)
        ignored_loggers = log_cfg.get("ignored_loggers") or []
        log_container = log_cfg.get("azure_container") or "logs"

        self.logger = LoggerMCP(
            storage=storage,
            container=log_container,
            level=logging_level,
            ignored_loggers=ignored_loggers,
        )

    def register(
        self,
        name: str,
        cmd: list[str],
        env: Optional[Dict[str, str]] = None,
        cwd: Optional[str] = None,
    ) -> None:
        self.logger.log(
            level="DEBUG",
            event="mcp_register",
            intent=f"mcp_reg_{name}",
            message=f"Registering MCP server '{name}' with cmd={cmd} cwd={cwd}",
            entity=None,
        )
        self.procs[name] = MCPProcess(name, cmd, env, cwd)

    def start_all(self) -> None:
        self.logger.log(
            level="DEBUG",
            event="mcp_start_all",
            intent="mcp_reg",
            message="Starting all MCP processes..",
            entity=None,
        )
        for p in self.procs.values():
            p.start()

    def stop_all(self) -> None:
        self.logger.log(
            level="DEBUG",
            event="mcp_stop_all",
            intent="mcp_reg",
            message="Stopping all MCP processes..",
            entity=None,
        )
        for p in self.procs.values():
            p.stop()

    def call(
        self, name: str, method: str, params: Dict[str, Any], timeout: float = 30.0
    ) -> Any:
        if name not in self.procs:
            raise MCPToolError(f"unknown MCP server '{name}'")

        self.logger.log(
            level="DEBUG",
            event=f"mcp_{name}_call_{method}",
            intent="mcp_reg",
            message=f"MCPRegistry.call -> {name}.{method}",
            entity=None,
            meta=truncate_log_payload(
                {"params": params}, max_str_len=100, max_list_len=3
            ),
        )
        return self.procs[name].rpc(method, params, timeout)
