import json
import os
import subprocess
import logging
from orchestrator.mcp_logger import LoggerMCP
from orchestrator.mcp_storage import StorageMCP
from typing import Any, Dict, Optional, Union
import sys
import time
import ctypes
from ctypes import wintypes
import httpx
from apps.common.paths import ensure_apps_in_path
from dotenv import load_dotenv
from apps.common.log_tools import truncate_log_payload

load_dotenv()
ensure_apps_in_path()

from apps.common.yaml_config import mcp_log_cfg  # noqa: E402

if sys.platform == "win32":
    import msvcrt


class MCPToolError(Exception):
    pass


class MCPHttpClient:
    def __init__(self, name: str, url: str):
        self.name = name
        self.url = url.rstrip("/")
        self.client = httpx.Client(timeout=120.0)
        log_cfg = mcp_log_cfg.get("mcp_client", {})

        cosmos_url = os.getenv("COSMOS_ENDPOINT", "")
        cosmos_key = os.getenv("COSMOS_KEY", "")
        cosmos_db_name = os.getenv("COSMOSDB_NAME", "")
        storage = StorageMCP(cosmos_url, cosmos_key, cosmos_db_name)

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

    def start(self):
        # HTTP services don't need "starting" from the client side
        pass

    def stop(self):
        try:
            self.client.close()
        except Exception as e:
            self.logger.log(
                level="WARNING",
                event="stop",
                intent="mcp_stop",
                message=f"Could not terminate client '{self.name}': {e}",
                entity=None,
            )

    def rpc(self, method: str, params: Dict[str, Any], timeout: float = 120.0) -> Any:
        endpoint = f"{self.url}/{method}"

        try:
            # Call the FastAPI endpoint
            resp = self.client.post(endpoint, json=params, timeout=timeout)

            if resp.status_code != 200:
                # Try to parse error message from server
                try:
                    err_msg = resp.json().get("detail", resp.text)
                except Exception:
                    err_msg = resp.text
                    raise MCPToolError(
                        f"{self.name} HTTP {resp.status_code}: {err_msg}"
                    )

            data = resp.json()

            # Return the inner 'result' if present (Standardizing output)
            return data.get("result", data)

        except httpx.TimeoutException:
            raise MCPToolError(f"{self.name} timed out after {timeout}s")
        except httpx.RequestError as e:
            raise MCPToolError(f"{self.name} connection failed: {str(e)}")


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

        # Debug: show exact launch info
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

    def stop(self) -> None:
        # Capture local variable for safety
        proc = self.p
        if proc:
            try:
                proc.terminate()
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

    def restart(self) -> None:
        """Force kills the current process and starts a fresh one."""
        self.logger.log(
            level="WARNING",
            event=f"mcp_client_{self.name}_restarting",
            intent="mcp_lifecycle",
            message=f"Restarting unresponsive MCP agent: {self.name}",
            entity=None,
        )
        self.stop()  # Kill the old handle
        self.start()  # Spawn a fresh subprocess

        # Give it a split second to initialize if necessary
        time.sleep(1.0)

    def _read_line_windows(self, timeout: float) -> str:
        """
        Windows-specific polling to implement timeout on a pipe read without threads.
        Uses PeekNamedPipe to check for data availability.
        """
        proc = self.p
        if not proc or not proc.stdout:
            raise MCPToolError("Process not active")

        # Get the OS handle for the stdout pipe
        handle = msvcrt.get_osfhandle(proc.stdout.fileno())

        start_time = time.time()

        while (time.time() - start_time) < timeout:
            total_bytes_avail = wintypes.DWORD(0)

            # Peek at the pipe
            success = ctypes.windll.kernel32.PeekNamedPipe(
                wintypes.HANDLE(handle),
                None,
                0,
                None,
                ctypes.byref(total_bytes_avail),
                None,
            )

            # If Peek failed, the process likely closed the pipe
            if not success:
                break

            # If data is available, readline() usually won't block
            if total_bytes_avail.value > 0:
                return proc.stdout.readline()

            # Check if process died while we were waiting
            if proc.poll() is not None:
                break

            # Prevent CPU spin
            time.sleep(0.05)

        raise TimeoutError(f"Timed out waiting for {self.name}")

    def rpc(self, method: str, params: Dict[str, Any], timeout: float = 30.0) -> Any:
        # We attempt the RPC call. If it times out, we restart and try ONE more time.
        max_retries = 2
        attempt = 0

        while attempt <= max_retries:
            try:
                return self._rpc_internal(method, params, timeout)
            except (TimeoutError, MCPToolError) as e:
                # If it's a timeout or a broken pipe, and we haven't retried yet...
                if attempt < max_retries:
                    self.logger.log(
                        level="WARNING",
                        event=f"mcp_client_{self.name}_retry",
                        intent="mcp_rpc",
                        message=f"RPC failed ({e}). Restarting agent and retrying...",
                        entity=None,
                    )
                    self.restart()
                    attempt += 1
                else:
                    # We already retried and it failed again. Give up.
                    raise e

    def _rpc_internal(
        self, method: str, params: Dict[str, Any], timeout: float = 30.0
    ) -> Any:
        """
        Send a JSON RPC request to the subprocess and wait for a single line response.
        Note: Without threading, the 'timeout' parameter is not enforced strictly during the read.
        """
        # ✅ Assign to local variable 'proc' to guarantee Type Safety for MyPy.
        # This fixes the "Item 'None' ... has no attribute 'stdin'" errors.
        proc = self.p

        if not (proc and proc.stdin and proc.stdout):
            self.logger.log(
                level="ERROR",
                event=f"mcp_client_{self.name}_not_started",
                intent="mcp_rpc",
                message=f"{self.name}: not started",
                entity=None,
            )
            raise MCPToolError(f"{self.name}: not started")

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
            # Write request
            proc.stdin.write(payload + "\n")
            proc.stdin.flush()

            # --- Read Response (Windows vs Unix) ---
            if sys.platform == "win32":
                try:
                    line = self._read_line_windows(timeout)
                except TimeoutError:
                    self.logger.log(
                        level="ERROR",
                        event=f"mcp_client_{self.name}_timeout",
                        intent="mcp_rpc",
                        message=f"{self.name}: RPC timed out after {timeout}s",
                        entity=None,
                    )
                    raise TimeoutError(f"{self.name}: RPC timed out after {timeout}s")
            else:
                # Unix/Linux/Mac support selectors on pipes
                import selectors

                sel = selectors.DefaultSelector()
                sel.register(proc.stdout, selectors.EVENT_READ)
                try:
                    events = sel.select(timeout=timeout)
                    if not events:
                        raise TimeoutError()
                    line = proc.stdout.readline()
                except TimeoutError:
                    self.logger.log(
                        level="ERROR",
                        event=f"mcp_client_{self.name}_timeout",
                        intent="mcp_rpc",
                        message=f"{self.name}: RPC timed out after {timeout}s",
                        entity=None,
                    )
                    raise TimeoutError(f"{self.name}: RPC timed out after {timeout}s")
                finally:
                    sel.close()

            # --- Common Processing ---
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
                # Process returned empty string? check stderr safely
                err_output = ""
                if proc.stderr is not None:
                    try:
                        # Reading stderr might block; handled best effort.
                        pass
                    except Exception:
                        pass

                self.logger.log(
                    level="ERROR",
                    event=f"mcp_client_{self.name}_empty_output",
                    intent="mcp_rpc",
                    message=f"MCPProcess.rpc no response: {err_output}",
                    entity=None,
                )
                raise MCPToolError(f"{self.name}: no response (agent may have crashed)")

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
            if proc.stderr is not None:
                try:
                    pass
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
                f"{self.name}: pipe write/read failed: {e}\nStderr:\n{err_output}"
            )

        # Check if data is None or not a dict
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
        # Store both types of clients here
        self.clients: Dict[str, Union[MCPProcess, MCPHttpClient]] = {}

        # Logger setup (keep your existing code)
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

    def register_stdio(
        self,
        name: str,
        cmd: list[str],
        env: Optional[Dict[str, str]] = None,
        cwd: Optional[str] = None,
    ) -> None:
        """Register a subprocess-based agent"""
        self.logger.log(
            level="DEBUG",
            event="mcp_register_stdio",
            message=f"Registering STDIO server '{name}'",
        )
        self.clients[name] = MCPProcess(name, cmd, env, cwd)

    def register_http(self, name: str, url: str) -> None:
        """Register an HTTP-based agent"""
        self.logger.log(
            level="DEBUG",
            event="mcp_register_http",
            message=f"Registering HTTP server '{name}' at {url}",
        )
        self.clients[name] = MCPHttpClient(name, url)

    def start_all(self) -> None:
        self.logger.log(
            level="DEBUG", event="mcp_start_all", message="Starting all MCP clients.."
        )
        for c in self.clients.values():
            c.start()

    def stop_all(self) -> None:
        self.logger.log(
            level="DEBUG", event="mcp_stop_all", message="Stopping all MCP clients.."
        )
        for c in self.clients.values():
            c.stop()

    def call(
        self, name: str, method: str, params: Dict[str, Any], timeout: float = 30.0
    ) -> Any:
        if name not in self.clients:
            raise MCPToolError(f"unknown MCP server '{name}'")

        self.logger.log(
            level="DEBUG",
            event=f"mcp_{name}_call_{method}",
            message=f"MCPRegistry.call -> {name}.{method}",
            meta=truncate_log_payload(
                {"params": params}, max_str_len=100, max_list_len=3
            ),
        )

        # Unified call for both Process and HTTP clients
        return self.clients[name].rpc(method, params, timeout)
