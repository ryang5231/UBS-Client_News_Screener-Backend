import json
import os
import subprocess
import logging
from typing import Any, Dict, Optional

# -------------------------
# Logging
# -------------------------
logging.basicConfig(level=logging.INFO)
logging.getLogger("azure.core.pipeline.policies.http_logging_policy").setLevel(
    logging.WARNING
)
logger = logging.getLogger(__name__)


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

    def start(self) -> None:
        if self.p:
            return

        # ✅ Debug: show exact launch info
        logger.debug(
            "[MCP Client] Launching MCP process '%s' with: %s CWD=%s",
            self.name,
            self.cmd,
            self.cwd,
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
        if self.p:
            try:
                self.p.terminate()
            except Exception as e:
                logger.warning(
                    f"[MCP Client] Could not terminate process '{self.name}': {e}"
                )

    def rpc(self, method: str, params: Dict[str, Any], timeout: float = 30.0) -> Any:
        """
        Send a JSON RPC request to the subprocess and wait for a single line response.
        """
        if not (self.p and self.p.stdin and self.p.stdout):
            raise MCPToolError(f"{self.name}: not started")

        payload = json.dumps({"method": method, "params": params})
        logger.debug(
            "[MCP Client] Trace: MCPProcess.rpc SENDING to %s: %s", self.name, payload
        )

        try:
            # Write to process
            self.p.stdin.write(payload + "\n")
            self.p.stdin.flush()

            # Read single line JSON response
            line = self.p.stdout.readline()
            logger.debug(
                "[MCP Client] Trace: MCPProcess.rpc RAW STDOUT from %s: %r",
                self.name,
                line,
            )

            # Also log to console for easier debugging
            print(f"[MCP DEBUG] {self.name} response: {line.strip()}")

            if not line.strip():
                # Process didn't return anything, grab stderr for debugging
                err_output = ""
                if self.p.stderr is not None:
                    try:
                        err_output = self.p.stderr.read() or ""
                    except Exception:
                        pass

                logger.error("[MCP Client] MCPProcess.rpc no response: %s", err_output)
                raise MCPToolError(
                    f"{self.name}: no response (agent may have crashed). Stderr:\n{err_output}"
                )

            # Parse JSON
            data = json.loads(line)
        except json.JSONDecodeError as e:
            logger.error("[MCP Client] JSONDecodeError - Raw line: %s", line)
            raise MCPToolError(f"{self.name}: bad JSON: {line}") from e
        except OSError as e:
            err_output = ""
            if self.p.stderr is not None:
                try:
                    err_output = self.p.stderr.read() or ""
                except Exception:
                    pass
            logger.error(
                "[MCP Client] Pipe failure writing to %s. STDERR:\n%s",
                self.name,
                err_output,
            )
            raise MCPToolError(
                f"{self.name}: pipe write/read failed: {e}\nStderr:\n{err_output}"
            )

        # Check if data is None or not a dict (could happen if JSON was "null" or non-object)
        if data is None:
            logger.error("[MCP Client] %s returned null response", self.name)
            raise MCPToolError(f"{self.name}: returned null response")

        if not isinstance(data, dict):
            logger.error(
                "[MCP Client] %s returned non-object response: %s", self.name, data
            )
            raise MCPToolError(
                f"{self.name}: expected JSON object, got {type(data).__name__}: {data}"
            )

        # Handle error response
        if "error" in data:
            logger.error("[MCP Client] %s returned error: %s", self.name, data["error"])
            raise MCPToolError(f"{self.name}: {data['error']}")

        # ✅ FIX: return the whole object if "result" key missing
        return data.get("result", data)


class MCPRegistry:
    def __init__(self):
        self.procs: Dict[str, MCPProcess] = {}

    def register(
        self,
        name: str,
        cmd: list[str],
        env: Optional[Dict[str, str]] = None,
        cwd: Optional[str] = None,
    ) -> None:
        logger.debug(
            "[MCP Client] Registering MCP server '%s' with cmd=%s cwd=%s",
            name,
            cmd,
            cwd,
        )
        self.procs[name] = MCPProcess(name, cmd, env, cwd)

    def start_all(self) -> None:
        logger.debug("[MCP Client] Starting all MCP processes...")
        for p in self.procs.values():
            p.start()

    def stop_all(self) -> None:
        logger.debug("[MCP Client] Stopping all MCP processes...")
        for p in self.procs.values():
            p.stop()

    def call(
        self, name: str, method: str, params: Dict[str, Any], timeout: float = 30.0
    ) -> Any:
        if name not in self.procs:
            raise MCPToolError(f"unknown MCP server '{name}'")

        logger.debug(
            "[MCP Client] Trace MCPRegistry.call -> %s.%s params=%s",
            name,
            method,
            params,
        )
        return self.procs[name].rpc(method, params, timeout)
