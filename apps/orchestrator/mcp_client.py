import json
import os
import subprocess
from typing import Any, Dict, Optional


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
        # print(f"[DEBUG] Launching MCP process '{self.name}' with: {self.cmd} CWD={self.cwd}")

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
                print(f"[WARN] Could not terminate process '{self.name}': {e}")

    def rpc(self, method: str, params: Dict[str, Any], timeout: float = 30.0) -> Any:
        """
        Send a JSON RPC request to the subprocess and wait for a single line response.
        """
        if not (self.p and self.p.stdin and self.p.stdout):
            raise MCPToolError(f"{self.name}: not started")

        payload = json.dumps({"method": method, "params": params})
        # print(f"[TRACE] MCPProcess.rpc SENDING to {self.name}: {payload}")

        try:
            # Write to process
            self.p.stdin.write(payload + "\n")
            self.p.stdin.flush()

            # Read single line JSON response
            line = self.p.stdout.readline()
            # print(f"[TRACE] MCPProcess.rpc RAW STDOUT from {self.name}: {line!r}")

            if not line.strip():
                # Process didn't return anything, grab stderr for debugging
                err_output = ""
                if self.p.stderr is not None:
                    try:
                        err_output = self.p.stderr.read() or ""
                    except Exception:
                        pass

                # print(f"[ERROR] MCPProcess.rpc no response. STDERR:\n{err_output}")
                raise MCPToolError(
                    f"{self.name}: no response (agent may have crashed). Stderr:\n{err_output}"
                )

            # Parse JSON
            data = json.loads(line)
        except json.JSONDecodeError as e:
            print(f"[ERROR] JSONDecodeError - Raw line: {line}")
            raise MCPToolError(f"{self.name}: bad JSON: {line}") from e
        except OSError as e:
            err_output = ""
            if self.p.stderr is not None:
                try:
                    err_output = self.p.stderr.read() or ""
                except Exception:
                    pass
            print(f"[ERROR] Pipe failure writing to {self.name}. STDERR:\n{err_output}")
            raise MCPToolError(
                f"{self.name}: pipe write/read failed: {e}\nStderr:\n{err_output}"
            )

        # Handle error response
        if "error" in data:
            print(f"[ERROR] {self.name} returned error: {data['error']}")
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
        # print(f"[DEBUG] Registering MCP server '{name}' with cmd={cmd} cwd={cwd}")
        self.procs[name] = MCPProcess(name, cmd, env, cwd)

    def start_all(self) -> None:
        # print("[DEBUG] Starting all MCP processes...")
        for p in self.procs.values():
            p.start()

    def stop_all(self) -> None:
        # print("[DEBUG] Stopping all MCP processes...")
        for p in self.procs.values():
            p.stop()

    def call(
        self, name: str, method: str, params: Dict[str, Any], timeout: float = 30.0
    ) -> Any:
        if name not in self.procs:
            raise MCPToolError(f"unknown MCP server '{name}'")

        # print(f"[TRACE] MCPRegistry.call -> {name}.{method} params={params}")
        return self.procs[name].rpc(method, params, timeout)
