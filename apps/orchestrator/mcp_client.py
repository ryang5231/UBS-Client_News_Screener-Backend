import json
import os
import subprocess
from subprocess import TimeoutExpired
from typing import Any, Dict, Optional


class MCPToolError(Exception): ...


class MCPProcess:
    def __init__(self, name: str, cmd: list[str], env: Optional[Dict[str, str]] = None):
        self.name, self.cmd = name, cmd
        self.env = {**os.environ, **(env or {})}
        self.p: Optional[subprocess.Popen] = None

    def start(self):
        if self.p:
            return
        self.p = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def stop(self, wait: float = 2.0) -> None:
        """Attempt to gracefully stop the process, then force-kill if needed."""
        p = self.p
        if not p:
            return
        try:
            p.terminate()
            try:
                p.wait(timeout=wait)
            except TimeoutExpired:
                p.kill()
                p.wait(timeout=wait)
        except (OSError, ValueError):
            # Process may already be gone or handle invalid
            pass
        finally:
            self.p = None

    def rpc(self, method: str, params: Dict[str, Any], timeout: float = 30.0) -> Any:
        if not (self.p and self.p.stdin and self.p.stdout):
            raise MCPToolError(f"{self.name}: not started")
        msg = {"method": method, "params": params}
        self.p.stdin.write(json.dumps(msg) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise MCPToolError(f"{self.name}: no response")
        try:
            data = json.loads(line)
        except json.JSONDecodeError as e:
            raise MCPToolError(f"{self.name}: bad JSON: {line}") from e
        if "error" in data:
            raise MCPToolError(f"{self.name}: {data['error']}")
        return data.get("result")


class MCPRegistry:
    def __init__(self):
        self.procs: Dict[str, MCPProcess] = {}

    def register(self, name: str, cmd: list[str], env: Dict[str, str] | None = None):
        self.procs[name] = MCPProcess(name, cmd, env)

    def start_all(self):
        for p in self.procs.values():
            p.start()

    def stop_all(self):
        for p in self.procs.values():
            p.stop()

    def call(
        self, name: str, method: str, params: Dict[str, Any], timeout: float = 30.0
    ):
        if name not in self.procs:
            raise MCPToolError(f"unknown MCP server '{name}'")
        return self.procs[name].rpc(method, params, timeout)
