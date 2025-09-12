import json
import os
import subprocess
from typing import Any, Dict, Optional


class MCPToolError(Exception): ...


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
        self.env = {
            k: os.path.expandvars(v) if isinstance(v, str) else v
            for k, v in merged.items()
        }
        self.cwd = os.path.expandvars(cwd) if cwd else None
        # text=True ensures str streams
        self.p: Optional[subprocess.Popen[str]] = None

    def start(self) -> None:
        if self.p:
            return
        # Ensure unbuffered IO for Python agents
        if "PYTHONUNBUFFERED" not in self.env:
            self.env["PYTHONUNBUFFERED"] = "1"
        self.p = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            cwd=self.cwd,  # important on Windows
            env=self.env,
        )

    def stop(self) -> None:
        if self.p:
            try:
                self.p.terminate()
            except Exception:
                pass

    def rpc(self, method: str, params: Dict[str, Any], timeout: float = 30.0) -> Any:
        if not (self.p and self.p.stdin and self.p.stdout):
            raise MCPToolError(f"{self.name}: not started")

        try:
            self.p.stdin.write(json.dumps({"method": method, "params": params}) + "\n")
            self.p.stdin.flush()
            line = self.p.stdout.readline()
            if not line:
                # surface agent stderr to help debugging
                err = ""
                err_stream = self.p.stderr
                if err_stream is not None:
                    try:
                        err = err_stream.read() or ""
                    except Exception:
                        pass
                raise MCPToolError(
                    f"{self.name}: no response (agent may have crashed). Stderr:\n{err}"
                )
            data = json.loads(line)
        except OSError as e:
            err = ""
            err_stream = self.p.stderr
            if err_stream is not None:
                try:
                    err = err_stream.read() or ""
                except Exception:
                    pass
            raise MCPToolError(
                f"{self.name}: pipe write/read failed: {e}\nStderr:\n{err}"
            )
        except json.JSONDecodeError as e:
            raise MCPToolError(f"{self.name}: bad JSON: {line}") from e

        if "error" in data:
            raise MCPToolError(f"{self.name}: {data['error']}")

        return data.get("result")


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
        self.procs[name] = MCPProcess(name, cmd, env, cwd)

    def start_all(self) -> None:
        for p in self.procs.values():
            p.start()

    def stop_all(self) -> None:
        for p in self.procs.values():
            p.stop()

    def call(
        self, name: str, method: str, params: Dict[str, Any], timeout: float = 30.0
    ) -> Any:
        if name not in self.procs:
            raise MCPToolError(f"unknown MCP server '{name}'")
        return self.procs[name].rpc(method, params, timeout)
