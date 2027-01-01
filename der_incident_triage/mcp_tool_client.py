"""A real, dependency-free ``ToolClient`` that speaks MCP stdio to ``@asobacloud/odse-mcp``.

This module implements the ``ToolClient`` protocol (see ``workflow.py``) by driving a
live ``@asobacloud/odse-mcp`` server over the Model Context Protocol stdio transport.
It requires **no third-party MCP SDK**: it speaks raw JSON-RPC 2.0 over the child
process's stdin/stdout, which is exactly what the MCP stdio transport uses.

Design: a single persistent stdout reader thread feeds a queue; each JSON-RPC request
writes to stdin and blocks on the queue for the matching response id (with timeout).

Usage::

    client = McpStdioToolClient(
        command=["node", "/path/to/odse-mcp/dist/index.js"],
        env={"ODSE_WORKSPACE": "/absolute/workspace", "PATH": os.environ["PATH"]},
    )
    result = client.call_tool("DetectAnomalies", {"payload_file": "...", "rated_capacity_kw": 5.5})
    client.close()
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time
from typing import Any, Mapping, Sequence

_PROTOCOL_VERSION = "2024-11-05"


class McpStdioToolClient:
    """Live ``ToolClient`` over the ``@asobacloud/odse-mcp`` stdio server.

    Parameters
    ----------
    command:
        Executable + args that launch the MCP server (default: ``node <ODSE_MCP_ENTRY>``).
    env:
        Environment for the child. Must include ``ODSE_WORKSPACE`` and ``PATH``.
    cwd:
        Working directory for the child (defaults to ``ODSE_WORKSPACE``).
    timeout:
        Seconds to wait for the handshake and each tool response.
    """

    def __init__(
        self,
        command: Sequence[str] | None = None,
        env: Mapping[str, str] | None = None,
        cwd: str | None = None,
        timeout: float = 200.0,
    ) -> None:
        if command is None:
            entry = os.environ.get("ODSE_MCP_ENTRY", "dist/index.js")
            command = ["node", entry]
        self._command = list(command)
        if env is None:
            env = {"ODSE_WORKSPACE": cwd or os.getcwd(), "PATH": os.environ.get("PATH", "")}
        self._env = dict(env)
        self._cwd = cwd or self._env.get("ODSE_WORKSPACE") or os.getcwd()
        self._timeout = timeout
        self._proc: subprocess.Popen | None = None
        self._stderr_lines: list[str] = []
        self._msg_queue: queue.Queue = queue.Queue()
        self._reader: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._id_counter = 0
        self._lock = threading.Lock()

    # --- lifecycle -----------------------------------------------------------

    def start(self) -> None:
        if self._proc is not None:
            return
        self._proc = subprocess.Popen(
            self._command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=self._cwd,
            env=self._env,
        )
        self._reader = threading.Thread(target=self._reader_loop, daemon=True)
        self._reader.start()
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()
        self._handshake()

    def _drain_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        for raw in iter(self._proc.stderr.readline, b""):
            self._stderr_lines.append(raw.decode("utf-8", errors="replace").rstrip("\r\n"))

    def _reader_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        while True:
            raw = self._proc.stdout.readline()
            if not raw:
                self._msg_queue.put(b"__EOF__")
                break
            self._msg_queue.put(raw)

    def _handshake(self) -> None:
        init = self._rpc("initialize", {
            "protocolVersion": _PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "powerwf-der-triage", "version": "1.0.0"},
        })
        if init.get("error"):
            raise RuntimeError(f"MCP initialize error: {init['error']}")
        self._notify("notifications/initialized")

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            self._proc.stdin.close()
        except Exception:
            pass
        try:
            self._proc.wait(timeout=5)
        except Exception:
            self._proc.kill()
        self._proc = None

    # --- stdio JSON-RPC plumbing --------------------------------------------

    def _next_id(self) -> int:
        with self._lock:
            self._id_counter += 1
            return self._id_counter

    def _write(self, message: Mapping[str, Any]) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        payload = (json.dumps(message, separators=(",", ":")) + "\n").encode("utf-8")
        self._proc.stdin.write(payload)
        self._proc.stdin.flush()

    def _wait_for(self, want_id: int) -> Mapping[str, Any]:
        deadline = time.monotonic() + self._timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"MCP response timeout after {self._timeout}s (last stderr: "
                    f"{self._stderr_lines[-5:] if self._stderr_lines else '<none>'})"
                )
            try:
                raw = self._msg_queue.get(timeout=remaining)
            except queue.Empty:
                raise TimeoutError(
                    f"MCP response timeout after {self._timeout}s (last stderr: "
                    f"{self._stderr_lines[-5:] if self._stderr_lines else '<none>'})"
                )
            if raw == b"__EOF__":
                raise RuntimeError("MCP server closed stdout unexpectedly")
            text = raw.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            try:
                message = json.loads(text)
            except json.JSONDecodeError:
                continue  # non-JSON banner/log line; keep reading
            if isinstance(message, Mapping) and message.get("id") == want_id:
                return message

    def _rpc(self, method: str, params: Mapping[str, Any]) -> Mapping[str, Any]:
        rid = self._next_id()
        self._write({"jsonrpc": "2.0", "id": rid, "method": method, "params": dict(params)})
        return self._wait_for(rid)

    def _notify(self, method: str) -> None:
        self._write({"jsonrpc": "2.0", "method": method})

    # --- ToolClient protocol -------------------------------------------------

    def call_tool(self, name: str, arguments: Mapping[str, Any]) -> Mapping[str, Any]:
        """Invoke ``name`` on the live MCP server; return an MCP result dict.

        Returns ``{"content": [{"type": "text", "text": ...}], "isError": bool}``
        (the exact shape consumed by ``workflow.run_der_incident_triage``).
        """
        if self._proc is None:
            self.start()
        response = self._rpc("tools/call", {"name": name, "arguments": dict(arguments)})
        if response.get("error"):
            err = response["error"]
            return {
                "isError": True,
                "content": [{"type": "text", "text": f"MCP error: {json.dumps(err)}"}],
            }
        result = response.get("result")
        if not isinstance(result, Mapping):
            return {"isError": True, "content": [{"type": "text", "text": "Malformed MCP result"}]}
        content = result.get("content", [])
        is_error = bool(result.get("isError", result.get("is_error", False)))
        return {"content": content, "isError": is_error}

    def __enter__(self) -> "McpStdioToolClient":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def default_server_command() -> list[str]:
    """Best-effort command to launch the local ``@asobacloud/odse-mcp`` server.

    Prefers an explicit ``ODSE_MCP_ENTRY`` env var, then a sibling ``odse-mcp``
    checkout relative to this repo, then falls back to ``npx -y @asobacloud/odse-mcp``.
    """
    entry = os.environ.get("ODSE_MCP_ENTRY")
    if entry:
        return ["node", entry]
    candidates = [
        os.path.expanduser("~/Workbench/odse-mcp/dist/index.js"),
    ]
    for cand in candidates:
        if os.path.isfile(cand):
            return ["node", cand]
    return ["npx", "-y", "@asobacloud/odse-mcp"]
