"""A real, dependency-free ``ToolClient`` that speaks MCP stdio to ``@asobacloud/odse-mcp``.

This module implements the ``ToolClient`` protocol (see ``workflow.py``) by driving a
live ``@asobacloud/odse-mcp`` server over the Model Context Protocol stdio transport.
It requires **no third-party MCP SDK**: it speaks raw JSON-RPC 2.0 over the child
process's stdin/stdout, which is exactly what the MCP stdio transport uses.

The server is started with ``node dist/index.js`` from a local ``@asobacloud/odse-mcp``
checkout (the repository this use case is built against). To run against the published
``@asobacloud/odse-mcp`` package instead, set the environment variable
``ODSE_MCP_ENTRY`` to the path of the package entrypoint.

The client performs the minimal MCP handshake (initialize -> initialized) and then
``tools/call``s the requested tool, returning an MCP result dict with:
  - ``"content"``: list of content blocks (each with ``"type"`` / ``"text"``), and
  - ``"isError"``: boolean failure flag,
which is the exact shape ``workflow.run_der_incident_triage`` consumes.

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
from typing import Any, Mapping, Sequence

_PROTOCOL_VERSION = "2024-11-05"


def _read_stdout_line(proc: subprocess.Popen) -> str:
    """Blocking reader: read one newline-terminated line from the child stdout."""
    raw = proc.stdout.readline()
    if not raw:
        return ""
    return raw.decode("utf-8", errors="replace").rstrip("\r\n")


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
        timeout: float = 60.0,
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
        self._stderr_thread: threading.Thread | None = None
        self._id_counter = 0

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
            text=False,
            bufsize=1,
        )
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr, daemon=True, name="odse-mcp-stderr"
        )
        self._stderr_thread.start()
        self._handshake()

    def _drain_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        for raw in iter(self._proc.stderr.readline, b""):
            self._stderr_lines.append(raw.decode("utf-8", errors="replace").rstrip("\r\n"))

    def _handshake(self) -> None:
        # initialize
        init = self._rpc("initialize", {
            "protocolVersion": _PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "powerwf-der-triage", "version": "1.0.0"},
        })
        if init.get("error"):
            raise RuntimeError(f"MCP initialize error: {init['error']}")
        # initialized notification (no response expected)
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
        self._id_counter += 1
        return self._id_counter

    def _write(self, message: Mapping[str, Any]) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        payload = json.dumps(message, separators=(",", ":")).encode("utf-8") + b"\n"
        self._proc.stdin.write(payload)
        self._proc.stdin.flush()

    def _read_response(self, want_id: int) -> Mapping[str, Any]:
        assert self._proc is not None and self._proc.stdout is not None
        deadline = self._timeout
        import time
        start = time.monotonic()
        buf: queue.Queue[str] = queue.Queue()
        reader = threading.Thread(target=self._reader_loop, args=(buf,), daemon=True)
        reader.start()
        while True:
            try:
                line = buf.get(timeout=max(0.1, deadline - (time.monotonic() - start)))
            except queue.Empty:
                if time.monotonic() - start > deadline:
                    raise TimeoutError(
                        f"MCP response timeout after {deadline}s (last stderr: "
                        f"{self._stderr_lines[-5:] if self._stderr_lines else '<none>'})"
                    )
                continue
            if not line:
                raise RuntimeError("MCP server closed stdout unexpectedly")
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                # Non-JSON banner/log line on stdout; keep reading.
                continue
            if isinstance(message, Mapping) and message.get("id") == want_id:
                return message
        # unreachable

    def _reader_loop(self, buf: queue.Queue[str]) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        while True:
            line = _read_stdout_line(self._proc)
            buf.put(line)
            if line == "":
                break

    def _rpc(self, method: str, params: Mapping[str, Any]) -> Mapping[str, Any]:
        rid = self._next_id()
        self._write({"jsonrpc": "2.0", "id": rid, "method": method, "params": dict(params)})
        return self._read_response(rid)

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
    # Sibling checkout heuristic: this use case is developed against ~/Workbench/odse-mcp.
    candidates = [
        os.path.expanduser("~/Workbench/odse-mcp/dist/index.js"),
    ]
    for cand in candidates:
        if os.path.isfile(cand):
            return ["node", cand]
    return ["npx", "-y", "@asobacloud/odse-mcp"]