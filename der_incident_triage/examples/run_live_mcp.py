#!/usr/bin/env python3
"""End-to-end MCP stdio proof harness: real ``@asobacloud/odse-mcp`` == direct ``odse``.

This script proves the full round-trip on the *real* local Sibaya telemetry dataset:
it streams a single-asset, single-day window from ``SIBAYA_DATA_PATH`` into a
temporary ODS-E CSV (normalized columns), then drives the *live* ``@asobacloud/odse-mcp``
``DetectAnomalies`` tool over the MCP stdio transport via
``der_incident_triage.mcp_tool_client.McpStdioToolClient``. It then compares the MCP
event set to the *direct* ``odse.detectors.PhysicalHeuristicDetector`` run on the exact
same normalized rows — and requires exact equality (zero missed, zero phantom).

Fails fast (exit 1) when ``odse``, the MCP server entry, or ``SIBAYA_DATA_PATH`` are
missing — there is no silent fallback to a fake client.

Usage::

    SIBAYA_DATA_PATH=/abs/path/sibaya_telemetry.csv \
    ODSE_MCP_ENTRY=/abs/path/odse-mcp/dist/index.js \
    python3 der_incident_triage/examples/run_live_mcp.py \
        --asset INV-1000000054495190 --date 2025-03-21 --start 06 --end 17

Exit code 0 => MCP stdio output exactly matches the direct detector on Sibaya.
Exit code 1 => missing prerequisite or a parity mismatch (see stderr).
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

# Make the `der_incident_triage` package importable regardless of CWD.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Canonical ODS-E column names both implementations understand.
_ODSE_COLUMN_MAP = {
    "power": "kW",
    "irradiance": "poa_irradiance",
    "temperature": "ambient_temperature_c",
    "wind_speed": "wind_speed_ms",
}

RATED_CAPACITY_KW = 5.5


def _fail(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    raise SystemExit(1)


def _require_prerequisites() -> None:
    sibaya = os.environ.get("SIBAYA_DATA_PATH", "").strip()
    if not sibaya:
        _fail("SIBAYA_DATA_PATH is not set. Point it at the real sibaya_telemetry.csv.")
    if not Path(sibaya).is_file():
        _fail(f"SIBAYA_DATA_PATH does not point to an existing file: {sibaya}")
    try:
        import odse  # noqa: F401
        odse_version = odse.__version__
    except ImportError as exc:
        _fail(f"the 'odse' Python package is required and not importable: {exc}")
    print(f"prereqs: odse {odse_version}, SIBAYA_DATA_PATH present.")


def _load_window(sibaya: str, asset_id: str, date_str: str, hour_min: int, hour_max: int):
    import pandas as pd

    df = pd.read_csv(
        sibaya,
        usecols=["asset_id", "timestamp", "power", "irradiance", "temperature", "wind_speed"],
        parse_dates=["timestamp"],
    )
    day = pd.Timestamp(date_str).date()
    hour = df["timestamp"].dt.hour
    if hour_max <= hour_min:
        hour_mask = (hour >= hour_min) | (hour < hour_max)
    else:
        hour_mask = (hour >= hour_min) & (hour < hour_max)
    sub = df[
        (df["asset_id"] == asset_id)
        & (df["timestamp"].dt.date == day)
        & hour_mask
    ].reset_index(drop=True)
    if sub.empty:
        _fail(f"no Sibaya rows for {asset_id} on {date_str} {hour_min:02d}:00-{hour_max:02d}:00")
    return sub


def _write_normalized_csv(sub, tmp_dir: str) -> str:
    import pandas as pd

    sub = sub.rename(columns=_ODSE_COLUMN_MAP)
    out = sub[["timestamp", "kW", "poa_irradiance", "ambient_temperature_c", "wind_speed_ms"]].copy()
    out["timestamp"] = out["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    path = os.path.join(tmp_dir, "sibaya_window_odse.csv")
    out.to_csv(path, index=False)
    return path


def _direct_event_set(sub) -> set[tuple[str, str, str]]:
    """TASK B reference: run odse.physics + PhysicalHeuristicDetector directly."""
    import pandas as pd
    from odse.detectors import PhysicalHeuristicDetector
    from odse.physics import inject_physical_residuals

    sub = sub.rename(columns=_ODSE_COLUMN_MAP).copy()
    enriched = inject_physical_residuals(sub, rated_capacity_kw=RATED_CAPACITY_KW)
    detector = PhysicalHeuristicDetector(rated_capacity_kw=RATED_CAPACITY_KW).fit(enriched)
    events_df = detector.detect(enriched)
    if len(events_df) == 0:
        return set()

    def _ts(v) -> str:
        try:
            return pd.Timestamp(v).strftime("%Y-%m-%dT%H:%M:%SZ")
        except (TypeError, ValueError):
            return str(v)

    return {
        (_ts(r["timestamp"]), str(r["detector_type"]), str(r["severity"]))
        for _, r in events_df.iterrows()
    }


def _mcp_event_set(mcp_csv_path: str) -> tuple[set[tuple[str, str, str]], str, dict]:
    """Drive the LIVE @asobacloud/odse-mcp DetectAnomalies tool over stdio."""
    import json

    from der_incident_triage.mcp_tool_client import McpStdioToolClient, default_server_command

    command = None
    entry = os.environ.get("ODSE_MCP_ENTRY")
    if entry:
        command = ["node", entry]
    else:
        command = default_server_command()
        if command[0] == "npx" and not os.path.isfile(command[-1] if command else ""):
            # default_server_command may return npx fallback; keep it but allow override.
            pass

    odse_workspace = os.environ.get("ODSE_WORKSPACE") or os.path.dirname(mcp_csv_path)
    child_env = {
        "ODSE_WORKSPACE": odse_workspace,
        "PATH": os.environ.get("PATH", ""),
        # Ensure the MCP-spawned python3 resolves the same odse as this proof run.
        "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
    }
    # Preserve any explicit interpreter override the operator sets.
    for k in ("PYTHONPATH", "ODSE_PYTHON"):
        if k in os.environ:
            child_env[k] = os.environ[k]

    with McpStdioToolClient(command=command, env=child_env, cwd=odse_workspace) as client:
        res = client.call_tool(
            "DetectAnomalies",
            {"payload_file": mcp_csv_path, "rated_capacity_kw": RATED_CAPACITY_KW},
        )

    text = "\n".join(
        b.get("text", "") for b in res.get("content", []) if isinstance(b, dict)
    )
    if res.get("isError") or not text.strip():
        _fail(f"MCP DetectAnomalies failed. content={text[:2000]!r} stderr_tail={''}")
    body = json.loads(text)
    if "error" in body:
        _fail(f"MCP DetectAnomalies returned an error body: {body}")

    anomalies = body.get("anomalies") or []
    odse_version = body.get("odse_version") or ""

    def _ts(v) -> str:
        import pandas as pd
        try:
            return pd.Timestamp(v).strftime("%Y-%m-%dT%H:%M:%SZ")
        except (TypeError, ValueError):
            return str(v)

    events = {(_ts(a.get("timestamp")), str(a.get("detector_type")), str(a.get("severity"))) for a in anomalies}
    return events, odse_version, body


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", default="INV-1000000054495190")
    parser.add_argument("--date", default="2025-03-21")
    parser.add_argument("--start", type=int, default=6)
    parser.add_argument("--end", type=int, default=17)
    args = parser.parse_args()

    _require_prerequisites()
    sibaya = os.environ["SIBAYA_DATA_PATH"].strip()

    sub = _load_window(sibaya, args.asset, args.date, args.start, args.end)
    print(f"loaded {len(sub)} rows for {args.asset} on {args.date} {args.start:02d}:00-{args.end:02d}:00")

    with tempfile.TemporaryDirectory(prefix="odse_mcp_proof_") as tmp:
        mcp_csv = _write_normalized_csv(sub, tmp)
        print(f"wrote normalized ODS-E window to: {mcp_csv}")

        direct = _direct_event_set(sub)
        print(f"direct odse detector events: {len(direct)}")

        import time
        t0 = time.time()
        mcp_events, mcp_version, mcp_body = _mcp_event_set(mcp_csv)
        print(f"live MCP DetectAnomalies events: {len(mcp_events)} (odse_version={mcp_version}) "
              f"[wall={time.time()-t0:.1f}s]")

        missing = mcp_events - direct   # MCP emitted but direct didn't
        extra = direct - mcp_events       # direct emitted but MCP missed
        if missing:
            _fail(f"MCP phantom events (not produced by direct detector): {sorted(missing)[:20]}")
        if extra:
            _fail(f"MCP missed events (produced by direct detector): {sorted(extra)[:20]}")

        print("MCP stdio output == direct odse detector output: PARITY OK")
        print(f"event_count={len(mcp_events)} mcp_count_field={mcp_body.get('count')} match=True")
        print("RESULT: PASS")


if __name__ == "__main__":
    main()