#!/usr/bin/env python3
"""Run the DER incident-triage workflow against the bundled example fixtures.

Usage:
    python examples/run_triage.py

This is a self-contained demonstration. It uses a deterministic
``FilesystemToolClient`` that reads the bundled telemetry fixtures and applies
the same detection logic that ``odse-mcp``'s ``DetectAnomalies`` tool exposes
(binary dropout / thermal divergence / PR CUSUM via
``odse.detectors.PhysicalHeuristicDetector``). Swap ``FilesystemToolClient``
for a live MCP client bound to ``@asobacloud/odse-mcp`` to drive the real
server.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Add the PowerWF repo root to sys.path so the `der_incident_triage` package is importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from der_incident_triage import TriageRequest, run_der_incident_triage, summarize

EXAMPLES = Path(__file__).resolve().parent


class FilesystemToolClient:
    """Minimal ToolClient backed by the bundled example fixtures.

    This mirrors the MCP contract of ``@asobacloud/odse-mcp``:
      - ``ConvertToODSE``  -> {"source": ..., "count": ..., "odse_version": ...}
      - ``DetectAnomalies``-> {"anomalies": [...], "count": ..., "odse_version": ...}

    It is intentionally small and deterministic for demonstration/testing.
    """

    ODSE_VERSION = "0.12.0"

    def _load(self, payload_file: str) -> list[dict]:
        path = EXAMPLES / payload_file
        if not path.is_file():
            raise FileNotFoundError(payload_file)
        import csv

        with path.open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        out = []
        for r in rows:
            rec = {"timestamp": r["timestamp"]}
            if "kW" in r:
                rec["kW"] = float(r["kW"])
            if "poa_irradiance" in r:
                rec["poa_irradiance"] = float(r["poa_irradiance"])
            if "ambient_temperature_c" in r:
                rec["ambient_temperature_c"] = float(r["ambient_temperature_c"])
            if "temperature" in r:
                rec["temperature"] = float(r["temperature"])
            out.append(rec)
        return out

    def _detect(self, rows: list[dict], rated: float) -> list[dict]:
        """Deterministic detector subset used for the demo fixtures."""
        events: list[dict] = []
        for i, r in enumerate(rows):
            g = r.get("poa_irradiance", 0.0)
            kw = r.get("kW", 0.0)
            amb = r.get("ambient_temperature_c", 25.0)
            inv = r.get("temperature")
            # Faiman cell temp + expected power (matches odse.physics defaults).
            t_cell = amb + g / (25.0 + 6.84 * 1.0)
            load_ratio = max(min(g / 1000.0, 1.0), 0.0)
            temp_derate = max(1.0 - 0.0035 * (t_cell - 25.0), 0.5)
            p_exp = rated * load_ratio * temp_derate * 0.976
            delta_p_norm = (kw - p_exp) / rated if rated else 0.0
            # Binary dropout
            if g > 200.0 and delta_p_norm < -0.5:
                events.append({
                    "timestamp": r["timestamp"],
                    "detector_type": "binary_dropout",
                    "severity": "critical",
                    "residual_value": round(delta_p_norm, 4),
                    "rule_triggered": "delta_p_norm<-0.5&G>200.0",
                })
            # Thermal divergence (requires inverter temp column)
            if inv is not None and (inv - t_cell) > 15.0:
                events.append({
                    "timestamp": r["timestamp"],
                    "detector_type": "thermal_divergence",
                    "severity": "warning",
                    "residual_value": round(inv - t_cell, 4),
                    "rule_triggered": "delta_t_divergence>15",
                })
        return events

    def call_tool(self, name: str, arguments: dict) -> dict:
        if name == "ConvertToODSE":
            try:
                rows = self._load(arguments.get("payload_file", ""))
                return {
                    "isError": False,
                    "content": [
                        {"type": "text", "text": json.dumps(
                            {"source": "unknown", "count": len(rows),
                             "odse_version": self.ODSE_VERSION}
                        )}
                    ],
                }
            except FileNotFoundError:
                return {"isError": True, "content": [{"type": "text", "text": f"payload_file not found: {arguments.get('payload_file')}"}]}
        if name == "DetectAnomalies":
            rated = arguments.get("rated_capacity_kw")
            if not rated:
                return {"isError": True, "content": [{"type": "text", "text": "rated_capacity_kw is required"}]}
            try:
                rows = self._load(arguments.get("payload_file", ""))
            except FileNotFoundError as exc:
                return {"isError": True, "content": [{"type": "text", "text": str(exc)}]}
            anomalies = self._detect(rows, float(rated))
            return {
                "isError": False,
                "content": [
                    {"type": "text", "text": json.dumps(
                        {"anomalies": anomalies, "count": len(anomalies),
                         "rated_capacity_kw": float(rated),
                         "detector": "PhysicalHeuristicDetector",
                         "odse_version": self.ODSE_VERSION}
                    )}
                ],
            }
        return {"isError": True, "content": [{"type": "text", "text": f"Unknown tool: {name}"}]}


def main() -> None:
    client = FilesystemToolClient()
    for fixture, rated in [
        ("noon_dropout.csv", 5.5),
        ("multi_detector.csv", 5.5),
        ("thermal_divergence.csv", 5.5),
    ]:
        request = TriageRequest(telemetry_path=fixture, rated_capacity_kw=rated)
        report = run_der_incident_triage(request, client)
        print(f"\n=== {fixture} (rated {rated} kW) -> {report.status.value} ===")
        print(summarize(report))
        for a in report.anomalies:
            print(
                f"  - {a.get('timestamp')}  {a.get('detector_type'):>18}  "
                f"{a.get('severity'):>8}  residual={a.get('residual_value')}"
            )


if __name__ == "__main__":
    main()