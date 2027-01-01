"""Deterministic tests for the DER incident-triage orchestration package.

These tests inject a fake MCP ``ToolClient`` (no ``odse`` dependency) and assert
the orchestration behavior: conversion is best-effort, detection is
authoritative, terminal states are explicit, and raw detector output is
preserved for audit.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from der_incident_triage import (  # noqa: E402
    TriageReport,
    TriageRequest,
    TriageStatus,
    run_der_incident_triage,
    summarize,
)

ODSE_VERSION = "0.12.0"


def _ok(payload: dict) -> dict:
    return {"isError": False, "content": [{"type": "text", "text": json.dumps(payload)}]}


def _err(text: str) -> dict:
    return {"isError": True, "content": [{"type": "text", "text": text}]}


class FakeToolClient:
    """Fake MCP client driven by an explicit DetectAnomalies response."""

    def __init__(self, detect_response: dict, convert_response: dict | None = None):
        self._detect = detect_response
        self._convert = convert_response
        self.calls: list[tuple[str, dict]] = []

    def call_tool(self, name: str, arguments: dict) -> dict:
        self.calls.append((name, arguments))
        if name == "DetectAnomalies":
            return self._detect
        if name == "ConvertToODSE":
            if self._convert is None:
                return _err("ConvertToODSE not configured in test")
            return self._convert
        return _err(f"Unknown tool: {name}")


def _detect_payload(anomalies: list[dict], count: int | None = None) -> dict:
    return {
        "anomalies": anomalies,
        "count": len(anomalies) if count is None else count,
        "detector": "PhysicalHeuristicDetector",
        "odse_version": ODSE_VERSION,
    }


# --- terminal-state tests ----------------------------------------------------


def test_triaged_when_anomalies_present():
    anomalies = [
        {
            "timestamp": "2024-06-15 12:00:00",
            "detector_type": "binary_dropout",
            "severity": "critical",
            "residual_value": -0.7918,
            "rule_triggered": "delta_p_norm<-0.5&G>200.0",
        }
    ]
    client = FakeToolClient(
        detect_response=_ok(_detect_payload(anomalies)),
        convert_response=_ok({"source": "unknown", "count": 13, "odse_version": ODSE_VERSION}),
    )
    report = run_der_incident_triage(
        TriageRequest("noon_dropout.csv", 5.5), client
    )
    assert report.status == TriageStatus.TRIAGED
    assert report.critical_count == 1
    assert report.warning_count == 0
    assert report.detector_types == ("binary_dropout",)
    assert report.odse_version == ODSE_VERSION
    assert report.raw_detect is not None
    assert report.raw_detect["count"] == 1


def test_clean_when_no_anomalies():
    client = FakeToolClient(
        detect_response=_ok(_detect_payload([])),
        convert_response=_ok({"source": "unknown", "count": 5, "odse_version": ODSE_VERSION}),
    )
    report = run_der_incident_triage(
        TriageRequest("clean.csv", 5.5), client
    )
    assert report.status == TriageStatus.CLEAN
    assert report.anomalies == ()
    assert report.critical_count == 0
    assert "No anomalies detected" in summarize(report)


def test_detection_error_status_when_tool_fails():
    client = FakeToolClient(
        detect_response=_err("Telemetry is missing required column(s): poa_irradiance"),
        convert_response=_ok({"source": "unknown", "count": 1, "odse_version": ODSE_VERSION}),
    )
    report = run_der_incident_triage(
        TriageRequest("bad.csv", 5.5), client
    )
    assert report.status == TriageStatus.DETECTION_ERROR
    assert report.error is not None
    assert "poa_irradiance" in report.error
    assert report.anomalies == ()
    assert "Detection failed" in summarize(report)


def test_no_capacity_terminal_state():
    client = FakeToolClient(detect_response=_ok(_detect_payload([])))
    report = run_der_incident_triage(
        TriageRequest("noon_dropout.csv", 0.0), client
    )
    assert report.status == TriageStatus.NO_CAPACITY
    assert report.error is not None
    # DetectAnomalies must NOT have been called when capacity is invalid.
    called = [name for name, _ in client.calls]
    assert "DetectAnomalies" not in called


# --- conversion best-effort behavior ----------------------------------------


def test_conversion_failure_does_not_block_detection():
    """If ConvertToODSE errors (telemetry already normalized), detection still runs."""
    anomalies = [
        {
            "timestamp": "2024-06-15 12:00:00",
            "detector_type": "binary_dropout",
            "severity": "critical",
            "residual_value": -0.7918,
            "rule_triggered": "delta_p_norm<-0.5&G>200.0",
        }
    ]
    client = FakeToolClient(
        detect_response=_ok(_detect_payload(anomalies)),
        convert_response=_err("payload_file not found: noon_dropout.csv"),
    )
    report = run_der_incident_triage(
        TriageRequest("noon_dropout.csv", 5.5), client
    )
    # Conversion failed but detection succeeded -> TRIAGED.
    assert report.status == TriageStatus.TRIAGED
    assert report.critical_count == 1


def test_detect_args_forward_rated_capacity_and_tuning():
    anomalies = [
        {
            "timestamp": "2024-06-15 12:00:00",
            "detector_type": "binary_dropout",
            "severity": "critical",
            "residual_value": -0.8207,
            "rule_triggered": "delta_p_norm<-0.7&G>200.0",
        }
    ]
    client = FakeToolClient(
        detect_response=_ok(_detect_payload(anomalies)),
        convert_response=_ok({"source": "unknown", "count": 1, "odse_version": ODSE_VERSION}),
    )
    run_der_incident_triage(
        TriageRequest(
            "multi_detector.csv",
            5.5,
            detector_kwargs={"tau_dropout": 0.7, "k_sigma": 0.9},
            weather="hourly_weather.csv",
        ),
        client,
    )
    # Find the DetectAnomalies call and verify forwarded arguments.
    detect_calls = [args for name, args in client.calls if name == "DetectAnomalies"]
    assert detect_calls, "DetectAnomalies was not called"
    sent = detect_calls[-1]
    assert sent["payload_file"] == "multi_detector.csv"
    assert sent["rated_capacity_kw"] == 5.5
    assert sent["tau_dropout"] == 0.7
    assert sent["k_sigma"] == 0.9
    assert sent["weather"] == "hourly_weather.csv"


# --- report serialization ----------------------------------------------------


def test_report_to_dict_is_serializable():
    anomalies = [
        {
            "timestamp": "2024-06-15 12:00:00",
            "detector_type": "binary_dropout",
            "severity": "critical",
            "residual_value": -0.7918,
            "rule_triggered": "delta_p_norm<-0.5&G>200.0",
        }
    ]
    client = FakeToolClient(
        detect_response=_ok(_detect_payload(anomalies)),
        convert_response=_ok({"source": "unknown", "count": 13, "odse_version": ODSE_VERSION}),
    )
    report = run_der_incident_triage(
        TriageRequest("noon_dropout.csv", 5.5, asset_id="inv-e2e-01"), client
    )
    d = report.to_dict()
    assert isinstance(d, dict)
    assert d["status"] == TriageStatus.TRIAGED.value
    assert d["critical_count"] == 1
    assert isinstance(d["anomalies"], list)
    assert json.dumps(d)  # round-trips through JSON


# --- summarize helpers -------------------------------------------------------


def test_summarize_reports_counts_and_types():
    anomalies = [
        {
            "timestamp": "2024-06-15 12:00:00",
            "detector_type": "binary_dropout",
            "severity": "critical",
            "residual_value": -0.82,
            "rule_triggered": "delta_p_norm<-0.5&G>200.0",
        },
        {
            "timestamp": "2024-06-15 10:00:00",
            "detector_type": "rolling_cusum",
            "severity": "warning",
            "residual_value": 4.02,
            "rule_triggered": "PR_CUSUM>4.0",
        },
    ]
    client = FakeToolClient(
        detect_response=_ok(_detect_payload(anomalies)),
        convert_response=_ok({"source": "unknown", "count": 1, "odse_version": ODSE_VERSION}),
    )
    report = run_der_incident_triage(
        TriageRequest("multi_detector.csv", 5.5), client
    )
    s = summarize(report)
    assert "1 critical" in s
    assert "1 warning" in s
    assert "binary_dropout" in s
    assert "rolling_cusum" in s


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))