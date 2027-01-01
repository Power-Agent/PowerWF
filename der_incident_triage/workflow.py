"""DER incident-triage orchestration driven by the ``odse-mcp`` MCP server.

This package is a *caller-facing orchestration layer*. It does not bundle the
``odse`` library or the ``odse-mcp`` server; instead it talks to them through a
dependency-injected MCP ``ToolClient`` (same pattern as
``cross_engine_validation``). Deployments supply a live MCP client bound to the
``@asobacloud/odse-mcp`` stdio server; tests supply a deterministic fake.

Responsibility split
--------------------
- **Calling agent / application:** owns the user request, selects the telemetry
  file(s), sets ``rated_capacity_kw``, and presents the triage report.
- **This orchestration package:** performs the deterministic conversion ->
  detection -> triage pipeline, preserves raw tool outputs for audit, and
  reports explicit terminal states. It does not invent domain verdicts beyond
  the detector severities that ``PhysicalHeuristicDetector`` emits.

MCP contract (from @asobacloud/odse-mcp)
----------------------------------------
- ``ConvertToODSE``: ``{payload_file?|payload, source?, asset_id?, timezone?}``
  -> JSON ``{source, count, records:[...], odse_version}``.
- ``DetectAnomalies``: ``{payload_file?|records, rated_capacity_kw, <tuning>?}``
  -> JSON ``{anomalies:[{timestamp,detector_type,severity,residual_value,
  rule_triggered}], count, detector, detector_params, odse_version}``.

Tool results arrive as MCP content blocks; this module reads the concatenated
text ``content`` and treats ``is_error`` (camelCase ``isError`` in some SDKs) as
a failure signal.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any, Mapping, Protocol, Sequence


class TriageStatus(StrEnum):
    """Terminal state of a DER incident-triage run."""

    TRIAGED = "triaged"
    CLEAN = "clean"
    CONVERSION_ERROR = "conversion_error"
    DETECTION_ERROR = "detection_error"
    NO_CAPACITY = "no_capacity"
    EMPTY_TELEMETRY = "empty_telemetry"


@dataclass(frozen=True)
class TriageRequest:
    """A single triage invocation.

    Parameters
    ----------
    telemetry_path:
        Telemetry file path as resolved by the ``odse-mcp`` server
        (relative paths resolve against ``ODSE_WORKSPACE``).
    rated_capacity_kw:
        Rated AC capacity in kW. Required by ``DetectAnomalies``.
    detector_kwargs:
        Optional detector tuning forwarded to ``DetectAnomalies``
        (``tau_dropout``, ``k_sigma``, ``h_threshold``, ...).
    weather:
        Optional hourly weather file (``timestamp,temp``) for backward
        ``merge_asof`` to supply ``ambient_temperature_c``.
    asset_id:
        Optional asset identifier echoed in the report for traceability.
    """

    telemetry_path: str
    rated_capacity_kw: float
    detector_kwargs: Mapping[str, Any] = field(default_factory=dict)
    weather: str | None = None
    asset_id: str | None = None

    def to_detect_args(self) -> dict[str, Any]:
        args: dict[str, Any] = {
            "payload_file": self.telemetry_path,
            "rated_capacity_kw": self.rated_capacity_kw,
        }
        if self.weather:
            args["weather"] = self.weather
        args.update(self.detector_kwargs)
        return args


@dataclass(frozen=True)
class TriageReport:
    """Deterministic triage outcome and the raw audit trail for a run."""

    status: TriageStatus
    telemetry_path: str
    rated_capacity_kw: float
    anomalies: tuple[Mapping[str, Any], ...] = ()
    critical_count: int = 0
    warning_count: int = 0
    detector_types: tuple[str, ...] = ()
    odse_version: str | None = None
    detector: str | None = None
    error: str | None = None
    raw_detect: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["anomalies"] = [dict(a) for a in self.anomalies]
        return d


class ToolClient(Protocol):
    """Injected MCP tool executor.

    ``call_tool`` returns an MCP result dict with at least:

    - ``"content"``: list of content blocks (each with ``"type"`` / ``"text"``)
      OR a plain string. This module normalizes both.
    - ``"isError"`` / ``"is_error"``: boolean failure flag (either spelling).
    """

    def call_tool(
        self, name: str, arguments: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        ...


# --- result normalisation ---------------------------------------------------


def _content_text(result: Mapping[str, Any]) -> str:
    content = result.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block.get("text", "")
            for block in content
            if isinstance(block, Mapping) and block.get("type") == "text"
        ]
        return "\n".join(parts)
    return ""


def _is_error(result: Mapping[str, Any]) -> bool:
    return bool(result.get("isError") or result.get("is_error"))


def _parse_json(text: str) -> Mapping[str, Any]:
    text = (text or "").strip()
    if not text:
        raise ValueError("tool returned empty content")
    return json.loads(text)


# --- public orchestration ---------------------------------------------------


def run_der_incident_triage(
    request: TriageRequest,
    tool_client: ToolClient,
) -> TriageReport:
    """Run the deterministic conversion -> detection -> triage pipeline.

    The conversion step is best-effort: if the telemetry is already normalized
    ODS-E, ``ConvertToODSE`` is skipped (its ``source`` would be ``unknown``),
    and detection proceeds directly on the same file. The detection step is
    authoritative for this workflow.

    Returns
    -------
    TriageReport
        Terminal status plus the detected anomalies and the raw detector
        output preserved for auditability.
    """
    if request.rated_capacity_kw is None or request.rated_capacity_kw <= 0:
        return TriageReport(
            status=TriageStatus.NO_CAPACITY,
            telemetry_path=request.telemetry_path,
            rated_capacity_kw=request.rated_capacity_kw or 0.0,
            error="rated_capacity_kw must be a positive number",
        )

    # Optional conversion pass (best-effort; detection is authoritative).
    converted_version: str | None = None
    try:
        convert_result = tool_client.call_tool(
            "ConvertToODSE",
            {"payload_file": request.telemetry_path},
        )
        if not _is_error(convert_result):
            convert_body = _parse_json(_content_text(convert_result))
            converted_version = convert_body.get("odse_version")
    except Exception:
        # Not already-normalized telemetry, or conversion tool unavailable.
        # Detection will succeed if the file is valid ODS-E telemetry.
        converted_version = None

    # Authoritative detection pass.
    detect_result = tool_client.call_tool(
        "DetectAnomalies", request.to_detect_args()
    )
    if _is_error(detect_result):
        return TriageReport(
            status=TriageStatus.DETECTION_ERROR,
            telemetry_path=request.telemetry_path,
            rated_capacity_kw=request.rated_capacity_kw,
            error=_content_text(detect_result) or "DetectAnomalies failed",
        )

    try:
        detect_body = _parse_json(_content_text(detect_result))
    except json.JSONDecodeError as exc:
        return TriageReport(
            status=TriageStatus.DETECTION_ERROR,
            telemetry_path=request.telemetry_path,
            rated_capacity_kw=request.rated_capacity_kw,
            error=f"malformed DetectAnomalies response: {exc}",
            raw_detect={"_raw": _content_text(detect_result)},
        )

    anomalies: Sequence[Mapping[str, Any]] = detect_body.get("anomalies") or []
    odse_version = detect_body.get("odse_version") or converted_version

    critical = sum(
        1 for a in anomalies if a.get("severity") == "critical"
    )
    warning = sum(
        1 for a in anomalies if a.get("severity") == "warning"
    )
    detector_types = tuple(sorted({a.get("detector_type", "unknown") for a in anomalies}))

    status = TriageStatus.CLEAN if not anomalies else TriageStatus.TRIAGED

    return TriageReport(
        status=status,
        telemetry_path=request.telemetry_path,
        rated_capacity_kw=request.rated_capacity_kw,
        anomalies=tuple(anomalies),
        critical_count=critical,
        warning_count=warning,
        detector_types=detector_types,
        odse_version=odse_version,
        detector=detect_body.get("detector"),
        raw_detect=detect_body,
    )


def summarize(report: TriageReport) -> str:
    """Human-readable one-paragraph summary of a triage report."""
    if report.status == TriageStatus.DETECTION_ERROR:
        return (
            f"Detection failed for {report.telemetry_path}: {report.error}"
        )
    if report.status == TriageStatus.NO_CAPACITY:
        return f"Cannot triage {report.telemetry_path}: {report.error}"
    if report.status == TriageStatus.CLEAN:
        return (
            f"No anomalies detected for {report.telemetry_path} "
            f"(rated {report.rated_capacity_kw} kW)."
        )
    type_list = ", ".join(report.detector_types) or "unknown"
    return (
        f"{report.critical_count} critical / {report.warning_count} warning "
        f"anomalies detected for {report.telemetry_path} (rated "
        f"{report.rated_capacity_kw} kW). Types: {type_list}."
    )