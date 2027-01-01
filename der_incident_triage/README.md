# DER Incident Triage with `odse-mcp`

A caller-facing orchestration layer that drives the [`odse-mcp`](https://github.com/AsobaCloud/odse-mcp) MCP
server to detect operational anomalies in OEM/Huawei energy-timeseries telemetry.

This package does **not** bundle the `odse` library or the `odse-mcp` server. It
talks to them through a dependency-injected MCP `ToolClient`, following the same
pattern as [`cross_engine_validation`](../cross_engine_validation/README.md).
Deployments supply a live MCP client bound to `@asobacloud/odse-mcp`; tests and
the bundled example use a deterministic fake.

## Why this workflow

OEM inverter telemetry (Huawei, Enphase, …) is not a format power-system
engineers consume directly. [`odse-mcp`](https://github.com/AsobaCloud/odse-mcp)
exposes two MCP tools:

- **`ConvertToODSE`** — convert raw OEM telemetry to ODS-E energy-timeseries records.
- **`DetectAnomalies`** — run `odse.detectors.PhysicalHeuristicDetector`
  (binary dropout, thermal divergence, PR CUSUM) over normalized telemetry.

This workflow orchestrates those tools into a single, auditable incident-triage
step: it performs a best-effort conversion, runs detection, and emits a
deterministic `TriageReport` (terminal status + detected anomalies + raw tool
output preserved for traceability).

## Responsibility split

- **Calling agent / application:** owns the user request, selects the telemetry
  file and `rated_capacity_kw`, and presents the triage summary.
- **This orchestration package:** performs the deterministic conversion →
  detection → triage pipeline and reports explicit terminal states.
- **`odse-mcp` server:** executes conversion and detection; this package does
  not reimplement `odse` logic.

## Terminal states

- `triaged` — anomalies were detected (see `anomalies`, `critical_count`,
  `warning_count`, `detector_types`).
- `clean` — no anomalies detected.
- `detection_error` — `DetectAnomalies` returned an error (e.g. missing columns).
- `no_capacity` — `rated_capacity_kw` missing or non-positive; detection not run.
- `empty_telemetry` / `conversion_error` — reserved for conversion-path failures.

## Usage

```python
from der_incident_triage import TriageRequest, run_der_incident_triage, summarize
from my_mcp_binding import OdseToolClient  # your live MCP client

client = OdseToolClient()  # bound to @asobacloud/odse-mcp stdio server

request = TriageRequest(
    telemetry_path="tests/fixtures/noon_dropout.csv",
    rated_capacity_kw=5.5,
    detector_kwargs={"tau_dropout": 0.7, "k_sigma": 0.9},  # optional tuning
    weather="tests/fixtures/hourly_weather.csv",           # optional merge_asof
    asset_id="inv-001",
)

report = run_der_incident_triage(request, client)
print(report.status.value)          # "triaged"
print(summarize(report))            # human-readable summary
print(report.anomalies)             # detected events
print(report.raw_detect)            # raw DetectAnomalies response (audit)
```

The `ToolClient` protocol only requires a `call_tool(name, arguments) -> dict`
method that returns the MCP result (`content` + `isError`). Any SDK binding
works.

## Examples

Bundled example telemetry (realistic synthetic ODS-E rows) lives in
[`examples/`](examples/):

- `noon_dropout.csv` — a midday binary dropout.
- `multi_detector.csv` — dropout + progressive under-production (PR CUSUM).
- `thermal_divergence.csv` — sustained inverter-vs-Faiman thermal divergence.
- `hourly_weather.csv` — hourly `timestamp,temp` for `--weather` merge_asof.

Run the bundled demonstration (uses the deterministic `FilesystemToolClient`):

```bash
python examples/run_triage.py
```

## Tests

Run from the repository root (no `odse` dependency required):

```bash
python -m pytest der_incident_triage/tests/test_der_incident_triage.py -q
```

These tests inject a deterministic fake MCP client and validate orchestration
and failure semantics. They do not execute the real `odse` detector pipeline;
that behavior is covered by the [`odse-mcp`](https://github.com/AsobaCloud/odse-mcp)
test suite (28/28 E2E MCP steps + 23 Python behavioral tests).

## Notes

- Conversion is best-effort: if telemetry is already normalized ODS-E,
  `ConvertToODSE` may fail and detection still proceeds (detection is
  authoritative).
- This package does not make engineering acceptance decisions beyond the
  detector severities emitted by `PhysicalHeuristicDetector`; it reports what
  the detectors found, with raw outputs preserved for human review.