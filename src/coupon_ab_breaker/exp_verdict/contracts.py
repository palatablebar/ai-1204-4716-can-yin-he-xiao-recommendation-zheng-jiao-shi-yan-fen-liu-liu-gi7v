"""Contracts for cross-module reconciliation and auditable verdict ledgers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ReconciliationAudit:
    """Cross-module consistency checks across topology, routing receipts, and breaker state."""

    layer_id: str
    experiment_id: str
    bucket_total: int
    expected_bucket_total: int
    bucket_conservation_ok: bool
    receipt_count: int
    latest_version_receipt_count: int
    stale_version_receipt_count: int
    open_breaker_violations: int
    breaker_propagation_ok: bool
    reconciliation_ok: bool
    findings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_id": self.layer_id,
            "experiment_id": self.experiment_id,
            "bucket_total": self.bucket_total,
            "expected_bucket_total": self.expected_bucket_total,
            "bucket_conservation_ok": self.bucket_conservation_ok,
            "receipt_count": self.receipt_count,
            "latest_version_receipt_count": self.latest_version_receipt_count,
            "stale_version_receipt_count": self.stale_version_receipt_count,
            "open_breaker_violations": self.open_breaker_violations,
            "breaker_propagation_ok": self.breaker_propagation_ok,
            "reconciliation_ok": self.reconciliation_ok,
            "findings": list(self.findings),
        }


@dataclass(frozen=True)
class AttributionWindowAudit:
    """Audit that estimates used only matured exposures and never dirty accounting rows."""

    layer_id: str
    experiment_id: str
    window_seconds: int
    window_version: int
    as_of_ts: int | None
    total_events: int
    exposed_events: int
    matured_exposures: int
    immature_exposures: int
    isolated_events: int
    isolation_counts: dict[str, int]
    matured_ratio: float
    carryover_events: int
    late_redemption_events: int
    split_ok: bool
    contamination_detected: bool
    window_ok: bool
    findings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_id": self.layer_id,
            "experiment_id": self.experiment_id,
            "window_seconds": self.window_seconds,
            "window_version": self.window_version,
            "as_of_ts": self.as_of_ts,
            "total_events": self.total_events,
            "exposed_events": self.exposed_events,
            "matured_exposures": self.matured_exposures,
            "immature_exposures": self.immature_exposures,
            "isolated_events": self.isolated_events,
            "isolation_counts": dict(self.isolation_counts),
            "matured_ratio": self.matured_ratio,
            "carryover_events": self.carryover_events,
            "late_redemption_events": self.late_redemption_events,
            "split_ok": self.split_ok,
            "contamination_detected": self.contamination_detected,
            "window_ok": self.window_ok,
            "findings": list(self.findings),
        }


@dataclass(frozen=True)
class ExperimentVerdict:
    """Final auditable release or circuit-breaker fallback verdict record."""

    verdict_id: str
    layer_id: str
    experiment_id: str
    topology_version: int
    topology_hash: str
    breaker_version: int
    breaker_state: str
    fallback_variant: str
    decision: str
    srm_status: str
    srm_p_value: float
    cuped_status: str
    cuped_uplift: float
    ips_uplift: float
    position_bias_delta: float
    reconciliation_ok: bool
    reconciliation: ReconciliationAudit
    audit_checksum: str
    summary: str
    attribution_window: AttributionWindowAudit | None = None
    attribution_window_seconds: int = 0
    attribution_window_version: int = 0
    as_of_ts: int | None = None
    matured_ratio: float = 0.0
    isolated_events: int = 0
    window_status: str = "UNKNOWN"

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict_id": self.verdict_id,
            "layer_id": self.layer_id,
            "experiment_id": self.experiment_id,
            "topology_version": self.topology_version,
            "topology_hash": self.topology_hash,
            "breaker_version": self.breaker_version,
            "breaker_state": self.breaker_state,
            "fallback_variant": self.fallback_variant,
            "decision": self.decision,
            "srm_status": self.srm_status,
            "srm_p_value": self.srm_p_value,
            "cuped_status": self.cuped_status,
            "cuped_uplift": self.cuped_uplift,
            "ips_uplift": self.ips_uplift,
            "position_bias_delta": self.position_bias_delta,
            "reconciliation_ok": self.reconciliation_ok,
            "reconciliation": self.reconciliation.to_dict(),
            "audit_checksum": self.audit_checksum,
            "summary": self.summary,
            "attribution_window": (
                self.attribution_window.to_dict() if self.attribution_window is not None else None
            ),
            "attribution_window_seconds": self.attribution_window_seconds,
            "attribution_window_version": self.attribution_window_version,
            "as_of_ts": self.as_of_ts,
            "matured_ratio": self.matured_ratio,
            "isolated_events": self.isolated_events,
            "window_status": self.window_status,
        }
