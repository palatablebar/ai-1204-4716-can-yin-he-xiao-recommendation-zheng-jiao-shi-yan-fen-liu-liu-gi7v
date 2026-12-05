"""Pure reconciliation and verdict synthesis engine for dining coupon experiments."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable

from coupon_ab_breaker.breaker_controller.contracts import BreakerSnapshot

from coupon_ab_breaker.cuped_estimator.contracts import CupedEstimateReport
from coupon_ab_breaker.exp_verdict.contracts import (
    AttributionWindowAudit,
    ExperimentVerdict,
    ReconciliationAudit,
)
from coupon_ab_breaker.layer_topology.contracts import LayerDefinition
from coupon_ab_breaker.srm_watchdog.contracts import SRMReport


def audit_attribution_window(
    *,
    layer: LayerDefinition,
    experiment_id: str,
    srm_report: SRMReport,
    cuped_report: CupedEstimateReport,
    min_matured_ratio: float = 0.5,
) -> AttributionWindowAudit:
    """Verify that SRM and CUPED/IPS saw the same windowed sample and no dirty rows.

    The two modules compute the window independently from the same store; if their
    maturity counters disagree, one of them silently consumed un-isolated rows.
    """
    findings: list[str] = []
    window_seconds = max(
        int(srm_report.attribution_window_seconds),
        int(cuped_report.attribution_window_seconds),
    )
    window_version = max(
        int(srm_report.attribution_window_version),
        int(cuped_report.attribution_window_version),
    )
    as_of_ts = srm_report.as_of_ts if srm_report.as_of_ts is not None else cuped_report.as_of_ts

    # SRM counts every valid exposure (immature included); CUPED counts matured outcomes.
    exposed = int(srm_report.total_exposures)
    matured = int(srm_report.matured_exposures) if srm_report.attribution_window_seconds else int(
        cuped_report.matured_outcome_count
    )
    immature = int(srm_report.immature_exposures) if srm_report.attribution_window_seconds else int(
        cuped_report.immature_exposure_count
    )
    isolated = int(srm_report.isolated_events) if srm_report.attribution_window_seconds else int(
        cuped_report.isolated_event_count
    )
    isolation_counts = dict(
        srm_report.isolation_counts
        if srm_report.attribution_window_seconds
        else cuped_report.isolation_counts
    )

    matured_ratio = round(matured / exposed, 8) if exposed > 0 else 0.0
    late = isolation_counts.get("LATE_REDEMPTION_AFTER_SNAPSHOT", 0)
    carryover = late
    contamination = any(
        isolation_counts.get(reason, 0) > 0
        for reason in ("REDEMPTION_BEFORE_EXPOSURE", "REDEMPTION_AFTER_WINDOW_CLOSE")
    )

    # Cross-module maturity consistency: CUPED outcomes must match matured SRM exposures.
    if (
        srm_report.attribution_window_seconds > 0
        and cuped_report.attribution_window_seconds > 0
        and int(cuped_report.matured_outcome_count) != matured
    ):
        findings.append(
            "maturity counter mismatch between SRM and CUPED "
            f"(srm_matured={matured}, cuped_matured={cuped_report.matured_outcome_count})"
        )

    if contamination:
        findings.append(
            "dirty accounting rows were quarantined: "
            f"{isolation_counts}"
        )
    if exposed == 0:
        findings.append("no experiment exposure rows present at the evaluation snapshot")
    elif matured_ratio < min_matured_ratio:
        findings.append(
            f"windowed sample un-matured at snapshot "
            f"(matured_ratio={matured_ratio:.4f} < {min_matured_ratio:.4f})"
        )
    if late > 0:
        findings.append(
            f"{late} late redemption backfill(s) isolated after evaluation snapshot {as_of_ts}"
        )

    split_ok = not contamination
    # An empty layer or an entirely immature sample is a degraded-empty / hold condition
    # handled by the verdict branches, not a window-audit failure. A *partially* matured
    # sample (some outcomes but below the ratio) is an audit failure: the estimate would
    # be computed on an unrepresentative early-converting subsample.
    window_ok = split_ok and (
        exposed == 0 or matured == 0 or matured_ratio >= min_matured_ratio
    )
    return AttributionWindowAudit(
        layer_id=layer.layer_id,
        experiment_id=experiment_id,
        window_seconds=window_seconds,
        window_version=window_version,
        as_of_ts=as_of_ts,
        total_events=exposed + isolated,
        exposed_events=exposed,
        matured_exposures=matured,
        immature_exposures=immature,
        isolated_events=isolated,
        isolation_counts=isolation_counts,
        matured_ratio=matured_ratio,
        carryover_events=carryover,
        late_redemption_events=late,
        split_ok=split_ok,
        contamination_detected=contamination,
        window_ok=window_ok,
        findings=tuple(findings),
    )


def reconcile_layer_state(
    *,
    layer: LayerDefinition,
    experiment_id: str,
    breaker: BreakerSnapshot,
    receipts: Iterable[dict[str, Any]],
) -> ReconciliationAudit:
    """Audit bucket conservation, version alignment, and OPEN-breaker control fallback."""
    findings: list[str] = []
    bucket_total = sum(alloc.bucket_count for alloc in layer.allocations)
    sorted_allocs = sorted(layer.allocations, key=lambda a: (a.start_bucket, a.end_bucket))

    contiguous = True
    cursor = 0
    for alloc in sorted_allocs:
        if alloc.start_bucket != cursor or alloc.end_bucket - alloc.start_bucket != alloc.bucket_count:
            contiguous = False
            findings.append(
                f"bucket interval discontinuity on {alloc.variant_id}: "
                f"[{alloc.start_bucket}, {alloc.end_bucket})"
            )
        cursor = alloc.end_bucket

    bucket_conservation_ok = (bucket_total == layer.total_buckets) and contiguous
    if not bucket_conservation_ok:
        findings.append(
            f"bucket conservation mismatch: assigned={bucket_total}, expected={layer.total_buckets}"
        )

    receipt_list = list(receipts)
    latest_count = 0
    stale_count = 0
    open_violations = 0

    for rcpt in receipt_list:
        rcpt_topo_v = int(rcpt.get("topology_version", 0))
        rcpt_topo_h = str(rcpt.get("topology_hash", ""))
        rcpt_brk_v = int(rcpt.get("breaker_version", 0))
        rcpt_brk_s = str(rcpt.get("breaker_state", "CLOSED"))
        rcpt_var = str(rcpt.get("variant_id", ""))
        rcpt_fallback = bool(rcpt.get("forced_control_fallback", False))

        if rcpt_topo_v == layer.version and rcpt_topo_h == layer.topology_hash:
            latest_count += 1
        else:
            stale_count += 1

        if breaker.state == "OPEN" and rcpt_brk_v >= breaker.version:
            if rcpt_var != breaker.fallback_variant or not rcpt_fallback:
                open_violations += 1
                findings.append(
                    f"breaker propagation violation on receipt {rcpt.get('receipt_id')}: "
                    f"expected fallback={breaker.fallback_variant}, got variant={rcpt_var}"
                )
        elif rcpt_brk_s == "OPEN" and rcpt_var != breaker.fallback_variant:
            open_violations += 1
            findings.append(
                f"historical OPEN receipt {rcpt.get('receipt_id')} routed to {rcpt_var}"
            )

    breaker_propagation_ok = open_violations == 0
    reconciliation_ok = bucket_conservation_ok and breaker_propagation_ok

    return ReconciliationAudit(
        layer_id=layer.layer_id,
        experiment_id=experiment_id,
        bucket_total=bucket_total,
        expected_bucket_total=layer.total_buckets,
        bucket_conservation_ok=bucket_conservation_ok,
        receipt_count=len(receipt_list),
        latest_version_receipt_count=latest_count,
        stale_version_receipt_count=stale_count,
        open_breaker_violations=open_violations,
        breaker_propagation_ok=breaker_propagation_ok,
        reconciliation_ok=reconciliation_ok,
        findings=tuple(findings),
    )


def synthesize_verdict(
    *,
    layer: LayerDefinition,
    experiment_id: str,
    breaker: BreakerSnapshot,
    srm_report: SRMReport,
    cuped_report: CupedEstimateReport,
    reconciliation: ReconciliationAudit,
    attribution_window: AttributionWindowAudit | None = None,
) -> ExperimentVerdict:
    """Combine SRM, CUPED/IPS, breaker state, and reconciliation into an auditable verdict."""
    window_status = (
        "AUDIT_WINDOW_OK" if attribution_window is not None and attribution_window.window_ok
        else "AUDIT_WINDOW_FAILED" if attribution_window is not None
        else "AUDIT_WINDOW_NOT_APPLIED"
    )
    if not reconciliation.reconciliation_ok:
        decision = "AUDIT_RECONCILIATION_FAILED"
        summary = (
            f"Layer {layer.layer_id} failed cross-module reconciliation: "
            + "; ".join(reconciliation.findings[:3])
        )
    elif attribution_window is not None and not attribution_window.window_ok:
        decision = "AUDIT_ATTRIBUTION_WINDOW_FAILED"
        summary = (
            f"Layer {layer.layer_id} failed attribution-window audit: "
            + "; ".join(attribution_window.findings[:3])
        )
    elif breaker.state == "OPEN" or srm_report.srm_detected:
        decision = "CIRCUIT_TRIPPED_FALLBACK"
        summary = (
            f"Traffic routed back to {breaker.fallback_variant} due to {breaker.reason_code} "
            f"(SRM={srm_report.status_code}, p={srm_report.p_value:.6g})"
        )
    elif (
        srm_report.status_code in {"EMPTY_TRAFFIC", "INSUFFICIENT_SAMPLE"}
        or cuped_report.cuped_status in {"EMPTY_VARIANT_GROUP", "EMPTY_WINDOWED_SAMPLE"}
        or (
            attribution_window is not None
            and attribution_window.immature_exposures > 0
            and attribution_window.matured_exposures == 0
        )
    ):
        decision = "DEGRADED_EMPTY_STATE"
        summary = (
            f"Degraded evaluation with insufficient traffic "
            f"(srm={srm_report.status_code}, cuped={cuped_report.cuped_status})"
        )
    elif cuped_report.cuped_uplift > 0.0 and cuped_report.ips_report.ips_uplift >= 0.0:
        decision = "RELEASE_APPROVED"
        summary = (
            f"Healthy orthogonal split with positive CUPED uplift={cuped_report.cuped_uplift:.4f} "
            f"and IPS uplift={cuped_report.ips_report.ips_uplift:.4f}"
        )
    else:
        decision = "HOLD_FOR_REVIEW"
        summary = (
            f"No SRM breach, but uplift inconclusive or negative "
            f"(cuped={cuped_report.cuped_uplift:.4f}, ips={cuped_report.ips_report.ips_uplift:.4f})"
        )

    verdict_seed = (
        f"{layer.layer_id}|{experiment_id}|{layer.version}|{layer.topology_hash}|"
        f"{breaker.version}|{breaker.state}|{decision}|"
        f"attr_v{attribution_window.window_version if attribution_window else 0}"
        f"w{attribution_window.window_seconds if attribution_window else 0}"
        f"s{attribution_window.as_of_ts if attribution_window else 0}"
    )
    verdict_id = "vrd_" + hashlib.sha256(verdict_seed.encode("utf-8")).hexdigest()[:16]

    checksum_payload = {
        "verdict_id": verdict_id,
        "layer_id": layer.layer_id,
        "experiment_id": experiment_id,
        "topology_version": layer.version,
        "topology_hash": layer.topology_hash,
        "breaker_version": breaker.version,
        "breaker_state": breaker.state,
        "decision": decision,
        "srm_status": srm_report.status_code,
        "cuped_uplift": cuped_report.cuped_uplift,
        "ips_uplift": cuped_report.ips_report.ips_uplift,
        "reconciliation_ok": reconciliation.reconciliation_ok,
        "attribution_window_seconds": attribution_window.window_seconds if attribution_window else 0,
        "attribution_window_version": attribution_window.window_version if attribution_window else 0,
        "matured_exposures": attribution_window.matured_exposures if attribution_window else 0,
    }
    audit_checksum = hashlib.sha256(
        json.dumps(checksum_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:24]

    return ExperimentVerdict(
        verdict_id=verdict_id,
        layer_id=layer.layer_id,
        experiment_id=experiment_id,
        topology_version=layer.version,
        topology_hash=layer.topology_hash,
        breaker_version=breaker.version,
        breaker_state=breaker.state,
        fallback_variant=breaker.fallback_variant,
        decision=decision,
        srm_status=srm_report.status_code,
        srm_p_value=srm_report.p_value,
        cuped_status=cuped_report.cuped_status,
        cuped_uplift=cuped_report.cuped_uplift,
        ips_uplift=cuped_report.ips_report.ips_uplift,
        position_bias_delta=cuped_report.ips_report.position_bias_delta,
        reconciliation_ok=reconciliation.reconciliation_ok,
        reconciliation=reconciliation,
        audit_checksum=audit_checksum,
        summary=summary,
        attribution_window=attribution_window,
        attribution_window_seconds=attribution_window.window_seconds if attribution_window else 0,
        attribution_window_version=attribution_window.window_version if attribution_window else 0,
        as_of_ts=attribution_window.as_of_ts if attribution_window else None,
        matured_ratio=attribution_window.matured_ratio if attribution_window else 0.0,
        isolated_events=attribution_window.isolated_events if attribution_window else 0,
        window_status=window_status,
    )
