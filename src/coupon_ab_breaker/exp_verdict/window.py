"""Attribution-window service facade used by HTTP/CLI and mounted on the app container.

Keeps the maturity split, dirty-record isolation ledger and rule update reachable
without adding a new physical package: the pure logic lives in ``core/attribution.py``,
the estimator reuse lives in ``cuped_estimator`` and this facade composes them for
the orchestrating layer (M7) and the API surface.
"""

from __future__ import annotations

from typing import Any

from coupon_ab_breaker.core.attribution import (
    CAT_IMMATURE_PENDING,
    CAT_LATE_BACKFILL,
    classify_records,
)
from coupon_ab_breaker.core.exp_store import ExperimentStore, load_policy
from coupon_ab_breaker.cuped_estimator.contracts import RedemptionEventRecord
from coupon_ab_breaker.cuped_estimator.estimator import compute_cuped_report
from coupon_ab_breaker.layer_topology.contracts import LayerDefinition
from coupon_ab_breaker.srm_watchdog.chi_square import chi2_survival_function


def _variant_of(record: Any) -> str:
    if isinstance(record, dict):
        return str(record["variant_id"])
    return str(record.variant_id)


def evaluate_attribution_window(
    store: ExperimentStore,
    *,
    layer_id: str,
    experiment_id: str | None = None,
    as_of_ts: int | None = None,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify the layer's redemption logs into split validity and isolation ledger."""
    from coupon_ab_breaker.cuped_estimator import CupedEstimatorService

    policy = policy if policy is not None else load_policy()
    row = store.get_layer(layer_id)
    if row is None:
        raise KeyError(f"unknown layer_id: {layer_id}")
    layer = LayerDefinition.from_store_row(row)
    target_exp = experiment_id or (
        layer.allocations[0].experiment_id if layer.allocations else "unknown"
    )
    ctrl = layer.control_variant_for(target_exp)
    trt_candidates = [
        alloc.variant_id
        for alloc in layer.allocations
        if alloc.experiment_id == target_exp and alloc.variant_id != ctrl
    ]
    trt = trt_candidates[0] if trt_candidates else "treatment"

    service = CupedEstimatorService(store, policy)
    rule = service.window_rule(layer_id)
    raw_rows = store.list_redemption_events(layer_id, target_exp)
    records = [RedemptionEventRecord.from_dict(item) for item in raw_rows]
    classified = classify_records(
        records,
        experiment_start_ts=layer.experiment_start_ts,
        window_seconds=rule.window_seconds,
        as_of_ts=as_of_ts,
        closed_tolerance_seconds=rule.closed_tolerance_seconds,
    )

    isolation_counts: dict[str, int] = {}
    for _, cls in classified:
        if cls.isolated and cls.isolation_reason:
            isolation_counts[cls.isolation_reason] = (
                isolation_counts.get(cls.isolation_reason, 0) + 1
            )

    exposure_records = [rec for rec, cls in classified if cls.counts_as_exposure]
    outcome_records = [rec for rec, cls in classified if cls.counts_as_outcome]
    immature = sum(1 for _, cls in classified if cls.category == CAT_IMMATURE_PENDING)
    late = sum(1 for _, cls in classified if cls.category == CAT_LATE_BACKFILL)
    matured = len(outcome_records)
    exposed = len(exposure_records)

    ctrl_exp = sum(1 for rec in exposure_records if _variant_of(rec) == ctrl)
    trt_exp = sum(1 for rec in exposure_records if _variant_of(rec) == trt)
    ctrl_out = [rec for rec in outcome_records if _variant_of(rec) == ctrl]
    trt_out = [rec for rec in outcome_records if _variant_of(rec) == trt]
    ctrl_rate = (
        sum(1 for rec in ctrl_out if _redeemed_of(rec)) / len(ctrl_out)
        if ctrl_out
        else 0.0
    )
    trt_rate = (
        sum(1 for rec in trt_out if _redeemed_of(rec)) / len(trt_out) if trt_out else 0.0
    )

    expected = layer.expected_ratios(target_exp)
    norm_sum = max(0.0, expected.get(ctrl, 0.0)) + max(0.0, expected.get(trt, 0.0))
    if exposed > 0 and norm_sum > 0.0:
        exp_ctrl = exposed * max(0.0, expected.get(ctrl, 0.0)) / norm_sum
        exp_trt = exposed * max(0.0, expected.get(trt, 0.0)) / norm_sum
        chi2 = (ctrl_exp - exp_ctrl) ** 2 / max(exp_ctrl, 1e-9) + (
            trt_exp - exp_trt
        ) ** 2 / max(exp_trt, 1e-9)
        p_value = chi2_survival_function(chi2, 1)
    else:
        chi2, p_value = 0.0, 1.0

    alpha = float(policy.get("srm_alpha", 0.001))
    split_imbalance = exposed > 0 and p_value < alpha
    contamination = any(
        isolation_counts.get(reason, 0) > 0
        for reason in ("REDEMPTION_BEFORE_EXPOSURE", "REDEMPTION_AFTER_WINDOW_CLOSE")
    )
    mature_ratio = round(matured / exposed, 8) if exposed > 0 else 0.0
    mature_enough = matured >= 2 and mature_ratio >= rule.min_matured_ratio_for_trip
    if exposed == 0:
        split_status = "EMPTY_WINDOWED_SAMPLE"
    elif split_imbalance:
        split_status = "WINDOWED_SPLIT_MISMATCH"
    elif contamination:
        split_status = "WINDOWED_SPLIT_CONTAMINATED"
    elif not mature_enough:
        split_status = "WINDOW_IMMATURE_HOLD"
    else:
        split_status = "WINDOWED_SPLIT_OK"

    uplift = compute_cuped_report(
        layer_id=layer_id,
        experiment_id=target_exp,
        experiment_start_ts=layer.experiment_start_ts,
        events=records,
        control_variant=ctrl,
        treatment_variant=trt,
        min_propensity=float(policy.get("min_ips_propensity", 0.05)),
        max_weight=float(policy.get("max_ips_weight", 20.0)),
        window_seconds=rule.window_seconds,
        window_version=rule.version,
        as_of_ts=as_of_ts,
        closed_tolerance_seconds=rule.closed_tolerance_seconds,
    )
    debiased = (
        uplift.ips_report.ips_uplift
        if uplift.ips_report.status_code == "IPS_OK"
        else uplift.cuped_uplift
    )

    return {
        "rule": rule.to_dict(),
        "attribution": {
            "layer_id": layer_id,
            "experiment_id": target_exp,
            "experiment_start_ts": layer.experiment_start_ts,
            "as_of_ts": as_of_ts,
            "window_seconds": rule.window_seconds,
            "window_version": rule.version,
            "total_events": len(classified),
            "exposure_events": exposed,
            "matured_exposures": matured,
            "immature_exposures": immature,
            "matured_ratio": mature_ratio,
            "late_redemption_events": late,
            "isolated_events": sum(isolation_counts.values()),
            "isolation_counts": isolation_counts,
        },
        "split_validity": {
            "layer_id": layer_id,
            "experiment_id": target_exp,
            "control_variant": ctrl,
            "treatment_variant": trt,
            "exposure_count": exposed,
            "control_exposures": ctrl_exp,
            "treatment_exposures": trt_exp,
            "outcome_count": matured,
            "matured_ratio": mature_ratio,
            "control_naive_rate": round(ctrl_rate, 8),
            "treatment_naive_rate": round(trt_rate, 8),
            "naive_uplift": round(trt_rate - ctrl_rate, 8),
            "chi_square_stat": round(chi2, 6),
            "p_value": round(p_value, 10),
            "alpha": alpha,
            "split_imbalance_detected": split_imbalance,
            "contamination_detected": contamination,
            "mature_enough_for_degradation_trip": mature_enough,
            "status_code": split_status,
        },
        "windowed_uplift": {
            "layer_id": layer_id,
            "experiment_id": target_exp,
            "control_variant": ctrl,
            "treatment_variant": trt,
            "sample_size": len(outcome_records),
            "control_naive_rate": uplift.ips_report.control_naive_rate,
            "treatment_naive_rate": uplift.ips_report.treatment_naive_rate,
            "naive_uplift": uplift.ips_report.naive_uplift,
            "control_ips_rate": uplift.ips_report.control_ips_rate,
            "treatment_ips_rate": uplift.ips_report.treatment_ips_rate,
            "ips_uplift": uplift.ips_report.ips_uplift,
            "cuped_uplift": uplift.cuped_uplift,
            "position_bias_delta": uplift.ips_report.position_bias_delta,
            "debiased_uplift": round(debiased, 8),
            "ips_status": uplift.ips_report.status_code,
            "cuped_status": uplift.cuped_status,
            "window_status": uplift.window_status,
        },
    }


def _redeemed_of(record: Any) -> bool:
    if isinstance(record, dict):
        return bool(record.get("redeemed", False))
    return bool(record.redeemed)


def update_attribution_rule(
    store: ExperimentStore,
    *,
    layer_id: str,
    window_seconds: int,
    closed_tolerance_seconds: int = 0,
    min_matured_ratio_for_trip: float | None = None,
    expected_version: int | None = None,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist an upstream attribution rule update so SRM/CUPED/breaker re-read it."""
    policy = policy if policy is not None else load_policy()
    if store.get_layer(layer_id) is None:
        raise KeyError(f"unknown layer_id: {layer_id}")
    ratio = (
        float(policy.get("min_matured_ratio_for_trip", 0.5))
        if min_matured_ratio_for_trip is None
        else float(min_matured_ratio_for_trip)
    )
    saved = store.save_attribution_rule(
        layer_id=layer_id,
        window_seconds=window_seconds,
        closed_tolerance_seconds=closed_tolerance_seconds,
        min_matured_ratio_for_trip=ratio,
        expected_version=expected_version,
    )
    return saved
