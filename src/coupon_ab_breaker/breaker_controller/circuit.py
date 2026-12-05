"""Circuit breaker transition rules for SRM imbalance and metric degradation."""

from __future__ import annotations

from coupon_ab_breaker.breaker_controller.contracts import (
    BreakerEvaluationInput,
    BreakerSnapshot,
    VALID_BREAKER_STATES,
)

ALLOWED_TRANSITIONS: dict[str, set[str]] = {
    "CLOSED": {"CLOSED", "OPEN"},
    "OPEN": {"OPEN", "HALF_OPEN"},
    "HALF_OPEN": {"OPEN", "CLOSED", "HALF_OPEN"},
}


def validate_state_transition(current_state: str, target_state: str) -> None:
    """Verify circuit state transition adheres to CLOSED <-> OPEN -> HALF_OPEN rules."""
    if current_state not in VALID_BREAKER_STATES:
        raise ValueError(f"invalid current breaker state: {current_state}")
    if target_state not in VALID_BREAKER_STATES:
        raise ValueError(f"invalid target breaker state: {target_state}")
    if target_state not in ALLOWED_TRANSITIONS[current_state]:
        raise ValueError(
            f"illegal breaker state transition: {current_state} -> {target_state}"
        )


def _attribution_is_immature(
    srm,
    cuped,
    min_matured_ratio: float,
) -> bool:
    """True when the windowed sample is too un-matured to trust a metric regression.

    A report with ``attribution_window_seconds == 0`` carries no window metadata (e.g. a
    caller-supplied arm observation); treat it as a fully-decided sample, not as immature.
    """
    if srm is not None and srm.attribution_window_seconds > 0 and srm.total_exposures > 0:
        return srm.matured_ratio < min_matured_ratio
    if cuped is not None and cuped.attribution_window_seconds > 0 and cuped.pit_exp_event_count > 0:
        return cuped.matured_ratio < min_matured_ratio
    return False


def decide_breaker_action(
    current: BreakerSnapshot,
    signal: BreakerEvaluationInput,
) -> tuple[str, str, str, float | None, float | None]:
    """Evaluate SRM and CUPED/IPS signals to determine target breaker state and reason.

    Returns (target_state, reason_code, reason_detail, srm_p_value, uplift_delta).
    """
    srm = signal.srm_report
    cuped = signal.cuped_report
    srm_p = srm.p_value if srm is not None else None
    uplift_delta: float | None = None
    if cuped is not None:
        uplift_delta = (
            cuped.relative_uplift if cuped.relative_uplift is not None else cuped.cuped_uplift
        )

    if srm is not None and srm.srm_detected:
        detail = (
            f"SRM breach detected (status={srm.status_code}, "
            f"chi2={srm.chi_square_stat}, p={srm.p_value} < alpha={srm.alpha})"
        )
        return "OPEN", "SRM_BREACH_TRIP", detail, srm_p, uplift_delta

    drop_limit = abs(signal.max_redemption_drop_relative)
    mature_ratio = signal.min_matured_ratio_for_trip
    # An un-matured window cannot distinguish "no redemption yet" from "redemption dropped":
    # until enough of the exposure sample has closed its attribution window, a metric
    # regression is held rather than tripped.
    immature = _attribution_is_immature(srm, cuped, mature_ratio)
    if cuped is not None and cuped.cuped_status != "EMPTY_VARIANT_GROUP":
        if cuped.relative_uplift is not None and cuped.relative_uplift < -drop_limit:
            if immature:
                detail = (
                    f"attribution window un-matured at snapshot "
                    f"(matured_ratio={cuped.matured_ratio:.4f} < {mature_ratio:.4f}); "
                    f"CUPED regression held as IMMATURE_PENDING rather than tripped"
                )
                return (
                    "CLOSED" if current.state != "OPEN" else "OPEN",
                    "ATTRIBUTION_IMMATURE_HOLD",
                    detail,
                    srm_p,
                    cuped.relative_uplift,
                )
            detail = (
                f"CUPED relative uplift regressed ({cuped.relative_uplift:.4f} < "
                f"-{drop_limit:.4f}, p={cuped.p_value:.6f})"
            )
            return "OPEN", "REDEMPTION_DEGRADATION_TRIP", detail, srm_p, cuped.relative_uplift

        ips = cuped.ips_report
        if ips.status_code == "IPS_OK" and ips.control_ips_rate > 1e-9:
            ips_rel = ips.ips_uplift / ips.control_ips_rate
            if ips_rel < -drop_limit:
                if immature:
                    detail = (
                        f"attribution window un-matured at snapshot "
                        f"(matured_ratio={cuped.matured_ratio:.4f} < {mature_ratio:.4f}); "
                        f"IPS regression held as IMMATURE_PENDING rather than tripped"
                    )
                    return (
                        "CLOSED" if current.state != "OPEN" else "OPEN",
                        "ATTRIBUTION_IMMATURE_HOLD",
                        detail,
                        srm_p,
                        round(ips_rel, 8),
                    )
                detail = (
                    f"IPS position-debiased uplift regressed ({ips_rel:.4f} < -{drop_limit:.4f}, "
                    f"naive_uplift={ips.naive_uplift:.4f}, ips_uplift={ips.ips_uplift:.4f})"
                )
                return "OPEN", "IPS_DEGRADATION_TRIP", detail, srm_p, round(ips_rel, 8)

    if current.state == "OPEN":
        return (
            "OPEN",
            current.reason_code,
            "breaker remains OPEN pending explicit HALF_OPEN probe",
            srm_p,
            uplift_delta,
        )

    if current.state == "HALF_OPEN":
        return (
            "CLOSED",
            "HALF_OPEN_PROBE_PASSED",
            "guardrail checks healthy in HALF_OPEN probe; circuit restored to CLOSED",
            srm_p,
            uplift_delta,
        )

    return (
        "CLOSED",
        "HEALTHY",
        "SRM and redemption guardrails within policy limits",
        srm_p,
        uplift_delta,
    )
