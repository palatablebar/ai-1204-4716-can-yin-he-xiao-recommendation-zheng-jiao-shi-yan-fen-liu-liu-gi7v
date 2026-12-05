"""M7: End-to-end experiment state reconciliation and auditable verdict ledger."""

from coupon_ab_breaker.exp_verdict.contracts import (
    AttributionWindowAudit,
    ExperimentVerdict,
    ReconciliationAudit,
)
from coupon_ab_breaker.exp_verdict.service import ExpVerdictService
from coupon_ab_breaker.exp_verdict.window import (
    evaluate_attribution_window,
    update_attribution_rule,
)

__all__ = [
    "AttributionWindowAudit",
    "ExpVerdictService",
    "ExperimentVerdict",
    "ReconciliationAudit",
    "evaluate_attribution_window",
    "update_attribution_rule",
]
