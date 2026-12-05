"""Service facade for SRM watchdog diagnostics backed by SQLite WAL logs."""

from __future__ import annotations

from typing import Any, Iterable

from coupon_ab_breaker.core.attribution import classify_records, resolve_rule
from coupon_ab_breaker.core.exp_store import ExperimentStore, load_policy
from coupon_ab_breaker.layer_topology.contracts import LayerDefinition
from coupon_ab_breaker.srm_watchdog.chi_square import evaluate_srm_goodness_of_fit
from coupon_ab_breaker.srm_watchdog.contracts import ArmTrafficObservation, SRMReport


class SRMWatchdogService:
    """Monitors traffic split health against expected 10,000-bucket quotas."""

    def __init__(
        self,
        store: ExperimentStore,
        policy: dict[str, Any] | None = None,
    ) -> None:
        self._store = store
        self._policy = policy if policy is not None else load_policy()

    def evaluate_observations(
        self,
        layer_id: str,
        experiment_id: str,
        observations: Iterable[ArmTrafficObservation],
        alpha: float | None = None,
        min_sample: int | None = None,
    ) -> SRMReport:
        eff_alpha = float(self._policy.get("srm_alpha", 0.001)) if alpha is None else alpha
        eff_min = int(self._policy.get("min_sample_for_srm", 100)) if min_sample is None else min_sample
        return evaluate_srm_goodness_of_fit(
            layer_id=layer_id,
            experiment_id=experiment_id,
            observations=observations,
            alpha=eff_alpha,
            min_sample=eff_min,
        )

    def evaluate_layer_from_store(
        self,
        layer_id: str,
        experiment_id: str | None = None,
        alpha: float | None = None,
        min_sample: int | None = None,
        as_of_ts: int | None = None,
    ) -> SRMReport:
        """Compute SRM from the experiment exposure sample only.

        The exposure sample never includes pre-experiment exposures, redemptions logged
        before their own impression, or redemptions outside their attribution window; those
        are reported as isolated counts. When ``as_of_ts`` is supplied, windows not yet
        mature at the snapshot are still counted as exposures (their assignment is known)
        but flagged as immature, so their missing redemption is never read as a drop.
        """
        row = self._store.get_layer(layer_id)
        if row is None:
            raise KeyError(f"unknown layer_id: {layer_id}")
        layer = LayerDefinition.from_store_row(row)
        target_exp = experiment_id or (
            layer.allocations[0].experiment_id if layer.allocations else "unknown"
        )
        expected_ratios = layer.expected_ratios(target_exp)
        raw_events = self._store.list_redemption_events(layer_id=layer_id, experiment_id=target_exp)
        rule = resolve_rule(
            layer_id,
            stored=self._store.get_attribution_rule(layer_id),
            default_window_seconds=int(
                self._policy.get("default_attribution_window_seconds", 86400)
            ),
            default_min_matured_ratio=float(
                self._policy.get("min_matured_ratio_for_trip", 0.5)
            ),
        )

        exposures_by_variant: dict[str, int] = {v: 0 for v in expected_ratios}
        redemptions_by_variant: dict[str, int] = {v: 0 for v in expected_ratios}
        isolated_by_variant: dict[str, int] = {v: 0 for v in expected_ratios}
        isolation_counts: dict[str, int] = {}
        matured = 0
        immature = 0

        classified_rows = classify_records(
            raw_events,
            experiment_start_ts=layer.experiment_start_ts,
            window_seconds=rule.window_seconds,
            as_of_ts=as_of_ts,
            closed_tolerance_seconds=rule.closed_tolerance_seconds,
        )
        for ev, classified in classified_rows:
            variant = str(ev["variant_id"])
            if variant not in expected_ratios:
                expected_ratios[variant] = 0.0
                exposures_by_variant.setdefault(variant, 0)
                redemptions_by_variant.setdefault(variant, 0)
                isolated_by_variant.setdefault(variant, 0)

            if classified.counts_as_exposure:
                exposures_by_variant[variant] += 1
                if classified.category == "IMMATURE_PENDING":
                    immature += 1
            if classified.counts_as_outcome:
                matured += 1
                if ev["redeemed"]:
                    redemptions_by_variant[variant] += 1
            if classified.isolated:
                isolated_by_variant[variant] += 1
                reason = classified.isolation_reason
                if reason:
                    isolation_counts[reason] = isolation_counts.get(reason, 0) + 1

        observations = [
            ArmTrafficObservation(
                variant_id=variant,
                expected_ratio=ratio,
                observed_exposures=exposures_by_variant.get(variant, 0),
                observed_redemptions=redemptions_by_variant.get(variant, 0),
                isolated_events=isolated_by_variant.get(variant, 0),
            )
            for variant, ratio in sorted(expected_ratios.items())
        ]
        report = self.evaluate_observations(
            layer_id=layer_id,
            experiment_id=target_exp,
            observations=observations,
            alpha=alpha,
            min_sample=min_sample,
        )
        return SRMReport(
            layer_id=report.layer_id,
            experiment_id=report.experiment_id,
            total_exposures=report.total_exposures,
            total_redemptions=report.total_redemptions,
            chi_square_stat=report.chi_square_stat,
            degrees_of_freedom=report.degrees_of_freedom,
            p_value=report.p_value,
            alpha=report.alpha,
            srm_detected=report.srm_detected,
            status_code=report.status_code,
            arm_details=report.arm_details,
            attribution_window_seconds=rule.window_seconds,
            attribution_window_version=rule.version,
            as_of_ts=as_of_ts,
            matured_exposures=matured,
            immature_exposures=immature,
            isolated_events=sum(isolation_counts.values()),
            isolation_counts=isolation_counts,
        )
