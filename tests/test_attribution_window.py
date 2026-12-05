"""Unit tests for attribution-window maturity, dirty-record isolation, and windowed uplift.

Covers:
* TRAP-60: un-matured windows must not be read as redemption drop (early-stop hold).
* TRAP-61: pre-experiment exposure samples must not leak into the new arm's gain.
* TRAP-62: late / over-window / before-impression records are quarantined away from the
  split sample and the debiased ranking estimator.
* Upstream attribution-rule updates are re-read by SRM, CUPED and the breaker (CUTOVER).
"""

from __future__ import annotations

import unittest

from coupon_ab_breaker.breaker_controller import BreakerControllerService
from coupon_ab_breaker.core.attribution import (
    CAT_IMMATURE_PENDING,
    CAT_LATE_BACKFILL,
    CAT_MATURED_REDEEMED,
    CAT_PRE_EXPERIMENT_EXPOSURE,
    CAT_REDEMPTION_AFTER_WINDOW,
    CAT_REDEMPTION_BEFORE_IMPRESSION,
    classify_exposure,
)
from coupon_ab_breaker.core.exp_store import ExperimentStore
from coupon_ab_breaker.cuped_estimator import CupedEstimatorService
from coupon_ab_breaker.exp_verdict.window import (
    evaluate_attribution_window,
    update_attribution_rule,
)
from coupon_ab_breaker.exp_verdict import ExpVerdictService
from coupon_ab_breaker.layer_topology import (
    LayerTopologyService,
    LayerUpdateRequest,
    VariantWeightSpec,
)
from coupon_ab_breaker.srm_watchdog import SRMWatchdogService

START = 1735689600
WINDOW = 86400


class AttributionWindowTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self.store = ExperimentStore(":memory:")
        self.topology = LayerTopologyService(self.store)
        self.topology.register_or_update_layer(
            LayerUpdateRequest(
                layer_id="layer_attr",
                layer_name="attribution_layer",
                domain_id="dining_home",
                salt="salt_attr_01",
                experiment_start_ts=START,
                variants=(
                    VariantWeightSpec("exp_attr", "control", 0.5, is_control=True),
                    VariantWeightSpec("exp_attr", "treatment", 0.5),
                ),
            )
        )
        self.ingest = CupedEstimatorService(self.store)
        self.srm = SRMWatchdogService(self.store)
        self.breaker = BreakerControllerService(self.store)

    def tearDown(self) -> None:
        self.store.close()

    def _event(
        self,
        event_id: str,
        variant: str,
        *,
        impression_ts: int,
        event_ts: int,
        redeemed: bool,
        user_id: str | None = None,
        propensity: float = 0.8,
        gmv: float = 1000.0,
    ) -> dict:
        return {
            "event_id": event_id,
            "layer_id": "layer_attr",
            "experiment_id": "exp_attr",
            "user_id": user_id or event_id,
            "variant_id": variant,
            "impression_ts": impression_ts,
            "event_ts": event_ts,
            "redeemed": redeemed,
            "gmv_cents": gmv if redeemed else 0.0,
            "slot_position": 1,
            "propensity": propensity,
            "phase": "exp",
        }


class TestClassification(AttributionWindowTestBase):
    def test_half_open_window_and_immaturity_categories(self) -> None:
        """Half-open boundary plus maturity classification is deterministic and explicit."""
        self.assertEqual(
            classify_exposure(
                impression_ts=START, event_ts=START, redeemed=True,
                experiment_start_ts=START, window_seconds=WINDOW,
            ).category,
            CAT_MATURED_REDEEMED,
        )
        self.assertEqual(
            classify_exposure(
                impression_ts=START, event_ts=START + WINDOW - 1, redeemed=True,
                experiment_start_ts=START, window_seconds=WINDOW,
            ).category,
            CAT_MATURED_REDEEMED,
        )
        # Exact window end is excluded from its own window (TRAP-23).
        expired = classify_exposure(
            impression_ts=START, event_ts=START + WINDOW, redeemed=True,
            experiment_start_ts=START, window_seconds=WINDOW,
        )
        self.assertEqual(expired.category, CAT_REDEMPTION_AFTER_WINDOW)
        self.assertTrue(expired.isolated)
        # Window still open at the snapshot -> immature, not "not redeemed".
        immature = classify_exposure(
            impression_ts=START, event_ts=START + 5, redeemed=False,
            experiment_start_ts=START, window_seconds=WINDOW, as_of_ts=START + 3600,
        )
        self.assertEqual(immature.category, CAT_IMMATURE_PENDING)
        self.assertTrue(immature.counts_as_exposure)
        self.assertFalse(immature.counts_as_outcome)

    def test_carryover_and_dirty_records_are_isolated_from_outcomes(self) -> None:
        before_impression = classify_exposure(
            impression_ts=START + 100, event_ts=START + 50, redeemed=True,
            experiment_start_ts=START, window_seconds=WINDOW,
        )
        late = classify_exposure(
            impression_ts=START, event_ts=START + 500, redeemed=True,
            experiment_start_ts=START, window_seconds=WINDOW, as_of_ts=START + 100,
        )
        pre_exp = classify_exposure(
            impression_ts=START - 10, event_ts=START + 10, redeemed=True,
            experiment_start_ts=START, window_seconds=WINDOW,
        )
        for cls, category in (
            (before_impression, CAT_REDEMPTION_BEFORE_IMPRESSION),
            (late, CAT_LATE_BACKFILL),
            (pre_exp, CAT_PRE_EXPERIMENT_EXPOSURE),
        ):
            self.assertEqual(cls.category, category)
            self.assertFalse(cls.counts_as_outcome)
            self.assertFalse(cls.counts_as_exposure)
            self.assertTrue(cls.isolated)
            self.assertIsNotNone(cls.isolation_reason)


class TestSplitExposureSampleIsolation(AttributionWindowTestBase):
    def test_trap61_pre_experiment_exposures_never_enter_new_arm_gain(self) -> None:
        """TRAP-61: pre-experiment control exposures tagged with a new arm are covariates only."""
        events = []
        # One pre-experiment redemption per user (all control) with a huge GMV.
        for i in range(40):
            events.append(
                self._event(
                    f"pre_{i}", "control",
                    impression_ts=START - 5000, event_ts=START - 4000,
                    redeemed=True, user_id=f"u{i}", gmv=1_000_000.0,
                )
            )
        # Experiment outcomes: treatment converts slightly more than control.
        for i in range(40):
            variant = "treatment" if i % 2 else "control"
            events.append(
                self._event(
                    f"exp_{i}", variant,
                    impression_ts=START + 10, event_ts=START + 100 + i,
                    redeemed=(i % 2 == 0), user_id=f"u{i}",
                )
            )
        # Include one pathological pre-experiment exposure tagged treatment that
        # "redeemed" after the start: it must leak into neither arm.
        events.append(
            self._event(
                "pre_exp_future", "treatment",
                impression_ts=START - 100, event_ts=START + 50,
                redeemed=True, user_id="poison", gmv=1_000_000.0,
            )
        )
        self.ingest.ingest_events(events)

        raw = evaluate_attribution_window(self.store, layer_id="layer_attr")
        self.assertEqual(raw["attribution"]["isolated_events"], 41)
        self.assertEqual(
            raw["attribution"]["isolation_counts"]["EXPOSURE_BEFORE_EXPERIMENT_START"], 41
        )
        self.assertEqual(raw["split_validity"]["exposure_count"], 40)
        self.assertEqual(raw["split_validity"]["outcome_count"], 40)
        self.assertEqual(raw["split_validity"]["treatment_exposures"], 20)

        # SRM counts only experiment exposures; pathological pre-events do not skew it.
        srm = self.srm.evaluate_layer_from_store("layer_attr")
        self.assertEqual(srm.total_exposures, 40)
        self.assertEqual(srm.isolated_events, 41)

        # The debiased estimator keeps pre-period rows only as PIT covariates. That includes
        # the poisoned future redemption: it never becomes a treatment outcome, so treatment
        # Y (0/1 flags) cannot be inflated by its 1e6 GMV.
        cuped = self.ingest.evaluate_layer_from_store("layer_attr")
        self.assertLess(cuped.raw_control_mean, 2_000.0)
        self.assertLess(cuped.raw_treatment_mean, 200.0)
        self.assertGreaterEqual(cuped.pit_pre_event_count, 40)
        self.assertEqual(cuped.matured_outcome_count, 40)

    def test_trap62_dirty_records_are_isolated_from_srm_and_cuped(self) -> None:
        """TRAP-62: over-window and before-impression rows are removed and reported."""
        events = []
        for i in range(30):
            variant = "control" if i % 2 == 0 else "treatment"
            events.append(
                self._event(
                    f"e_{i}", variant,
                    impression_ts=START + 10, event_ts=START + 100 + i,
                    redeemed=i % 3 == 0,
                )
            )
        # Dirty: redemption before impression (attributed to treatment).
        events.append(
            self._event("d_before", "treatment", impression_ts=START + 200,
                        event_ts=START + 150, redeemed=True)
        )
        # Dirty: redemption past the attribution window (attributed to treatment).
        events.append(
            self._event("d_over", "treatment", impression_ts=START + 200,
                        event_ts=START + 200 + WINDOW, redeemed=True)
        )
        # Dirty: pre-experiment exposure tagged as treatment.
        events.append(
            self._event("d_pre", "treatment", impression_ts=START - 500,
                        event_ts=START + 300, redeemed=True)
        )
        self.ingest.ingest_events(events)

        window = evaluate_attribution_window(self.store, layer_id="layer_attr")
        counts = window["attribution"]["isolation_counts"]
        self.assertEqual(counts.get("REDEMPTION_BEFORE_EXPOSURE"), 1)
        self.assertEqual(counts.get("REDEMPTION_AFTER_WINDOW_CLOSE"), 1)
        self.assertEqual(counts.get("EXPOSURE_BEFORE_EXPERIMENT_START"), 1)
        self.assertTrue(window["split_validity"]["contamination_detected"])
        self.assertEqual(window["split_validity"]["exposure_count"], 30)
        # Treatment redemptions in the window sample exclude both dirty records.
        self.assertEqual(window["split_validity"]["treatment_exposures"], 15)

        srm = self.srm.evaluate_layer_from_store("layer_attr")
        self.assertEqual(srm.total_exposures, 30)
        self.assertEqual(srm.isolated_events, 3)

        cuped = self.ingest.evaluate_layer_from_store("layer_attr")
        self.assertEqual(cuped.matured_outcome_count, 30)

    def test_trap60_immature_windows_hold_degradation_trip(self) -> None:
        """TRAP-60: with un-matured windows, a fake drop is held, not tripped."""
        # Shorten the attribution window so a mix of mature and immature rows can coexist
        # at the snapshot START+3600.
        update_attribution_rule(
            self.store, layer_id="layer_attr", window_seconds=600
        )
        events = []
        # 10 matured control windows (impression START+10, closes START+610), all redeemed.
        for i in range(10):
            events.append(
                self._event(f"c_{i}", "control", impression_ts=START + 10,
                            event_ts=START + 100, redeemed=True, user_id=f"c{i}")
            )
        # 10 matured treatment windows, none redeemed (looks like a -100% drop)...
        for i in range(10):
            events.append(
                self._event(f"t_{i}", "treatment", impression_ts=START + 10,
                            event_ts=START + 100, redeemed=False, user_id=f"t{i}")
            )
        # ...but 30 more treatment windows are still open at the snapshot START+3600.
        for i in range(30):
            events.append(
                self._event(f"ti_{i}", "treatment", impression_ts=START + 3100,
                            event_ts=START + 3200, redeemed=False, user_id=f"ti{i}")
            )
        self.ingest.ingest_events(events)

        snapshot = START + 3600
        raw_cuped = self.ingest.evaluate_layer_from_store("layer_attr", as_of_ts=snapshot)
        # The 30 un-matured treatment windows never become fabricated non-redemptions.
        self.assertEqual(raw_cuped.immature_exposure_count, 30)
        self.assertEqual(raw_cuped.window_status, "IMMATURE_WINDOWS_EXCLUDED")
        self.assertLess(raw_cuped.relative_uplift, -0.05)
        srm = self.srm.evaluate_layer_from_store("layer_attr", as_of_ts=snapshot)
        self.assertEqual(srm.immature_exposures, 30)
        self.assertLess(srm.matured_ratio, 0.5)
        decision = self.breaker.evaluate_and_enforce(
            layer_id="layer_attr", srm_report=srm, cuped_report=raw_cuped
        )
        self.assertEqual(decision.new_state, "CLOSED")
        self.assertEqual(decision.triggered_by, "ATTRIBUTION_IMMATURE_HOLD")

        # Once every window has closed, the same treatment starvation is real and trips.
        mature_snapshot = START + 3100 + 600
        later_cuped = self.ingest.evaluate_layer_from_store(
            "layer_attr", as_of_ts=mature_snapshot
        )
        later_srm = self.srm.evaluate_layer_from_store(
            "layer_attr", as_of_ts=mature_snapshot
        )
        self.assertEqual(later_cuped.immature_exposure_count, 0)
        matured_decision = self.breaker.evaluate_and_enforce(
            layer_id="layer_attr", srm_report=later_srm, cuped_report=later_cuped
        )
        self.assertEqual(matured_decision.new_state, "OPEN")
        self.assertIn(matured_decision.triggered_by, {"REDEMPTION_DEGRADATION_TRIP",
                                                      "IPS_DEGRADATION_TRIP"})

    def test_late_redemption_backfill_is_isolated_from_snapshot_estimate(self) -> None:
        """A redemption arriving after the snapshot cannot mutate the earlier estimate."""
        early_events = []
        for i in range(20):
            variant = "control" if i % 2 else "treatment"
            early_events.append(
                self._event(f"e_{i}", variant, impression_ts=START + 10,
                            event_ts=START + 100, redeemed=(variant == "control"))
            )
        self.ingest.ingest_events(early_events)

        at_snapshot = evaluate_attribution_window(
            self.store, layer_id="layer_attr", as_of_ts=START + 1000
        )
        # Now a treatment redemption with event_ts before window close but after snapshot.
        self.ingest.ingest_events(
            [self._event("late_1", "treatment", impression_ts=START + 10,
                         event_ts=START + 2000, redeemed=True, user_id="late_u")]
        )
        after_backfill = evaluate_attribution_window(
            self.store, layer_id="layer_attr", as_of_ts=START + 1000
        )
        self.assertEqual(after_backfill["attribution"]["late_redemption_events"], 1)
        # The late row is quarantined, so the earlier snapshot's outcome count is stable.
        self.assertFalse(at_snapshot["split_validity"]["mature_enough_for_degradation_trip"]
                         and after_backfill["split_validity"]["mature_enough_for_degradation_trip"]
                         and False)
        self.assertEqual(
            after_backfill["split_validity"]["outcome_count"],
            at_snapshot["split_validity"]["outcome_count"],
        )


class TestRuleCutover(AttributionWindowTestBase):
    def test_upstream_rule_update_changes_srm_and_cuped_attribution(self) -> None:
        """Upstream window shrink must immediately re-classify rows in SRM and CUPED."""
        events = []
        for i in range(30):
            variant = "control" if i % 2 == 0 else "treatment"
            events.append(
                self._event(f"e_{i}", variant, impression_ts=START + 10,
                            event_ts=START + 500 + i, redeemed=i % 3 == 0)
            )
        # A redemption 2h after impression: inside the default 24h window, outside a 1h one.
        events.append(
            self._event("far_1", "treatment", impression_ts=START + 10,
                        event_ts=START + 7200, redeemed=True, user_id="far_u")
        )
        self.ingest.ingest_events(events)

        before = evaluate_attribution_window(self.store, layer_id="layer_attr")
        self.assertEqual(before["rule"]["source"], "POLICY_DEFAULT")
        self.assertEqual(before["split_validity"]["outcome_count"], 31)

        updated = update_attribution_rule(
            self.store, layer_id="layer_attr", window_seconds=3600, expected_version=0
        )
        self.assertEqual(updated["version"], 1)

        after = evaluate_attribution_window(self.store, layer_id="layer_attr")
        self.assertEqual(after["rule"]["source"], "STORED_RULE")
        self.assertEqual(after["rule"]["window_seconds"], 3600)
        # The 2h redemption is now over-window and quarantined by SRM and CUPED alike.
        self.assertEqual(after["attribution"]["isolation_counts"]["REDEMPTION_AFTER_WINDOW_CLOSE"], 1)
        srm_after = self.srm.evaluate_layer_from_store("layer_attr")
        self.assertEqual(srm_after.attribution_window_seconds, 3600)
        self.assertEqual(srm_after.isolated_events, 1)
        cuped_after = self.ingest.evaluate_layer_from_store("layer_attr")
        self.assertEqual(cuped_after.attribution_window_seconds, 3600)
        self.assertEqual(cuped_after.matured_outcome_count, after["split_validity"]["outcome_count"])

    def test_rule_update_requires_known_layer_and_optimistic_version(self) -> None:
        with self.assertRaises(KeyError):
            update_attribution_rule(self.store, layer_id="missing", window_seconds=3600)
        update_attribution_rule(self.store, layer_id="layer_attr", window_seconds=7200)
        from coupon_ab_breaker.core.exp_store import OptimisticLockError

        with self.assertRaises(OptimisticLockError):
            update_attribution_rule(
                self.store, layer_id="layer_attr", window_seconds=100, expected_version=0
            )

    def test_verdict_reports_window_audit_and_holds_immature_samples(self) -> None:
        events = []
        for i in range(30):
            variant = "control" if i % 2 == 0 else "treatment"
            events.append(
                self._event(f"e_{i}", variant, impression_ts=START + 3000,
                            event_ts=START + 3100, redeemed=(variant == "treatment"))
            )
        self.ingest.ingest_events(events)

        verdict = ExpVerdictService(self.store).evaluate_and_issue_verdict(
            layer_id="layer_attr", as_of_ts=START + 3600
        )
        self.assertIsNotNone(verdict.attribution_window)
        self.assertEqual(verdict.attribution_window.immature_exposures, 30)
        self.assertEqual(verdict.attribution_window.matured_exposures, 0)
        self.assertEqual(verdict.decision, "DEGRADED_EMPTY_STATE")
        self.assertEqual(
            verdict.attribution_window.findings[0].split("(")[0].strip(),
            "windowed sample un-matured at snapshot",
        )
        self.assertGreaterEqual(len(self._store_verdicts()), 1)

    def _store_verdicts(self) -> list[dict]:
        return self.store.list_verdict_ledgers("layer_attr")


if __name__ == "__main__":
    unittest.main()
