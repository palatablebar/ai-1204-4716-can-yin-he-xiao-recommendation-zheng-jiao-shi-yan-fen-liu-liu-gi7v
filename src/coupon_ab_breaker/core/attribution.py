"""Pure attribution-window primitives shared by SRM (M4), CUPED/IPS (M5) and verdict (M7).

Rules implemented here (single source of truth for every module):

* A redemption is attributable to an exposure only inside its own half-open window
  ``[impression_ts, impression_ts + window_seconds)`` (TRAP-23, reused).
* ``as_of_ts`` is the evaluation snapshot. A window is *matured* once the snapshot has
  reached its close, i.e. ``as_of_ts >= impression_ts + window_seconds + tolerance``.
  While a window is not mature, the future redemption may still arrive, so absence of a
  redemption is not evidence of a drop; these rows are quarantined as ``IMMATURE_PENDING``.
* A row whose redemption timestamp is after the snapshot is a *late backfill*: it cannot
  retroactively mutate a decision computed at ``as_of_ts`` and is quarantined.
* Rows that overshoot the window, precede their own impression, or whose impression
  precedes the experiment start never enter the split exposure sample or the debiased
  ranking estimator.
"""

from __future__ import annotations

from dataclasses import dataclass

CAT_PRE_EXPERIMENT_EXPOSURE = "PRE_EXPERIMENT_EXPOSURE"
CAT_REDEMPTION_BEFORE_IMPRESSION = "REDEMPTION_BEFORE_IMPRESSION"
CAT_REDEMPTION_AFTER_WINDOW = "REDEMPTION_AFTER_WINDOW"
CAT_LATE_BACKFILL = "LATE_REDEMPTION_BACKFILL"
CAT_IMMATURE_PENDING = "IMMATURE_PENDING"
CAT_MATURED_REDEEMED = "MATURED_REDEEMED"
CAT_MATURED_NOT_REDEEMED = "MATURED_NOT_REDEEMED"

#: Rows excluded from the split exposure sample and from SNIPS / CUPED outcome samples.
DIRTY_CATEGORIES = frozenset(
    {
        CAT_PRE_EXPERIMENT_EXPOSURE,
        CAT_REDEMPTION_BEFORE_IMPRESSION,
        CAT_REDEMPTION_AFTER_WINDOW,
        CAT_LATE_BACKFILL,
    }
)

#: Rows that are legitimate experiment exposures (their assignment is known).
EXPOSURE_CATEGORIES = frozenset(
    {CAT_IMMATURE_PENDING, CAT_MATURED_REDEEMED, CAT_MATURED_NOT_REDEEMED}
)

#: Rows usable as experiment outcomes (window closed and not a late backfill).
OUTCOME_CATEGORIES = frozenset({CAT_MATURED_REDEEMED, CAT_MATURED_NOT_REDEEMED})

ISOLATION_REASON: dict[str, str] = {
    CAT_PRE_EXPERIMENT_EXPOSURE: "EXPOSURE_BEFORE_EXPERIMENT_START",
    CAT_REDEMPTION_BEFORE_IMPRESSION: "REDEMPTION_BEFORE_EXPOSURE",
    CAT_REDEMPTION_AFTER_WINDOW: "REDEMPTION_AFTER_WINDOW_CLOSE",
    CAT_LATE_BACKFILL: "LATE_REDEMPTION_AFTER_SNAPSHOT",
}


@dataclass(frozen=True)
class AttributionRule:
    """Resolved attribution rule for one layer."""

    layer_id: str
    window_seconds: int
    closed_tolerance_seconds: int = 0
    version: int = 0
    source: str = "POLICY_DEFAULT"
    min_matured_ratio_for_trip: float = 0.5

    def __post_init__(self) -> None:
        if self.window_seconds <= 0:
            raise ValueError(f"window_seconds must be positive, got {self.window_seconds}")
        if self.closed_tolerance_seconds < 0:
            raise ValueError(
                f"closed_tolerance_seconds must be non-negative, "
                f"got {self.closed_tolerance_seconds}"
            )
        if not 0.0 <= self.min_matured_ratio_for_trip <= 1.0:
            raise ValueError(
                f"min_matured_ratio_for_trip must be in [0, 1], "
                f"got {self.min_matured_ratio_for_trip}"
            )

    def to_dict(self) -> dict:
        return {
            "layer_id": self.layer_id,
            "window_seconds": self.window_seconds,
            "closed_tolerance_seconds": self.closed_tolerance_seconds,
            "min_matured_ratio_for_trip": self.min_matured_ratio_for_trip,
            "version": self.version,
            "source": self.source,
        }


@dataclass(frozen=True)
class WindowClassification:
    """Pure classification of one exposure/redemption pair against its own window."""

    category: str
    in_window: bool
    matured: bool
    late: bool
    isolated: bool
    counts_as_exposure: bool
    counts_as_outcome: bool
    window_end_ts: int
    isolation_reason: str | None

    def to_dict(self) -> dict:
        return {
            "category": self.category,
            "in_window": self.in_window,
            "matured": self.matured,
            "late": self.late,
            "isolated": self.isolated,
            "counts_as_exposure": self.counts_as_exposure,
            "counts_as_outcome": self.counts_as_outcome,
            "window_end_ts": self.window_end_ts,
            "isolation_reason": self.isolation_reason,
        }


def resolve_rule(
    layer_id: str,
    *,
    stored: dict | None,
    default_window_seconds: int,
    default_tolerance_seconds: int = 0,
    default_min_matured_ratio: float = 0.5,
) -> AttributionRule:
    """Prefer the persisted upstream rule; otherwise fall back to policy defaults."""
    if stored is not None:
        return AttributionRule(
            layer_id=layer_id,
            window_seconds=int(stored["window_seconds"]),
            closed_tolerance_seconds=int(stored.get("closed_tolerance_seconds", 0)),
            min_matured_ratio_for_trip=float(stored.get("min_matured_ratio_for_trip", 0.5)),            version=int(stored.get("version", 0)),
            source="STORED_RULE",
        )
    return AttributionRule(
        layer_id=layer_id,
        window_seconds=int(default_window_seconds),
        closed_tolerance_seconds=int(default_tolerance_seconds),
        version=0,
        source="POLICY_DEFAULT",
        min_matured_ratio_for_trip=float(default_min_matured_ratio),
    )


def classify_exposure(
    *,
    impression_ts: int,
    event_ts: int,
    redeemed: bool,
    experiment_start_ts: int,
    window_seconds: int,
    as_of_ts: int | None = None,
    closed_tolerance_seconds: int = 0,
) -> WindowClassification:
    """Classify one row. ``as_of_ts=None`` means a fully-matured offline replay."""
    if window_seconds <= 0:
        raise ValueError(f"window_seconds must be positive, got {window_seconds}")
    window_end = int(impression_ts) + int(window_seconds)

    if impression_ts < experiment_start_ts:
        return WindowClassification(
            category=CAT_PRE_EXPERIMENT_EXPOSURE,
            in_window=False,
            matured=False,
            late=False,
            isolated=True,
            counts_as_exposure=False,
            counts_as_outcome=False,
            window_end_ts=window_end,
            isolation_reason=ISOLATION_REASON[CAT_PRE_EXPERIMENT_EXPOSURE],
        )
    if event_ts < impression_ts:
        return WindowClassification(
            category=CAT_REDEMPTION_BEFORE_IMPRESSION,
            in_window=False,
            matured=False,
            late=False,
            isolated=True,
            counts_as_exposure=False,
            counts_as_outcome=False,
            window_end_ts=window_end,
            isolation_reason=ISOLATION_REASON[CAT_REDEMPTION_BEFORE_IMPRESSION],
        )
    if event_ts >= window_end:
        return WindowClassification(
            category=CAT_REDEMPTION_AFTER_WINDOW,
            in_window=False,
            matured=False,
            late=False,
            isolated=True,
            counts_as_exposure=False,
            counts_as_outcome=False,
            window_end_ts=window_end,
            isolation_reason=ISOLATION_REASON[CAT_REDEMPTION_AFTER_WINDOW],
        )

    matured = (
        True
        if as_of_ts is None
        else int(as_of_ts) >= window_end + int(closed_tolerance_seconds)
    )
    late = as_of_ts is not None and event_ts > int(as_of_ts)

    if late:
        category = CAT_LATE_BACKFILL
        in_window = True
        isolated = True
        counts_as_exposure = False
        counts_as_outcome = False
    elif not matured:
        category = CAT_IMMATURE_PENDING
        in_window = True
        isolated = True
        counts_as_exposure = True
        counts_as_outcome = False
    else:
        category = CAT_MATURED_REDEEMED if redeemed else CAT_MATURED_NOT_REDEEMED
        in_window = True
        isolated = False
        counts_as_exposure = True
        counts_as_outcome = True

    return WindowClassification(
        category=category,
        in_window=in_window,
        matured=matured and not late,
        late=late,
        isolated=isolated,
        counts_as_exposure=counts_as_exposure,
        counts_as_outcome=counts_as_outcome,
        window_end_ts=window_end,
        isolation_reason=ISOLATION_REASON.get(category),
    )


def classify_records(
    records: list,
    *,
    experiment_start_ts: int,
    window_seconds: int,
    as_of_ts: int | None = None,
    closed_tolerance_seconds: int = 0,
) -> list[tuple[object, WindowClassification]]:
    """Classify every record once and return (record, classification) pairs."""
    classified: list[tuple[object, WindowClassification]] = []
    for record in records:
        if isinstance(record, dict):
            impression_ts = int(record.get("impression_ts", record["event_ts"]))
            event_ts = int(record["event_ts"])
            redeemed = bool(record.get("redeemed", False))
        else:
            impression_ts = int(record.impression_ts)
            event_ts = int(record.event_ts)
            redeemed = bool(record.redeemed)
        classified.append(
            (
                record,
                classify_exposure(
                    impression_ts=impression_ts,
                    event_ts=event_ts,
                    redeemed=redeemed,
                    experiment_start_ts=experiment_start_ts,
                    window_seconds=window_seconds,
                    as_of_ts=as_of_ts,
                    closed_tolerance_seconds=closed_tolerance_seconds,
                ),
            )
        )
    return classified


def filter_stratified_events(
    records: list,
    *,
    experiment_start_ts: int,
    window_seconds: int,
    as_of_ts: int | None = None,
    closed_tolerance_seconds: int = 0,
) -> tuple[list, list, dict[str, int], int, int]:
    """Split records into (outcome records, exposure records, isolation counts, matured, immature).

    Records may be ``RedemptionEventRecord`` objects or dict rows with the same keys.
    Outcome records are a subset of exposure records: exposures also include immature
    windows whose assignment is known but whose redemption is not yet decidable.
    """
    outcomes: list = []
    exposures: list = []
    isolation_counts: dict[str, int] = {}
    matured = 0
    immature = 0

    for record, classified in classify_records(
        records,
        experiment_start_ts=experiment_start_ts,
        window_seconds=window_seconds,
        as_of_ts=as_of_ts,
        closed_tolerance_seconds=closed_tolerance_seconds,
    ):
        if classified.counts_as_exposure:
            exposures.append(record)
            if classified.category == CAT_IMMATURE_PENDING:
                immature += 1
        if classified.counts_as_outcome:
            outcomes.append(record)
            matured += 1
        if classified.isolated:
            reason = classified.isolation_reason
            if reason:
                isolation_counts[reason] = isolation_counts.get(reason, 0) + 1
    return outcomes, exposures, isolation_counts, matured, immature
