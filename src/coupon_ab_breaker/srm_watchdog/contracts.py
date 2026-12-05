"""Contracts for SRM chi-square evaluation and zero-conversion bucket health."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ArmTrafficObservation:
    """Observed exposure and redemption counts for one variant arm."""

    variant_id: str
    expected_ratio: float
    observed_exposures: int
    observed_redemptions: int = 0
    isolated_events: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "variant_id": self.variant_id,
            "expected_ratio": self.expected_ratio,
            "observed_exposures": self.observed_exposures,
            "observed_redemptions": self.observed_redemptions,
            "isolated_events": self.isolated_events,
        }


@dataclass(frozen=True)
class BucketConversionHealth:
    """Per-variant exposure share, residual, and zero-safe redemption rate."""

    variant_id: str
    expected_ratio: float
    observed_exposures: int
    expected_exposures: float
    observed_share: float
    observed_redemptions: int
    redemption_rate: float | None
    pearson_residual: float
    status_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "variant_id": self.variant_id,
            "expected_ratio": self.expected_ratio,
            "observed_exposures": self.observed_exposures,
            "expected_exposures": self.expected_exposures,
            "observed_share": self.observed_share,
            "observed_redemptions": self.observed_redemptions,
            "redemption_rate": self.redemption_rate,
            "pearson_residual": self.pearson_residual,
            "status_code": self.status_code,
        }


@dataclass(frozen=True)
class SRMReport:
    """Complete Sample Ratio Mismatch diagnostic report for one experiment layer."""

    layer_id: str
    experiment_id: str
    total_exposures: int
    total_redemptions: int
    chi_square_stat: float
    degrees_of_freedom: int
    p_value: float
    alpha: float
    srm_detected: bool
    status_code: str
    arm_details: tuple[BucketConversionHealth, ...]
    attribution_window_seconds: int = 0
    attribution_window_version: int = 0
    as_of_ts: int | None = None
    matured_exposures: int = 0
    immature_exposures: int = 0
    isolated_events: int = 0
    isolation_counts: dict[str, int] = field(default_factory=dict)

    @property
    def matured_ratio(self) -> float:
        if self.total_exposures <= 0:
            return 0.0
        return round(self.matured_exposures / self.total_exposures, 8)

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_id": self.layer_id,
            "experiment_id": self.experiment_id,
            "total_exposures": self.total_exposures,
            "total_redemptions": self.total_redemptions,
            "chi_square_stat": self.chi_square_stat,
            "degrees_of_freedom": self.degrees_of_freedom,
            "p_value": self.p_value,
            "alpha": self.alpha,
            "srm_detected": self.srm_detected,
            "status_code": self.status_code,
            "arm_details": [item.to_dict() for item in self.arm_details],
            "attribution_window_seconds": self.attribution_window_seconds,
            "attribution_window_version": self.attribution_window_version,
            "as_of_ts": self.as_of_ts,
            "matured_exposures": self.matured_exposures,
            "immature_exposures": self.immature_exposures,
            "matured_ratio": self.matured_ratio,
            "isolated_events": self.isolated_events,
            "isolation_counts": dict(self.isolation_counts),
        }
