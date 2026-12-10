"""Opt-in S5000 MP31 sampling calibration for a pinned MUSA kernel revision."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from importlib.resources import files
from typing import Any, Mapping, Sequence

from .contract import ContractError
from .sampling import (
    DTYPE_BYTES,
    SamplingBranch,
    SamplingGeometry,
    SamplingScenario,
    SamplingWorkload,
)


@dataclass(frozen=True)
class S5000SamplingPrediction:
    branch: SamplingBranch
    geometry: SamplingGeometry
    analytical_us: float
    residual_us: float

    @property
    def predicted_us(self) -> float:
        return self.analytical_us + self.residual_us


def load_s5000_sampling_profile() -> dict[str, Any]:
    """Load a fresh copy of the bundled, versioned calibration coefficients."""
    profile = files("tilesight.arch").joinpath("sampling_s5000.json")
    return json.loads(profile.read_text(encoding="utf-8"))


def _dot(features: Sequence[float], coefficients: Sequence[float]) -> float:
    if len(features) != len(coefficients) or any(
        not math.isfinite(value) or value < 0 for value in coefficients
    ):
        raise ContractError(
            "Sampling profile coefficients must match the features and be nonnegative"
        )
    return sum(feature * rate for feature, rate in zip(features, coefficients))


def _interpolate(vocab: int, rates: Mapping[str, float]) -> float:
    points = sorted((int(width), rate) for width, rate in rates.items())
    if (
        len(points) < 2
        or len({width for width, _ in points}) != len(points)
        or any(width < 1 or not math.isfinite(rate) or rate < 0 for width, rate in points)
    ):
        raise ContractError("Invalid vocabulary calibration table")
    if not points[0][0] <= vocab <= points[-1][0]:
        raise ContractError("Vocabulary outside calibrated width range")
    for (left_width, left_rate), (right_width, right_rate) in zip(points, points[1:]):
        if vocab <= right_width:
            fraction = (vocab - left_width) / (right_width - left_width)
            return left_rate + (right_rate - left_rate) * fraction
    raise AssertionError("No interpolation interval")


def _topk_residual(
    work: SamplingWorkload,
    activity: SamplingScenario,
    branch: SamplingBranch,
    rates: Mapping[str, Any],
) -> float:
    if (work.batch, work.parts, work.threads) != (1, 1, 1024):
        raise ContractError("TopK calibration requires the single-row, single-CTA route")
    data_bytes = 2 * work.vocab * DTYPE_BYTES[work.dtype]
    base = _dot((1, data_bytes / 262_144), rates["base"])
    base += _dot((activity.bypass_private_site_bytes,), (rates["private_by_dtype"][work.dtype],))
    if branch == "bypass":
        return base
    if not activity.radix_rounds or not activity.padded_visits:
        raise ContractError("TopK search requires radix rounds and padded visits")
    return base + _dot(activity.topk_search_features(), rates["search"])


def _topp_residual(
    work: SamplingWorkload,
    activity: SamplingScenario,
    waves: int,
    coefficients: Sequence[float],
) -> float:
    if (work.dtype, work.passes, work.bins) != ("float32", 4, 256):
        raise ContractError("TopP calibration requires the four-pass FP32 route")
    if work.parts == 1:
        valid_launch = work.threads == 1024 and work.grid_barriers == 0
    else:
        valid_launch = (
            work.threads in (512, 1024) and work.grid_barriers == 9 and work.streamed_elements == 0
        )
    if not valid_launch or not activity.weighted_updates:
        raise ContractError("TopP calibration requires a supported launch and weighted updates")
    return _dot(activity.topp_features(work, waves), coefficients)


def _fused_residual(
    work: SamplingWorkload,
    activity: SamplingScenario,
    branch: SamplingBranch,
    waves: int,
    k: int | None,
    distribution: str,
    rates: Mapping[str, Any],
) -> float:
    if (work.dtype, work.parts, work.threads) != ("float32", 1, 1024):
        raise ContractError("Fused calibration requires the single-CTA-per-row FP32 route")
    if branch == "weighted_only":
        if not activity.weighted_rounds or not activity.weighted_updates:
            raise ContractError("Fused bypass requires weighted rounds and updates")
        return _dot(activity.fused_bypass_features(work, waves), rates["fused_skip_fp32"])
    if k != 50 or distribution != "normal":
        raise ContractError("Fused regular calibration requires k=50 and Normal logits")
    return waves * _interpolate(work.vocab, rates["fused_regular_fp32_per_wave"])


def predict_s5000_sampling(
    work: SamplingWorkload,
    activity: SamplingScenario,
    *,
    architecture: str,
    kernel_source_commit: str,
    analytical_us: float,
    k: int | None = None,
    p: float | None = None,
    distribution: str = "normal",
    profile: Mapping[str, Any] | None = None,
) -> S5000SamplingPrediction:
    """Add a per-launch residual to the matching analytical kernel-body baseline.

    The caller supplies the baseline used by the calibration and the selected
    kernel's revision and shape-derived launch. Activity is scenario specific.
    """
    if profile is None:
        profile = load_s5000_sampling_profile()
    if profile["schema_version"] != 1 or architecture != profile["architecture"]:
        raise ContractError("Sampling calibration profile schema or architecture mismatch")
    if kernel_source_commit != profile["kernel_source_commit"]:
        raise ContractError("Sampling calibration kernel revision mismatch")
    if not math.isfinite(analytical_us) or analytical_us < 0:
        raise ContractError("Analytical kernel-body time must be finite and nonnegative")
    if work.cluster_size != 1 or work.residency != profile["residency"]:
        raise ContractError("Sampling cluster or residency outside the S5000 profile")
    branch = work.branch(k)
    if branch == "conditional":
        raise ContractError("Bind k or evaluate separate sampling scenarios")
    if work.operator != "topk" and p != 0.9:
        raise ContractError("Weighted S5000 calibration requires p=0.9")

    max_vocab = 131_072 if work.operator == "topp" else 128_256
    if not 32_768 <= work.vocab <= max_vocab:
        raise ContractError("Vocabulary outside calibrated width range")
    geometry = work.geometry(profile["sm_count"])
    if work.grid_barriers and geometry.waves > 1:
        raise ContractError("Sampling grid barriers require the whole grid to be resident")
    rates = profile["rates"]
    if work.operator == "topk":
        residual = _topk_residual(work, activity, branch, rates["topk_b1"])
    elif work.operator == "topp":
        residual = _topp_residual(work, activity, geometry.waves, rates["topp_fp32"])
    else:
        residual = _fused_residual(work, activity, branch, geometry.waves, k, distribution, rates)
    return S5000SamplingPrediction(branch, geometry, analytical_us, residual)
