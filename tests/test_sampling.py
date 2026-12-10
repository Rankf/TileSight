"""Regression coverage for native sampling geometry and frozen S5000 predictions."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import nnls

import tilesight as ts
from tilesight.arch import H200_SXM
from tilesight.modeling.program import ContractError
from tilesight.modeling.program.sampling_s5000 import (
    load_s5000_sampling_profile,
    predict_s5000_sampling,
)

FIXTURES = Path(__file__).parent / "fixtures" / "sampling"
VALIDATION = json.loads((FIXTURES / "s5000_validation.json").read_text(encoding="utf-8"))


def test_native_dispatch_uses_residency_and_tail_policy():
    arch = H200_SXM().set_to_microbench()
    work = ts.SamplingWorkload("topk", arch.sm_count + 1, 32_768, "float16", 1024)
    report = ts.analyze_sampling(work, arch)
    launch = report.io.launches["mask"]
    geometry = work.geometry(arch.sm_count)
    assert report.branch == "conditional"
    assert launch.physical_ctas == geometry.physical_ctas
    assert launch.slots == geometry.capacity
    assert (launch.waves, launch.tail_work_units) == (2, 1)
    assert launch.spatial_scope == "list_schedule_tail_active_sms"

    context = ts.Context(residency_overrides=(("mask", 2),))
    report = ts.analyze_sampling(work, arch, k=work.vocab, context=context)
    launch = report.io.launches["mask"]
    assert report.branch == "bypass"
    assert (launch.waves, launch.slots, launch.residency_source) == (
        1,
        arch.sm_count * 2,
        "context_override",
    )


def test_cluster_capacity_and_rank_aware_boundary():
    work = ts.SamplingWorkload("topk_topp", 64, 32_768, "float16", 256, parts=4, cluster_size=4)
    assert work.geometry(132) == ts.SamplingGeometry(256, 64, 33, 2, 31)
    assert work.branch(50) == "regular"
    assert work.branch(work.vocab) == "weighted_only"
    with pytest.raises(ContractError, match="rank-aware"):
        ts.sampling_io_program(work)


def test_h200_fixed_topp_includes_streaming_and_scratch():
    work = ts.SamplingWorkload(
        "topp",
        batch=64,
        vocab=262_144,
        dtype="float16",
        threads=256,
        parts=4,
        residency=2,
        passes=4,
        streamed_elements=196_608,
        grid_barriers=9,
    )
    arch = H200_SXM().set_to_microbench()
    report = ts.analyze_sampling(work, arch)
    launch = report.io.launches["mask"]
    scratch = 4 * (1 + 256 * 4)
    assert report.branch == "weighted"
    assert (
        report.logical_read_bytes_per_cta
        == (262_144 * 2 + 4) / 4 + 196_608 * 2 * 5 / 4 + 4 * scratch
    )
    assert report.logical_write_bytes_per_cta == 262_144 * 2 / 4 + scratch
    assert launch.physical_ctas == 256
    assert launch.kernel_body_s > 0


def _predict_case(case, **overrides):
    kwargs = {
        "architecture": VALIDATION["architecture"],
        "kernel_source_commit": VALIDATION["kernel_source_commit"],
        "analytical_us": case["analytical_us"],
        "k": case.get("k"),
        "p": case.get("p"),
    }
    return predict_s5000_sampling(
        ts.SamplingWorkload(**case["workload"]),
        ts.SamplingScenario(**case["scenario"]),
        **(kwargs | overrides),
    )


def _case_id(case):
    work = case["workload"]
    return f"{work['operator']}-{work['batch']}x{work['vocab']}-{work['dtype']}-k{case.get('k')}"


@pytest.mark.parametrize("case", VALIDATION["cases"], ids=_case_id)
def test_frozen_s5000_prediction(case):
    actual = _predict_case(case)
    assert actual.predicted_us == pytest.approx(case["expected_us"], abs=1e-7, rel=0)
    assert abs(actual.predicted_us / case["observed_us"] - 1) < 0.20


@pytest.mark.parametrize(
    "override, error",
    [
        ({"architecture": "nvidia_h200"}, "architecture"),
        ({"kernel_source_commit": "another_revision"}, "kernel revision"),
        ({"k": None}, "Bind k"),
        ({"p": 0.8}, "p=0.9"),
        ({"distribution": "uniform"}, "Normal logits"),
        ({"analytical_us": float("nan")}, "finite"),
    ],
)
def test_s5000_rejects_incompatible_evidence(override, error):
    case = next(
        case
        for case in VALIDATION["cases"]
        if case["workload"]["operator"] == "topk_topp" and case["k"] == 50
    )
    with pytest.raises(ContractError, match=error):
        _predict_case(case, **override)


def test_topk_bypass_excludes_integer_search_service():
    case = next(case for case in VALIDATION["cases"] if case["workload"]["operator"] == "topk")
    regular = _predict_case(case)
    bypass = _predict_case(case, k=case["workload"]["vocab"])
    assert bypass.branch == "bypass"
    assert 0 < bypass.residual_us < regular.residual_us


def test_s5000_split_topp_requires_a_resident_grid():
    original = next(
        case
        for case in VALIDATION["cases"]
        if case["workload"]["operator"] == "topp" and case["workload"]["parts"] > 1
    )
    case = {**original, "workload": {**original["workload"], "batch": 5}}
    with pytest.raises(ContractError, match="whole grid"):
        _predict_case(case)


def test_refit_s5000_topp_uses_separate_training_rows():
    profile = load_s5000_sampling_profile()
    training = json.loads((FIXTURES / "s5000_topp_training.json").read_text(encoding="utf-8"))
    for name in ("schema_version", "architecture", "kernel_source_commit"):
        assert training[name] == profile[name] == VALIDATION[name]
    assert len(training["cases"]) == 15
    features, targets = [], []
    for case in training["cases"]:
        work = ts.SamplingWorkload(**case["workload"])
        activity = ts.SamplingScenario(**case["scenario"])
        waves = work.geometry(profile["sm_count"]).waves
        weight = 1 / max(case["measured_us"], 50)
        features.append(np.asarray(activity.topp_features(work, waves)) * weight)
        targets.append((case["measured_us"] - case["analytical_us"]) * weight)
    rates, _ = nnls(np.asarray(features), np.asarray(targets))
    assert rates == pytest.approx(profile["rates"]["topp_fp32"], abs=1e-7, rel=0)
