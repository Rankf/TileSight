"""Profile one TileLang kernel with TileSight.

    from tilesight.tilelang import profile_source_file
    result = profile_source_file("kernels/gemm.py", "build_kernel", factory_args={...})
    print(result.status, result.payload()["estimate"])

A refused analysis is a result, not an exception: ``status == "refused"`` and
``refusal`` names the missing fact.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional

from ..modeling import program as sight
from . import backend
from .capture import Capture, capture
from .diagnose import POLICY, diagnose, loop_service
from .emit import build, inject_mir, lane_enumeration_ids, match_mir_components
from .entry import KernelRequest, resolve
from .errors import Refusal
from .mcc_facts import CompilerFacts, extract as extract_mcc, split_compile_flags
from .residency import Residency, solve as solve_residency
from .s5000_chip import (DEFAULT_CALIBRATION, REFERENCE_CALIBRATION, S5000ChipCalibration, S5000InnerWork,
                         inner_work_from_profile, static_work_from_profile)
from .translate import LoopN, Op, Program, translate

SCHEMA = "tilesight-tilelang-profile/v1"
_CONTRACT_ERRORS = {"ContractError", "UnsupportedError", "ModelingValidationError", "LoweringError"}


@dataclass
class Profile:
    status: str
    request: Dict[str, Any]
    refusal: Optional[Dict[str, str]] = None
    capture: Optional[Capture] = None
    program: Optional[Program] = None
    residency: Optional[Residency] = None
    estimate: Optional[backend.Estimate] = None
    arch_name: str = ""
    arch_profile: str = ""
    context: Dict[str, Any] = field(default_factory=dict)
    observation: Optional[Dict[str, Any]] = None   # joint analysis: measured facts, adopted inputs, steps
    baseline_s: Optional[float] = None               # estimate from compile facts alone (joint analysis)
    notes: List[str] = field(default_factory=list)
    compiler_facts: Optional[CompilerFacts] = None
    compiler_refusal: Optional[Dict[str, str]] = None
    finite_l2: bool = False
    mir_work: bool = False
    chip_calibration: Optional[S5000ChipCalibration] = None
    static_precision: bool = False

    @property
    def predicted_s(self) -> Optional[float]:
        """End-to-end prediction, including modeled startup and CTA dispatch."""
        if self.estimate is None:
            return None
        if self.chip_calibration is None:
            return self.estimate.kernel_body_s
        return self.chip_calibration.predict_us(self.s5000_work()) * 1e-6

    def s5000_work(self) -> S5000InnerWork:
        """Return uncalibrated S5000 service terms used for the prediction."""
        arch_obj = backend.arch(self.arch_name, self.arch_profile)
        if self.static_precision and self.compiler_facts is not None:
            launch = builder(self, include_mir=False)(self.estimate.effective_residency).launches[0]
            return static_work_from_profile(self, launch, arch_obj)
        return inner_work_from_profile(self, arch_obj)

    @property
    def result(self) -> Any:
        """TileSight's analysis of one CTA per SM (per-op costs, loops, cache, traffic)."""

        return None if self.estimate is None else self.estimate.single

    def payload(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"schema": SCHEMA, "status": self.status, "request": self.request,
                               "refusal": self.refusal, "notes": list(self.notes)}
        if self.capture is not None:
            device = self.capture.device
            out["identity"] = {
                "planned_ir_sha256": self.capture.planned_sha256,
                "kernel_source_sha256": hashlib.sha256(self.capture.kernel_source.encode()).hexdigest(),
                "compiler": dict(self.capture.compiler),
                "pass_configs": {k: v for k, v in self.capture.pass_configs},
                "target_arch": self.capture.target_arch,
                "tilesight_version": _tilesight_version(),
                "arch": self.arch_name, "arch_profile": self.arch_profile, "context": self.context,
            }
            out["launch"] = {"symbol": device.symbol, "threads": device.thread_count,
                             "device_grid": [axis if isinstance(axis, int) else str(axis) for axis in device.grid],
                             "dynamic_shared_bytes": device.dynamic_shared_bytes,
                             "mechanisms": list(device.mechanisms)}
        if self.program is not None:
            out["launch"].update({"grid": dict(self.program.grid), "warp_specialized": self.program.warp_specialized,
                                  "roles": list(self.program.actors), "bindings": dict(self.program.bindings)})
            out["program"] = _program_payload(self.program)
        if self.compiler_facts is not None:
            out["compiler_facts"] = asdict(self.compiler_facts)
        if self.compiler_refusal is not None:
            out["compiler_refusal"] = self.compiler_refusal
        if self.residency is not None:
            r = self.residency
            out["residency"] = {"ctas_per_sm": r.resident_ctas_per_sm, "source": "TileSight + offline MCC" if self.compiler_facts else "TileSight declared storage",
                                "max_blocks_per_sm": r.max_blocks_per_sm,
                                "hardware_limits": dict(r.hardware_limits), "binding": list(r.binding),
                                "storage_per_cta_bytes": dict(r.storage_per_cta),
                                "capacity_per_sm_bytes": dict(r.capacity_per_sm),
                                "unchecked_register_buffers": list(r.unchecked_registers)}
        if self.estimate is not None:
            out.update(_analysis_payload(self))
        if self.observation is not None:
            out["observation"] = dict(self.observation)
            if self.estimate is not None:
                out["observation"]["comparison"] = _comparison(self, out)
        return out


def _comparison(profile: "Profile", payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    facts = profile.observation["measured"]
    traffic = payload["traffic"]
    declared = dict(profile.residency.storage_per_cta) if profile.residency else {}
    threads = profile.capture.device.thread_count
    utilization = next((d["values"].get("kernel_utilization", {}) for d in payload["diagnoses"]
                        if d["kind"] == "pipeline_bottleneck"), {})
    rows = [
        ("kernel time (s)", profile.estimate.kernel_body_s, facts["kernel_time_s"]),
        ("DRAM read (bytes)", traffic["ddr_read_bytes"], facts["dram_read_bytes"]),
        ("DRAM write (bytes)", traffic["ddr_write_bytes"], facts["dram_write_bytes"]),
        ("L2 read (bytes)", traffic["l2_read_request_bytes"], facts["l2_read_bytes"]),
        ("L2 write (bytes)", traffic["l2_write_request_bytes"], facts["l2_write_bytes"]),
        ("resident CTAs per SM", profile.residency.resident_ctas_per_sm if profile.residency else profile.estimate.residency,
         facts["resident_ctas_per_sm"]),
        ("register file per CTA (bytes)", declared.get("register") or None,
         None if facts["registers_per_thread"] is None else facts["registers_per_thread"] * threads * 4),
        ("shared memory per CTA (bytes)", declared.get("smem") or None, facts["smem_per_cta_bytes"]),
        ("tensor pipe busy (%)", 100 * utilization["tensor"] if "tensor" in utilization else None,
         facts["tensor_utilization_pct"]),
    ]
    return [{"quantity": q, "model": m, "measured": v,
             "ratio": None if m is None or v is None or not v else m / v} for q, m, v in rows]


def _program_payload(program: Program) -> Dict[str, Any]:
    def item(x: Any) -> Dict[str, Any]:
        if isinstance(x, LoopN):
            return {"loop": x.name, "trips": x.trips if isinstance(x.trips, int) else str(x.trips), "stages": x.stages,
                    "prologue": [item(y) for y in x.prologue], "body": [item(y) for y in x.body],
                    "epilogue": [item(y) for y in x.epilogue],
                    "issue_order": {k: list(v) for k, v in x.issue_order.items()},
                    "barriers": [list(h) for h in x.hints]}
        op: Op = x
        def side(value: Any) -> Any:
            return value if isinstance(value, (str, type(None))) else {"tensor": value.tensor, "items": [list(i) for i in value.items],
                                                                           "volume_only": value.volume_only,
                                                                           "region_bytes": value.region_bytes}
        return {"op": op.name, "kind": op.kind, "role": op.actor, "window": op.window, "src": side(op.src),
                "dst": side(op.dst), "engine": op.engine, "inputs": list(op.inputs), "output": op.output,
                "work_per_element": [list(w) for w in op.ops]}
    return {
        "tensors": {n: {"shape": list(t.shape), "dtype": t.dtype, "source": t.source,
                        "view": None if t.view is None else list(t.view)} for n, t in program.tensors.items()},
        "buffers": {n: {"storage": b.storage, "shape": list(b.shape), "dtype": b.dtype, "slots": b.slots,
                        "carried": b.carried} for n, b in program.buffers.items()},
        "items": [item(x) for x in program.items],
    }


def _traffic(t: Any) -> Dict[str, float]:
    return {k: float(getattr(t, k)) for k in ("payload_read_bytes", "payload_write_bytes", "ddr_read_bytes",
                                                "ddr_write_bytes", "l2_read_request_bytes", "l2_write_request_bytes",
                                                "l1_5_read_request_bytes", "l1_5_write_request_bytes")}


def _tilesight_version() -> Optional[str]:
    try:
        return importlib.metadata.version("tilesight")
    except importlib.metadata.PackageNotFoundError:
        return None


def _analysis_payload(profile: Profile) -> Dict[str, Any]:
    est = profile.estimate
    single = est.single
    launch = single.launches["main"]
    loops = []
    for path in single.regions:
        region = single.regions[path]
        if region.kind != "loop":
            continue
        ii = region.ii
        loops.append({
            "path": path, "trips": region.trip_count, "total_s": region.total_s, "steady_s": region.steady_s,
            "ii": None if ii is None else {k: getattr(ii, k) for k in ("resource_ii_s", "recurrence_ii_s", "credit_ii_s",
                                                                        "selected_ii_s", "scope", "search_complete")},
            "service_per_iteration_s": loop_service(single, path) if ii is not None else {},
        })
    ops = []
    for path in single.ops:
        op = single.ops[path]
        group = op.cost_groups[0] if op.cost_groups else None
        ops.append({"path": path, "kind": op.kind, "count": op.count, "useful_flops": op.useful_flops,
                    "executed_bytes": op.executed_bytes,
                    "latency_s": None if group is None else group.completion_latency_s,
                    "service_s": {} if group is None else {r: s for r, s in group.service_s},
                    "traffic": _traffic(op.traffic_total)})
    payload = {
        "estimate": {"predicted_s": profile.predicted_s, "kernel_body_s": est.kernel_body_s, "upper_s": est.upper_s, "composition": est.composition,
                     "compile_facts_only_s": profile.baseline_s,
                     "resident_ctas_per_sm": est.residency, "effective_resident_ctas_per_sm": est.effective_residency,
                     "single_cta_kernel_body_s": launch.kernel_body_s,
                     "waves_single_cta": launch.waves, "work_units": launch.work_units, "sm_count": launch.sm_count},
        "loops": loops, "ops": ops, "traffic": _traffic(launch.traffic_total),
        "tilesight_notes": list(single.diagnostics.notes) + list(getattr(single.diagnostics, "approximations", ())),
    }
    payload["diagnoses"] = diagnose(profile, payload, profile.observation)
    payload["diagnosis_policy"] = dict(POLICY)
    return payload


def builder(profile: Profile, *, include_mir: bool = True) -> Any:
    """``residency -> tilesight Program`` for this profile's translated kernel."""

    program, device = profile.program, profile.capture.device
    facts = profile.compiler_facts
    promoted = profile.chip_calibration is not None
    arch_obj = backend.arch(profile.arch_name, profile.arch_profile) if (profile.mir_work or promoted) and facts else None

    metadata = {}
    if profile.finite_l2:
        metadata["finite_l2"] = True
    if profile.arch_name == "S5000" and profile.capture.target_arch.removeprefix("musa:") == "mp_31":
        metadata["frontend_trace_event_budget"] = 250_000

    def build_at(residency):
        native = build(program, sight, residency=residency, mechanisms=device.mechanisms, metadata=metadata)
        if promoted and arch_obj is not None and device.dynamic_shared_bytes is not None:
            launch = native.launches[0]
            capacity = arch_obj.configurable_smem_capacity
            physical = device.dynamic_shared_bytes + facts.static_smem_bytes
            if 0 < physical <= capacity < launch.storage_bytes().get("smem", 0):
                # Shared buffers in planned TIR can later alias or be
                # reallocated. Use the compiled allocation for admission
                # only when the logical declaration would reject the CTA.
                launch = replace(launch, metadata=(*launch.metadata, ("compiler_smem_bytes", physical)))
                native = replace(native, launches=(launch,))
        if include_mir and profile.mir_work and facts is not None:
            lanes = lane_enumeration_ids(program.items) if promoted else ()
            actors = dict(program.actor_threads) if profile.static_precision else {}
            components = match_mir_components(native.launches[0], facts.loop_components,
                                              lane_loops=lanes, actor_threads=actors) if (
                                                  profile.static_precision and len(facts.loop_components) > 1) else ()
            return inject_mir(native, facts, arch_obj.occupancy_warp_size, lane_loops=lanes,
                              component_bindings=components, actor_threads=actors)
        return native

    return build_at


def _request(kernel: KernelRequest) -> Dict[str, Any]:
    return {"file": kernel.file, "function": kernel.function, "factory_args": dict(kernel.factory_args),
            "specialization": dict(kernel.specialization), "target_arch": kernel.target_arch,
            "pass_configs": None if kernel.pass_configs is None else dict(kernel.pass_configs),
            "bindings": dict(kernel.bindings)}


def _contract_refusal(error):
    name = type(error).__name__
    if name not in _CONTRACT_ERRORS:
        raise error
    return {"code": "TILESIGHT_" + name.upper(), "message": str(error)}


def _estimate_profile(profile, *, clock_overrides=None, residency_override=None):
    arch_obj = backend.arch(profile.arch_name, profile.arch_profile)
    device = profile.capture.device
    build_program = builder(profile)
    profile.residency = solve_residency(build_program(1), arch_obj, backend.options(),
                                        threads_per_cta=device.thread_count,
                                        dynamic_smem_bytes=device.dynamic_shared_bytes,
                                        compiler_facts=profile.compiler_facts)
    profile.notes.extend(profile.residency.notes)
    residency = residency_override or profile.residency.resident_ctas_per_sm
    context = None
    if clock_overrides:
        context = sight.Context(clock_overrides=tuple(sorted(clock_overrides.items())), label="calibrated")
        profile.context = {"clock_overrides": dict(clock_overrides)}
    profile.estimate = backend.estimate(build_program, arch_obj, residency, context=context)
    profile.status = "complete"


_MCC_FALLBACK_NOTE = "Offline MCC unavailable. Using the TIR-only residency limits."


def _load_compiler_facts(profile, *, compile_flags=(), cache_dir=None):
    profile.compiler_facts = None
    profile.compiler_refusal = None
    if profile.capture is None:
        return
    capture = profile.capture
    try:
        profile.compiler_facts = extract_mcc(capture.kernel_source, symbol=capture.device.symbol,
                                             target_arch=capture.target_arch,
                                             compile_flags=split_compile_flags(compile_flags), cache_dir=cache_dir)
    except Refusal as refusal:
        profile.compiler_refusal = refusal.payload()
        profile.notes.append(_MCC_FALLBACK_NOTE)


def profile_with_mcc(baseline: Profile, *, compile_flags=(), cache_dir=None) -> Profile:
    """Reuse the same lowering and translation with optional offline MCC facts."""
    notes = list(baseline.notes)
    if baseline.residency is not None:
        count = len(baseline.residency.notes)
        if count:
            del notes[-count:]
    profile = replace(baseline, notes=[note for note in notes if note != _MCC_FALLBACK_NOTE])
    _load_compiler_facts(profile, compile_flags=compile_flags, cache_dir=cache_dir)
    if profile.program is not None and (baseline.status == "complete" or profile.compiler_facts is not None):
        profile = replace(profile, status="refused", refusal=None, estimate=None, residency=None)
        try:
            _estimate_profile(profile, clock_overrides=profile.context.get("clock_overrides"))
        except Refusal as refusal:
            profile.refusal = refusal.payload()
        except Exception as error:
            profile.refusal = _contract_refusal(error)
    elif baseline.residency is not None:
        profile.notes.extend(baseline.residency.notes)
    return profile


def profile_inner_stages(baseline: Profile, *, finite_l2: bool = True, mir_work: bool = False,
                         use_compiler_facts: bool = True) -> Profile:
    """Reprice a captured profile without compiling or changing its frontend route."""
    if baseline.status != "complete":
        return baseline
    profile = replace(baseline, status="refused", refusal=None, estimate=None, residency=None,
                      finite_l2=finite_l2, mir_work=mir_work, chip_calibration=None, static_precision=False,
                      notes=list(baseline.notes),
                      compiler_facts=baseline.compiler_facts if use_compiler_facts else None)
    try:
        _estimate_profile(profile, clock_overrides=profile.context.get("clock_overrides"))
    except Refusal as refusal:
        profile.refusal = refusal.payload()
    except Exception as error:
        profile.refusal = _contract_refusal(error)
    return profile


def profile_request(kernel: KernelRequest, *, arch: str = "H200_SXM", arch_profile: str = "set_to_microbench",
                    clock_overrides: Optional[Mapping[str, float]] = None,
                    residency_override: Optional[int] = None,
                    prim_func: Any = None, use_mcc: Optional[bool] = None, mcc_cache_dir=None,
                    compile_flags=(), legacy_s5000: bool = False, s5000_static_precision: bool = True) -> Profile:
    promoted = arch == "S5000" and kernel.target_arch.removeprefix("musa:") == "mp_31" and not legacy_s5000
    calibration = DEFAULT_CALIBRATION if s5000_static_precision else REFERENCE_CALIBRATION
    profile = Profile("refused", _request(kernel), arch_name=arch, arch_profile=arch_profile,
                      finite_l2=promoted, mir_work=promoted,
                      chip_calibration=calibration if promoted else None,
                      static_precision=promoted and s5000_static_precision)
    factory_flags = ()
    try:
        target = kernel.target_arch
        musa_arch = arch == "S5000"
        if (target.startswith(("mp_", "musa")) and not musa_arch) or (target.startswith("sm_") and musa_arch):
            raise Refusal("TARGET_ARCH_MISMATCH",
                          f"Target {target!r} is incompatible with architecture {arch!r}. "
                          "Use --arch S5000 for MUSA targets and a CUDA architecture for sm_* targets.")
        if prim_func is None:
            resolved = resolve(kernel)
            prim_func, configs = resolved.prim_func, dict(resolved.pass_configs)
            profile.notes.append("pass configs from %s" % resolved.pass_configs_source)
            factory_flags = resolved.compile_flags
        else:
            configs = dict(kernel.pass_configs or {})
        profile.capture = capture(prim_func, target_arch=kernel.target_arch, pass_configs=configs)
        compiler_enabled = promoted if use_mcc is None else use_mcc
        if compiler_enabled:
            attrs = prim_func.attrs
            embedded = attrs.get("tilelang_compile_flags") if attrs is not None else None
            flags = split_compile_flags(embedded) + factory_flags + split_compile_flags(compile_flags)
            _load_compiler_facts(profile, compile_flags=flags, cache_dir=mcc_cache_dir)
        bindings = dict(kernel.bindings)
        profile.program = translate(profile.capture, bindings)
        profile.notes.extend(profile.program.notes)
        _estimate_profile(profile, clock_overrides=clock_overrides, residency_override=residency_override)
    except Refusal as refusal:
        profile.refusal = refusal.payload()
    except Exception as error:  # a TileSight contract violation is a refusal of this program, with the reason
        profile.refusal = _contract_refusal(error)
    return profile


def profile_source_file(file: str, function: str = "build_kernel", *, factory_args: Optional[Mapping[str, Any]] = None,
                        specialization: Optional[Mapping[str, Any]] = None, target_arch: str = "sm_90a",
                        pass_configs: Optional[Mapping[str, Any]] = None, bindings: Optional[Mapping[str, int]] = None,
                        prim_func_name: Optional[str] = None, **options: Any) -> Profile:
    kernel = KernelRequest(str(file), function, dict(factory_args or {}), dict(specialization or {}), target_arch,
                           None if pass_configs is None else dict(pass_configs), dict(bindings or {}), prim_func_name)
    return profile_request(kernel, **options)


def profile_primfunc(prim_func: Any, *, target_arch: str = "sm_90a", pass_configs: Optional[Mapping[str, Any]] = None,
                     bindings: Optional[Mapping[str, int]] = None, name: str = "primfunc", **options: Any) -> Profile:
    kernel = KernelRequest(name, "<primfunc>", {}, {}, target_arch, dict(pass_configs or {}), dict(bindings or {}))
    return profile_request(kernel, prim_func=prim_func, **options)


def dumps(profile: Profile) -> str:
    return json.dumps(profile.payload(), indent=1, sort_keys=True, default=str)
