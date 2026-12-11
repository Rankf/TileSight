import pytest

from conftest import needs_tilelang
from tilesight.arch import S5000
from tilesight.tilelang import backend
from tilesight.tilelang.api import builder, profile_primfunc, profile_with_mcc
from tilesight.tilelang.capture import capture
from tilesight.tilelang.mcc_facts import CompilerFacts, extract, instruction_families
from tilesight.tilelang.residency import hardware_limits, solve


def test_s5000_profiles():
    arch = backend.arch("S5000", "set_to_microbench")
    assert isinstance(arch, S5000)
    assert (arch.sm_count, arch.l2_capacity, arch.configurable_smem_capacity) == (60, 60 * 1024**2, 192 * 1024)
    assert (arch.register_capacity_per_sm, arch.max_resident_threads_per_sm, arch.max_blocks_per_sm) == (
        512 * 1024, 2048, 16)
    assert arch.ddr_bandwidth * arch.ddr_max_util == pytest.approx(1401.6e9)
    assert arch.base_freq == 1.75e9
    assert arch.set_to_spec().base_freq == 1.5e9
    assert not (arch.support_wgmma or arch.support_utcmma or arch.l1_5_group_size)


@pytest.fixture
def kernels():
    from tilelang import language as T, tvm

    try:
        tvm.target.Target({"kind": "musa", "arch": "mp_31"})
    except (ValueError, RuntimeError):
        pytest.skip("TileLang-MUSA is required")

    @T.prim_func
    def add(A: T.Tensor((4096,), "float32"), B: T.Tensor((4096,), "float32")):
        with T.Kernel(32, threads=128) as bx:
            for i in T.Parallel(128):
                B[bx * 128 + i] = A[bx * 128 + i] + 1

    @T.prim_func
    def gemm(A: T.Tensor((64, 64), "float16"), B: T.Tensor((64, 64), "float16"),
             C: T.Tensor((64, 64), "float32")):
        with T.Kernel(1, threads=128):
            lhs = T.alloc_shared((64, 64), "float16")
            rhs = T.alloc_shared((64, 64), "float16")
            acc = T.alloc_fragment((64, 64), "float32")
            T.copy(A, lhs)
            T.copy(B, rhs)
            T.clear(acc)
            T.gemm(lhs, rhs, acc)
            T.copy(acc, C)

    return add, gemm


@needs_tilelang
@pytest.mark.parametrize("index", [0, 1])
def test_capture_musa(kernels, index):
    result = capture(kernels[index], target_arch="musa:mp_31")
    assert sum(p.split(".")[-1] == "PipelinePlanning" for p in result.passes) == 1
    assert result.device.threads == (128, 1, 1)
    assert result.device.symbol in result.kernel_source
    if index:
        assert result.device.dynamic_shared_bytes > 0
        assert "mma" in result.device.mechanisms


@needs_tilelang
def test_mcc_and_residency(kernels, tmp_path):
    from pathlib import Path

    if not Path("/usr/local/musa/bin/mcc").is_file():
        pytest.skip("MCC is required")
    profile = profile_primfunc(kernels[0], target_arch="mp_31", arch="S5000")
    assert profile.status == "complete", profile.refusal
    compiled = profile_with_mcc(profile, cache_dir=tmp_path)
    facts = compiled.compiler_facts
    assert facts is not None, compiled.compiler_refusal
    assert compiled.status == "complete", compiled.refusal
    assert facts.registers_per_thread > 0
    assert facts.static_smem_bytes == 0
    assert facts.instruction_family_counts["memory"] > 0
    assert sum(facts.machine_opcode_counts.values()) == sum(facts.instruction_family_counts.values())
    assert extract(profile.capture.kernel_source, symbol=profile.capture.device.symbol, cache_dir=tmp_path) == facts
    assert len(list(tmp_path.glob("*.json"))) == 1
    gemm = capture(kernels[1], target_arch="mp_31")
    gemm_facts = extract(gemm.kernel_source, symbol=gemm.device.symbol, cache_dir=tmp_path)
    assert gemm_facts.registers_per_thread > 0
    assert gemm_facts.instruction_family_counts["memory"] > 0
    assert instruction_families({"TCE_SQMMA_FFMMA_646464": 2, "ASYNC_SYNC": 6}) == {
        "tensor": 2, "synchronization": 6,
    }
    program = builder(profile)(1)
    arch = S5000()
    assert solve(program, arch, backend.options(), threads_per_cta=128).resident_ctas_per_sm == 16
    assert solve(program, arch, backend.options(), threads_per_cta=128,
                 compiler_facts=CompilerFacts(256, 0)).resident_ctas_per_sm == 3
    assert solve(program, arch, backend.options(), threads_per_cta=128, dynamic_smem_bytes=16 * 1024,
                 compiler_facts=CompilerFacts(16, 80 * 1024)).resident_ctas_per_sm == 2


@needs_tilelang
def test_mcc_failure_falls_back(kernels, monkeypatch):
    from tilesight.tilelang.errors import Refusal

    def unavailable(*args, **kwargs):
        raise Refusal("MCC_UNAVAILABLE", "test compiler failure")

    monkeypatch.setattr("tilesight.tilelang.api.extract_mcc", unavailable)
    baseline = profile_primfunc(kernels[0], target_arch="mp_31", arch="S5000")
    profile = profile_primfunc(kernels[0], target_arch="mp_31", arch="S5000", use_mcc=True)
    assert baseline.status == profile.status == "complete"
    assert profile.compiler_facts is None
    assert profile.compiler_refusal["code"] == "MCC_UNAVAILABLE"
    assert profile.estimate.kernel_body_s == baseline.estimate.kernel_body_s


@needs_tilelang
def test_int64_symbol_binding_preserves_dtype(kernels):
    from tilelang import tvm
    from tilesight.tilelang.translate import _Env

    size = tvm.tirx.Var("size", "int64")
    bound = _Env({size: 1 << 34}).subst(size + tvm.tirx.IntImm("int64", 1))
    assert str(bound.dtype) == "int64"
    assert int(bound) == (1 << 34) + 1

@pytest.mark.parametrize("threads,regs,static,dynamic,expected", [
    (16, 13, 0, 0, 16),
    (128, 5, 0, 0, 16),
    (256, 27, 0, 0, 8),
    (128, 71, 0, 0, 13),
    (128, 74, 0, 8704, 12),
    (256, 256, 0, 32768, 1),
    (128, 8, 7, 49152, 3),
])
def test_mp31_allocator(threads, regs, static, dynamic, expected):
    caps = hardware_limits(S5000(), threads, dynamic, CompilerFacts(regs, static))
    assert min(caps.values()) == expected


@needs_tilelang
def test_guarded_indirect_uint32_and_int8(kernels):
    from tilelang import language as T

    @T.prim_func
    def gather(A: T.Tensor((4096,), "int8"), I: T.Tensor((256,), "uint32"),
               B: T.Tensor((256,), "int8")):
        with T.Kernel(2, threads=128) as bx:
            if I[bx] < 4050:
                for i in T.Parallel(128):
                    B[bx * 128 + i] = A[I[bx * 128 + i] % 4096]
            else:
                for i in T.Parallel(128):
                    B[bx * 128 + i] = T.Cast("int8", 0)

    profile = profile_primfunc(gather, target_arch="mp_31", arch="S5000")
    assert profile.status == "complete", profile.refusal
    assert any("guarded_predicate" in note for note in profile.program.notes)
    assert any("non_affine_or_indirect_index" in note for note in profile.program.notes)
    assert {t.dtype for t in profile.program.tensors.values()} == {"int8", "uint32"}
    assert any(op.src.volume_only for op in profile.program.items if op.kind == "load")


@needs_tilelang
@pytest.mark.parametrize("trans_b", [False, True])
def test_transposed_a_mma(kernels, trans_b):
    from tilelang import language as T

    @T.prim_func
    def gemm(A: T.Tensor((32, 64), "float16"),
             B: T.Tensor((64, 32) if trans_b else (32, 64), "float16"),
             C: T.Tensor((64, 64), "float32")):
        with T.Kernel(1, threads=128):
            lhs = T.alloc_shared((32, 64), "float16")
            rhs = T.alloc_shared((64, 32) if trans_b else (32, 64), "float16")
            acc = T.alloc_fragment((64, 64), "float32")
            T.copy(A, lhs)
            T.copy(B, rhs)
            T.clear(acc)
            T.gemm(lhs, rhs, acc, transpose_A=True, transpose_B=trans_b)
            T.copy(acc, C)

    profile = profile_primfunc(gemm, target_arch="mp_31", arch="S5000")
    assert profile.status == "complete", profile.refusal
    op = next(op for op in profile.program.items if op.kind == "gemm")
    assert op.transpose_a and op.transpose_b is trans_b
    assert any(cost.useful_flops == 2 * 64 * 64 * 32 for cost in profile.result.ops.values())


@needs_tilelang
def test_extern_work_and_async_barrier(kernels):
    from dataclasses import replace
    from tilelang import language as T, tvm
    from tilesight.tilelang.translate import translate

    @T.prim_func
    def math(A: T.Tensor((128,), "float32"), B: T.Tensor((128,), "float32")):
        with T.Kernel(1, threads=128):
            for i in T.Parallel(128):
                B[i] = T.call_pure_extern("float32", "__powf", A[i], 2.0)

    captured = capture(math, target_arch="mp_31")
    tir = tvm.tirx
    barrier = tir.Evaluate(tir.Call("handle", tvm.ir.Op.get("tl.ptx_cp_async_barrier_noinc"), [tir.IntImm("int32", 0)]))
    staged = captured.planned.with_body(tir.SeqStmt([barrier, captured.planned.body]))
    program = translate(replace(captured, planned=staged), {})
    assert any(op.kind == "barrier" for op in program.items)
    assert any(("pow", 1.0, "sfu") in op.ops for op in program.items)


def test_multistage_runner_composes_only_complete_launches(monkeypatch, tmp_path):
    pytest.importorskip("tools.eval_s5000_unified_205")
    from tools import eval_s5000_unified_205 as runner

    monkeypatch.setattr(runner, "profile_stage", lambda latency, *_: {
        mode: {"status": "ok", "predicted_us": latency, "tir_ops": 1} for mode in runner.MODES
    })
    fixture = dict(case="test", op="test", stages=2, binding="test", inventory_family="test")
    monkeypatch.setattr(runner, "reconstruct", lambda *_: ([1.5, 2.0], {}, None, "fixture"))
    complete = runner.predict(fixture, {}, tmp_path)
    assert all(complete[mode]["predicted_us"] == 3.5 for mode in runner.MODES)
    assert len(complete["stage_profiles"]) == 2

    monkeypatch.setattr(runner, "reconstruct", lambda *_: ([1.5], {}, None, "fixture"))
    incomplete = runner.predict(fixture, {}, tmp_path)
    assert all(incomplete[mode]["code"] == "MULTI_KERNEL_OP" for mode in runner.MODES)
    assert all(incomplete[mode]["predicted_us"] is None for mode in runner.MODES)
    assert len(incomplete["stage_profiles"]) == 1


def test_volume_only_compulsory_reads_use_backing_footprint():
    import tilesight

    kb = tilesight.KernelBuilder("main", grid={"x": 4}, threads=128)
    original = kb.tensor("original", (64,), "fp32")
    view = kb.tensor("view", (16,), "fp32")
    dst = kb.fragment("temp", (16,), "fp32")
    with kb.loop("repeat", 8):
        kb.copy_volume(view, dst, write=False, engine="ldst", name="load", footprint=original)
    launch = backend.analyze(kb.program(), S5000().set_to_microbench()).launches["main"]
    traffic = launch.traffic_total
    assert traffic.ddr_read_bytes == pytest.approx(64 * 4)
    assert traffic.l2_read_request_bytes == pytest.approx(4 * 8 * 16 * 4)
    assert traffic.payload_read_bytes == pytest.approx(4 * 8 * 16 * 4)


@needs_tilelang
def test_two_arm_tir_expected_issue_does_not_double_memory(kernels):
    from tilelang import language as T

    @T.prim_func
    def choose(A: T.Tensor((512,), "float32"), B: T.Tensor((512,), "float32"),
               I: T.Tensor((4,), "int32"), C: T.Tensor((512,), "float32")):
        with T.Kernel(4, threads=128) as bx:
            if I[bx] > 0:
                for i in T.Parallel(128):
                    C[bx * 128 + i] = A[bx * 128 + i]
            else:
                for i in T.Parallel(128):
                    C[bx * 128 + i] = B[bx * 128 + i]

    profile = profile_primfunc(choose, target_arch="mp_31", arch="S5000")
    assert profile.status == "complete", profile.refusal
    assert any("equal then/else" in note for note in profile.program.notes)
    assert profile.result.launches["main"].traffic_total.payload_write_bytes == pytest.approx(512 * 4)
    assert all(op.issue_fraction == 0.5 for op in profile.program.items)


def test_chip_constants_and_prediction_are_bounded_and_label_free():
    pytest.importorskip("tools.s5000_legacy_model")
    from dataclasses import fields, replace
    import inspect
    from tools.s5000_legacy_model import S5000ChipCalibration, S5000Work

    work = S5000Work(10, 9, 8, 20, 0.5, 1.0, 0.25)
    base = S5000ChipCalibration()
    assert base.predict_us(work) == 10
    assert list(inspect.signature(base.predict_us).parameters) == ["work"]
    assert all(field.name not in {"op", "family", "domain", "case_id"} for field in fields(work))
    for field, low_or_high in zip(fields(base), (1.0, 0.5, 0.5, 0.05, 1.0, 1.0, 1.0)):
        assert replace(base, **{field.name: low_or_high}).predict_us(work) > base.predict_us(work)
    for field, (low, _) in zip(fields(base), base.BOUNDS):
        with pytest.raises(ValueError, match=field.name):
            replace(base, **{field.name: low - 0.01})


def test_lofo_splits_and_fit_exclude_held_out_family():
    pytest.importorskip("tools.eval_s5000_unified_lofo")
    pytest.importorskip("tools.s5000_legacy_model")
    from tools.eval_s5000_unified_lofo import fit_chip, lofo_splits
    from tools.s5000_legacy_model import S5000Work

    labels = ("a", "a", "b", "b", "c")
    splits = lofo_splits(labels, (0, 1, 2, 3))
    assert splits["c"][1] == ()
    for family, (train, test) in splits.items():
        assert set(train).isdisjoint(test)
        assert all(labels[i] != family for i in train)
        assert all(labels[i] == family for i in test)

    work = (S5000Work(1, 0, 0, 0, 0, 0, 0),)
    actual = [3.0, 3.0, 5.0, 5.0]
    train, _ = splits["a"]
    original, _ = fit_chip((work, actual[i]) for i in train)
    actual[0:2] = [1e6, 1e6]
    repeat, _ = fit_chip((work, actual[i]) for i in train)
    assert repeat == original
    assert original.predict_us(work[0]) == pytest.approx(5.0, abs=1e-3)


@needs_tilelang
def test_carried_parallel_point_is_not_replicated_by_implicit_threads(kernels):
    from tilelang import language as T

    @T.prim_func
    def recurrence(A: T.Tensor((128, 4), "float32"), B: T.Tensor((128,), "float32")):
        with T.Kernel(1, threads=128):
            for lane in T.Parallel(128):
                v = T.alloc_var("float32", init=0)
                for k in T.serial(4):
                    v = v * A[lane, k] + 1
                B[lane] = v

    profile = profile_primfunc(recurrence, target_arch="mp_31", arch="S5000")
    assert profile.status == "complete", profile.refusal
    assert any("parallel_point_loop" in note for note in profile.program.notes)
    assert profile.result.launches["main"].traffic_total.payload_read_bytes == pytest.approx(128 * 4 * 4)
    assert all(buf.shape == (1,) for name, buf in profile.program.buffers.items() if "v__lanes" in name)


def test_s5000_pipe_work_uses_effective_residency_and_priced_service():
    pytest.importorskip("tools.s5000_ablation_model")
    from types import SimpleNamespace as NS
    from tools.s5000_ablation_model import pipe_work_from_profile, task4_pipe_work_from_profile

    arch = S5000().set_to_microbench()
    traffic = NS(ddr_read_bytes=arch.ddr_bandwidth * arch.ddr_max_util * 3e-6,
                 ddr_write_bytes=0, l2_read_request_bytes=0,
                 l2_write_request_bytes=arch.l2_bandwidth * arch.l2_max_util * 5e-6)
    single_group = NS(key=NS(wave_kind="full"), count=252, service_s=(("tensor", 3e-6),))
    full = NS(key=NS(wave_kind="full"), count=240,
              service_s=(("tensor", 7e-6), ("cuda", 2e-6), ("sfu", 3e-6)))
    tail = NS(key=NS(wave_kind="tail"), count=12, service_s=(("tensor", 44e-6),))
    single_launch = NS(traffic_total=traffic, work_units=252, tail_work_units=12, residency=1,
                       slots=60, active_sms=60, waves=5, spatial_scope="list_schedule_full_wave_costs")
    shared_launch = NS(traffic_total=traffic, work_units=252, tail_work_units=12, residency=4,
                       slots=240, active_sms=60, waves=2, spatial_scope="list_schedule_tail_active_sms")
    single = NS(ops={"compute": NS(kind="compute", cost_groups=(single_group,))},
                launches={"main": single_launch})
    shared = NS(ops={"compute": NS(kind="compute", cost_groups=(full, tail))},
                launches={"main": shared_launch})
    facts = NS(instruction_family_counts={"synchronization": 2}, machine_opcode_counts={"ASYNC_SYNC": 2},
               local_bytes=0, spill_load_bytes=0, spill_store_bytes=0)
    profile = NS(status="complete", program=NS(items=[]), compiler_facts=facts,
                 capture=NS(device=NS(thread_count=128, mechanisms=())),
                 estimate=NS(kernel_body_s=10e-6, effective_residency=4, single=single, shared=shared))
    old = task4_pipe_work_from_profile(profile, arch)
    work = pipe_work_from_profile(profile, arch)
    assert (old.resident_warps, old.exposed_sync_wave_sites) == (4, 10)
    assert (work.effective_residency, work.resident_warps, work.waves, work.exposed_sync_wave_sites) == (4, 16, 2, 4)
    assert (work.ddr_us, work.l2_us, work.tensor_us, work.scalar_us) == pytest.approx((3, 5, 18, 5))
    assert work.tensor_us > work.body_us
    assert work.scheduler_exposure == 0


def test_s5000_surgical_memory_tiers_share_one_pipe():
    pytest.importorskip("tools.s5000_ablation_model")
    from dataclasses import replace
    from tools.s5000_ablation_model import S5000ResidentPipeWork, S5000SurgicalCalibration

    work = S5000ResidentPipeWork(
        body_us=45, ddr_us=60, l2_us=60, tensor_us=0, scalar_us=0, local_l2_us=10,
        resident_warps=16, saturation_warps=16, active_sms=60, sm_count=60, barrier_wave_sites=10,
        exposed_sync_wave_sites=2, expansion_issue_us=500, bounded_scalar_us=1, underfill=0.75,
        effective_residency=4, waves=2, legacy_ddr_service_us=45, legacy_compute_service_us=0,
    )
    base = S5000SurgicalCalibration()
    assert base.predict_us(work) == 45
    assert base.surgical_us(work) == 45
    assert replace(base, ddr_rw_util_scale=0.5, local_spill_l2_multiplier=4).predict_us(work) == 90
    assert replace(base, local_spill_l2_multiplier=4).predict_us(work) == 75
    assert replace(base, mcc_inst_expansion_weight=4).predict_us(work) == pytest.approx(45, abs=0.001)
    assert replace(base, barrier_sync_us_per_wave_site=0.1).predict_us(work) == pytest.approx(45.2)
    assert base.predict_us(replace(work, l2_us=120)) == 45


def test_s5000_pipes_overlap_spill_and_scalar_work_and_price_exposed_sync():
    pytest.importorskip("tools.s5000_ablation_model")
    from dataclasses import replace
    from inspect import signature
    from tools.s5000_ablation_model import (
        S5000PipelineCalibration, S5000PipeWork, _exposed_sync_sites,
    )

    work = S5000PipeWork(body_us=100, ddr_us=90, l2_us=10, tensor_us=0, scalar_us=5,
                         local_l2_us=10, resident_warps=16, saturation_warps=16, active_sms=60,
                         sm_count=60, barrier_wave_sites=100, exposed_sync_wave_sites=3,
                         expansion_issue_us=1000, bounded_scalar_us=10, underfill=0.75)
    model = S5000PipelineCalibration(mcc_inst_expansion_weight=1, low_occupancy_latency_factor=2)
    assert list(signature(model.predict_us).parameters) == ["work"]
    assert model.predict_us(work) == pytest.approx(100)
    assert model.predict_us(replace(work, resident_warps=8)) == pytest.approx(200)
    assert replace(model, barrier_sync_us_per_wave_site=0.1).predict_us(work) == pytest.approx(100.3)
    assert replace(model, ddr_rw_util_scale=0.5).predict_us(work) > model.predict_us(work)
    assert model.predict_us(replace(work, local_l2_us=400)) > model.predict_us(work)
    with pytest.raises(ValueError, match="local_spill_l2_multiplier"):
        replace(model, local_spill_l2_multiplier=16)
    opcodes = {"ASYNC_WAIT_BARIDIMM": 5, "ASYNC_SYNC": 2, "SHFL_SYNC_BFLY": 20, "ASYNC_ARRIVE": 8}
    assert _exposed_sync_sites(opcodes, async_pipeline=True) == 2
    assert _exposed_sync_sites(opcodes, async_pipeline=False) == 7


def test_s5000_ablation_uses_disjoint_folds_and_excludes_shape_times():
    pytest.importorskip("tools.eval_s5000_ablation")
    pytest.importorskip("tools.s5000_ablation_model")
    from tools.s5000_ablation_model import S5000PipeWork
    from tools.eval_s5000_ablation import evaluate

    work = S5000PipeWork(body_us=2, ddr_us=1, l2_us=1, tensor_us=0, scalar_us=0,
                         local_l2_us=0, resident_warps=16, saturation_warps=16, active_sms=60,
                         sm_count=60, barrier_wave_sites=0, exposed_sync_wave_sites=0,
                         expansion_issue_us=0, bounded_scalar_us=0, underfill=0.75)
    fixed = [dict(case=f"fixed-{i}", inventory_family=family, actual_us=3 + i)
             for i, family in enumerate(("one", "one", "two", "two"))]
    shapes = [dict(case="new-shape", inventory_family="one", actual_us=4.0)]
    first = evaluate(3, fixed, shapes, lambda row: (work,))
    changed_fixed = [dict(row, actual_us=30) if row["inventory_family"] == "one" else row
                     for row in fixed]
    later = evaluate(3, changed_fixed, [dict(shapes[0], actual_us=900)], lambda row: (work,))
    assert first["folds"]["one"] == later["folds"]["one"]
    assert first["shape_predictions"]["new-shape"]["lofo"] == later["shape_predictions"]["new-shape"]["lofo"]
    same_fixed = evaluate(3, fixed, [dict(shapes[0], actual_us=900)], lambda row: (work,))
    assert first["global_parameters"] == same_fixed["global_parameters"]
    assert first["shape_predictions"] == same_fixed["shape_predictions"]


def test_mp31_mir_cfg_separates_cycles_and_weighted_once_work():
    from tilesight.tilelang.mcc_facts import _parse

    raw = """# Machine code for function probe: NoPHIs
bb.0 (%ir-block.5):
  successors: %bb.1(0x40000000), %bb.2(0x40000000); %bb.1(50.00%), %bb.2(50.00%)
  BR_ALLPEF %bb.2, 0
bb.1 (%ir-block.10):
  successors: %bb.3(0x80000000)
  $r1 = IADD $r2, 1
bb.2.entry (%ir-block.11):
  successors: %bb.3(0x80000000)
  $r1 = CVT_F32 $r2
bb.3 (%ir-block.12):
  successors: %bb.4(0x80000000)
  ASYNC_SYNC
bb.4 (%ir-block.15):
  BR_ANYP0T %bb.3, 0
  BR %bb.5
  $r1 = IADD $r2, 1
bb.5:
  RET
# End machine code for function probe.
# Machine code for function another:
bb.0:
  $r1 = MOV $r3
# End machine code for function another.
[mtgpu as info] Compiling entry function 'probe'
[mtgpu as info] Register usage: Temp 8
[mtgpu as info] Shared memory: 0 Bytes
"""
    facts = _parse(raw, "probe")
    assert (facts.loop_bb_count, facts.total_bb_count, facts.loop_component_count) == (2, 6, 1)
    assert facts.loop_sync_sites == 1 and facts.non_loop_sync_sites == 0
    assert facts.loop_instruction_family_counts == {"integer": 1, "synchronization": 1, "control": 2}
    assert facts.non_loop_instruction_family_counts["integer"] == 1
    assert facts.non_loop_expected_family_counts["integer"] == pytest.approx(0.5)
    assert facts.non_loop_expected_family_counts["conversion"] == pytest.approx(0.5)
    assert "movement" not in facts.instruction_family_counts


def test_s5000_finite_cache_preserves_local_reuse_and_evicts_cross_wave():
    import tilesight
    from tilesight.modeling.program.cache_binding import _capacity_read_bytes

    arch = S5000().set_to_microbench()
    mib = 1024**2

    def traffic(footprint_mib, ctas, finite):
        kb = tilesight.KernelBuilder("main", grid={"x": ctas}, threads=128, residency=1,
                                     metadata={"finite_l2": finite})
        tensor = kb.tensor("x", (footprint_mib * mib // 4,), "fp32")
        tile = kb.fragment("tile", (mib // 4,), "fp32")
        with kb.loop("walk", 8):
            kb.copy_volume(tensor, tile, write=False, engine="ldst", name="read")
        return backend.analyze(kb.program(), arch).launches["main"].traffic_total

    small = traffic(48, 240, True)
    assert small.ddr_read_bytes == pytest.approx(48 * mib)
    large = traffic(120, 240, True)
    assert traffic(120, 240, False).ddr_read_bytes == pytest.approx(120 * mib)
    assert large.ddr_read_bytes == pytest.approx(180 * mib)
    assert large.l2_read_request_bytes == pytest.approx(240 * 8 * mib)
    assert traffic(120, 60, True).ddr_read_bytes == pytest.approx(120 * mib)
    assert _capacity_read_bytes(100, 25, 90, 200, 50) == pytest.approx(73.75)


def test_s5000_mir_work_lands_in_periodic_ii_and_once_per_cta():
    import tilesight
    from tilesight.tilelang.emit import inject_mir
    from tilesight.tilelang.mcc_facts import CompilerFacts

    kb = tilesight.KernelBuilder("main", grid={"x": 60}, threads=128, residency=1)
    acc = kb.fragment("acc", (32,), "fp32")
    with kb.loop("repeat", 9, stages=2):
        kb.elementwise("modeled", (), acc, (("mov", 1, "cuda"),))
    program = kb.program()
    facts = CompilerFacts(8, 0, loop_instruction_family_counts={"integer": 256},
                          non_loop_instruction_family_counts={"integer": 30}, loop_bb_count=1,
                          total_bb_count=2, loop_component_count=1)
    transformed = inject_mir(program, facts, 32)
    base = backend.analyze(program, S5000().set_to_microbench())
    new = backend.analyze(transformed, S5000().set_to_microbench())
    inner = new.ops["main/repeat/__mir_loop_cuda"]
    outside = new.ops["main/__mir_once_cuda"]
    assert inner.count == 60 * 9 and outside.count == 60
    assert new.regions["main/repeat"].ii.resource_ii_s > base.regions["main/repeat"].ii.resource_ii_s
    assert inject_mir(program, CompilerFacts(8, 0), 32) == program


def test_s5000_inner_dispatch_scales_by_cta_and_keeps_neutral_body():
    from dataclasses import fields, replace
    from inspect import signature
    from tilesight.tilelang.s5000_chip import S5000InnerCalibration, S5000InnerWork

    work = S5000InnerWork(400, 80, 70, 500, 5, 80, 0, 2_097_152 / 60)
    pure = S5000InnerCalibration()
    assert pure.predict_us(work) == 400
    assert list(signature(pure.predict_us).parameters) == ["work"]
    assert {f.name for f in fields(work)}.isdisjoint({"op", "family", "domain", "case_id"})
    model = replace(pure, cta_dispatch_ns=35)
    assert model.predict_us(work) == pytest.approx(400 + 35 * 2_097_152 / 60 / 1000)
    assert model.predict_us(replace(work, ctas_per_active_mp=1)) == pytest.approx(400.035)
    with pytest.raises(ValueError, match="cta_dispatch_ns"):
        replace(model, cta_dispatch_ns=251)


def test_s5000_inner_fit_excludes_the_held_out_family_and_all_shape_times():
    pytest.importorskip("tools.eval_s5000_ablation")
    pytest.importorskip("tools.s5000_inner_stages_report")
    from tools.eval_s5000_ablation import evaluate
    from tools.s5000_inner_stages_report import fit, predict
    from tilesight.tilelang.s5000_chip import S5000InnerWork

    work = S5000InnerWork(2, 1, 1, 0, 0, 0, 0, 1)
    fixed = [dict(case=f"fixed-{i}", inventory_family=label, actual_us=3 + i)
             for i, label in enumerate(("one", "one", "two", "two"))]
    shapes = [dict(case="new", inventory_family="one", actual_us=4.0)]

    def run(fixed_rows, shape_rows):
        return evaluate("A+B+C", fixed_rows, shape_rows, lambda row: (work,),
                        fit_model=fit, predict_model=predict)

    original = run(fixed, shapes)
    changed = run([dict(row, actual_us=30) if row["inventory_family"] == "one" else row
                   for row in fixed], [dict(shapes[0], actual_us=400)])
    assert original["folds"]["one"] == changed["folds"]["one"]
    assert original["shape_predictions"]["new"]["lofo"] == changed["shape_predictions"]["new"]["lofo"]
    shape_only = run(fixed, [dict(shapes[0], actual_us=400)])
    assert original["global_parameters"] == shape_only["global_parameters"]
    assert original["shape_predictions"] == shape_only["shape_predictions"]


@needs_tilelang
def test_s5000_default_profile_prices_cache_mir_and_cta_dispatch(kernels, monkeypatch):
    from tilesight.tilelang.s5000_chip import DEFAULT_CALIBRATION

    facts = CompilerFacts(16, 0, total_bb_count=1,
                          non_loop_instruction_family_counts={"integer": 8192},
                          expected_acyclic_private_bytes=32768)
    calls = []

    def offline(*args, **kwargs):
        calls.append(kwargs["symbol"])
        return facts

    monkeypatch.setattr("tilesight.tilelang.api.extract_mcc", offline)
    profile = profile_primfunc(kernels[0], target_arch="mp_31", arch="S5000")
    assert profile.status == "complete", profile.refusal
    assert calls and profile.compiler_facts is facts
    assert dict(builder(profile)(1).launches[0].metadata)["finite_l2"] is True
    assert "main/__mir_once_cuda" in profile.result.ops
    work = profile.s5000_work()
    assert profile.static_precision and work.local_l2_us == 0
    baseline = profile_primfunc(kernels[0], target_arch="mp_31", arch="S5000", s5000_static_precision=False)
    assert work.l2_us > baseline.s5000_work().l2_us
    renamed = profile_primfunc(kernels[0], target_arch="mp_31", arch="S5000", name="unrelated_label")
    assert renamed.s5000_work() == work and renamed.predicted_s == profile.predicted_s
    assert profile.predicted_s == pytest.approx(DEFAULT_CALIBRATION.predict_us(work) * 1e-6)
    assert profile.predicted_s > profile.estimate.kernel_body_s
    assert profile.payload()["estimate"]["predicted_s"] == profile.predicted_s

    tir = profile_primfunc(kernels[0], target_arch="mp_31", arch="S5000", use_mcc=False)
    assert tir.status == "complete", tir.refusal
    assert tir.finite_l2 and tir.compiler_facts is None and tir.predicted_s is not None
    assert "main/__mir_once_cuda" not in tir.result.ops
    assert len(calls) == 3

    legacy = profile_primfunc(kernels[0], target_arch="mp_31", arch="S5000", legacy_s5000=True)
    assert legacy.status == "complete", legacy.refusal
    assert not legacy.finite_l2 and legacy.predicted_s == legacy.estimate.kernel_body_s
    assert len(calls) == 3

    from tilesight.tilelang.errors import Refusal

    def unavailable(*args, **kwargs):
        raise Refusal("MCC_UNAVAILABLE", "test without a compiler")

    monkeypatch.setattr("tilesight.tilelang.api.extract_mcc", unavailable)
    fallback = profile_primfunc(kernels[0], target_arch="mp_31", arch="S5000")
    assert fallback.status == "complete" and fallback.compiler_refusal["code"] == "MCC_UNAVAILABLE"
    assert fallback.predicted_s == tir.predicted_s


@needs_tilelang
def test_s5000_returning_atomic_keeps_read_modify_write_and_value(kernels):
    from tilelang import language as T

    @T.prim_func
    def atomic(A: T.Tensor((128,), "int32"), B: T.Tensor((128,), "int32")):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            B[tx] = T.atomic_add(A[tx], T.int32(1), return_prev=True) + T.int32(2)

    profile = profile_primfunc(atomic, target_arch="mp_31", arch="S5000", use_mcc=False)
    assert profile.status == "complete", profile.refusal
    assert any("pre-update value" in note for note in profile.program.notes)
    ops = profile.payload()["program"]["items"]
    assert sum(o["kind"] == "load" for o in ops) >= 1
    assert sum(o["kind"] == "store" for o in ops) == 2


def test_s5000_compiled_smem_capacity_keeps_logical_pipeline_buffers():
    import tilesight

    kb = tilesight.KernelBuilder("main", grid={"x": 64}, threads=128, residency=2,
                                 metadata={"compiler_smem_bytes": 64 * 1024})
    tensor = kb.tensor("x", (262144,), "fp32")
    shared = kb.shared("shared", (65536,), "fp32")
    kb.copy_volume(tensor, shared, write=False, engine="ldst", name="read")
    program = kb.program()
    launch = program.launches[0]
    assert launch.storage_bytes()["smem"] == 256 * 1024
    assert launch.capacity_storage_bytes()["smem"] == 64 * 1024
    assert backend.analyze(program, S5000().set_to_microbench()).launches["main"].residency == 2


def test_s5000_mir_does_not_repeat_inside_a_lane_enumeration():
    import tilesight
    from tilesight.tilelang.emit import inject_mir

    kb = tilesight.KernelBuilder("main", grid={"x": 60}, threads=128, residency=1)
    acc = kb.fragment("acc", (32,), "fp32")
    with kb.loop("repeat", 9):
        with kb.loop("lanes", 4):
            kb.elementwise("modeled", (), acc, (("mov", 1, "cuda"),))
    program = kb.program()
    facts = CompilerFacts(8, 0, loop_instruction_family_counts={"integer": 256},
                          loop_bb_count=1, total_bb_count=2, loop_component_count=1)
    transformed = inject_mir(program, facts, 32, lane_loops={"lanes"})
    result = backend.analyze(transformed, S5000().set_to_microbench())
    assert result.ops["main/repeat/__mir_loop_cuda"].count == 60 * 9
    assert "main/repeat/lanes/__mir_loop_cuda" not in result.ops


def test_s5000_compiler_private_memory_is_separated_from_shared_and_global():
    from dataclasses import asdict
    from tilesight.tilelang.mcc_facts import CompilerFacts, _parse

    mir = """# Machine code for function sample:
bb.0:
  successors: %bb.1(0x80000000)
  LSU_ST_B32 :: (store (s32) into %ir.1, addrspace 5)
  LMA_LD_U32 :: (load (s32), addrspace 3)
bb.1:
  successors: %bb.1(0x40000000), %bb.2(0x40000000)
  LSU_LD_B64 :: (load (s64) from %ir.2, addrspace 5)
  LSU_LD_B128 :: (load (s128) from %ir.3, addrspace 1)
  BR %bb.1
bb.2:
  successors: %bb.2(0x40000000), %bb.3(0x40000000)
  TCE_SQMMA
  LSU_ST_B16 :: (store (s16) into %ir.4, addrspace 5)
bb.3:
  RET
# End machine code for function sample.
[mtgpu as info] Compiling entry function 'sample'
[mtgpu as info] Register usage: Temp 8
[mtgpu as info] Shared memory: 0 Bytes
[mtgpu as info] Stack frame: 128 Bytes
[mtgpu as info] Spill load: 0 Bytes
[mtgpu as info] Spill store: 0 Bytes
"""
    facts = _parse(mir, "sample")
    assert facts.stack_frame_bytes == 128
    assert facts.expected_acyclic_private_bytes == 4
    assert [c.private_bytes for c in facts.loop_components] == [8, 2]
    assert [c.latch_expected_iterations for c in facts.loop_components] == [2, 2]
    assert [c.has_tensor for c in facts.loop_components] == [False, True]
    assert CompilerFacts(**asdict(facts)) == facts


def test_s5000_multi_scc_pairs_ordered_structures_and_rejects_tiny_helpers():
    import tilesight
    from tilesight.tilelang.emit import inject_mir
    from tilesight.tilelang.emit import match_mir_components
    from tilesight.tilelang.mcc_facts import CompilerFacts, LoopComponentFacts
    from tilesight.tilelang.s5000_chip import private_traffic

    kb = tilesight.KernelBuilder("main", grid={"x": 60}, threads=128, residency=1)
    t = kb.tensor("x", (1024,), "fp32")
    acc = kb.fragment("acc", (32,), "fp32")
    with kb.loop("reads", 3):
        kb.copy_volume(t, acc, write=False, engine="ldst", name="load")
    with kb.loop("transcendental", 4):
        kb.elementwise("modeled", (), acc, (("exp", 1, "sfu"),))
    program = kb.program()
    first = LoopComponentFacts(2, {"memory": 1, "integer": 3}, 0, private_bytes=8)
    second = LoopComponentFacts(1, {"sfu": 8}, 0, private_bytes=2)
    facts = CompilerFacts(8, 0, stack_frame_bytes=128, total_bb_count=3, loop_component_count=2,
                          loop_components=(first, second), expected_acyclic_private_bytes=4)
    launch = program.launches[0]
    mapping = match_mir_components(launch, facts.loop_components)
    assert [x[0] for x in mapping] == ["reads", "transcendental"]
    assert not match_mir_components(launch, [LoopComponentFacts(1, {"integer": 5}, 0)] * 2)
    assert private_traffic(facts, launch, set(), {}) == (4, 32, 2)
    result = backend.analyze(inject_mir(program, facts, 32, component_bindings=mapping), S5000().set_to_microbench())
    assert result.ops["main/reads/__mir_loop__reads_cuda"].count == 180
    assert result.ops["main/transcendental/__mir_loop__transcendental_sfu"].count == 240


def test_s5000_fp64_sensitivity_is_isolated_from_the_qualified_profile():
    pytest.importorskip("tools.s5000_static_candidates")
    from tools.s5000_static_candidates import FP64Sensitivity

    for method in ("set_to_spec", "set_to_microbench"):
        base = getattr(S5000(), method)()
        sensitivity = getattr(FP64Sensitivity(), method)()
        assert getattr(base, "fp64_cuda_core_flops", None) is None
        assert sensitivity.fp64_cuda_core_flops == sensitivity.fp32_cuda_core_flops / 2


def test_s5000_multi_scc_maps_warp_specialized_roles_and_filters_async_sites():
    from types import SimpleNamespace
    import tilesight
    from tilesight.tilelang.emit import match_mir_components
    from tilesight.tilelang.mcc_facts import CompilerFacts, LoopComponentFacts
    from tilesight.tilelang.s5000_chip import S5000InnerWork
    from tilesight.tilelang.s5000_chip import with_pipeline_overlap

    kb = tilesight.KernelBuilder("main", grid={"x": 120}, threads=128, residency=2)
    x = kb.tensor("x", (16, 16), "fp16")
    a = kb.shared("a", (16, 16), "fp16", stages=2)
    b = kb.shared("b", (16, 16), "fp16", stages=1)
    out = kb.fragment("out", (16, 16), "fp32", carried=True)
    kb.copy_volume(x, b, write=False, engine="ldst", name="initial_read")
    with kb.loop("k", 4, stages=2):
        kb.copy_volume(x, a, write=False, engine="tma", name="async_read", actor="producer")
        kb.gemm(a, b, out, name="tensor_update", actor="consumer")
    launch = kb.program().launches[0]
    parts = (LoopComponentFacts(1, {"tensor": 4}, 2), LoopComponentFacts(2, {"tme": 3}, 4))
    matched = match_mir_components(launch, parts, actor_threads={"producer": 32, "consumer": 96})
    assert [(name, role) for name, role, _ in matched] == [("k", "consumer"), ("k", "producer")]
    assert not match_mir_components(launch, parts, actor_threads={})
    facts = CompilerFacts(8, 0, instruction_family_counts={"tensor": 4},
                          machine_opcode_counts={"ASYNC_WAIT_BARIDIMM": 2, "ASYNC_ARRIVE": 4, "ASYNC_SYNC": 5})
    work = S5000InnerWork(10, 2, 3, 7, 11, 0, 0.75, 2)
    profile = SimpleNamespace(capture=SimpleNamespace(device=SimpleNamespace(mechanisms=("tme",))),
                              program=SimpleNamespace(warp_specialized=True),
                              estimate=SimpleNamespace(effective_residency=2))
    repriced = with_pipeline_overlap(work, facts, profile, launch, S5000().set_to_microbench())
    assert repriced.barrier_wave_sites == 5
    assert repriced.underfill == 0.375
    assert repriced.body_us == work.body_us
