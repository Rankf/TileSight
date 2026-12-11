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
    import os
    import shutil
    from pathlib import Path

    if not (os.environ.get("MUSA_MCC") or shutil.which("mcc") or Path("/usr/local/musa/bin/mcc").is_file()):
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
    predicate = next(op for op in profile.program.items if op.kind == "load" and op.src.tensor == "I")
    assert predicate.issue_fraction == 1.0
    comparison = next(op for op in profile.program.items if op.name.startswith("predicate_"))
    assert comparison.issue_fraction == 1.0 and ("cmp", 1, "cuda") in comparison.ops
    writes = [op for op in profile.program.items if op.kind == "store"]
    assert len(writes) == 2 and all(op.issue_fraction == 0.5 for op in writes)
    assert profile.result.launches["main"].traffic_total.payload_read_bytes == pytest.approx(512 * 4 + 4 * 4)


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


@pytest.mark.parametrize("target,arch", [("mp_31", "H200_SXM"), ("musa:mp_31", "B200"), ("sm_90a", "S5000")])
def test_target_arch_mismatch_refuses_before_lowering(monkeypatch, target, arch):
    def unexpected(*args, **kwargs):
        pytest.fail("the target mismatch must refuse before lowering")

    monkeypatch.setattr("tilesight.tilelang.api.capture", unexpected)
    profile = profile_primfunc(object(), target_arch=target, arch=arch)
    assert profile.status == "refused"
    assert profile.refusal["code"] == "TARGET_ARCH_MISMATCH"


def test_cli_musa_target_requires_explicit_s5000(tmp_path):
    import json
    from tilesight.tilelang.cli import main

    report = tmp_path / "profile.json"
    assert main(["missing.py:build_kernel", "--target", "mp_31", "--output", str(report)]) == 3
    assert json.loads(report.read_text())["refusal"]["code"] == "TARGET_ARCH_MISMATCH"


@needs_tilelang
def test_partial_global_copy_prices_region_and_refuses_invalid_shape(kernels):
    from tilelang import language as T
    from tilesight.tilelang.errors import Refusal
    from tilesight.tilelang.translate import _Region, _Walker

    @T.prim_func
    def partial(A: T.Tensor((64,), "float32"), B: T.Tensor((64,), "float32")):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((64,), "float32")
            T.copy(A[4:8], shared[0:4])
            T.copy(shared[0:4], B[4:8])

    profile = profile_primfunc(partial, target_arch="mp_31", arch="S5000", use_mcc=False)
    assert profile.status == "complete", profile.refusal
    launch = profile.result.launches["main"]
    assert launch.traffic_total.payload_read_bytes == 16
    assert launch.traffic_total.payload_write_bytes == 16
    transfers = [op for op in profile.program.items if op.kind in ("load", "store")]
    assert [(op.src if op.kind == "load" else op.dst).region_bytes for op in transfers] == [16, 16]

    # A non-affine start cannot hide an invalid extent in the volume path.
    from tilelang import tvm
    walker = _Walker(profile.capture.planned, profile.capture, {})
    tensor = next(iter(walker.func.buffer_map.values()))
    start = tvm.tirx.Var("indirect_start", "int32")
    with pytest.raises(Refusal) as error:
        walker._region_slice(_Region(tensor, (start,), (4,)), (8,), "bad copy")
    assert error.value.code == "REGION_SHAPE_MISMATCH"
    assert walker._region_slice(_Region(tensor, (start,), (4,)), (4,), "valid copy").region_bytes == 16


@needs_tilelang
def test_trace_budget_is_only_on_mp31(kernels):
    from dataclasses import replace

    profile = profile_primfunc(kernels[0], target_arch="mp_31", arch="S5000", use_mcc=False)
    assert profile.status == "complete", profile.refusal
    assert dict(builder(profile)(1).launches[0].metadata)["frontend_trace_event_budget"] == 250_000
    for arch in ("H200_SXM", "B200"):
        cuda = replace(profile, arch_name=arch, capture=replace(profile.capture, target_arch="sm_90a"),
                       finite_l2=False, mir_work=False, chip_calibration=None, static_precision=False)
        assert "frontend_trace_event_budget" not in dict(builder(cuda)(1).launches[0].metadata)


def test_joint_traffic_assumptions_preserve_guarded_adopted_totals():
    from types import SimpleNamespace
    import tilesight
    from tilesight.tilelang.joint import _scaled_traffic

    kb = tilesight.KernelBuilder("main", grid={"x": 4}, threads=128, residency=1)
    tensor = kb.tensor("input", (64,), "fp32")
    fragment = kb.fragment("tile", (16,), "fp32")
    with kb.expected_issue(0.5):
        kb.copy_volume(tensor, fragment, write=False, name="guarded", engine="ldst")
    program = kb.program()
    arch = S5000().set_to_microbench()
    before = backend.analyze(program, arch)
    assert before.launches["main"].traffic_total.ddr_read_bytes == 128
    assumptions, _ = _scaled_traffic(SimpleNamespace(result=before), {"dram_read_bytes": 96.0, "l2_read_bytes": 144.0})
    result = backend.analyze(program, arch, context=tilesight.Context(traffic_assumptions=assumptions))
    traffic = result.launches["main"].traffic_total
    assert traffic.ddr_read_bytes == 96
    assert traffic.l2_read_request_bytes == 144


def test_dynamic_smem_caps_residency_without_mcc():
    import tilesight

    kb = tilesight.KernelBuilder("main", grid={"x": 60}, threads=128, residency=1)
    fragment = kb.fragment("tile", (16,), "fp32")
    kb.elementwise("init", (), fragment, (("mov", 1, "cuda"),))
    arch = S5000().set_to_microbench()
    report = solve(kb.program(), arch, backend.options(), threads_per_cta=128, dynamic_smem_bytes=96 * 1024)
    assert report.resident_ctas_per_sm == 2
    assert dict(report.hardware_limits)["dynamic_smem"] == 2
    assert any("static shared memory" in note for note in report.notes)
    assert hardware_limits(arch, 128, 96 * 1024 + 1)["dynamic_smem"] == 1


@needs_tilelang
def test_mcc_retry_clears_facts_refusal_and_reprices(kernels, monkeypatch):
    from tilesight.tilelang.errors import Refusal

    facts = CompilerFacts(256, 0)
    original = profile_primfunc(kernels[0], target_arch="mp_31", arch="S5000", use_mcc=False)
    monkeypatch.setattr("tilesight.tilelang.api.extract_mcc", lambda *args, **kwargs: facts)
    success = profile_with_mcc(original)
    assert success.compiler_facts is facts and success.residency.resident_ctas_per_sm < original.residency.resident_ctas_per_sm

    def unavailable(*args, **kwargs):
        raise Refusal("MCC_UNAVAILABLE", "retry failed")

    monkeypatch.setattr("tilesight.tilelang.api.extract_mcc", unavailable)
    fallback = profile_with_mcc(success)
    assert fallback.compiler_facts is None and fallback.compiler_refusal["code"] == "MCC_UNAVAILABLE"
    assert fallback.residency == original.residency and fallback.predicted_s == original.predicted_s
    assert success.compiler_facts is facts

    monkeypatch.setattr("tilesight.tilelang.api.extract_mcc", lambda *args, **kwargs: facts)
    recovered = profile_with_mcc(fallback)
    assert recovered.compiler_facts is facts and recovered.compiler_refusal is None
    assert recovered.residency == success.residency
    assert not any("Offline MCC unavailable" in note for note in recovered.notes)


def test_private_traffic_single_loop_requires_correspondence():
    import tilesight
    from tilesight.tilelang.mcc_facts import LoopComponentFacts
    from tilesight.tilelang.s5000_chip import private_traffic

    kb = tilesight.KernelBuilder("main", grid={"x": 1}, threads=128, residency=1)
    tile = kb.fragment("tile", (16,), "fp32")
    with kb.loop("compute", 100):
        kb.elementwise("math", (), tile, (("exp", 1, "sfu"),))
    launch = kb.program().launches[0]
    helper = LoopComponentFacts(1, {"memory": 1}, 0, private_bytes=16, latch_expected_iterations=3)
    facts = CompilerFacts(8, 0, total_bb_count=1, loop_component_count=1, loop_components=(helper,))
    assert private_traffic(facts, launch, (), {}) == (0, 48, 0)
