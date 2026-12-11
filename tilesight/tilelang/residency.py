"""Resident CTAs per SM from TileSight storage and available hardware facts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Set, Tuple

from ..modeling.liveness import analyze_liveness
from ..modeling.program.lowering import lower_launch
from .errors import Refusal
from .mcc_facts import CompilerFacts

_CAPACITY = {"smem": "configurable_smem_capacity", "tmem": "tmem_capacity_per_sm", "register": "register_capacity_per_sm"}


@dataclass(frozen=True)
class Residency:
    resident_ctas_per_sm: int
    max_blocks_per_sm: int
    binding: Tuple[str, ...]                          # what keeps one more CTA out
    storage_per_cta: Tuple[Tuple[str, float], ...]    # bytes per CTA that TileSight checks, by storage
    capacity_per_sm: Tuple[Tuple[str, float], ...]
    unchecked_registers: Tuple[str, ...] = ()         # declared register buffers the liveness analysis does not see
    notes: Tuple[str, ...] = field(default=())
    hardware_limits: Tuple[Tuple[str, int], ...] = ()


def _kib(value: float) -> str:
    return "%.1f KiB" % (value / 1024.0)


def hardware_limits(arch: Any, threads_per_cta: int | None,
                    dynamic_smem_bytes: int | None = None,
                    compiler_facts: CompilerFacts | None = None) -> Dict[str, int]:
    """Independent launch caps. Architecture allocation quanta are opt-in."""
    ceiling = getattr(arch, "max_blocks_per_sm", None)
    if not isinstance(ceiling, int) or isinstance(ceiling, bool) or ceiling < 1:
        raise Refusal("ARCH_RESIDENCY_UNKNOWN", "the TileSight architecture has no max_blocks_per_sm")
    limits = {"max_blocks_per_sm": ceiling}
    warp = getattr(arch, "occupancy_warp_size", 1)
    warps = ((threads_per_cta + warp - 1) // warp) if threads_per_cta else 0
    slot_threads = warp * warps
    max_threads = getattr(arch, "max_resident_threads_per_sm", None)
    if slot_threads and max_threads:
        limits["thread_limit"] = max_threads // slot_threads

    if compiler_facts is not None:
        regs = compiler_facts.registers_per_thread
        registers = getattr(arch, "register_capacity_per_sm", 0) // 4
        if regs and slot_threads and registers:
            if hasattr(arch, "occupancy_register_granularity_per_warp"):
                quantum = arch.occupancy_register_granularity_per_warp
                per_warp = ((regs * warp + quantum - 1) // quantum) * quantum
                partitions = arch.sm_sub_partitions
                budget = arch.occupancy_registers_per_sm
                limits["compiler_register"] = ((budget // partitions // per_warp) * partitions) // warps
            else:
                alignment = getattr(arch, "register_allocation_granularity_per_thread", 1)
                aligned = ((regs + alignment - 1) // alignment) * alignment
                limits["compiler_register"] = registers // (aligned * slot_threads)
    capacity = getattr(arch, "configurable_smem_capacity", 0)
    smem = (dynamic_smem_bytes or 0) + (compiler_facts.static_smem_bytes if compiler_facts is not None else 0)
    if smem and capacity:
        granularity = getattr(arch, "occupancy_smem_granularity", 1)
        allocated = ((smem + granularity - 1) // granularity) * granularity
        limits["compiler_smem" if compiler_facts is not None else "dynamic_smem"] = capacity // allocated
    return limits


def solve(program: Any, arch: Any, options: Any, *, threads_per_cta: int | None = None,
          dynamic_smem_bytes: int | None = None, compiler_facts: CompilerFacts | None = None) -> Residency:
    launch = program.launches[0]
    limits = hardware_limits(arch, threads_per_cta, dynamic_smem_bytes, compiler_facts)
    ceiling = limits["max_blocks_per_sm"]
    capacity = {s: float(getattr(arch, a, 0) or 0) for s, a in _CAPACITY.items()}
    hardware_ceiling = min(limits.values())
    if hardware_ceiling < 1:
        raise Refusal("HARDWARE_RESIDENCY_ZERO", f"No CTA fits the hardware limits: {limits}")
    declared = launch.capacity_storage_bytes()
    physical_smem = launch.compiler_smem_bytes
    kernels = [lower_launch(launch, group_id, group, options).kernel
               for group_id, group in launch.effective_work_units().groups]

    def exceeded(residency: int) -> Set[str]:
        over = {s for s, amount in declared.items() if capacity.get(s) and amount > capacity[s] / residency + 1e-9}
        for kernel in kernels:
            over.update(item.storage_scope for item in analyze_liveness(kernel, arch, resident_ctas_per_sm=residency).capacity
                        if item.exceeds_capacity is True
                        and not (physical_smem is not None and item.storage_scope == "smem"))
        return over

    per_cta: Dict[str, float] = dict(declared)
    for kernel in kernels:
        seen: Dict[str, float] = {}
        for item in analyze_liveness(kernel, arch, resident_ctas_per_sm=1).capacity:
            scope = "register" if item.storage_scope == "fragment" else item.storage_scope
            seen[scope] = seen.get(scope, 0.0) + item.aggregate_peak_bytes
        for scope, amount in seen.items():
            if physical_smem is not None and scope == "smem":
                continue
            per_cta[scope] = max(per_cta.get(scope, 0.0), amount)
    buffers, _groups = launch.allocations()
    registers = sorted(name for name, item in buffers.items() if item.storage in ("register", "fragment"))
    unchecked = tuple(registers) if registers and not per_cta.get("register") else ()

    stored = ", ".join("%s %s" % (s, _kib(v)) for s, v in sorted(per_cta.items()) if v) or "none"
    over = exceeded(1)
    if over:
        # Recorded, not refused, as TileSight's liveness report does; the program layer's own shared-memory check
        # still refuses the analysis when shared memory is what does not fit.
        residency, binding = 1, tuple(sorted(over))
        notes = ["one CTA already exceeds the SM's %s (%s); TileSight records it and the analysis uses one CTA per SM"
                 % (" and ".join(binding), ", ".join("%s %s of %s" % (s, _kib(per_cta.get(s, 0.0)), _kib(capacity.get(s, 0.0)))
                                                     for s in binding))]
    else:
        residency = next(r for r in range(hardware_ceiling, 0, -1) if not exceeded(r))
        binding = exceeded(residency + 1) | {name for name, cap in limits.items() if cap == residency}
        # Keep one display label for the same shared-memory bottleneck.
        # The independent launch limit remains visible in hardware_limits.
        if "smem" in binding:
            binding.discard("dynamic_smem")
        binding = tuple(sorted(binding))
        notes = ["residency %d: %s (declared storage per CTA: %s)"
                 % (residency, " and ".join(binding), stored)]
    if unchecked:
        notes.append("register buffers %s are outside TileSight's liveness analysis (it covers pipelines) and do not "
                     "limit the residency" % ", ".join(unchecked))
    if compiler_facts is None:
        notes.append("Compiler register allocation and static shared memory were unavailable to the solver.")
    return Residency(residency, ceiling, binding, tuple(sorted(per_cta.items())),
                     tuple(sorted((s, v) for s, v in capacity.items() if v)), unchecked, tuple(notes),
                     tuple(sorted(limits.items())))
