"""Native Program adapter for resolved TopK, TopP, and fused mask kernels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from .analysis import analyze
from .contract import ContractError, Launch, Load, Program, Sequence, Store, WorkAxis
from .options import Context, Options
from .results import AnalysisResult

DTYPE_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4}
SamplingBranch = Literal["weighted", "conditional", "regular", "bypass", "weighted_only"]


@dataclass(frozen=True)
class SamplingWorkload:
    """Shape and launch parameters resolved for one kernel dispatch.

    Parts are physical CTAs per row. Residency is resident work units per
    slot. Passes, streamed elements and barriers describe the selected kernel.
    """

    operator: str
    batch: int
    vocab: int
    dtype: str
    threads: int
    parts: int = 1
    residency: int = 1
    cluster_size: int = 1
    slots: int = 0
    passes: int = 0
    bins: int = 256
    streamed_elements: int = 0
    grid_barriers: int = 0

    def __post_init__(self) -> None:
        if self.operator not in ("topk", "topp", "topk_topp") or self.dtype not in DTYPE_BYTES:
            raise ContractError("Unsupported sampling operator or dtype")
        for name in ("batch", "vocab", "threads", "parts", "residency", "cluster_size", "bins"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ContractError(f"Sampling {name} must be a positive integer")
        for name in ("slots", "passes", "streamed_elements", "grid_barriers"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ContractError(f"Sampling {name} must be a nonnegative integer")
        if self.streamed_elements > self.vocab or self.parts % self.cluster_size:
            raise ContractError("Inconsistent sampling row extent or cluster layout")

    @property
    def ctas(self) -> int:
        return self.batch * self.parts

    def geometry(self, sm_count: int) -> SamplingGeometry:
        """Capacity arithmetic for offline estimates with bound residency."""
        if type(sm_count) is not int or sm_count < self.cluster_size:
            raise ContractError("Invalid SM count for the sampling cluster")
        units = self.ctas // self.cluster_size
        capacity = (sm_count // self.cluster_size) * self.residency
        full_waves, tail = divmod(units, capacity)
        return SamplingGeometry(self.ctas, units, capacity, full_waves + bool(tail), tail)

    def branch(self, k: int | None) -> SamplingBranch:
        """Resolve a uniform k. None leaves integer search conditional."""
        if self.operator == "topp":
            return "weighted"
        if k is None:
            return "conditional"
        if type(k) is not int or k < 1:
            raise ContractError("Sampling k must be a positive integer")
        if k < self.vocab:
            return "regular"
        return "bypass" if self.operator == "topk" else "weighted_only"

    def per_cta_io(self) -> tuple[float, float]:
        """Average logical read and write bytes for the represented route."""
        size = DTYPE_BYTES[self.dtype]
        parameter_bytes = 8 if self.operator == "topk_topp" else 4
        read = (self.vocab * size + parameter_bytes) / self.parts
        write = self.vocab * size / self.parts
        if self.operator == "topp":
            read += self.streamed_elements * size * (self.passes + 1) / self.parts
            if self.parts > 1:
                scratch = 4 * (1 + self.bins * self.passes)
                read += self.parts * scratch
                write += scratch
        return read, write


@dataclass(frozen=True)
class SamplingGeometry:
    physical_ctas: int
    work_units: int
    capacity: int
    waves: int
    tail_work_units: int


@dataclass(frozen=True)
class SamplingScenario:
    """Per-row activity derived from a representative input or source analysis."""

    radix_rounds: int = 0
    weighted_rounds: int = 0
    weighted_updates: int = 0
    weighted_hot: int = 0
    padded_visits: int = 0
    radix_hot: int = 0
    bypass_private_site_bytes: int = 0
    search_private_site_bytes: int = 0

    def __post_init__(self) -> None:
        if any(type(value) is not int or value < 0 for value in vars(self).values()):
            raise ContractError("Sampling activity must be nonnegative integer counts")

    def topk_search_features(self) -> tuple[float, ...]:
        return (
            self.radix_rounds,
            self.padded_visits / 100_000,
            self.radix_hot / 1_000,
            self.search_private_site_bytes / 1_024,
        )

    def topp_features(self, work: SamplingWorkload, waves: int) -> tuple[float, ...]:
        return (
            1,
            waves * work.passes,
            waves * self.weighted_updates / work.parts / 100_000,
            work.grid_barriers,
            work.passes * work.parts if work.parts > 1 else 0,
        )

    def fused_bypass_features(self, work: SamplingWorkload, waves: int) -> tuple[float, ...]:
        return (
            waves * work.vocab * self.weighted_rounds / 128_256,
            waves * self.weighted_updates / 32_768,
            waves * self.weighted_hot / 32_768,
        )


@dataclass(frozen=True)
class SamplingAnalysis:
    branch: SamplingBranch
    logical_read_bytes_per_cta: float
    logical_write_bytes_per_cta: float
    io: AnalysisResult


def sampling_io_program(work: SamplingWorkload) -> Program:
    """Represent logical traffic using the native single-CTA work-unit model."""
    if work.cluster_size != 1:
        raise ContractError("Cluster sampling I/O needs a rank-aware kernel adapter")
    read, write = work.per_cta_io()
    body = Sequence(
        (
            Load("row_read", "global", "register", engine="ldst", bytes=read),
            Store("mask_write", "register", "global", engine="ldst", bytes=write),
        )
    )
    launch = Launch(
        "mask",
        body,
        (WorkAxis("cta", work.ctas),),
        threads=work.threads,
        residency=work.residency,
    )
    return Program((launch,), name="sampling_interface")


def analyze_sampling(
    work: SamplingWorkload,
    arch: Any,
    *,
    k: int | None = None,
    options: Options | None = None,
    context: Context | None = None,
) -> SamplingAnalysis:
    """Analyze sampling traffic and scheduling through the native Program API."""
    branch = work.branch(k)
    read, write = work.per_cta_io()
    if options is None:
        options = Options(
            cache="none", missing_traffic_policy="assume_miss", tail_policy="tail_active_sms"
        )
    result = analyze(sampling_io_program(work), arch, options=options, context=context)
    return SamplingAnalysis(branch, read, write, result)
