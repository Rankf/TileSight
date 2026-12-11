"""Offline MP31 compiler resource and late machine instruction facts."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile
from typing import Optional, Sequence

from .capture import compiler_identity
from .errors import Refusal

_DEFAULT_MCC = "/usr/local/musa/bin/mcc"
_LATE_PASS = "mtgpu-linear-scan-fence-setting"
_ENTRY = re.compile(r"(?m)^\[mtgpu as info\] Compiling entry function '([^']+)'")
_MIR_FUNCTION = re.compile(r"(?m)^# Machine code for function ([^:]+):")
_OPERAND_FLAGS = {
    "renamable", "killed", "dead", "undef", "frame-setup", "frame-destroy",
    "nnan", "ninf", "nsz", "arcp", "contract", "afn", "reassoc",
    "nsw", "nuw", "exact", "nofpexcept",
}
_FAMILIES = (
    ("tensor", ("TCE_", "SQMMA", "MMA", "WMMA", "HMMA", "IMMA")),
    ("tme", ("TME",)),
    ("memory", ("LSU", "LMA", "LMS", "LD", "ST")),
    ("float", ("FADD", "FMUL", "FMA", "FOP", "FMAX", "FMIN", "FCMP", "HF", "FP64")),
    ("integer", ("IADD", "IMUL", "IMA", "IMIN", "IMAX", "ICMP", "UCMP", "CMPZ", "BIT", "LOP")),
    ("sfu", ("SFU", "RCP", "RSQ", "EXP", "LOG", "SIN", "COS", "SQRT", "TANH")),
    ("synchronization", ("ASYNC_", "BAR", "SYNC", "FENCE", "WAIT")),
    ("control", ("BRA", "BR", "CALL", "RET", "END", "COND")),
    ("conversion", ("CVT", "CONVERT", "IZEXT", "ISEXT")),
    ("movement", ("MOV", "FMOV", "IMOV", "SHFL", "SWP", "LIMM")),
    ("pseudo", ("IMPLICIT_DEF", "INLINEASM")),
)


@dataclass(frozen=True)
class LoopComponentFacts:
    """One cyclic region in MIR layout order, before any TIR association."""

    bb_count: int
    instruction_family_counts: dict[str, int]
    sync_sites: int
    private_bytes: int = 0
    latch_expected_iterations: Optional[float] = None

    @property
    def has_tensor(self) -> bool:
        return bool(self.instruction_family_counts.get("tensor"))

    @property
    def has_tme(self) -> bool:
        return bool(self.instruction_family_counts.get("tme"))

    @property
    def has_memory(self) -> bool:
        return bool(self.instruction_family_counts.get("memory") or self.has_tme)

    @property
    def has_sfu(self) -> bool:
        return bool(self.instruction_family_counts.get("sfu"))


@dataclass(frozen=True)
class CompilerFacts:
    registers_per_thread: int
    static_smem_bytes: int
    local_bytes: Optional[int] = None
    spill_load_bytes: Optional[int] = None
    spill_store_bytes: Optional[int] = None
    stack_frame_bytes: Optional[int] = None
    instruction_family_counts: Optional[dict[str, int]] = None
    machine_opcode_counts: Optional[dict[str, int]] = None
    instruction_source: Optional[str] = None
    loop_instruction_family_counts: Optional[dict[str, int]] = None
    non_loop_instruction_family_counts: Optional[dict[str, int]] = None
    loop_bb_count: int = 0
    total_bb_count: int = 0
    loop_sync_sites: int = 0
    non_loop_sync_sites: int = 0
    loop_component_count: int = 0
    non_loop_expected_family_counts: Optional[dict[str, float]] = None
    loop_components: tuple[LoopComponentFacts, ...] = ()
    expected_acyclic_private_bytes: float = 0.0

    def __post_init__(self) -> None:
        # JSON cache entries deserialize nested dataclasses as dictionaries.
        object.__setattr__(self, "loop_components", tuple(
            LoopComponentFacts(**item) if isinstance(item, dict) else item for item in self.loop_components
        ))


_BLOCK = re.compile(r"^\s*bb\.(\d+)(?:[.\w-]+)?(?:\s+\([^\n]*\))?:\s*$")
_EDGE = re.compile(r"%bb\.(\d+)\b")
_WEIGHT = re.compile(r"%bb\.(\d+)\(0x([0-9a-fA-F]+)\)")
_OPCODE = re.compile(r"[A-Z][A-Z0-9_.]+")
_PRIVATE_MMO = re.compile(r"\b(?:load|store) \(s(\d+)\)[^)]*?\baddrspace 5\b")
_SLOT = re.compile(r"^\s*[0-9]+[A-Za-z]\s+")


def _machine_body(text, symbol):
    sections = _MIR_FUNCTION.split(text)
    body = next((section for name, section in zip(sections[1::2], sections[2::2])
                 if name == symbol), "")
    return body.split("# End machine code", 1)[0]


def _instruction(line):
    if not line.startswith((" ", "\t")):
        return None
    instruction = _SLOT.sub("", line).strip()
    if " = " in instruction:
        instruction = instruction.split(" = ", 1)[1]
    tokens = (token for token in instruction.split() if token not in _OPERAND_FLAGS)
    opcode = next(tokens, "")
    return opcode if _OPCODE.fullmatch(opcode) and opcode not in {"BUNDLE", "DBG_VALUE"} else None


def _cyclic_components(edges):
    """Iterative Kosaraju SCC partition, including single-block back edges."""
    visited = set()
    order = []
    reverse = {i: set() for i in edges}
    for source, targets in edges.items():
        for target in targets:
            reverse[target].add(source)
    for root in edges:
        if root in visited:
            continue
        visited.add(root)
        stack = [(root, iter(edges[root]))]
        while stack:
            node, children = stack[-1]
            child = next(children, None)
            if child is None:
                order.append(node)
                stack.pop()
            elif child not in visited:
                visited.add(child)
                stack.append((child, iter(edges[child])))
    seen = set()
    components = []
    for root in reversed(order):
        if root in seen:
            continue
        pending = [root]
        seen.add(root)
        component = set()
        while pending:
            node = pending.pop()
            component.add(node)
            new = reverse[node] - seen
            seen.update(new)
            pending.extend(new)
        if len(component) > 1 or root in edges[root]:
            components.append(component)
    return components


def _outside_expected(blocks, edges, weights, components):
    """Propagate entry mass on the DAG after collapsing the cyclic regions."""
    if not blocks:
        return Counter()
    owner = {i: min(group) for group in components for i in group}
    nodes = {owner.get(i, i): Counter() for i in blocks}
    incoming = dict.fromkeys(nodes, 0)
    for source, targets in edges.items():
        parent = owner.get(source, source)
        for target in targets:
            child = owner.get(target, target)
            if child != parent:
                nodes[parent][child] += weights.get(source, {}).get(target, 1)
    for adjacent in nodes.values():
        for child in adjacent:
            incoming[child] += 1
    ready = deque(i for i in nodes if incoming[i] == 0)
    first = next(iter(blocks))
    flow = Counter({owner.get(first, first): 1.0})
    expected = Counter()
    while ready:
        node = ready.popleft()
        if node not in owner:
            for opcode, count in blocks[node].items():
                expected[opcode] += flow[node] * count
        outgoing = nodes[node]
        weight = sum(outgoing.values())
        for child, value in outgoing.items():
            flow[child] += flow[node] * (value / weight if weight else 1 / len(outgoing))
            incoming[child] -= 1
            if incoming[child] == 0:
                ready.append(child)
    return expected


def _latch_iterations(component, edges, weights):
    """Decode the geometric prior of a single weighted exit/backedge."""
    latches = [block for block in component if edges[block] - component]
    if len(latches) != 1:
        return None
    latch = latches[0]
    successors = edges[latch]
    within = successors & component
    rates = weights.get(latch, {})
    if len(within) != 1 or not successors <= rates.keys():
        return None
    exit_mass = sum(rates[node] for node in successors - component)
    return sum(rates[node] for node in successors) / exit_mass if exit_mass > 0 else None


def _mir_counts(text, symbol):
    blocks = {}
    private = {}
    explicit_edges = {}
    weights = {}
    branch_edges = {}
    total = Counter()
    block = None
    for line in _machine_body(text, symbol).splitlines():
        header = _BLOCK.fullmatch(line)
        if header:
            block = int(header[1])
            blocks[block] = Counter()
            private[block] = Counter()
            branch_edges[block] = set()
        elif block is not None and line.lstrip().startswith("successors:"):
            explicit_edges[block] = {int(i) for i in _EDGE.findall(line)}
            weights[block] = {int(i): int(value, 16) for i, value in _WEIGHT.findall(line)}
        else:
            opcode = _instruction(line)
            if opcode is not None:
                total[opcode] += 1
                if block is not None:
                    blocks[block][opcode] += 1
                    if " :: " in line:
                        widths = _PRIVATE_MMO.findall(line.split(" :: ", 1)[1])
                        private[block]["bytes"] += sum((int(width) + 7) // 8 for width in widths)
                    if opcode.removeprefix("MTGPU_").startswith(("BR", "JMP")):
                        branch_edges[block].update(int(i) for i in _EDGE.findall(line))
    edges = {i: explicit_edges.get(i, branch_edges[i]) & blocks.keys() for i in blocks}
    components = _cyclic_components(edges)
    cyclic = set().union(*components)
    loops = Counter()
    for i in cyclic:
        loops.update(blocks[i])
    outside = _outside_expected(blocks, edges, weights, components)
    layout = {block: i for i, block in enumerate(blocks)}
    details = []
    for component in sorted(components, key=lambda c: min(layout[b] for b in c)):
        counts = Counter()
        for block in sorted(component, key=layout.__getitem__):
            counts.update(blocks[block])
        families = _cfg_families(counts)
        details.append(LoopComponentFacts(len(component), families, families.get("synchronization", 0),
                                          sum(private[block]["bytes"] for block in component),
                                          _latch_iterations(component, edges, weights)))
    return total, loops, total - loops, len(cyclic), len(blocks), len(components), outside, tuple(details), _outside_expected(private, edges, weights, components)["bytes"]


def _opcodes(text: str, symbol: str) -> Counter:
    return _mir_counts(text, symbol)[0]


def _cfg_families(opcodes):
    counts = Counter(instruction_families(opcodes))
    # LSU barriers are classified as memory in the historical flat summary.
    extra = sum(count for opcode, count in opcodes.items()
                if opcode.removeprefix("MTGPU_").startswith("LSU_BAR"))
    counts["synchronization"] += extra
    if extra:
        counts["memory"] -= extra
    return {name: count for name, count in counts.items() if count}


def instruction_families(opcodes: dict[str, int]) -> dict[str, int]:
    """Aggregate MP31 machine opcodes while retaining opaque MIR in its own family."""
    families: Counter = Counter()
    for opcode, count in opcodes.items():
        name = opcode.removeprefix("MTGPU_")
        family = next((family for family, prefixes in _FAMILIES if name.startswith(prefixes)), "other")
        families[family] += count
    return dict(families)


def _parse(text: str, symbol: str) -> CompilerFacts:
    sections = _ENTRY.split(text)
    resource = next((section for name, section in zip(sections[1::2], sections[2::2])
                     if name == symbol), "")

    def number(pattern):
        match = re.search(pattern, resource)
        return int(match[1]) if match else None

    registers = number(r"Register usage[^\n]*:\s*Temp\s+(\d+)")
    shared = number(r"\[mtgpu as info\] Shared memory:\s+(\d+)\s+Bytes")
    if registers is None or shared is None:
        raise Refusal("MCC_METADATA_MISSING", f"MCC did not report registers and static shared bytes for {symbol!r}")
    opcodes, loop, non_loop, loop_bb, total_bb, components, expected, details, private_once = _mir_counts(text, symbol)
    loop_families, non_loop_families = _cfg_families(loop), _cfg_families(non_loop)
    return CompilerFacts(
        registers, shared,
        number(r"Local memory:\s+(\d+)\s+Bytes"),
        number(r"Spill load:\s+(\d+)\s+Bytes"),
        number(r"Spill store:\s+(\d+)\s+Bytes"),
        number(r"Stack frame:\s+(\d+)\s+Bytes"),
        instruction_families(opcodes) if opcodes else None, dict(opcodes) if opcodes else None,
        f"MCC late MIR ({_LATE_PASS})" if opcodes else None,
        loop_families if total_bb else None, non_loop_families if total_bb else None,
        loop_bb, total_bb, loop_families.get("synchronization", 0),
        non_loop_families.get("synchronization", 0), components,
        _cfg_families(expected) if total_bb else None, details, private_once,
    )


def _run(argv: Sequence[str], timeout: int):
    try:
        result = subprocess.run(argv, capture_output=True, text=True, errors="replace", timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise Refusal("MCC_UNAVAILABLE", str(error)) from error
    output = result.stdout + "\n" + result.stderr
    if result.returncode:
        errors = [line for line in output.splitlines() if re.search(r"\berror:|fatal", line, re.I)]
        raise Refusal("MCC_COMPILE_FAILED", "\n".join(errors[:8]) or output[-2400:].strip())
    return output


@lru_cache(maxsize=8)
def _identity(mcc: str) -> str:
    return _run([mcc, "--version"], 10)


def extract(kernel_source: str, *, symbol: str, target_arch: str = "mp_31",
            compile_flags: Sequence[str] = (), cache_dir: Optional[Path] = None,
            mcc: Optional[str] = None, timeout: int = 120) -> CompilerFacts:
    """Compile one captured translation unit without loading or launching it."""
    mcc = mcc or os.environ.get("MUSA_MCC") or shutil.which("mcc") or _DEFAULT_MCC
    arch = target_arch.removeprefix("musa:")
    if arch != "mp_31" or not kernel_source:
        raise Refusal("MCC_INPUT_UNSUPPORTED", "offline MCC requires MP31 kernel source")
    try:
        from tilelang.contrib.mcc import default_compile_options
    except ImportError as error:
        raise Refusal("MCC_UNAVAILABLE", str(error)) from error
    options = [
        "--cuda-device-only", f"--cuda-gpu-arch={arch}",
        "-Wno-error=address-of-temporary", "-Wno-error=c++11-narrowing",
        *default_compile_options(list(compile_flags)),
        "-D__MUSA_ARCH_LIST__=310", "-mllvm", "-mtgpu-alloc-shared-memory-from-zero=1",
        "-resource-usage", "-mllvm", f"-print-after={_LATE_PASS}",
    ]
    # Also invalidate cache entries when the parser/command changes.
    key = hashlib.sha256(json.dumps([
        kernel_source, symbol, mcc, _identity(mcc), compiler_identity(), options,
        hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    ], sort_keys=True).encode()).hexdigest()
    root = Path(cache_dir) if cache_dir is not None else Path(os.environ.get(
        "XDG_CACHE_HOME", Path.home() / ".cache")) / "tilesight" / "mcc"
    cache = root / f"{key}.json"
    try:
        return CompilerFacts(**json.loads(cache.read_text()))
    except (OSError, TypeError, ValueError):
        pass
    with tempfile.TemporaryDirectory(prefix="tilesight-mcc-") as temp:
        source = Path(temp) / "kernel.mu"
        source.write_text(kernel_source)
        output = _run([mcc, *options, "-o", str(source.with_suffix(".mubin")), str(source)], timeout)
        facts = _parse(output, symbol)
    try:
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as stream:
            staging = Path(stream.name)
            try:
                json.dump(asdict(facts), stream)
                stream.close()
                staging.replace(cache)
            finally:
                staging.unlink(missing_ok=True)
    except OSError:
        pass
    return facts


def split_compile_flags(flags) -> tuple[str, ...]:
    return tuple(shlex.split(flags)) if isinstance(flags, str) else tuple(str(flag) for flag in flags or ())
