"""Neutral tile program -> TileSight ``KernelBuilder`` calls."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .errors import Refusal
from .translate import Buf, CtaTrips, LoopN, Op, Program, Slice


def _count(shape: Tuple[int, ...]) -> int:
    total = 1
    for extent in shape:
        total *= extent
    return total


def _engine(op: Op, storage: str, mechanisms: Tuple[str, ...], notes: List[str]) -> str:
    """Transfer engine: explicit in the IR, else the single async family the kernel source shows."""

    if op.engine:
        return op.engine
    if storage == "register":
        return "ldst"
    transfer_engines = {"tma" if mechanism == "tme" else mechanism for mechanism in mechanisms}
    families = [m for m in ("tma", "cp_async") if m in transfer_engines]
    if len(families) == 1:
        return families[0]
    if families:
        notes.append("%s: kernel source shows %s; engine not attributable per copy, modeled as ldst"
                     % (op.name, " and ".join(families)))
    return "ldst"


def build(program: Program, sight: Any, *, residency: Any = "auto", mechanisms: Tuple[str, ...] = (),
          metadata: Optional[Dict[str, Any]] = None) -> Any:
    kb = sight.KernelBuilder("main", grid=dict(program.grid), threads=program.threads, residency=residency,
                             metadata={"frontend_trace_event_budget": 250_000, **dict(metadata or {})})
    tiles = sight.tiles
    tensors = {name: kb.tensor(name, t.shape, t.dtype) for name, t in program.tensors.items()}
    refs: Dict[str, Any] = {}

    def ref(name: str) -> Any:
        if name not in refs:
            buf: Buf = program.buffers[name]
            if buf.storage == "smem":
                refs[name] = kb.shared(name, buf.shape, buf.dtype, stages=buf.slots, carried=buf.carried)
            else:
                refs[name] = kb.fragment(name, buf.shape, buf.dtype, carried=buf.carried)
        return refs[name]

    def view(sl: Slice, tensor: Any) -> Any:
        items = []
        for item in sl.items:
            if item[0] == "tile":
                items.append(tiles(item[1]))
            elif item[0] == "pick":
                items.append(tuple(item[1]))
            else:
                items.append(slice(None))
        if all(isinstance(item, tuple) for item in items):
            # one element per CTA: walking the last single-axis pick in tiles of 1 reads the same element
            last = next((i for i in range(len(items) - 1, -1, -1) if len(items[i]) == 1), None)
            if last is None:
                raise Refusal("INDEX_UNSUPPORTED", "one element of %s picked only by composite axes" % sl.tensor)
            items[last] = tiles(items[last][0])
        return tensor[tuple(items)]

    access_variants: Dict[str, set] = {}

    def collect_accesses(items: List[Any]) -> None:
        for item in items:
            if isinstance(item, LoopN):
                collect_accesses(item.prologue + item.body + item.epilogue)
            elif item.kind in ("load", "store"):
                sl, buf = (item.src, item.dst) if item.kind == "load" else (item.dst, item.src)
                if not sl.volume_only:
                    access_variants.setdefault(sl.tensor, set()).add((sl.items, program.buffers[buf].shape))

    collect_accesses(program.items)
    variant_refs = {}
    for name, variants in access_variants.items():
        if len(variants) > 1:
            base = program.tensors[name]
            for i, (items, shape) in enumerate(sorted(variants, key=repr)):
                variant_refs[name, items, shape] = kb.tensor(f"{name}@region{i}", base.shape, base.dtype)
            note = f"{name}: affine access variants retain separate cache identities"
            if note not in program.notes:
                program.notes.append(note)

    def kwargs(op: Op) -> Dict[str, Any]:
        out: Dict[str, Any] = {"window_offset": op.window} if op.window else {}
        if op.actor:
            out["actor"] = op.actor
        return out

    def operand(name: str, op: Op) -> Any:
        if name in op.row_inputs:
            return kb.row_state(ref(name))
        if name in op.mapped_inputs:
            return kb.mapped(ref(name), {"kind": "affine", "elements": int(_count(program.buffers[name].shape))})
        return ref(name)

    def transfer(sl: Slice, buffer: Any, *, write: bool, engine: str, name: str, **options: Any) -> None:
        # An all-point projection with only composite axes cannot be expressed
        # as a TensorSlice. Preserve its element count through the volume path.
        tensor_view = None
        if not sl.volume_only:
            try:
                tensor = variant_refs.get((sl.tensor, sl.items, buffer.shape), tensors[sl.tensor])
                if len(sl.items) == len(tensor.shape):
                    tensor_view = view(sl, tensor)
            except Refusal as error:
                if error.code != "INDEX_UNSUPPORTED":
                    raise
        if tensor_view is None:
            note = "non_affine_or_indirect_index: %s priced without inferred cache reuse" % sl.tensor
            if note not in program.notes:
                program.notes.append(note)
            declared = program.tensors[sl.tensor]
            original = tensors.get(declared.source, tensors[sl.tensor])
            kb.copy_volume(tensors[sl.tensor], buffer, write=write, engine=engine, name=name,
                           footprint=original, **options)
        elif write:
            kb.copy(buffer, tensor_view, engine=engine, name=name, **options)
        else:
            kb.copy(tensor_view, buffer, engine=engine, name=name, **options)

    def emit(op: Op) -> None:
        if op.kind == "load":
            dst = program.buffers[op.dst]
            tensor = program.tensors[op.src.tensor]
            engine = _engine(op, dst.storage, mechanisms, program.notes)
            if tensor.dtype != dst.dtype:
                raw = kb.fragment(op.name + "__raw", dst.shape, tensor.dtype)
                transfer(op.src, raw, write=False, engine="ldst", name=op.name, **kwargs(op))
                converted = ref(op.dst) if dst.storage == "register" else kb.fragment(
                    op.name + "__cast", dst.shape, dst.dtype)
                kb.cast(raw, converted, name=op.name + "_convert", **kwargs(op))
                if dst.storage != "register":
                    kb.copy(converted, ref(op.dst), engine="ldst", name=op.name + "_shared", **kwargs(op))
            else:
                transfer(op.src, ref(op.dst), write=False, engine=engine, name=op.name, **kwargs(op))
        elif op.kind == "store":
            src = program.buffers[op.src]
            tensor = program.tensors[op.dst.tensor]
            if tensor.dtype != src.dtype:
                source = ref(op.src)
                if src.storage != "register":
                    source = kb.fragment(op.name + "__raw", src.shape, src.dtype)
                    kb.copy(ref(op.src), source, engine="ldst", name=op.name + "_shared", **kwargs(op))
                converted = kb.fragment(op.name + "__cast", src.shape, tensor.dtype)
                kb.cast(source, converted, name=op.name + "_convert", **kwargs(op))
                transfer(op.dst, converted, write=True, engine=_engine(op, "register", mechanisms, program.notes),
                         name=op.name, **kwargs(op))
            else:
                transfer(op.dst, ref(op.src), write=True, engine=_engine(op, src.storage, mechanisms, program.notes),
                         name=op.name, **kwargs(op))
        elif op.kind == "move":
            src, dst = program.buffers[op.src], program.buffers[op.dst]
            if op.move_elements is not None or src.storage == dst.storage == "smem":
                elements = op.move_elements or _count(src.shape)
                source, dest = ref(op.src), ref(op.dst)
                if src.dtype != dst.dtype:
                    raw = kb.fragment(op.name + "__raw", (elements,), src.dtype)
                    if src.storage == "register":
                        kb.elementwise(op.name + "_gather", [kb.mapped(source, {"kind": "affine", "elements": elements})],
                                       raw, (("mov", 1., "cuda"),), **kwargs(op))
                    else:
                        kb.copy_region(source, raw, elements, name=op.name + "_read", **kwargs(op))
                    converted = kb.fragment(op.name + "__cast", (elements,), dst.dtype)
                    kb.cast(raw, converted, name=op.name + "_convert", **kwargs(op))
                    if dst.storage == "register":
                        kb.elementwise(op.name, [kb.mapped(converted, {"kind": "affine", "elements": elements})],
                                       dest, (("mov", elements / _count(dst.shape), "cuda"),), **kwargs(op))
                    else:
                        kb.copy_region(converted, dest, elements, name=op.name, **kwargs(op))
                    return
                if src.storage == dst.storage == "smem":
                    scratch = kb.fragment(op.name + "__move", (elements,), src.dtype)
                    kb.copy_region(source, scratch, elements, name=op.name + "_read", **kwargs(op))
                    kb.copy_region(scratch, dest, elements, name=op.name, **kwargs(op))
                elif src.storage == dst.storage == "register":
                    fraction = elements / _count(dst.shape)
                    mapped = kb.mapped(source, {"kind": "affine", "elements": elements})
                    kb.elementwise(op.name, [mapped], dest, (("mov", fraction, "cuda"),),
                                   compute_dtype="fp32", **kwargs(op))
                else:
                    kb.copy_region(source, dest, elements, name=op.name, **kwargs(op))
                return
            if src.storage == "register" and dst.storage == "register":
                cls = "convert" if src.dtype != dst.dtype else "mov"
                kb.elementwise(op.name, [ref(op.src)], ref(op.dst), ((cls, 1.0, "cuda"),),
                               compute_dtype="fp32", **kwargs(op))
            else:
                kb.copy(ref(op.src), ref(op.dst), engine=op.engine or "ldst", name=op.name, **kwargs(op))
        elif op.kind == "gemm":
            a, b = op.inputs
            kb.gemm(ref(a), ref(b), ref(op.output), transpose_a=op.transpose_a, transpose_b=op.transpose_b, name=op.name, **kwargs(op))
        elif op.kind == "elementwise":
            output = program.buffers[op.output]
            inputs = [operand(name, op) for name in op.inputs if name != op.output or not output.carried]
            kb.elementwise(op.name, inputs, ref(op.output), op.ops, compute_dtype=op.compute_dtype,
                           **kwargs(op))
        elif op.kind == "reduce":
            (source,) = op.inputs
            kb.reduce(op.name, ref(source), ref(op.output), axis=op.axis, reducer=op.reducer, ops=op.ops,
                      **kwargs(op))
        elif op.kind == "barrier":
            kb.sync(op.name, "barrier", actor=op.actor or "compute")
        else:
            raise Refusal("OPERATION_UNSUPPORTED", "cannot emit %s" % op.kind)

    def walk(items: List[Any], scheduled_loop=None, expanded=None) -> None:
        for item in items:
            if isinstance(item, Op):
                start = len(scheduled_loop.body_operations) if scheduled_loop is not None else 0
                if item.issue_fraction == 1.0:
                    emit(item)
                else:
                    with kb.expected_issue(item.issue_fraction):
                        emit(item)
                if scheduled_loop is not None:
                    expanded[item.name] = scheduled_loop.body_operations[start:]
                continue
            trips = kb.from_work_group() if isinstance(item.trips, CtaTrips) else item.trips
            stages = item.stages
            if (stages is not None and not item.hints and not item.issue_order
                    and any(isinstance(op, LoopN) for op in item.body)
                    and all(not isinstance(op, Op) or op.window == 0 for op in item.body)):
                stages = None
                note = f"{item.name}: serial outer loop preserves nested dependency order"
                if note not in program.notes:
                    program.notes.append(note)
            with kb.loop(item.name, trips, stages=stages) as loop:
                if item.prologue:
                    with loop.prologue():
                        walk(item.prologue)
                expanded_ops = {}
                walk(item.body, loop if item.hints or item.issue_order else None, expanded_ops)
                windows = {op.name: op.window for op in item.body if isinstance(op, Op)}
                for role, names in item.issue_order.items():
                    loop.actor_order(role, [(emitted, windows[name]) for name in names
                                            for emitted in expanded_ops[name]])
                for source, target, distance in item.hints:
                    loop.schedule.after(expanded_ops[source][-1], expanded_ops[target][0], distance=distance)
                if item.epilogue:
                    with loop.epilogue():
                        walk(item.epilogue)

    walk(program.items)
    if not program.work_groups:
        return kb.program(name="kernel")
    units = sight.WorkUnits(groups=tuple((gid, sight.WorkGroup(loop_trip_counts=trips)) for gid, trips in program.work_groups),
                            order=tuple(sight.WorkRun(gid, count) for gid, count in program.work_order))
    return kb.program(name="kernel", work_units=units)


def lane_enumeration_ids(items):
    """Loop IDs that enumerate logical lanes, without a physical back edge."""
    result = set()
    for item in items:
        if isinstance(item, LoopN):
            if item.lane_enumeration:
                result.add(item.name)
            result.update(lane_enumeration_ids((*item.prologue, *item.body, *item.epilogue)))
    return result


def match_mir_components(launch, components, *, lane_loops=(), actor_threads=None):
    """Map strong SCC signatures to physical loops or explicit WS roles.

    A layout-ordered pairing is accepted only when all repeated loop
    signatures agree. Pure scalar SCCs carry too little evidence for a map.
    """
    from tilesight.modeling.program.contract import Compute, Load, Pipeline, Store

    if len(components) < 2:
        return ()
    actors = actor_threads or {}
    groups = launch.effective_work_units().groups
    loops = {l.loop_id: l for l in launch.loops() if l.loop_id not in lane_loops
             and any(launch.bound_trip_count(l, group) > 1 for _, group in groups)}
    if not loops:
        return ()
    work = {loop: [] for loop in loops}
    for site in launch.op_sites():
        chain = [name for name, scope in site.chain if scope == "body" and name in loops]
        if chain:
            work[chain[-1]].append(site.op)

    def signature(ops):
        return (
            any(isinstance(x, Compute) and any(w.engine.name == "tensor" for w in x.spec.work_items)
                for x in ops),
            any(isinstance(x, Load) and x.engine in ("tma", "tme") for x in ops),
            any(isinstance(x, (Load, Store)) for x in ops),
            any(isinstance(x, Compute) and any(w.engine.name == "sfu" for w in x.spec.work_items)
                for x in ops),
        )

    def compatible(component, sig):
        tensor, tme, memory, sfu = sig
        return ((component.has_tensor or component.has_tme or component.has_memory or component.has_sfu)
                and (component.has_tensor, component.has_tme) == (tensor, tme)
                and (tensor or tme or (component.has_memory, component.has_sfu) == (memory, sfu)))

    if len(loops) == len(components):
        paired = tuple((name, None, part) for name, part in zip(loops, components))
        if all(compatible(part, signature(work[name])) for name, _, part in paired):
            return paired
    if len(loops) == 1 and len(components) == 2:
        loop = next(iter(loops.values()))
        if isinstance(loop.body, Pipeline):
            roles = [r for r in loop.body.actors if actors.get(r.name, 0) > 0]
            paired = []
            for part in components:
                # The split needs complementary producer/consumer evidence;
                # a helper memory or scalar-only SCC cannot fill either role.
                if part.has_tensor == part.has_tme:
                    return ()
                candidates = [r for r in roles if compatible(part, signature(r.ops))]
                if len(candidates) != 1:
                    return ()
                paired.append((loop.loop_id, candidates[0].name, part))
            if len({role for _, role, _ in paired}) == 2:
                return tuple(paired)
    return ()


def inject_mir(program, facts, warp_size, *, lane_loops=(), component_bindings=(), actor_threads=None):
    """Price compiled work using the default single loop or explicit CFG bindings."""
    from dataclasses import replace
    import math

    from ..modeling.ops.schema import ElementwiseOpSpec, ScalarWorkSpec, TensorOperandSpec, TensorResultSpec
    from ..modeling.program.contract import Actor, Compute, Loop, Pipeline, Sequence, expected_issue_fraction

    if not facts.total_bb_count:
        return program
    launch = program.launches[0]
    units = launch.effective_work_units()
    groups = units.group_counts()
    loops = {loop.loop_id: loop for loop in launch.loops()}
    sites = launch.op_sites()

    def executions(chain):
        return sum(groups[gid] * math.prod(launch.bound_trip_count(loops[loop_id], group)
                                            for loop_id, where in chain if where == "body")
                   for gid, group in units.groups) / sum(groups.values())

    candidates = {}
    if facts.loop_component_count == 1:
        for site in sites:
            repeated = tuple(loop_id for loop_id, where in site.chain
                             if where == "body" and any(launch.bound_trip_count(loops[loop_id], group) > 1
                                                        for _, group in units.groups))
            for index, loop_id in enumerate(repeated):
                structural_depth = next(j for j, (name, _) in enumerate(site.chain) if name == loop_id)
                candidates[loop_id] = (structural_depth, repeated[:index + 1])
    depth = max((i for i, _chain in candidates.values()), default=-1)
    deepest = [chain for i, chain in candidates.values() if i == depth]
    target = None
    if len(deepest) == 1:
        # Relocate only a uniquely identified scope, to its nearest real
        # ancestor. Dropping lane loops cannot resolve a separate CFG/TIR
        # ambiguity across multiple candidate branches.
        target = next((loop_id for loop_id in reversed(deepest[0]) if loop_id not in lane_loops), None)
    matches = {(target, None): facts.loop_instruction_family_counts} if target else {}
    if component_bindings:
        matches = {(name, role): part.instruction_family_counts for name, role, part in component_bindings}
    actor_threads = actor_threads or {}
    modeled_total = dict(cuda=0.0, sfu=0.0)
    modeled_cyclic = dict(cuda=0.0, sfu=0.0)
    modeled_iteration = {key: dict(cuda=0.0, sfu=0.0) for key in matches}
    for site in sites:
        if not isinstance(site.op, Compute):
            continue
        count = executions(site.chain)
        for work in site.op.spec.work_items:
            engine = work.engine.name
            if engine not in modeled_total:
                continue
            amount = work.count * expected_issue_fraction(site.op)
            modeled_total[engine] += amount * count
            attributed = False
            for index, (loop_id, where) in enumerate(site.chain):
                if where != "body":
                    continue
                key = (loop_id, site.op.actor) if (loop_id, site.op.actor) in matches else (loop_id, None)
                if key in matches:
                    modeled_iteration[key][engine] += amount * executions(site.chain[index + 1:])
                    attributed = True
            if attributed:
                modeled_cyclic[engine] += amount * count

    def additions(counts, modeled, scope, *, lanes=launch.threads, role=None):
        lane_issues = warp_size * math.ceil(lanes / warp_size)
        if not counts:
            return ()
        requests = dict(cuda=sum(counts.get(name, 0) for name in
                                 ("integer", "conversion", "float", "control", "movement")),
                        sfu=counts.get("sfu", 0))
        result = []
        for engine, opcode_count in requests.items():
            excess = opcode_count * lane_issues - modeled[engine]
            if excess <= 0:
                continue
            name = f"__mir_{scope}_{engine}"
            work = ScalarWorkSpec("mov" if engine == "cuda" else "exp", excess, engine, "fp32",
                                  0.0, 1.0, {"issue_unit": "cuda_instruction" if engine == "cuda" else "sfu_op"})
            spec = ElementwiseOpSpec(name, (TensorOperandSpec("issue_input", (1,)),),
                                     TensorResultSpec("issue_output", (1,)), (work,))
            result.append(Compute(name, spec, engine=engine, actor=name,
                                  metadata=(("mir_scope", scope), ("mir_excess_lane_issues", excess), ("mir_role", role or "cta"))))
        return tuple(result)

    cyclic = {}
    for (name, role), counts in matches.items():
        suffix = "loop" if target else "__".join(v for v in ("loop", name, role) if v)
        added = additions(counts, modeled_iteration[name, role], suffix,
                          lanes=actor_threads.get(role, launch.threads), role=role)
        if added:
            cyclic[name] = cyclic.get(name, ()) + added
    outside = additions(facts.non_loop_expected_family_counts or facts.non_loop_instruction_family_counts,
                        {engine: modeled_total[engine] - modeled_cyclic[engine] for engine in modeled_total},
                        "once")

    def inject(region):
        if isinstance(region, Sequence):
            return replace(region, children=tuple(inject(child) for child in region.children))
        if isinstance(region, Loop):
            if region.loop_id in cyclic:
                extra = cyclic[region.loop_id]
                if isinstance(region.body, Pipeline):
                    actors = tuple(Actor(node.actor, (node,)) for node in extra)
                    return replace(region, body=replace(region.body, actors=region.body.actors + actors))
                return replace(region, body=Sequence((inject(region.body), *extra)))
            return replace(region, body=inject(region.body),
                           prologue=inject(region.prologue), epilogue=inject(region.epilogue))
        return region

    if not cyclic and not outside:
        return program
    body = inject(launch.body) if cyclic else launch.body
    if outside:
        body = Sequence((body, *outside))
    return replace(program, launches=(replace(launch, body=body),))
