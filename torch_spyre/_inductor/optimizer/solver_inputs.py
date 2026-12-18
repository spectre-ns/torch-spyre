# Copyright 2026 The Torch-Spyre Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""The placement solver's buffers, built from what the optimization graph holds."""

import logging
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Optional

from torch._inductor.graph import GraphLowering
from torch._inductor.ir import ComputedBuffer, Operation

from torch_spyre._inductor import config
from torch_spyre._inductor.constants import SPYRE_LX_ALLOCATION_GRANULARITY_BYTES
from torch_spyre._inductor.logging_utils import get_inductor_logger
from torch_spyre._inductor.optimizer.relayout_edges import intern_view_group
from torch_spyre._inductor.optimizer.graph import SpyreOptimizationGraph
from torch_spyre._inductor.optimizer.solve_facts import RelayoutEdge, SolveFacts
from torch_spyre._inductor.scratchpad.lx_relayout import (
    LXRelayoutPlan,
    RelayoutCandidate,
)
from torch_spyre._inductor.scratchpad.plan_solver import (
    CoreDivisionAndTiling,
    CoreDivisionBuffer,
    LifetimeBoundBuffer,
    RelayoutCopyBuffer,
    build_relayout_copy,
)
from torch_spyre._inductor.scratchpad.utils import round_up_to_alignment

if TYPE_CHECKING:
    from torch_spyre._inductor.scratchpad.coarse_tiling import TileReads


logger = get_inductor_logger("scratchpad.solver_inputs")

Pairs = list[tuple[int, int]]


def solve_facts(graph: SpyreOptimizationGraph) -> SolveFacts:
    assert graph.solve is not None, "the graph was built without a read for the solve"
    return graph.solve


def op_buffer_names(graph: SpyreOptimizationGraph) -> list[str]:
    """The ops' buffers, in program order."""
    return [
        name for name, b in solve_facts(graph).buffers.items() if b.tick is not None
    ]


def uses_by_name(graph: SpyreOptimizationGraph) -> dict[str, list[int]]:
    """Each buffer's use ticks. The lists are the caller's to edit."""
    return {name: list(b.uses) for name, b in solve_facts(graph).buffers.items()}


def lifetimes_by_name(graph: SpyreOptimizationGraph) -> dict[str, tuple[int, int]]:
    """Each buffer's ``(start, exclusive end)`` where it has one. A planned drain
    has already held its storage to the graph exit."""
    return {
        name: b.lifetime
        for name, b in solve_facts(graph).buffers.items()
        if b.lifetime is not None
    }


def in_place_candidates(graph: SpyreOptimizationGraph) -> dict[str, list[str]]:
    """Each op's buffer to the reads whose slot it may take."""
    buffers = solve_facts(graph).buffers
    return {
        name: list(buffers[name].in_place_parents) for name in op_buffer_names(graph)
    }


def residency_by_buffer(
    graph: SpyreOptimizationGraph, tileable: Collection[str] = ()
) -> dict[str, str | None]:
    """Each op's buffer to why it may not reside in LX (``None``: it may).

    An op in ``tileable`` has a menu that tiles it, so it takes the verdict that lifts
    the bars an untiled op has. The dict is the caller's to edit.
    """
    buffers = solve_facts(graph).buffers
    return {
        name: buffers[name].tiled_residency_reason
        if name in tileable
        else buffers[name].residency_reason
        for name in op_buffer_names(graph)
    }


def eligible_clone_inputs(graph: SpyreOptimizationGraph) -> list[str]:
    """The graph inputs that may be cloned into LX, in graph-input order."""
    return [
        name
        for name, b in solve_facts(graph).buffers.items()
        if b.tick is None and b.residency_reason is None
    ]


def placement_buffers(
    graph: SpyreOptimizationGraph, lx_relayout_plans: Sequence[LXRelayoutPlan] = ()
) -> list[LifetimeBoundBuffer]:
    """One buffer per op output and graph input under the committed work divisions,
    barred or not.

    Nothing is dropped for eligibility: an ineligible buffer is handed over
    carrying its ``residency_reason`` and the solver declines to place it (see
    :meth:`MemoryPlanSolver.excluded`). Only buffers with no lifetime at all are
    skipped -- an unused graph input has no ``uses[0]``, so there is no interval to
    reason about. Each planned relayout's private destination sits next to its
    source.
    """
    facts = solve_facts(graph)
    buffers: list[LifetimeBoundBuffer] = []
    for name, buffer in facts.buffers.items():
        if not buffer.uses:
            continue
        assert buffer.lifetime is not None, f"{name} is used but has no lifetime"
        buffers.append(
            LifetimeBoundBuffer(
                name,
                # An unsized (-1) or core-div-mismatched (negative) entry is always
                # barred, so its footprint is never used; clamp it so a nonsense
                # size can never look placeable.
                max(0, buffer.size_per_core),
                list(buffer.uses),
                first_use_is_read=buffer.tick is None,
                in_place_parents=list(buffer.in_place_parents),
                residency_reason=buffer.residency_reason,
                lifetime=buffer.lifetime,
                lx_view=buffer.lx_view,
                must_reside=buffer.must_reside,
            )
        )
    if lx_relayout_plans:
        by_name = {buffer.name: buffer for buffer in buffers}
        for plan in lx_relayout_plans:
            by_name[plan.source_name].lx_relayout_plans.append(plan)
    ticks = {
        name: buffer.tick
        for name, buffer in facts.buffers.items()
        if buffer.tick is not None
    }
    append_lx_relayout_destinations(ticks, buffers)
    return buffers


def clear_lx_relayout_groups(
    allocation: Sequence[LifetimeBoundBuffer],
    sources: set[str],
) -> None:
    by_name = {buffer.name: buffer for buffer in allocation}
    names = set(sources)
    for source_name in sources:
        source = by_name[source_name]
        names.update(plan.destination_name for plan in source.lx_relayout_plans)
        source.lx_relayout_plans = []
    for buffer in allocation:
        if buffer.name in names:
            buffer.address = None


def append_lx_relayout_destinations(
    ticks: Mapping[str, int], buffers: list[LifetimeBoundBuffer]
) -> None:
    """Add each planned relayout's private destination next to its source, and move
    every tick to the odd half-ticks so a transfer fits between two ops. ``ticks``
    maps each op's name to its index in the program."""
    entries = []
    invalid = set()
    for source in buffers:
        for plan in source.lx_relayout_plans:
            consumer_ticks = [ticks[name] for name in plan.consumer_names]
            assert all(tick in source.uses for tick in consumer_ticks)
            if source.residency_reason is not None:
                invalid.add(plan.source_name)
            else:
                entries.append((source, plan, consumer_ticks))
    if invalid:
        entries = [entry for entry in entries if entry[0].name not in invalid]
        clear_lx_relayout_groups(buffers, invalid)
    planned_sources = {source.name for source, _, _ in entries}
    for buffer in buffers:
        buffer.in_place_parents = [
            parent
            for parent in buffer.in_place_parents
            if parent not in planned_sources
        ]
    if not entries:
        return
    # A use ``u`` becomes ``2u + 1`` and a widened bound ``b`` becomes ``2b``;
    # an unwidened bound follows the doubled uses, so take the widening
    # before doubling and rebuild the lifetime from the doubled uses.
    widenings: dict[str, tuple[Optional[int], Optional[int]]] = {}
    for buffer in buffers:
        start, end = widening(buffer)
        start = None if start is None else 2 * start
        end = None if end is None else 2 * end
        widenings[buffer.name] = (start, end)
        buffer.uses = [2 * use + 1 for use in buffer.uses]
        buffer.lifetime = with_widening(buffer.uses, start, end)

    # Adjacent half-ticks rely on DSCs within a bundle executing serially;
    # otherwise the allocator's lifetime reuse is unsound beyond relayout too.
    entries_by_source: dict[
        str, list[tuple[LifetimeBoundBuffer, LXRelayoutPlan, list[int]]]
    ] = defaultdict(list)
    for entry in entries:
        entries_by_source[entry[0].name].append(entry)

    for source_entries in entries_by_source.values():
        source = source_entries[0][0]
        original_start, original_end = widenings[source.name]
        transfer_ticks = []
        for _, plan, original_ticks in source_entries:
            consumer_ticks = [2 * tick + 1 for tick in original_ticks]
            transfer_tick = consumer_ticks[0] - 1
            transfer_ticks.append(transfer_tick)
            source.uses = sorted(
                {use for use in source.uses if use not in consumer_ticks}
                | {transfer_tick}
            )
            nominal_destination_end = consumer_ticks[-1] + 1
            destination_end = (
                original_end
                if original_end is not None and original_end > nominal_destination_end
                else None
            )
            destination = LifetimeBoundBuffer(
                plan.destination_name,
                round_up_to_alignment(
                    plan.destination_footprint_bytes or source.size,
                    SPYRE_LX_ALLOCATION_GRANULARITY_BYTES,
                ),
                [transfer_tick, *consumer_ticks],
                lifetime=with_widening(
                    [transfer_tick, *consumer_ticks],
                    original_start,
                    destination_end,
                ),
                lx_view=plan.destination_view,
            )
            buffers.insert(buffers.index(source), destination)
            source.paired_with.append(destination)

        # Once relayout owns every later read, the extended lifetime moves
        # from the source to its destinations. A same-view reader after the
        # last transfer still needs the original source through the loop.
        remaining_reads = source.uses[0 if source.first_use_is_read else 1 :]
        if not any(use > max(transfer_ticks) for use in remaining_reads):
            source.lifetime = None
        else:
            # The uses changed (consumer reads moved to the destinations, a
            # transfer read added), so rebuild the lifetime from them.
            source.lifetime = with_widening(source.uses, original_start, original_end)


def with_widening(
    uses: Sequence[int], start: Optional[int], end: Optional[int]
) -> tuple[int, int]:
    """The lifetime ``(start, exclusive end)`` of a buffer with ``uses``, widened
    to ``start`` and ``end`` where they lie outside the uses' span; ``None`` is
    no widening.  ``uses`` must be non-empty: a buffer without uses has no span
    to widen.  The inverse of :func:`widening`."""
    assert uses, "a lifetime needs at least one use"
    lo, hi = uses[0], uses[-1] + 1
    return (
        lo if start is None else min(lo, start),
        hi if end is None else max(hi, end),
    )


def widening(buffer: LifetimeBoundBuffer) -> tuple[Optional[int], Optional[int]]:
    """How far ``buffer.lifetime`` reaches past its uses: the start when it is
    below ``uses[0]`` and the end when it is above ``uses[-1] + 1``, each
    ``None`` otherwise.  ``buffer.uses`` must be non-empty.  The inverse of
    :func:`with_widening`."""
    assert buffer.uses, f"buffer {buffer.name} has no uses to widen past"
    if buffer.lifetime is None:
        return None, None
    start, end = buffer.lifetime
    return (
        start if start < buffer.uses[0] else None,
        end if end > buffer.uses[-1] + 1 else None,
    )


def _renumbered(
    pairs: Collection[tuple[int, int]],
    parent_indices: Sequence[int],
    consumer_indices: Sequence[int],
) -> Pairs:
    """``pairs`` over the full menus, kept where both divisions are among the ones
    the solve chooses from, renumbered to their positions there."""
    parents = {entry: position for position, entry in enumerate(parent_indices)}
    consumers = {entry: position for position, entry in enumerate(consumer_indices)}
    return [
        (parents[parent], consumers[consumer])
        for parent, consumer in pairs
        if parent in parents and consumer in consumers
    ]


def producer_division_pairs(
    graph: SpyreOptimizationGraph,
    consumer: str,
    parent_names: Sequence[str],
    indices: Mapping[str, Sequence[int]],
    residency_by_buf: Mapping[str, str | None],
) -> dict[str, Pairs]:
    """The division pairs of ``consumer`` with each producer it reads that may reside
    in LX, in the order of ``parent_names``. ``indices`` gives, for each op, the entry
    of its full menu that each division the solve chooses from came from."""
    table = solve_facts(graph).pairs.producers.get(consumer, {})
    return {
        parent: _renumbered(table[parent], indices[parent], indices[consumer])
        for parent in parent_names
        if parent in table and residency_by_buf.get(parent, "not in graph") is None
    }


def relayout_edge_over_kept_divisions(
    graph: SpyreOptimizationGraph,
    consumer: str,
    parent: str,
    indices: Mapping[str, Sequence[int]],
) -> RelayoutEdge | None:
    """The relayout options of ``consumer``'s read of ``parent``, kept where both
    divisions are among the ones the solve chooses from and renumbered to their
    positions there, in the order of ``(producer, consumer)`` division; ``None``
    where none is left. ``indices`` is as for :func:`producer_division_pairs`."""
    edge = solve_facts(graph).relayouts.get(consumer, {}).get(parent)
    if edge is None:
        return None
    parent_positions = {entry: at for at, entry in enumerate(indices[parent])}
    consumer_positions = {entry: at for at, entry in enumerate(indices[consumer])}
    options = sorted(
        (
            replace(
                option,
                source_division=parent_positions[option.source_division],
                consumer_division=consumer_positions[option.consumer_division],
            )
            for option in edge.options
            if option.source_division in parent_positions
            and option.consumer_division in consumer_positions
        ),
        key=lambda option: (option.source_division, option.consumer_division),
    )
    if not options:
        return None
    costs = edge.consumer_costs
    return replace(
        edge,
        options=tuple(options),
        consumer_costs=None
        if costs is None
        else {
            consumer_positions[entry]: cost
            for entry, cost in costs.items()
            if entry in consumer_positions
        },
    )


@dataclass
class CarryOwnership:
    """The loop-carry storages whose ownership the solve ties to their writers.

    ``writer_pairs`` maps each writer of a kept storage to the storage and the pairs
    of its divisions with the storage's. ``writers`` lists the writers of a storage
    besides its update.
    """

    writer_pairs: dict[str, tuple[str, Pairs]] = field(default_factory=dict)
    writers: dict[str, list[str]] = field(default_factory=dict)


def carry_ownership(
    graph: SpyreOptimizationGraph,
    indices: Mapping[str, Sequence[int]],
    residency_by_buf: dict[str, str | None],
) -> CarryOwnership:
    """Tie each resident-eligible loop-carry storage to its update and its other
    writers, e.g. the copy-back of an all_reduce_ into the loop result.

    A storage whose update or a writer has no ownership edge stays in HBM, which this
    records in ``residency_by_buf``, and loses every edge on it.
    """
    carry = CarryOwnership()
    writes = solve_facts(graph).pairs.carry_writes
    for name, write in writes.items():
        if not write.tagged_update:
            continue
        if write.pairs is None:
            if residency_by_buf.get(write.storage_name) is None:
                residency_by_buf[write.storage_name] = (
                    "loop carry update ownership unavailable"
                )
        elif residency_by_buf.get(write.storage_name) is None:
            carry.writer_pairs[name] = (
                write.storage_name,
                _renumbered(write.pairs, indices[write.storage_name], indices[name]),
            )
    for name, write in writes.items():
        if (
            not write.mutates_storage
            or name in carry.writer_pairs
            or residency_by_buf.get(write.storage_name) is not None
        ):
            continue
        if write.pairs is not None:
            carry.writer_pairs[name] = (
                write.storage_name,
                _renumbered(write.pairs, indices[write.storage_name], indices[name]),
            )
            carry.writers.setdefault(write.storage_name, []).append(name)
            continue
        logger.warning(
            "loop carry %s stays in HBM: its writer %s has no ownership edge",
            write.storage_name,
            name,
        )
        # Warned here, so the spilled-carry warning must not warn again.
        carry.writers.pop(write.storage_name, None)
        residency_by_buf[write.storage_name] = "loop carry writer ownership unavailable"
        carry.writer_pairs = {
            writer: owned
            for writer, owned in carry.writer_pairs.items()
            if owned[0] != write.storage_name
        }
    return carry


def carry_read_pairs(
    graph: SpyreOptimizationGraph,
    carry: CarryOwnership,
    consumer: str,
    indices: Mapping[str, Sequence[int]],
) -> dict[str, Pairs]:
    """The pairs of ``consumer`` with each kept carry storage it reads through a
    writer, in the order of its reads."""
    kept = {storage for storage, _ in carry.writer_pairs.values()}
    return {
        storage: _renumbered(pairs, indices[storage], indices[consumer])
        for storage, pairs in solve_facts(graph)
        .pairs.carry_reads.get(consumer, {})
        .items()
        if storage in kept
    }


def input_clone_divisions(
    graph: SpyreOptimizationGraph, input_name: str, indices: Mapping[str, Sequence[int]]
) -> tuple[list[CoreDivisionAndTiling], dict[str, Pairs]]:
    """The divisions of a graph input's clone, one per distinct slicing its
    consumers read it by, and each consumer's pairs with them. Empty where no
    consumer division can read a clone."""
    divisions: list[CoreDivisionAndTiling] = []
    clone_of_partition: dict[int, int] = {}
    matches: dict[str, Pairs] = {}
    for read in solve_facts(graph).pairs.clone_reads.get(input_name, ()):
        pairs: Pairs = []
        for position, entry_index in enumerate(indices[read.consumer]):
            entry = read.entries[entry_index] if read.entries else None
            if entry is None:
                continue
            if entry.partition not in clone_of_partition:
                clone_of_partition[entry.partition] = len(divisions)
                # A clone op cannot have a reduction split.
                divisions.append(
                    CoreDivisionAndTiling(
                        splits=dict(entry.splits), reduction_syms=frozenset()
                    )
                )
            pairs.append((clone_of_partition[entry.partition], position))
        matches[read.consumer] = pairs
    return divisions, matches


def tile_reads(
    graph: GraphLowering, op: ComputedBuffer, op_by_name: dict[str, Operation]
) -> dict[str, "TileReads"]:
    """``CoreDivisionBuffer.tile_reads`` for ``op``: one per computed
    buffer it reads."""
    # Local import: ``coarse_tiling`` imports this module.
    from torch_spyre._inductor.scratchpad.coarse_tiling import TileReads

    return {
        name: TileReads(graph, producer, op)
        for name in sorted({read.name for read in op.get_read_writes().reads})
        if isinstance(producer := op_by_name.get(name), ComputedBuffer)
    }


def relayout_copy_buffers(
    buffers: Sequence[CoreDivisionBuffer],
    capacity: int | None = None,
) -> list[RelayoutCopyBuffer]:
    """One :class:`RelayoutCopyBuffer` per relayout group enumerated across
    ``buffers``: the destination the solver places, live from the group's
    first consumer to its last, carrying every priced candidate that lands
    on it. A group whose source is not among the buffers has nothing to
    shuffle from and gets no copy; the solver then ignores its candidates.

    ``capacity`` is the planner's per-core LX budget. A group whose
    destination span alone exceeds it can never be resident, so building a
    copy for it only adds a buffer the solver must place and prove out; such
    groups get no copy either (the residency gate ignores candidates whose
    group has none). On the 304-op decode attention graph these copies are a
    measurable share of a model whose presolve alone outlived the time limit.
    """
    by_name = {b.name: b for b in buffers}
    groups: dict[tuple[str, int], list[RelayoutCandidate]] = {}
    for consumer in buffers:
        for candidates in consumer.cd_parent_relayouts.values():
            for candidate in candidates:
                groups.setdefault(candidate.group_key, []).append(candidate)
    ticks = {b.name: b.start_time for b in buffers}
    copies: list[RelayoutCopyBuffer] = []
    oversized = 0
    for (parent, group), candidates in sorted(groups.items()):
        source = by_name.get(parent)
        if source is None:
            logger.debug(
                "[lx solver relayout] %s/g%d: source is not in the solve; "
                "no copy built",
                parent,
                group,
            )
            continue
        copy = build_relayout_copy(source, group, candidates, ticks)
        if capacity is not None and copy.per_core_footprint > capacity:
            oversized += 1
            continue
        copies.append(copy)
    if oversized:
        logger.debug(
            "[lx solver relayout] %d relayout group(s) skipped: destination "
            "span exceeds the %d-byte LX budget",
            oversized,
            capacity,
        )
    return copies


def cap_relayout_groups(
    parent: str,
    consumer: str,
    candidates: list[RelayoutCandidate],
    consumer_divs: list[CoreDivisionAndTiling],
    consumer_costs: dict[int, float] | None = None,
    pinned_consumer_divisions: frozenset[int] = frozenset(),
) -> list[RelayoutCandidate]:
    """Keep the candidates of the ``config.lx_solver_relayout_groups_per_edge``
    cheapest destination views of one (source, consumer) edge, retaining
    coverage of a fully replicated operand when one is available.

    Each distinct consumer read partition is its own
    relayout group, and every group becomes a copy buffer the solver must
    place, though the consumer will read through at most one of them. A
    group is ranked by copy plus consumer execution cost, not copy cost
    alone: a cheap copy can feed an expensive matmul division. This is a
    shortlist estimate, not the whole-graph objective. A full replica
    serves consumer divisions that do not split this operand at all.
    Partial views can crowd it out under this isolated-op estimate even
    when the whole graph chooses such a division to preserve its other
    LX handoffs. Reserve one of the existing slots for the cheapest full
    replica if a slot remains after sibling-pinned groups; never add an
    unpriced pair or increase the cap for a replica. Ties favor more
    consumer cores, the solver's existing preference. Dropping a group only
    removes an option:
    a consumer division without a copy is treated exactly like an unpriced
    pair (match for free or spill), and every fired relayout is still
    certified at materialization.

    ``pinned_consumer_divisions`` (divisions another parent already
    matches for free, per ``producer_division_pairs``) are kept regardless of
    cost rank: cost alone can't see that reaching one of them lets every
    parent land on the same division, so the cap must not drop it.
    """
    cap = config.lx_solver_relayout_groups_per_edge
    if cap <= 0 or not candidates:
        return candidates
    by_group: dict[int, list[RelayoutCandidate]] = {}
    for candidate in candidates:
        by_group.setdefault(candidate.group, []).append(candidate)
    if len(by_group) <= cap:
        return candidates

    pinned_groups = {
        group
        for group, members in by_group.items()
        if any(c.consumer_division in pinned_consumer_divisions for c in members)
    }

    def rank(item: tuple[int, list[RelayoutCandidate]]) -> tuple:
        group, members = item
        best = min(
            c.cost_ns
            + (
                consumer_costs[c.consumer_division]
                if consumer_costs is not None
                else 0.0
            )
            for c in members
        )
        cores = max(consumer_divs[c.consumer_division].cores_used for c in members)
        return (best, -cores, group)

    ranked = sorted(by_group.items(), key=rank)
    remaining = max(cap - len(pinned_groups), 0)
    unpinned = [group for group, _ in ranked if group not in pinned_groups]
    cost_kept = set(unpinned[:remaining])
    kept = pinned_groups | cost_kept
    full_replica = next(
        (
            group
            for group, members in ranked
            if members[0].destination_view.split_product == 1
            and members[0].destination_num_cores > 1
        ),
        None,
    )
    if (
        config.lx_extended_ownership
        and full_replica is not None
        and full_replica not in kept
        and cost_kept
    ):
        kept.remove(unpinned[remaining - 1])
        kept.add(full_replica)
    logger.debug(
        "[lx solver relayout] %s -> %s: keeping %d of %d destination views"
        " (%d pinned by a sibling parent match)",
        parent,
        consumer,
        len(kept),
        len(by_group),
        len(pinned_groups),
    )
    return [c for c in candidates if c.group in kept]


def _sibling_pinned_divisions(
    parent: str,
    parent_coarse_tiled: bool,
    cd_parent_matches: Optional[dict[str, list[tuple[int, int]]]],
) -> frozenset[int]:
    """Consumer divisions another parent already matches for free, which
    ``cap_relayout_groups`` keeps past the cap.

    Only for a coarse-tiled parent, the edges solver_relayout_edge_context's
    same-tile-group exception admits. Elsewhere a sibling usually matches most
    consumer divisions, and pinning them all would leave the edge uncapped.
    """
    if not parent_coarse_tiled:
        return frozenset()
    return frozenset(
        j
        for other_parent, pairs in (cd_parent_matches or {}).items()
        if other_parent != parent
        for _, j in pairs
    )


def cd_parent_relayout_candidates(
    optimization_graph: SpyreOptimizationGraph,
    consumer: str,
    consumer_divs: list[CoreDivisionAndTiling],
    parent_names: list[str],
    indices: Mapping[str, Sequence[int]],
    residency_by_buf: dict[str, Optional[str]],
    cd_parent_matches: Optional[dict[str, list[tuple[int, int]]]] = None,
    *,
    carry_writers: Mapping[str, Sequence[str]],
    view_groups: dict[str, dict[object, int]],
) -> dict[str, list[RelayoutCandidate]]:
    """Priced relayout candidates for each divided producer this op reads.

    Sibling of :func:`producer_division_pairs`: where that records the
    division pairs whose per-core views are EQUAL (residency is free), this
    one records the pairs whose views DIFFER but are relayout-compatible -
    the producer could stay LX-resident by paying a shuffle - as
    :class:`RelayoutCandidate` records priced by the fitted relayout law.
    The graph holds the options (``read_relayout_edges``); this keeps those
    of the divisions the solve chooses from, from the producers that may
    reside in LX. A carry that another op writes after the loop is no
    source. ``carry_writers`` is what ``carry_ownership`` found; it is a
    required argument, so the writers are recorded before any candidate is
    built. ``indices`` gives, for each op, the entry of its full menu that
    each division the solve chooses from came from.

    ``cd_parent_matches`` (the caller's own ``producer_division_pairs`` result)
    gives a coarse-tiled parent's cap-and-rank step the other parents'
    already-free divisions, so it won't drop the one group that would let
    this parent join them.

    ``view_groups`` is the plan's interning table of destination views,
    per parent, shared by every consumer's call in one plan so that two
    consumers reading the same view of a parent share one group. The caller
    owns it; it is a required argument so a call cannot silently start a
    fresh table and split a group.
    """
    relayouts: dict[str, list[RelayoutCandidate]] = {}
    for parent in parent_names:
        # The source must be residency-eligible: a relayout keeps it in LX.
        if residency_by_buf.get(parent, "not in graph") is not None:
            continue
        # One copy serves every reader of its view. A carry that another op
        # writes after the loop (the copy-back of an in-place collective)
        # has readers before and after that write, so it is no source.
        if parent in carry_writers:
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "relayout source %s declined for %s: written after its loop by %s",
                    parent,
                    consumer,
                    ", ".join(carry_writers[parent]),
                )
            continue
        edge = relayout_edge_over_kept_divisions(
            optimization_graph, consumer, parent, indices
        )
        if edge is None:
            continue
        # Destination views are interned per parent across every consumer
        # of this solve: two consumers whose candidates land on the same
        # physical view of the same parent share one group, hence one
        # shuffle (interned by ownership, so spelling cannot split a group).
        parent_groups = view_groups.setdefault(parent, {})
        candidates = [
            RelayoutCandidate(
                parent=parent,
                consumer=consumer,
                source_division=option.source_division,
                consumer_division=option.consumer_division,
                group=intern_view_group(parent_groups, option.destination_view),
                source_view=option.source_view,
                destination_view=option.destination_view,
                cost_ns=option.cost_ns,
                source_footprint_bytes=option.source_footprint_bytes,
                destination_footprint_bytes=option.destination_footprint_bytes,
                reduction=option.reduction,
            )
            for option in edge.options
        ]
        sibling_pinned = _sibling_pinned_divisions(
            parent, edge.parent_coarse_tiled, cd_parent_matches
        )
        candidates = cap_relayout_groups(
            parent,
            consumer,
            candidates,
            consumer_divs,
            edge.consumer_costs,
            sibling_pinned,
        )
        if candidates:
            relayouts[parent] = candidates
            logger.debug(
                "[lx solver relayout] %s -> %s: %d priced candidate pair(s), "
                "cheapest %.1f ns",
                parent,
                consumer,
                len(candidates),
                min(c.cost_ns for c in candidates),
            )
    return relayouts
