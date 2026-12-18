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

"""User directives on values: ``spyre_directive`` (RFC 6012).

A directive constrains the buffer that holds one value: where it lives (``lx``)
and how the op that writes it is divided across cores (``work_div``). Every
directive is mandatory: the compile meets it or raises ``Unsupported``.

The directive travels through tracing in three steps:

1. ``spyre_directive`` calls the marker op ``spyre::directive`` under
   ``torch.compile`` on a Spyre tensor, and returns its argument otherwise.
2. :func:`fold_spyre_directives` (pre-grad) moves each directive onto the
   node that produced the value, as ``meta["custom"]["spyre_directive"]``.
   AOT tracing copies ``custom`` meta onto every ATen node the producer
   becomes. The marker stays, with its arguments, so the FX graph cache,
   which keys a graph by its code, tells apart graphs that differ only in
   their directives.
3. :func:`place_spyre_directives` (post-grad) erases the markers and keeps
   each directive on the one ATen node that writes the value, so
   :func:`check_spyre_directives` can verify every directive after the last
   pass that changes LX allocations.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any, Optional

import regex as re
import torch

from . import config
from .constants import DEVICE_NAME
from .errors import Unsupported
from .logging_utils import get_inductor_logger

if TYPE_CHECKING:
    from torch._inductor.graph import GraphLowering
    from torch._inductor.ir import Operation

logger = get_inductor_logger("directives")

# The custom-meta key a directive rides on, and the key that tags its operands.
DIRECTIVE_KEY = "spyre_directive"
OPERAND_KEY = "spyre_directive_operands"

# One (axis, split) pair per entry, counted in the operand's own dimensions.
AxisSplits = tuple[tuple[int, int], ...]


@dataclasses.dataclass(frozen=True)
class WorkDivEntry:
    """Split ``axis`` of one operand ``split`` ways.

    ``operand`` names the operand. Before placement it is a tag (``<id>.<k>``),
    also stored on the operand's node under :data:`OPERAND_KEY`, or
    ``input:<position>`` for a graph input. Placement turns the latter into
    ``input=<name>``, the graph input's buffer name.
    """

    operand: str
    axis: int
    split: int


@dataclasses.dataclass(frozen=True)
class Directive:
    """One directive: its id, the user's source line and its keys."""

    ident: str
    source: str
    lx: Optional[bool] = None
    work_div: tuple[WorkDivEntry, ...] = ()
    # Set by place_spyre_directives on the one node that writes the value.
    placed: bool = False


def _pairs(key: torch.Tensor, value: Any) -> AxisSplits:
    """``value`` as a tuple of ``(axis, split)`` pairs; one bare pair is allowed."""

    def is_int(v: Any) -> bool:
        return isinstance(v, int) and not isinstance(v, bool)

    if isinstance(value, tuple) and len(value) == 2 and all(map(is_int, value)):
        value = (value,)
    try:
        pairs = tuple(tuple(pair) for pair in value)
    except TypeError:
        raise TypeError(
            f"spyre_directive() work_div values are (axis, split) pairs, got {value!r}"
        ) from None
    for pair in pairs:
        if len(pair) != 2 or not all(map(is_int, pair)):
            raise TypeError(
                "spyre_directive() work_div values are (axis, split) pairs of "
                f"ints, got {pair!r}"
            )
        axis, split = pair
        if not -key.dim() <= axis < key.dim():
            raise ValueError(
                f"spyre_directive() work_div axis {axis} is out of range for a "
                f"tensor with {key.dim()} dimensions"
            )
        if split < 1:
            raise ValueError(
                f"spyre_directive() work_div split {split} for axis {axis} must "
                "be positive"
            )
    return tuple((axis % key.dim(), split) for axis, split in pairs)


def spyre_directive(
    t: torch.Tensor,
    *,
    lx: Optional[bool] = None,
    work_div: Optional[Mapping[torch.Tensor, Any]] = None,
) -> torch.Tensor:
    """Return ``t``. Under ``torch.compile`` on Spyre, constrain the buffer that
    holds ``t``: its residency (``lx``) and its producer's core division
    (``work_div``). At least one key must be given.

    Args:
        t: The value whose buffer the directive names.
        lx: ``True``: the buffer is in LX for its whole lifetime. ``False``: it
            stays in HBM. ``None``: the planner decides.
        work_div: ``{operand: ((axis, split), ...)}``: split each listed axis
            of a tensor the producing op reads. One pair may be written without
            the outer tuple.

    The entries are checked here, so a malformed directive fails in eager mode
    too. Every directive is mandatory: the compile meets it or raises
    ``Unsupported``.
    """
    if lx is not None and not isinstance(lx, bool):
        raise TypeError(f"spyre_directive() lx must be a bool or None, got {lx!r}")
    if lx is None and not work_div:
        raise ValueError("spyre_directive() needs lx= or work_div=")
    operands: list[torch.Tensor] = []
    axes: list[int] = []
    splits: list[int] = []
    if work_div is not None and not isinstance(work_div, Mapping):
        raise TypeError(
            "spyre_directive() work_div keys are the operand tensors: give a "
            f"mapping, got {type(work_div).__name__}"
        )
    for key, value in (work_div or {}).items():
        if not isinstance(key, torch.Tensor):
            raise TypeError(
                "spyre_directive() work_div keys are the operand tensors, got "
                f"{type(key).__name__}"
            )
        for axis, split in _pairs(key, value):
            operands.append(key)
            axes.append(axis)
            splits.append(split)
    if not torch.compiler.is_compiling() or t.device.type != DEVICE_NAME:
        return t
    return torch.ops.spyre.directive(t, lx, operands, axes, splits)


# ---------------------------------------------------------------------------
# Custom meta: copy on write, since tracing shares one dict between nodes.
# ---------------------------------------------------------------------------


def _custom(node: torch.fx.Node) -> dict[str, Any]:
    return node.meta.get("custom") or {}


def _set_custom(node: torch.fx.Node, key: str, value: Any) -> None:
    custom = dict(_custom(node))
    if value is None:
        custom.pop(key, None)
    else:
        custom[key] = value
    node.meta["custom"] = custom


def node_directive(node: torch.fx.Node) -> Optional[Directive]:
    value = _custom(node).get(DIRECTIVE_KEY)
    return value if isinstance(value, Directive) else None


def op_directive(op: Operation) -> Optional[Directive]:
    """The directive on ``op``'s buffer, read off its FX origins."""
    origin = getattr(op, "origin_node", None) or getattr(
        getattr(op, "data", None), "origin_node", None
    )
    if isinstance(origin, torch.fx.Node) and node_directive(origin) is not None:
        return node_directive(origin)
    for fx_node in sorted(getattr(op, "origins", ()), key=lambda n: n.name):
        directive = node_directive(fx_node)
        if directive is not None:
            return directive
    return None


def op_lx_directive(op: Operation) -> Optional[Directive]:
    """The directive on ``op``'s buffer, when it names a residency."""
    directive = op_directive(op)
    return directive if directive is not None and directive.lx is not None else None


def lx_directed_buffers(graph: GraphLowering) -> dict[str, Directive]:
    """Each buffer's name to its directive, for the graph inputs and ops whose
    directive names a residency (``lx=True`` or ``lx=False``), inputs first."""
    from .loop_node import all_ops

    directed = {}
    for name, given in graph_input_directives(graph).items():
        if given.lx is not None:
            directed[name] = given
    for op in all_ops(graph.operations):
        directive = op_lx_directive(op)
        if directive is not None:
            directed[op.get_name()] = directive
    return directed


def graph_input_directives(graph: GraphLowering) -> dict[str, Directive]:
    """Each graph input's name to the directive on it."""
    module = getattr(graph, "module", None)
    if module is None:
        return {}
    names = set(graph.graph_input_names)
    return {
        str(node.target): directive
        for node in module.graph.nodes  # type: ignore[union-attr]
        if node.op == "placeholder"
        and str(node.target) in names
        and (directive := node_directive(node)) is not None
    }


def lx_false_reason(directive: Directive) -> str:
    """The residency reason of a buffer a directive keeps in HBM."""
    return f"user directive at {directive.source}: lx=False"


def op_operand_tags(op: Operation) -> frozenset[str]:
    """The work_div operand tags on ``op``'s buffer."""
    tags: set[str] = set()
    for fx_node in getattr(op, "origins", ()):
        tags.update(_custom(fx_node).get(OPERAND_KEY) or ())
    return frozenset(tags)


# ---------------------------------------------------------------------------
# Pre-grad: fold each marker into the value's producer.
# ---------------------------------------------------------------------------

_FRAME_RE = re.compile(r'File "([^"]+)", line (\d+)')


def _source(node: torch.fx.Node) -> str:
    """The user's ``file:line`` of the ``spyre_directive`` call."""
    frames = _FRAME_RE.findall(node.stack_trace or "")
    user = [(f, line) for f, line in frames if not f.endswith("directives.py")]
    if not user:
        return f"<unknown source> ({node.name})"
    file, line = user[-1]
    return f"{file}:{line}"


def _is_marker(node: torch.fx.Node) -> bool:
    marker = getattr(torch.ops.spyre, "directive", None)
    return (
        marker is not None
        and node.op == "call_function"
        and node.target in (marker, marker.default)
    )


def _marker_args(node: torch.fx.Node) -> tuple[Any, ...]:
    names = ("x", "lx", "operands", "axes", "splits")
    args = list(node.args)
    for name in names[len(args) :]:
        args.append(node.kwargs[name])
    return tuple(args)


def _is_view_value(node: torch.fx.Node) -> bool:
    value = node.meta.get("example_value", node.meta.get("val"))
    return isinstance(value, torch.Tensor) and value._is_view()


def _merge(old: Directive, new: Directive) -> Directive:
    """Two directives on one buffer: they must agree on every key both set."""
    if old.lx is not None and new.lx is not None and old.lx != new.lx:
        raise Unsupported(
            f"spyre_directive at {new.source}: lx={new.lx} conflicts with "
            f"lx={old.lx} at {old.source} on the same buffer"
        )
    return dataclasses.replace(
        old,
        lx=old.lx if old.lx is not None else new.lx,
        work_div=old.work_div + new.work_div,
        source=old.source
        if old.source == new.source
        else f"{old.source}, {new.source}",
    )


def _drop_opted_out(directive: Directive) -> Optional[Directive]:
    if config.ignore_lx_directives:
        directive = dataclasses.replace(directive, lx=None)
    if config.ignore_work_division_hints:
        directive = dataclasses.replace(directive, work_div=())
    if directive.lx is None and not directive.work_div:
        return None
    return directive


def fold_spyre_directives(graph: torch.fx.Graph) -> None:
    """Fold each ``spyre::directive`` marker into the node it names.

    The marker itself stays in the graph until ``place_spyre_directives``: the
    FX graph cache keys a graph by its code, not its node meta, so its arguments
    are what keep two graphs that differ only in their directives from sharing a
    compiled kernel.

    Raises ``Unsupported`` for a directive on a view, or with a work_div key
    the producing op does not read.
    """
    placeholders = [n for n in graph.nodes if n.op == "placeholder"]
    position = {n: i for i, n in enumerate(placeholders)}
    for node in list(graph.nodes):
        if not _is_marker(node):
            continue
        x, lx, operands, axes, splits = _marker_args(node)
        while _is_marker(x):
            # A marker folded already names the value it was put on.
            x = _marker_args(x)[0]
        source = _source(node)
        if x.op == "placeholder":
            if operands and not config.ignore_work_division_hints:
                # TODO: a work_div on a graph input would name the copy that
                # divides it; only lx is supported there.
                raise Unsupported(
                    f"spyre_directive at {source}: {x.name} is a graph input, "
                    "which no op writes: work_div is not supported on it. Put "
                    "the directive on a value computed from it"
                )
            # The AOT trace does not carry meta onto a placeholder, so the
            # directive rides on the marker; place_spyre_directives moves it.
            directive = _drop_opted_out(Directive(node.name, source, lx))
            if directive is not None:
                old = node_directive(node)
                _set_custom(
                    node,
                    DIRECTIVE_KEY,
                    directive if old is None else _merge(old, directive),
                )
            continue
        if _is_view_value(x):
            raise Unsupported(
                f"spyre_directive at {source}: {x.name} is a view, which Inductor "
                "never realizes as its own buffer. Wrap the value the view is "
                "taken of instead, e.g. spyre_directive(a @ b, lx=True).T"
            )
        entries = []
        for k, (operand, axis, split) in enumerate(zip(operands, axes, splits)):
            if operand not in x.all_input_nodes:
                raise Unsupported(
                    f"spyre_directive at {source}: work_div key {operand.name} is "
                    f"not read by the producing op {x.name}. Key the tensor the "
                    "op reads (bind a converted tensor to a name first)"
                )
            if operand.op == "placeholder":
                entries.append(WorkDivEntry(f"input:{position[operand]}", axis, split))
                continue
            if operand.op != "call_function" and operand.op != "call_method":
                raise Unsupported(
                    f"spyre_directive at {source}: work_div key {operand.name} "
                    "must be a graph input or a computed tensor"
                )
            if _is_view_value(operand):
                raise Unsupported(
                    f"spyre_directive at {source}: work_div key {operand.name} is "
                    "a view. Key the tensor it is taken of, with its own axes"
                )
            tag = f"{node.name}.{k}"
            tags = tuple(_custom(operand).get(OPERAND_KEY) or ()) + (tag,)
            _set_custom(operand, OPERAND_KEY, tags)
            entries.append(WorkDivEntry(tag, axis, split))
        directive = _drop_opted_out(Directive(node.name, source, lx, tuple(entries)))
        if directive is not None:
            old = node_directive(x)
            _set_custom(
                x, DIRECTIVE_KEY, directive if old is None else _merge(old, directive)
            )


# ---------------------------------------------------------------------------
# Post-grad: keep each directive on the one node that writes the value.
# ---------------------------------------------------------------------------


def _is_view_node(node: torch.fx.Node) -> bool:
    target = node.target
    return isinstance(target, torch._ops.OpOverload) and (
        target.is_view or target is torch.ops.aten._unsafe_view.default
    )


def _writer(group: list[torch.fx.Node], what: str, source: str) -> torch.fx.Node:
    """The node of ``group`` (the ATen nodes one traced node became) that writes
    the value: the one read outside the group, through any trailing views."""
    members = set(group)
    finals = [n for n in group if not n.users or any(u not in members for u in n.users)]
    if len(finals) != 1:
        raise Unsupported(
            f"spyre_directive at {source}: cannot tell which op writes the "
            f"{what} ({', '.join(n.name for n in finals) or 'none'})"
        )
    node = finals[0]
    while _is_view_node(node):
        source_node = node.args[0]
        if not isinstance(source_node, torch.fx.Node) or source_node not in members:
            raise Unsupported(
                f"spyre_directive at {source}: the {what} is a view of "
                f"{getattr(source_node, 'name', source_node)}, not a buffer"
            )
        node = source_node
    return node


def _subgraph_directives(gm: torch.fx.GraphModule) -> Iterable[Directive]:
    for node in gm.graph.nodes:
        if node.op != "get_attr":
            continue
        sub = getattr(gm, str(node.target), None)
        if isinstance(sub, torch.fx.GraphModule):
            for inner in sub.graph.nodes:
                directive = node_directive(inner)
                if directive is not None:
                    yield directive
            yield from _subgraph_directives(sub)


def place_spyre_directives(graph: torch.fx.Graph) -> None:
    """Keep each directive on the one node that writes its value.

    Runs on the post-grad graph, before ``collect_spyre_hints`` snapshots the
    custom meta. Idempotent: Inductor calls the pre-pass hook more than once.
    """
    gm = graph.owning_module
    assert gm is not None
    for nested in _subgraph_directives(gm):
        raise Unsupported(
            f"spyre_directive at {nested.source}: a directive inside a "
            "for_each_tile body or another subgraph is not supported yet"
        )
    for node in list(graph.nodes):
        if _is_marker(node):
            # Folded already: it was kept only to key the graph cache. A marker
            # on a graph input hands its directive to the placeholder first.
            value = _marker_args(node)[0]
            directive = node_directive(node)
            if directive is not None:
                if value.op != "placeholder":
                    raise Unsupported(
                        f"spyre_directive at {directive.source}: cannot find the "
                        "graph input the directive names"
                    )
                held = node_directive(value)
                directive = dataclasses.replace(directive, placed=True)
                _set_custom(
                    value,
                    DIRECTIVE_KEY,
                    directive if held is None else _merge(held, directive),
                )
                logger.info(
                    "spyre_directive at %s: on graph input %s (lx=%s)",
                    directive.source,
                    value.name,
                    directive.lx,
                )
            node.replace_all_uses_with(value)
            graph.erase_node(node)
    input_names = [n.target for n in graph.nodes if n.op == "placeholder"]
    groups: dict[str, list[torch.fx.Node]] = {}
    operand_groups: dict[str, list[torch.fx.Node]] = {}
    for node in graph.nodes:
        directive = node_directive(node)
        if directive is not None:
            groups.setdefault(directive.ident, []).append(node)
        for tag in _custom(node).get(OPERAND_KEY) or ():
            operand_groups.setdefault(tag, []).append(node)
    for group in groups.values():
        directive = node_directive(group[0])
        assert directive is not None  # the group is keyed by it
        writer = _writer(group, "value", directive.source)
        if directive.placed:
            continue  # this pass already ran on the graph
        entries = []
        for entry in directive.work_div:
            if entry.operand.startswith("input:"):
                name = input_names[int(entry.operand.removeprefix("input:"))]
                entry = dataclasses.replace(entry, operand=f"input={name}")
            entries.append(entry)
        directive = dataclasses.replace(directive, work_div=tuple(entries), placed=True)
        for node in group:
            _set_custom(node, DIRECTIVE_KEY, directive if node is writer else None)
        logger.info(
            "spyre_directive at %s: on %s (lx=%s, work_div=%s)",
            directive.source,
            writer.name,
            directive.lx,
            [(e.operand, e.axis, e.split) for e in directive.work_div],
        )
    for tag, group in operand_groups.items():
        writer = _writer(group, f"work_div key {tag}", tag)
        for node in group:
            tags = tuple(t for t in _custom(node).get(OPERAND_KEY) or () if t != tag)
            if node is writer:
                tags += (tag,)
            _set_custom(node, OPERAND_KEY, tags or None)


# ---------------------------------------------------------------------------
# After the last pass that changes LX allocations: check every directive.
# ---------------------------------------------------------------------------


def graph_directives(graph: GraphLowering) -> dict[str, Directive]:
    """Every directive of the lowered FX graph, by id."""
    return {
        directive.ident: directive
        for node in graph.module.graph.nodes  # type: ignore[union-attr]
        if (directive := node_directive(node)) is not None
    }


def _check_work_div(
    graph: GraphLowering, op: Operation, directive: Directive, where: str
) -> None:
    """The committed division of ``op`` is the one the directive pins."""
    expected = getattr(graph, "_spyre_directive_splits", {}).get(directive.ident)
    if expected is None:
        raise Unsupported(
            f"{where}: work_div on {op.get_name()} was never applied (the "
            "work-division pass did not divide this op)"
        )
    ownership = getattr(op, "iteration_space_ownership", None)
    committed = ownership.work_slices if ownership is not None else {}
    unmet = {
        str(sym): (split, int(committed.get(sym, 1)))
        for sym, split in expected.items()
        if int(committed.get(sym, 1)) != split
    }
    if unmet:
        raise Unsupported(
            f"{where}: work_div on {op.get_name()} is not met; "
            + ", ".join(f"{s} wants {w}, is {h}" for s, (w, h) in unmet.items())
        )
    logger.info("%s: work_div on %s is met: %s", where, op.get_name(), expected)


def _why(graph: GraphLowering, name: str) -> str:
    """`` (reason)``: why the planner spilled ``name``, when it said."""
    reason = getattr(graph, "_spyre_spill_reasons", {}).get(name)
    return f" ({reason})" if reason else ""


def _check_input_lx(
    graph: GraphLowering, name: str, directive: Directive, where: str
) -> None:
    """A graph input is in LX when the plan copied it there (the copy the
    consumers read, ``graph._spyre_input_copies``); otherwise it is in HBM."""
    if directive.lx is None:
        return
    if directive.lx and not config.lx_planning:
        raise Unsupported(
            f"{where}: lx=True on graph input {name} needs LX planning (LX_PLANNING=1)"
        )
    from .scratchpad.lx_context_switching import _is_lx_resident

    copy = getattr(graph, "_spyre_input_copies", {}).get(name)
    resident = copy is not None and _is_lx_resident(graph, copy)
    if resident != directive.lx:
        raise Unsupported(
            f"{where}: lx={directive.lx} on graph input {name} is not met: the plan "
            f"kept it in {'LX' if resident else 'HBM'}{_why(graph, name)}"
        )
    logger.info("%s: lx=%s on graph input %s is met", where, directive.lx, name)


def check_spyre_directives(graph: GraphLowering) -> None:
    """Raise ``Unsupported`` for a directive the final plan does not meet."""
    expected = graph_directives(graph)
    if not expected:
        return
    from .loop_node import all_ops
    from .scratchpad.lx_context_switching import _is_lx_resident

    found: dict[str, Operation] = {}
    for op in all_ops(graph.operations):
        directive = op_directive(op)
        if directive is not None and directive.ident not in found:
            found[directive.ident] = op
    inputs = {d.ident: name for name, d in graph_input_directives(graph).items()}
    for ident, directive in expected.items():
        op = found.get(ident)
        where = f"spyre_directive at {directive.source}"
        if ident in inputs:
            _check_input_lx(graph, inputs[ident], directive, where)
            continue
        if op is None:
            raise Unsupported(
                f"{where}: no op writes the value any more (a pass replaced the "
                "op that carried the directive)"
            )
        name = op.get_name()
        if directive.work_div:
            _check_work_div(graph, op, directive, where)
        if directive.lx is None:
            continue
        if directive.lx and not config.lx_planning:
            raise Unsupported(
                f"{where}: lx=True on {name} needs LX planning (LX_PLANNING=1)"
            )
        resident = _is_lx_resident(graph, name)
        if resident != directive.lx:
            raise Unsupported(
                f"{where}: lx={directive.lx} on {name} is not met: the plan put "
                f"it in {'LX' if resident else 'HBM'}{_why(graph, name)}"
            )
        logger.info("%s: lx=%s on %s is met", where, directive.lx, name)
