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

"""The beam search's stick decisions, recorded as directives.

The beam search (``optimize_restickify``) chooses every op's layout, and
``finalize_layouts`` commits it and works out the restickifies the consumers need.
Each of those decisions is recorded once here, as a frozen record on the op that
writes the buffer, the way a ``spyre_directive`` is recorded on the FX node that
writes its value (``directives.py``). The optimization graph carries the records as
pins, and the plan check (``check_decisions``, which the tests run) fails the plan
when the lowering it plans no longer matches them. The solve chooses none of these decisions: each record is a constant
to it.

RFC 6012 gives users no directive on a layout or a restickify: those are hidden
tensors. These records are internal, and ``source`` names the pass that decided.
"""

import dataclasses
from typing import Optional

from torch._inductor.graph import GraphLowering
from torch._inductor.ir import Buffer, Operation

from .ir import FixedTiledLayout

BEAM_SEARCH = "beam search"

# The attributes the records live under, on the op (or graph input buffer) that
# writes the buffer and on the restickify op that serves the edge.
LAYOUT_DIRECTIVE_ATTR = "_layout_directive"
RESTICKIFY_DIRECTIVE_ATTR = "_restickify_directive"


@dataclasses.dataclass(frozen=True, eq=False)
class LayoutDirective:
    """The layout the beam kept for ``buffer``, as ``finalize_layouts`` commits it.

    Passes after it may pad the layout or reorder its non-stick dims; the stick is
    the beam's decision, and that is what the graph pins.
    """

    buffer: str
    layout: FixedTiledLayout
    source: str = BEAM_SEARCH


@dataclasses.dataclass(frozen=True, eq=False)
class RestickifyDirective:
    """A restickify the beam's layouts need: ``consumer`` reads ``arg`` in
    ``target`` instead of the layout ``arg`` has. ``occurrence`` tells apart reads
    of ``arg`` at the same index."""

    consumer: str
    arg: str
    occurrence: int
    target: FixedTiledLayout
    source: str = BEAM_SEARCH


def record_layout(buffer: Operation | Buffer, layout: FixedTiledLayout) -> None:
    """Record the committed ``layout`` of ``buffer`` as its layout directive."""
    setattr(buffer, LAYOUT_DIRECTIVE_ATTR, LayoutDirective(buffer.get_name(), layout))


def record_restickify(
    graph: GraphLowering, directive: RestickifyDirective
) -> RestickifyDirective:
    """Record ``directive`` with the graph, so the plan can check that a step serves
    it. The restickify op that serves it carries it too (``mark_restickify``)."""
    restickify_directives(graph).append(directive)
    return directive


def mark_restickify(op: Operation, directive: Optional[RestickifyDirective]) -> None:
    """Mark ``op`` as the restickify that serves ``directive``."""
    if directive is not None:
        setattr(op, RESTICKIFY_DIRECTIVE_ATTR, directive)


def layout_directive(buffer: object) -> Optional[LayoutDirective]:
    value = getattr(buffer, LAYOUT_DIRECTIVE_ATTR, None)
    return value if isinstance(value, LayoutDirective) else None


def restickify_directive(op: object) -> Optional[RestickifyDirective]:
    value = getattr(op, RESTICKIFY_DIRECTIVE_ATTR, None)
    return value if isinstance(value, RestickifyDirective) else None


def restickify_directives(graph: GraphLowering) -> list[RestickifyDirective]:
    """Every restickify directive ``finalize_layouts`` recorded for ``graph``."""
    if not hasattr(graph, "_restickify_directives"):
        graph._restickify_directives = []  # type: ignore[attr-defined]
    return graph._restickify_directives  # type: ignore[attr-defined]
