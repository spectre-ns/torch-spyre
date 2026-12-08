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

"""The relayout price, and what CP-SAT charges for it.

``RelayoutEdge.menu`` writes one read edge's copy cost as the fitted law over
the two ends' split symbols (``_relayout_menu``): per side and per division a
scaled rate, the rank of the side's governing key and an inverse core count,
each an implemented function the CP-SAT printer tabulates over that buffer's
divisions. These tests pin that price against the reference pair cost
(``solver_relayout_pair_cost``, times how often the source runs) on every
pair, including both governing sides and unequal core counts, and check that
the CP-SAT model charges it: held to one pair, an edge relayouts exactly when
its price is below the spill it avoids. Whether a plan implies a relayout is
checked on every solve in ``test_solver_relayout_decision``.
"""

import itertools
import math

import pytest
import sympy
from sympy import Mod, floor
from sympy.utilities.lambdify import implemented_function

pytest.importorskip("ortools")

from torch_spyre._inductor.cost_features import per_core_run
from torch_spyre._inductor.pass_utils import PerCoreView
from torch_spyre._inductor.scratchpad.ilp_solver_ortools import CpSatLayoutSolver
from torch_spyre._inductor.scratchpad.lx_relayout import (
    RelayoutCandidate,
    _relayout_menu,
    solver_relayout_pair_cost,
)
from torch_spyre._inductor.scratchpad.plan_solver import (
    CoreDivision,
    CoreDivisionBuffer,
)

_CORE = sympy.Symbol("core_id")
# Logical [4, 256, 512] fp16 lays out as device [32, 8, 8, 64]; the split keys
# stand for the iteration dims a division splits.
_DIMS = [32, 8, 8, 64]
_ELEMS = math.prod(_DIMS)
_DTYPE_BYTES = 2
_EXECUTIONS = 3  # the source runs three times, so every copy is charged thrice
_K0, _K2 = sympy.symbols("k0 k2", integer=True, positive=True)

# P's two divisions and their write views, on 8 cores.
_SOURCE = [
    (
        {_K0: 2, _K2: 4},
        PerCoreView(
            ((0, 2), (2, 4)), ((0, floor(_CORE / 4)), (2, Mod(_CORE, 4))), num_cores=8
        ),
    ),
    ({_K0: 8}, PerCoreView(((0, 8),), ((0, _CORE),), num_cores=8)),
]
# C's three divisions and their read views: two on 8 cores, one on 4.
_CONSUMER = [
    (
        {_K0: 4, _K2: 2},
        PerCoreView(
            ((0, 4), (2, 2)), ((0, floor(_CORE / 2)), (2, Mod(_CORE, 2))), num_cores=8
        ),
    ),
    ({_K2: 8}, PerCoreView(((2, 8),), ((2, _CORE),), num_cores=8)),
    ({_K2: 4}, PerCoreView(((2, 4),), ((2, _CORE),), num_cores=4)),
]


def _reference_ns(i, j):
    """The reference price of P's division ``i`` into C's division ``j``, or
    ``None`` where the law declines the pair."""
    (_, source), (_, destination) = _SOURCE[i], _CONSUMER[j]
    cost = solver_relayout_pair_cost(
        source,
        destination,
        source.num_cores,
        _DIMS,
        _ELEMS,
        _DTYPE_BYTES,
        destination_num_cores=destination.num_cores,
    )
    return None if cost is None else cost * _EXECUTIONS


_PAIRS = [
    pair
    for pair in itertools.product(range(len(_SOURCE)), range(len(_CONSUMER)))
    if _reference_ns(*pair) is not None
]


def _buffer(name, uses, divisions, **kwargs) -> CoreDivisionBuffer:
    return CoreDivisionBuffer(
        name,
        _ELEMS * _DTYPE_BYTES,
        uses,
        core_divisions=[CoreDivision(splits=dict(s)) for s, _ in divisions],
        **kwargs,
    )


def _ends(source=_SOURCE, consumer=_CONSUMER):
    return (
        _buffer("P", [0, 1], source),
        _buffer("C", [1, 2], consumer, parents=["P"], cd_parent_matches={"P": []}),
    )


class _Edge:
    """P -> C as the CP-SAT model asks it: the real menu (``_relayout_menu``)
    over the pairs the reference law prices, without a graph."""

    parent, consumer = "P", "C"
    device_dims, out_elems, dtype_bytes = _DIMS, _ELEMS, _DTYPE_BYTES
    executions = _EXECUTIONS

    def __init__(self, source=_SOURCE, consumer=_CONSUMER, pairs=None):
        self.views = source, consumer
        self.pairs = pairs

    def menu(self, source, consumer):
        sources, consumers = self.views
        candidates = {}
        for i, j in itertools.product(range(len(sources)), range(len(consumers))):
            if self.pairs is not None and (i, j) not in self.pairs:
                continue
            (_, sv), (_, dv) = sources[i], consumers[j]
            if (
                solver_relayout_pair_cost(
                    sv,
                    dv,
                    sv.num_cores,
                    _DIMS,
                    _ELEMS,
                    _DTYPE_BYTES,
                    destination_num_cores=dv.num_cores,
                )
                is None
            ):
                continue
            candidates[i, j] = RelayoutCandidate(
                "P",
                "C",
                i,
                j,
                sv,
                dv,
                _ELEMS * _DTYPE_BYTES // sv.num_cores,
                _ELEMS * _DTYPE_BYTES // dv.num_cores,
            )
        return _relayout_menu(self, source, consumer, candidates)  # type: ignore[arg-type]


def _governs(i, j) -> str:
    source = per_core_run(_SOURCE[i][1], _DIMS)
    destination = per_core_run(_CONSUMER[j][1], _DIMS)
    key = lambda run_split: (run_split[0], -run_split[1])  # noqa: E731
    return "source" if key(source) <= key(destination) else "destination"


def test_the_pairs_cover_both_governing_sides_and_unequal_domains():
    """So the price checks below are not vacuous: the law prices pairs the
    source governs and pairs the destination governs, and pairs between core
    domains of different sizes."""
    assert {_governs(i, j) for i, j in _PAIRS} == {"source", "destination"}
    assert {
        _SOURCE[i][1].num_cores == _CONSUMER[j][1].num_cores for i, j in _PAIRS
    } == {True, False}


def test_the_menu_price_is_the_reference_pair_cost():
    """On every pair the menu offers, its price over the two ends' split
    values is the reference pair cost, up to the price's integer encoding."""
    source, consumer = _ends()
    menu = _Edge().menu(source, consumer)
    assert set(menu.candidates) == set(_PAIRS)
    for pair in _PAIRS:
        assert menu.price_ns(*pair) == pytest.approx(_reference_ns(*pair), rel=1e-3)
    # Both sides vary, so the price is a function of both ends' splits.
    assert menu.price.free_symbols >= {
        *source.sym_core_divs.values(),
        *consumer.sym_core_divs.values(),
    }


def test_divisions_that_share_split_values_but_not_features_are_not_offered():
    """A per-side term is one table over the side's split values, so two
    divisions with equal splits must price alike. Two of C's divisions split
    alike (4 ways) but read different views; their pairs are dropped, and the
    third division's pair keeps the reference price."""
    consumer = [
        ({_K2: 4}, PerCoreView(((2, 4),), ((2, _CORE),), num_cores=4)),
        ({_K2: 4}, PerCoreView(((0, 4),), ((0, _CORE),), num_cores=4)),
        _CONSUMER[1],
    ]
    assert per_core_run(consumer[0][1], _DIMS) != per_core_run(consumer[1][1], _DIMS)
    source, destination = _ends(_SOURCE[:1], consumer)
    edge = _Edge(_SOURCE[:1], consumer)
    menu = edge.menu(source, destination)
    assert set(menu.candidates) == {(0, 2)}
    assert menu.price_ns(0, 2) == pytest.approx(_reference_ns(0, 1), rel=1e-3)
    assert (
        _Edge(_SOURCE[:1], consumer, pairs={(0, 0), (0, 1)}).menu(source, destination)
        is None
    )


_NAMES = itertools.count()


def _hold(buffer, division) -> sympy.Expr:
    """A cost that keeps ``buffer`` on ``division``: an implemented function
    of its split symbols, 0 there and far above any price elsewhere."""
    keys = list(buffer.sym_core_divs)
    split = lambda cd: tuple(cd.splits.get(k, 1) for k in keys)  # noqa: E731
    held = split(buffer.core_divisions[division])
    function = implemented_function(
        sympy.Function(f"hold_{next(_NAMES)}", integer=True, nonnegative=True),
        lambda *s: 0 if tuple(int(v) for v in s) == held else 10**8,
    )
    return function(*buffer.sym_core_divs.values())


@pytest.mark.parametrize("pair", _PAIRS)
@pytest.mark.parametrize("margin, fires", [(1.02, True), (0.98, False)])
def test_cpsat_charges_the_menu_price(pair, margin, fires):
    """Held to one pair, P resides only by relaying out to C, so the edge
    fires exactly when the price CP-SAT charges is below P's spill: just above
    the menu price it fires, just below it does not. The lowered price is the
    menu's, within 2%."""
    source, consumer = _ends()
    i, j = pair
    spill = margin * _reference_ns(i, j)
    expr = (1 - source.sym_is_lx) * spill + _hold(source, i) + _hold(consumer, j)
    solver = CpSatLayoutSolver(
        [source, consumer], 1 << 20, alignment=1, relayout_edges=[_Edge()]
    )
    result = {b.name: b for b in solver.plan_layout_and_core_divisions(expr)}
    assert (result["P"].chosen_division, result["C"].chosen_division) == pair
    assert (("P", "C") in solver.chosen_relayouts) is fires
    assert (result["P"].address is not None) is fires
    (entry,) = solver.relayout_report()
    assert entry["fired"] is fires
    if fires:
        assert entry["value_ns"] == pytest.approx(_reference_ns(i, j), rel=1e-3)
