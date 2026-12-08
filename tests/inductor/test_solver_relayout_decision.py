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

"""The relayout decision, driven without a graph.

Only the CP-SAT co-optimizer decides relayouts. The allocator hands it the read
edges that may relayout (``relayout_edges``); at model build it asks each for
its menu (``RelayoutEdge.menu``): the division pairs a copy can serve and the
copy's price over the two ends' split symbols. A pair whose copy is taller
than LX is never offered. The edge relayouts when its source is resident and
the two ends' divisions are one of its pairs and not a match, and the edge's
own copy sits in LX at the consumer's tick; the price joins the objective
beside the cost expression. Handcrafted buffers and stub edges with crafted
prices drive the pieces directly - no graph, no compile:

- a relayout fires when its price beats the spill it avoids, and only then;
  the copy occupies real LX (capacity can veto); no relayout is decided under
  the fallback objective; with no match and no offered pair the source still
  spills;
- every consumer pays for its own copy, the price follows the chosen
  divisions, and the relayouts the solver reports are the ones its plan
  implies;
- the commit path makes one plan per fired edge.

The producer P (uses [0, 1]) feeds consumer C (uses [1, 2]). P and C each
carry one 4-way division; ``cd_parent_matches`` is EMPTY on the edge, so
residency for P is possible only through a relayout.
"""

import itertools
from dataclasses import replace

import pytest
import sympy
from sympy.utilities.lambdify import implemented_function

pytest.importorskip("ortools")

from torch_spyre._inductor import config
from torch_spyre._inductor.pass_utils import PerCoreView
from torch_spyre._inductor.scratchpad import ilp_solver_ortools
from torch_spyre._inductor.scratchpad.ilp_solver_ortools import CpSatLayoutSolver
from torch_spyre._inductor.scratchpad.lx_relayout import (
    ChosenRelayout,
    FiredRelayoutGroup,
    LXRelayoutPlan,
    RelayoutCandidate,
    RelayoutMenu,
    division_split_bindings,
    realize_relayouts,
)
from torch_spyre._inductor.scratchpad.plan_solver import (
    CoreDivision,
    CoreDivisionBuffer,
    solved_bindings,
)

_SPILL_NS = 20000.0  # what spilling P charges in the crafted objective
_CORE = sympy.Symbol("core_id")
_PER_CORE = 16  # P is 64 bytes sliced 4 ways


def _view(slot: int, num_cores: int = 4) -> PerCoreView:
    """A 4-way per-core view of device dim 1 on ``num_cores`` cores; ``slot``
    rotates the ownership so distinct slots are distinct (relayout-compatible)
    views. More cores than owners is a broadcast destination."""
    return PerCoreView(((1, 4),), ((1, sympy.Mod(_CORE + slot, 4)),), num_cores)


def _candidate(
    consumer,
    i,
    j=0,
    slot=0,
    destination_span=16,
    destination_cores=4,
    parent="P",
) -> RelayoutCandidate:
    """The candidate a menu would offer for ``parent`` -> consumer under
    source division ``i`` / consumer division ``j``, landing on destination
    view ``slot``. The solver only carries the views, so their exact geometry
    is immaterial here; they must merely differ from the source and be
    distinct per slot."""
    return RelayoutCandidate(
        parent=parent,
        consumer=consumer,
        source_division=i,
        consumer_division=j,
        source_view=_view(0),
        destination_view=_view(slot + 1, destination_cores),
        # P is 64 bytes over 4 cores; a permutation of an outer split keeps
        # the equal share as its per-core span on both sides.
        source_footprint_bytes=16,
        destination_footprint_bytes=destination_span,
    )


_NAMES = itertools.count()


def _side_price(buffer, table: dict[int, float]) -> sympy.Expr:
    """``table`` (division index -> ns) as an implemented function of
    ``buffer``'s split symbols, the form a real menu's per-side terms take,
    so the printer tabulates it over the buffer's divisions."""
    keys = list(buffer.sym_core_divs)
    by_splits = {
        tuple(cd.splits.get(key, 1) for key in keys): int(table[d])
        for d, cd in enumerate(buffer.core_divisions)
        if d in table
    }
    function = implemented_function(
        sympy.Function(f"stub_price_{next(_NAMES)}", integer=True, nonnegative=True),
        lambda *splits: by_splits.get(tuple(int(s) for s in splits), 0),
    )
    return function(*buffer.sym_core_divs.values())


class _Edge:
    """A read edge as the CP-SAT model asks one (``RelayoutEdge.menu``), with
    a crafted price instead of the fitted law. ``prices`` maps each offered
    (source division, consumer division) pair to what its copy costs in ns; a
    price may vary with one end's division, not with both."""

    def __init__(
        self,
        consumer,
        prices,
        *,
        parent="P",
        slot=0,
        destination_span=16,
        destination_cores=4,
    ):
        self.parent, self.consumer = parent, consumer
        self.prices = dict(prices)
        self._geometry = dict(
            slot=slot,
            destination_span=destination_span,
            destination_cores=destination_cores,
        )

    def _price(self, source, consumer) -> sympy.Expr:
        values = set(self.prices.values())
        if len(values) == 1:
            return sympy.Integer(int(values.pop()))
        by_source: dict[int, set] = {}
        by_consumer: dict[int, set] = {}
        for (i, j), ns in self.prices.items():
            by_source.setdefault(i, set()).add(ns)
            by_consumer.setdefault(j, set()).add(ns)
        if all(len(v) == 1 for v in by_source.values()):
            return _side_price(source, {i: v.pop() for i, v in by_source.items()})
        if all(len(v) == 1 for v in by_consumer.values()):
            return _side_price(consumer, {j: v.pop() for j, v in by_consumer.items()})
        raise NotImplementedError("a stub price varies with one end only")

    def menu(self, source, consumer) -> RelayoutMenu:
        return RelayoutMenu(
            self,  # type: ignore[arg-type]
            {
                (i, j): _candidate(
                    self.consumer, i, j, parent=self.parent, **self._geometry
                )
                for i, j in self.prices
            },
            self._price(source, consumer),
            tuple(division_split_bindings(source)),
            tuple(division_split_bindings(consumer)),
        )


def _producer(uses, divisions=1) -> CoreDivisionBuffer:
    """P with ``divisions`` 4-way divisions (index 0 splits dim 1, index 1 dim 0)."""
    return CoreDivisionBuffer(
        "P",
        64,
        uses,
        core_divisions=[CoreDivision(splits={1 - d: 4}) for d in range(divisions)],
    )


def _consumer(name, start, end, *, matches=(), parent="P") -> CoreDivisionBuffer:
    return CoreDivisionBuffer(
        name,
        64,
        [start, end],
        core_divisions=[CoreDivision(splits={1: 4})],
        parents=[parent],
        cd_parent_matches={parent: list(matches)},
    )


def _objective(buffers, spill_ns=None) -> sympy.Expr:
    """Spilling a source costs its ``spill_ns`` entry (P: _SPILL_NS). The
    relayout prices are not in it: the solver adds them itself."""
    spill_ns = {"P": _SPILL_NS, **(spill_ns or {})}
    expr = sympy.Integer(0)
    for b in buffers:
        if b.name in spill_ns:
            expr = expr + (1 - b.sym_is_lx) * spill_ns[b.name]
    return expr


def _assert_plan_agrees(result, solver):
    """An edge fired exactly when its plan implies it: the source resident
    and the two chosen divisions one of the pairs the solver offered. The
    fired ones are what ``chosen_relayouts`` holds, under the chosen pair."""
    report = solver.relayout_report()
    for entry in report:
        source, consumer = result[entry["source"]], result[entry["consumer"]]
        pair = (source.chosen_division, consumer.chosen_division)
        offered = {
            (p["source_division"], p["consumer_division"]) for p in entry["pairs"]
        }
        assert entry["fired"] == (source.address is not None and pair in offered), entry
    chosen = solver.chosen_relayouts
    assert set(chosen) == {(e["source"], e["consumer"]) for e in report if e["fired"]}
    for (parent, consumer), fired in chosen.items():
        assert (fired.candidate.source_division, fired.candidate.consumer_division) == (
            result[parent].chosen_division,
            result[consumer].chosen_division,
        )


def _solve(buffers, edges=(), size=64, expr="default", **spill_ns):
    """Solve ``buffers`` under CP-SAT with ``edges``. Returns the solved
    buffers by name and the solver; the solver returns the buffers it was
    handed, none of its own, and the relayouts it reports are the ones its
    plan implies."""
    if expr == "default":
        expr = _objective(buffers, spill_ns)
    solver = CpSatLayoutSolver(buffers, size, alignment=1, relayout_edges=edges)
    result = {b.name: b for b in solver.plan_layout_and_core_divisions(expr)}
    assert set(result) == {b.name for b in buffers}
    _assert_plan_agrees(result, solver)
    return result, solver


def _chosen(solver, consumer, parent="P"):
    return solver.chosen_relayouts.get((parent, consumer))


def _cost(buffers, result, solver, spill_ns=None) -> float:
    """The objective at the solved plan: the spills, plus the fired relayouts'
    prices, which the solver charges outside the expression."""
    spills = _objective(buffers, spill_ns).subs(solved_bindings(list(result.values())))
    return float(spills) + solver.off_expression_ns().get("relayouts", 0.0)


def _disjoint(a_addr, b_addr, a_footprint=_PER_CORE, b_footprint=_PER_CORE) -> bool:
    """Whether [a_addr, +a_footprint) and [b_addr, +b_footprint) are apart."""
    return not (a_addr < b_addr + b_footprint and b_addr < a_addr + a_footprint)


@pytest.mark.parametrize("priced", [False, True])
def test_relayout_solve_presolves_by_default(monkeypatch, priced):
    from ortools.sat.python import cp_model

    buffers = [_producer([0, 1]), _consumer("C", 1, 2)]
    original = cp_model.CpSolver.Solve
    parameters = []

    def solve(solver, model, *args, **kwargs):
        parameters.append(solver.parameters.cp_model_presolve)
        assert solver.parameters.max_time_in_seconds == config.cpsat_time_limit_seconds
        return original(solver, model, *args, **kwargs)

    monkeypatch.setattr(cp_model.CpSolver, "Solve", solve)
    _, solver = _solve(
        buffers,
        [_Edge("C", {(0, 0): 5000.0})],
        expr=_objective(buffers) if priced else None,
    )
    assert parameters and all(parameters)
    assert (_chosen(solver, "C") is not None) == priced


@pytest.mark.parametrize(
    "deterministic,num_cpus,expected_workers",
    # Two counts, so the case cannot pass by detection happening to match one.
    [(False, 4, 4), (False, 16, 16), (True, 16, 1)],
)
def test_relayout_solve_uses_available_parallel_search_workers(
    monkeypatch, deterministic, num_cpus, expected_workers
):
    """Only deterministic mode restricts CP-SAT's parallel search portfolio."""
    from ortools.sat.python import cp_model

    buffers = [_producer([0, 1]), _consumer("C", 1, 2)]
    original = cp_model.CpSolver.Solve
    workers = []

    with config.patch(num_cpus=num_cpus):
        monkeypatch.setattr(
            ilp_solver_ortools.torch,
            "are_deterministic_algorithms_enabled",
            lambda: deterministic,
        )

        def solve(solver, model, *args, **kwargs):
            workers.append(solver.parameters.num_search_workers)
            assert solver.parameters.share_level_zero_bounds
            return original(solver, model, *args, **kwargs)

        monkeypatch.setattr(cp_model.CpSolver, "Solve", solve)
        _solve(buffers, [_Edge("C", {(0, 0): 5000.0})])
        assert workers == [expected_workers]


@config.patch(num_cpus=3)
def test_cpu_count_setting_overrides_detection():
    """A set ``num_cpus`` is returned as is, before any detection runs."""
    assert config.get_cpu_count() == 3


def test_cpu_count_detects_when_the_setting_is_unset():
    """None means "detect"; a set 0 is not a CPU count either, so it detects the
    same count, and a patched count lasts only as long as its patch."""
    with config.patch(num_cpus=None):
        detected = config.get_cpu_count()
        assert detected >= 1
    with config.patch(num_cpus=0):
        assert config.get_cpu_count() == detected
    with config.patch(num_cpus=None):
        with config.patch(num_cpus=detected + 1):
            assert config.get_cpu_count() == detected + 1
        assert config.num_cpus is None
        assert config.get_cpu_count() == detected


def _inductor_cache_key_config():
    return config.save_config_portable(
        ignore_private_configs=False, readonly_values=True
    )


# Settings that describe the machine, or where logs and kernels go, not the
# graph. Each maps to a function giving a value that differs from the current
# one, so the test also changes something when the environment sets it.
_KEPT_OUT_OF_THE_CACHE_KEY = {
    "num_cpus": lambda value: (value or 1) + 2,
    "backend_compile_timeout_seconds": lambda value: value + 1,
    "timing": lambda value: not value,
    "timing_out": lambda value: value + ".other",
    "dump_cost_expr_file": lambda value: value + ".other",
    "kernel_cost_dir": lambda value: value + "/other",
    "spyre_kernel_cache": lambda value: not value,
}


@pytest.mark.parametrize("name", sorted(_KEPT_OUT_OF_THE_CACHE_KEY))
def test_setting_stays_out_of_the_inductor_cache_key(name):
    """These settings do not change the compiled code: setting one must not
    change the FX graph cache key, which ``save_config_portable`` of this config
    module feeds (it is the backend's ``device_custom_config``). A setting that
    does shape the compile still changes the key, so the config is still in it."""
    base = _inductor_cache_key_config()
    assert name not in base
    new_value = _KEPT_OUT_OF_THE_CACHE_KEY[name](getattr(config, name))
    with config.patch({name: new_value}):
        assert _inductor_cache_key_config() == base
    with config.patch(cpsat_time_limit_seconds=config.cpsat_time_limit_seconds + 1):
        assert _inductor_cache_key_config() != base


def test_each_cache_key_ignore_prefix_matches_only_known_settings():
    """The ignore list matches by prefix, so a new setting whose name starts with
    one of them would leave the cache key without notice. Pin what each prefix
    matches today: such a setting fails here first."""
    names = config.get_config_copy()
    matched = {
        prefix: sorted(name for name in names if name.startswith(prefix))
        for prefix in config._cache_config_ignore_prefix
    }
    assert matched == {
        "num_cpus": ["num_cpus"],
        "backend_compile_timeout_seconds": ["backend_compile_timeout_seconds"],
        "timing": ["timing", "timing_out"],
        "dump_cost_expr_file": ["dump_cost_expr_file"],
        "kernel_cost_dir": ["kernel_cost_dir"],
        "spyre_kernel_cache": ["spyre_kernel_cache"],
        "precomputed_kernel_key": ["precomputed_kernel_key"],
    }


def test_cpu_count_is_read_per_call():
    """No cached count: a patched ``num_cpus`` takes effect on the next call."""
    with config.patch(num_cpus=5):
        assert config.get_cpu_count() == 5
    with config.patch(num_cpus=7):
        assert config.get_cpu_count() == 7


@pytest.mark.parametrize(
    "cpu_max,expected",
    [
        ("400000 100000\n", 4),  # a container quota below the host count
        ("50000 100000\n", 1),  # a fractional quota still gets one worker
    ],
)
@config.patch(num_cpus=None)
def test_cpu_count_detects_the_cgroup_quota(monkeypatch, cpu_max, expected):
    """Without a setting, the cgroup v2 quota wins over the host's CPU count."""
    import builtins
    import io

    real_open = builtins.open

    def fake_open(path, *args, **kwargs):
        if path == "/sys/fs/cgroup/cpu.max":
            return io.StringIO(cpu_max)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_open)
    monkeypatch.setattr(config.os, "cpu_count", lambda: 32)
    assert config.get_cpu_count() == expected


@config.patch(num_cpus=None)
def test_cpu_count_without_a_quota_is_at_least_one(monkeypatch):
    """An unlimited cgroup (``max``) falls through to the host count, never 0."""
    import builtins
    import io

    real_open = builtins.open

    def fake_open(path, *args, **kwargs):
        if path == "/sys/fs/cgroup/cpu.max":
            return io.StringIO("max 100000\n")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_open)
    assert config.get_cpu_count() >= 1


@pytest.mark.parametrize(
    "value,expected",
    [
        (None, None),
        ("", None),
        ("8", 8),
        (" 8 ", 8),
        ("0", None),
        ("-2", None),
        ("abc", None),
    ],
)
def test_num_cpus_env_accepts_only_positive_integers(monkeypatch, value, expected):
    """SPYRE_NUM_CPUS backs ``num_cpus``; anything but a positive integer is None,
    "detect", as before the setting moved into the config."""
    if value is None:
        monkeypatch.delenv("SPYRE_NUM_CPUS", raising=False)
    else:
        monkeypatch.setenv("SPYRE_NUM_CPUS", value)
    assert config._positive_int_env("SPYRE_NUM_CPUS") == expected


# ---------------------------------------------------------------------------
# What a relayout reserves, and the plan it commits
# ---------------------------------------------------------------------------


def test_a_broadcast_plan_keeps_the_source_core_count():
    """A source on 4 cores feeding a matmul on 8 (#3440 broadcast): the copy
    is the destination, sliced one span per destination core, while the plan
    keeps the source's core count."""
    (group,) = FiredRelayoutGroup.from_chosen(
        [ChosenRelayout(_candidate("C", 0, destination_cores=8), 16)]
    )
    plan = group.plan(source_address=0)
    assert plan.num_cores == 4, "the plan's core count is the source's (#3440)"
    assert plan.destination_view.num_cores == 8
    with pytest.raises(ValueError, match="destination on 6 cores is incompatible.*4"):
        _candidate("C", 0, destination_cores=6)
    with pytest.raises(ValueError, match="no physical core count"):
        RelayoutCandidate("P", "C", 0, 0, _view(0), _view(1, None), 16, 16)


def test_plan_carries_the_measured_spans():
    """The plan hands the allocator the spans the menu measured, so the
    committed side sizes source and destination exactly as the solver did."""
    fired = ChosenRelayout(_candidate("C1", 0, destination_span=48), 16)
    (group,) = FiredRelayoutGroup.from_chosen([fired])
    plan = group.plan(source_address=0)
    assert (plan.source_footprint_bytes, plan.destination_footprint_bytes) == (16, 48)


@pytest.mark.parametrize("span, offered", [(48, False), (32, True)])
def test_a_pair_whose_copy_exceeds_lx_is_never_offered(span, offered):
    """A destination span LX can never hold can never relayout (#4595): the
    model offers no pair whose copy is taller than LX, so an edge left with
    none is not modelled at all. A span LX holds keeps its pair, even where
    the copy cannot sit beside its source."""
    bufs = [_producer([0, 1]), _consumer("C", 1, 2)]
    r, solver = _solve(
        bufs, [_Edge("C", {(0, 0): 1.0}, destination_span=span)], size=32
    )
    report = solver.relayout_report()
    assert bool(report) is offered
    if offered:
        (entry,) = report
        assert [
            (p["source_division"], p["consumer_division"]) for p in entry["pairs"]
        ] == [(0, 0)]
    assert r["P"].address is None and _chosen(solver, "C") is None


# ---------------------------------------------------------------------------
# The decision
# ---------------------------------------------------------------------------


def _pc():
    return [_producer([0, 1]), _consumer("C", 1, 2)]


def _pc_edge(relayout_cost_ns, **geometry):
    return [_Edge("C", {(0, 0): relayout_cost_ns}, **geometry)]


def test_relayout_fires_when_cheaper_than_the_spill():
    bufs = _pc()
    r, solver = _solve(bufs, _pc_edge(5000.0))
    p = r["P"]
    assert p.address is not None, "P must reside: relayout beats the spill"
    chosen = _chosen(solver, "C")
    assert chosen.candidate == _candidate("C", 0)
    # The copy is real LX space, disjoint from P's per-core footprint (both
    # are alive at C's tick): [addr, addr+16) each, 64-byte capacity.
    assert 0 <= chosen.destination_address <= 64 - _PER_CORE
    assert _disjoint(chosen.destination_address, p.address), "copy overlaps P"
    assert _cost(bufs, r, solver) == 5000
    (entry,) = solver.relayout_report()
    assert entry["fired"] and entry["value_ns"] == 5000.0
    assert solver.off_expression_ns() == {"relayouts": 5000.0}


def test_relayout_declines_when_dearer_than_the_spill():
    r, solver = _solve(_pc(), _pc_edge(50000.0))
    assert r["P"].address is None, "spilling is cheaper: P must not reside"
    assert solver.chosen_relayouts == {}
    (entry,) = solver.relayout_report()
    assert not entry["fired"] and entry["value_ns"] is None
    assert entry["pairs"] == [
        {"source_division": 0, "consumer_division": 0, "cost_ns": 50000.0}
    ]


def test_capacity_vetoes_a_profitable_relayout():
    # 16-byte LX: P's per-core footprint fills it, so the copy cannot coexist
    # with P at C's tick, and P without a relayout cannot reside (gate: match
    # or relayout).
    r, solver = _solve(_pc(), _pc_edge(5000.0), size=16)
    assert r["P"].address is None and solver.chosen_relayouts == {}


def test_fallback_objective_never_decides_a_relayout():
    # Under the HBM-bytes fallback (cost_expr=None) a shuffle is unpriced and
    # would look free, so none is decided: no match pair -> P spilled.
    r, solver = _solve(_pc(), _pc_edge(5000.0), expr=None)
    assert r["P"].address is None and solver.chosen_relayouts == {}


def test_a_barred_source_never_relayouts():
    # P is barred from LX by the allocator (residency_reason). Its relayout
    # is profitable and fits, but a relayout copies a resident source.
    p = _producer([0, 1])
    p.residency_reason = "barred for the test"
    r, solver = _solve([p, _consumer("C", 1, 2)], _pc_edge(1.0))
    assert r["P"].address is None and solver.chosen_relayouts == {}


def test_gate_without_a_relayout_edge_is_unchanged():
    # No match pairs and no relayout edge: in_buffer is forced off exactly
    # as before (regression guard for the constrain_residency rewrite), and
    # there is no price term either.
    r, solver = _solve(_pc())
    assert r["P"].address is None and solver.chosen_relayouts == {}
    assert solver.relayout_report() == [] and solver.off_expression_ns() == {}


def test_a_matching_edge_is_read_directly_not_copied():
    # The edge both matches under (0, 0) and is offered there: a match is
    # free, so the pair is not offered and the solver chooses no relayout.
    bufs = [_producer([0, 1]), _consumer("C", 1, 2, matches=[(0, 0)])]
    r, solver = _solve(bufs, _pc_edge(1.0))
    assert r["P"].address is not None and solver.chosen_relayouts == {}
    assert solver.relayout_report() == []


def _fanout(relayout_cost_ns):
    """P feeds C1 (uses [1, 2]) and C2 (uses [2, 3]) through the same
    destination view; neither edge matches, and each offers one pair."""
    return (
        [_producer([0, 3]), _consumer("C1", 1, 2), _consumer("C2", 2, 3)],
        [
            _Edge("C1", {(0, 0): relayout_cost_ns}),
            _Edge("C2", {(0, 0): relayout_cost_ns}),
        ],
    )


def test_each_consumer_pays_for_its_own_copy():
    """Two consumers on one destination view do not share a copy: each edge
    pays its own price. At 12000 each the pair (24000) loses to the 20000
    spill, so P spills; at 8000 each (16000) both fire, each copy alive at its
    own consumer's tick."""
    r, solver = _solve(*_fanout(12000.0))
    assert r["P"].address is None
    assert solver.chosen_relayouts == {}

    bufs, edges = _fanout(8000.0)
    r, solver = _solve(bufs, edges)
    assert r["P"].address is not None
    for name in ("C1", "C2"):
        assert _disjoint(_chosen(solver, name).destination_address, r["P"].address)
    assert _cost(bufs, r, solver) == 16000


def _distant(relayout_cost_ns, blocker_size):
    """P (uses [0, 10]) feeds C1 at tick 1 and C2 at tick 8 through the same
    destination view. B (uses [3, 7], no parents) needs ``blocker_size`` bytes
    of LX in the gap between them."""
    return (
        [
            _producer([0, 10]),
            _consumer("C1", 1, 2),
            _consumer("C2", 8, 9),
            CoreDivisionBuffer(
                "B",
                blocker_size,
                [3, 7],
                core_divisions=[CoreDivision(splits={1: 1})],
            ),
        ],
        [
            _Edge("C1", {(0, 0): relayout_cost_ns}),
            _Edge("C2", {(0, 0): relayout_cost_ns}),
        ],
    )


def test_a_copy_lives_only_at_its_consumers_tick():
    """Each edge's copy is alive at its consumer's tick only, so no copy holds
    LX across the gap: P's slice (16) and a 40-byte B fit the 64-byte LX
    together, B stays resident however cheap its spill, and both edges still
    relayout."""
    r, solver = _solve(*_distant(5000.0, blocker_size=40), B=1000.0)
    assert r["P"].address is not None and r["B"].address is not None
    assert set(solver.chosen_relayouts) == {("P", "C1"), ("P", "C2")}


def test_a_matching_consumer_between_two_relayouts_reads_directly():
    """C2 (tick 4) reads P through a free slicing match and offers no relayout
    pair; C1 (tick 1) and C3 (tick 7) must relayout. Each of those reads its
    own copy, and C2 keeps reading the source directly."""
    bufs = [
        _producer([0, 9]),
        _consumer("C1", 1, 2),
        _consumer("C2", 4, 5, matches=[(0, 0)]),
        _consumer("C3", 7, 8),
    ]
    edges = [_Edge("C1", {(0, 0): 5000.0}), _Edge("C3", {(0, 0): 5000.0})]
    r, solver = _solve(bufs, edges)
    assert r["P"].address is not None
    assert set(solver.chosen_relayouts) == {("P", "C1"), ("P", "C3")}


def test_price_follows_the_chosen_source_division():
    """P offers two divisions whose shuffles into the same destination view
    price differently (5000 vs 3000 ns). The solver picks the cheaper source
    division, and the edge's price charges that one: with the spill at 4000
    only the cheaper division makes the relayout worth it."""
    bufs = [_producer([0, 3], divisions=2), _consumer("C", 1, 2)]
    r, solver = _solve(bufs, [_Edge("C", {(0, 0): 5000.0, (1, 0): 3000.0})], P=4000.0)
    assert r["P"].address is not None and r["P"].chosen_division == 1
    assert _chosen(solver, "C").candidate == _candidate("C", 1), "cheaper wins"
    assert _cost(bufs, r, solver, {"P": 4000.0}) == 3000
    (entry,) = solver.relayout_report()
    assert sorted((p["source_division"], p["cost_ns"]) for p in entry["pairs"]) == [
        (0, 5000.0),
        (1, 3000.0),
    ]


def test_a_consumer_reads_the_copy_only_under_an_offered_pair():
    """P has two divisions but only division 0 is offered into C's view, and
    that shuffle (50000) is dearer than the spill. Division 1 is not offered,
    so no relayout can serve it: P must spill rather than read a copy under a
    pair the menu never listed."""
    bufs = [_producer([0, 3], divisions=2), _consumer("C", 1, 2)]
    r, solver = _solve(bufs, [_Edge("C", {(0, 0): 50000.0})])
    assert r["P"].address is None and solver.chosen_relayouts == {}


@pytest.mark.parametrize("span, fits", [(48, False), (32, True)])
def test_copy_is_sized_by_the_destination_span_not_the_source_share(span, fits):
    """A view that splits an inner device dim spans more LX per core than its
    equal share (#3440 reserves the span for the committed destination). The
    copy must reserve the same, or the solver packs a neighbour into bytes the
    shuffle will write: a 48-byte span cannot sit beside P's 16 bytes in 56
    bytes of LX (16 + 48 > 56); a 32-byte span can."""
    r, solver = _solve(_pc(), _pc_edge(1.0, destination_span=span), size=56)
    assert (r["P"].address is not None) is fits
    chosen = _chosen(solver, "C")
    assert (chosen is not None) is fits
    if fits:
        assert chosen.destination_address + span <= 56
        assert _disjoint(chosen.destination_address, r["P"].address, span)


def _chain(relayout_cost_ns):
    """P (uses [0, 1]) -> M (uses [1, 2]) -> C (uses [2, 3]), no slicing match
    on either edge, so P and M reach LX only by relaying out. P -> M is offered
    only into M's division 1; M -> C lands on one view of M, offered from either
    of M's divisions. Both links fire only with M at division 1: M is the
    consumer of one copy and the source of the next."""
    m = CoreDivisionBuffer(
        "M",
        64,
        [1, 2],
        core_divisions=[CoreDivision(splits={1 - d: 4}) for d in range(2)],
        parents=["P"],
        cd_parent_matches={"P": []},
    )
    c = _consumer("C", 2, 3, parent="M")
    edges = [
        _Edge("M", {(0, 1): relayout_cost_ns}),
        _Edge("C", {(0, 0): relayout_cost_ns, (1, 0): relayout_cost_ns}, parent="M"),
    ]
    return [_producer([0, 1]), m, c], edges


def test_a_chain_of_relayouts_fires_both_links():
    """Spilling P or M costs 20000 each, a shuffle 1000: both links fire, with
    M at the one division both are offered for."""
    r, solver = _solve(*_chain(1000.0), M=20000.0)
    assert r["P"].address is not None and r["M"].address is not None
    assert r["M"].chosen_division == 1
    assert _chosen(solver, "M").candidate.consumer_division == 1
    assert _chosen(solver, "C", parent="M").candidate.source_division == 1


def test_an_edge_whose_ends_are_not_in_the_solve_is_not_modelled():
    """An edge is modelled only when both its ends choose a division in this
    solve; one naming a buffer the solve does not hold is ignored."""
    r, solver = _solve(_pc(), [_Edge("C", {(0, 0): 1.0}, parent="Q")])
    assert solver.relayout_report() == [] and r["P"].address is None


# ---------------------------------------------------------------------------
# The commit path's view
# ---------------------------------------------------------------------------


def test_each_fired_edge_is_its_own_group():
    """The commit path's view of a solve: every fired edge is a group of its
    own, even where two edges land on one view, ordered by (parent,
    consumer), and the plan carries the candidate's views and the copy's
    address."""
    c1 = ChosenRelayout(_candidate("C1", 0), 16)
    c2 = ChosenRelayout(_candidate("C2", 0), 16)
    other = ChosenRelayout(_candidate("C3", 0, slot=1), 48)
    groups = FiredRelayoutGroup.from_chosen([other, c2, c1])
    assert [g.consumer_names for g in groups] == [("C1",), ("C2",), ("C3",)]
    plan = groups[0].plan(source_address=0)
    assert (plan.source_name, plan.consumer_names) == ("P", ("C1",))
    assert (plan.source_view, plan.destination_view) == (_view(0), _view(1))
    assert (plan.num_cores, plan.source_address, plan.destination_address) == (
        4,
        0,
        16,
    )
    assert c1.scaled(128).destination_address == 16 * 128
    with pytest.raises(ValueError, match="equal views"):
        RelayoutCandidate("P", "C", 0, 0, _view(0), _view(0), 16, 16)
    # The core counts are the views': a view without one cannot be a candidate.
    bare = PerCoreView(((1, 4),), ((1, sympy.Mod(_CORE + 1, 4)),))
    with pytest.raises(ValueError, match="no physical core count"):
        RelayoutCandidate("P", "C", 0, 0, _view(0), bare, 16, 16)


# ---------------------------------------------------------------------------
# Realizing relayouts from the committed collector (R1)
# ---------------------------------------------------------------------------


def _certified(*consumers, slot=0, destination_span=16) -> LXRelayoutPlan:
    """The committed collector's plan for P read by ``consumers`` through the
    destination view of ``slot``, with the spans :func:`_candidate` gives."""
    return LXRelayoutPlan(
        "P",
        tuple(consumers),
        _view(0),
        _view(slot + 1),
        4,
        source_footprint_bytes=16,
        destination_footprint_bytes=destination_span,
    )


def _reserved(*edges):
    """``(consumer, slot, address)`` triples as the solve's reservations."""
    return {
        ("P", consumer): ChosenRelayout(_candidate(consumer, 0, slot=slot), address)
        for consumer, slot, address in edges
    }


def test_realized_plans_carry_the_solved_addresses():
    """Each realized edge is a plan of its own, cut from the certified plan,
    with the source's address and its copy's."""
    plans, leftover = realize_relayouts(
        [_certified("C2", "C1")],
        _reserved(("C1", 0, 32), ("C2", 0, 48)),
        {"P": 0},
    )
    assert leftover == []
    assert plans == [
        replace(_certified("C1"), source_address=0, destination_address=32),
        replace(_certified("C2"), source_address=0, destination_address=48),
    ]


def test_each_edge_is_its_own_plan_even_at_one_address():
    # Each edge's copy is alive at its consumer only, so two copies of one
    # view may reuse an address at different ticks: still two plans.
    plans, _ = realize_relayouts(
        [_certified("C1", "C2")],
        _reserved(("C1", 0, 32), ("C2", 0, 32)),
        {"P": 0},
    )
    assert [(p.consumer_names, p.destination_address) for p in plans] == [
        (("C1",), 32),
        (("C2",), 32),
    ]


def test_each_destination_view_is_its_own_plan():
    plans, _ = realize_relayouts(
        [_certified("C1"), _certified("C2", slot=1)],
        _reserved(("C1", 0, 32), ("C2", 1, 48)),
        {"P": 0},
    )
    assert [(p.consumer_names, p.destination_address) for p in plans] == [
        (("C1",), 32),
        (("C2",), 48),
    ]


def test_a_certified_consumer_the_solve_reads_directly_is_left_out():
    plans, _ = realize_relayouts(
        [_certified("C1", "C2")], _reserved(("C1", 0, 32)), {"P": 0}
    )
    assert [p.consumer_names for p in plans] == [("C1",)]


def test_an_uncertified_relayout_raises():
    with pytest.raises(RuntimeError, match="does not certify"):
        realize_relayouts([], _reserved(("C1", 0, 32)), {"P": 0})


def test_an_uncertifiable_source_is_left_to_the_caller():
    plans, leftover = realize_relayouts(
        [], _reserved(("C1", 0, 32)), {"P": 0}, uncertifiable_sources={"P"}
    )
    assert plans == []
    assert leftover == [("P", "C1")]


@pytest.mark.parametrize(
    "certified, what",
    [
        (_certified("C1", slot=1), "destination view"),
        (_certified("C1", destination_span=32), "destination span"),
    ],
    ids=["view", "span"],
)
def test_disagreeing_geometry_raises(certified, what):
    with pytest.raises(RuntimeError, match=what):
        realize_relayouts([certified], _reserved(("C1", 0, 32)), {"P": 0})
