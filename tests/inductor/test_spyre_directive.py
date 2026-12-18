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

"""spyre_directive (RFC 6012): the API, the passes that carry a directive
through tracing, and the check that the final plan meets it."""

import contextlib
import logging
import logging.handlers
import operator
from types import SimpleNamespace

import pytest
import torch
from torch._dynamo.exc import BackendCompilerFailed
from torch._inductor.virtualized import V
from torch.fx.experimental.proxy_tensor import make_fx

import torch_spyre  # noqa: F401  registers the "spyre" device
from torch_spyre._inductor import config, spyre_directive
from torch_spyre._inductor.directives import (
    DIRECTIVE_KEY,
    OPERAND_KEY,
    Directive,
    WorkDivEntry,
    fold_spyre_directives,
    node_directive,
    place_spyre_directives,
)
from torch_spyre._inductor.directives import _why
from torch_spyre._inductor.dump_cost_model import _directive_lines
from torch_spyre._inductor.errors import Unsupported

from utils_inductor import expects_raise

marker = torch.ops.spyre.directive


# ---------------------------------------------------------------------------
# The API, in eager mode.
# ---------------------------------------------------------------------------


def test_eager_returns_its_argument():
    a = torch.randn(4, 8)
    b = torch.randn(8, 4)
    y = a @ b
    assert spyre_directive(y, lx=True) is y
    assert spyre_directive(y, work_div={a: (0, 2)}) is y


@pytest.mark.parametrize(
    "kwargs, error, match",
    [
        ({}, ValueError, "needs lx= or work_div="),
        ({"lx": 1}, TypeError, "lx must be a bool"),
        ({"work_div": {"a": (0, 2)}}, TypeError, "keys are the operand tensors"),
        ({"work_div": {0: (0, 2)}}, TypeError, "keys are the operand tensors"),
        ({"work_div": "A"}, TypeError, "keys are the operand tensors"),
    ],
)
def test_eager_rejects_malformed_keys(kwargs, error, match):
    with pytest.raises(error, match=match):
        spyre_directive(torch.randn(4), **kwargs)


@pytest.mark.parametrize(
    "value, error, match",
    [
        ((2, 2), ValueError, "axis 2 is out of range"),
        ((0, 0), ValueError, "split 0 for axis 0 must be positive"),
        (((0, 2, 1),), TypeError, "pairs of ints"),
        ((0.5, 2), TypeError, "pairs"),
        (4, TypeError, "pairs"),
    ],
)
def test_eager_rejects_malformed_work_div(value, error, match):
    a = torch.randn(4, 8)
    with pytest.raises(error, match=match):
        spyre_directive(a.sum(), work_div={a: value})


# ---------------------------------------------------------------------------
# fold_spyre_directives, on the graph Dynamo captures (no device needed).
# ---------------------------------------------------------------------------


def _capture(fn, *args):
    """The Dynamo graph of ``fn``, before any pass."""
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    torch._dynamo.reset()
    torch.compile(fn, backend=backend, fullgraph=True)(*args)
    (gm,) = graphs
    return gm


def _markers(gm):
    return [n for n in gm.graph.nodes if n.target in (marker, marker.default)]


def _producer(gm):
    return [n for n in gm.graph.nodes if node_directive(n) is not None]


def test_fold_moves_the_directive_onto_the_producer():
    def fn(a, b):
        c = a * 2
        y = c + b
        return marker(y, True, [c], [1], [4]) * 3

    gm = _capture(fn, torch.randn(4, 8), torch.randn(4, 8))
    fold_spyre_directives(gm.graph)
    # The folded marker stays, with its arguments, until the post-grad pass:
    # the FX graph cache keys the graph by its code, not its node meta.
    (kept,) = _markers(gm)
    assert node_directive(kept) is None and kept.args[3:] == ([1], [4])
    (producer,) = _producer(gm)
    assert producer.target is operator.add
    directive = node_directive(producer)
    assert directive.lx is True
    assert directive.source.endswith(f"{__file__}:{_line_of('return marker(y, True')}")
    (entry,) = directive.work_div
    assert (entry.axis, entry.split) == (1, 4)
    (c,) = [
        n
        for n in gm.graph.nodes
        if entry.operand in (n.meta.get("custom") or {}).get(OPERAND_KEY, ())
    ]
    assert c.target is operator.mul


def _line_of(text):
    with open(__file__) as f:
        for number, line in enumerate(f, 1):
            if text in line and "_line_of" not in line:
                return number
    raise AssertionError(text)


def test_fold_names_a_graph_input_operand_by_position():
    def fn(a, b):
        y = a + b
        return marker(y, None, [b], [0], [2])

    gm = _capture(fn, torch.randn(4, 8), torch.randn(4, 8))
    fold_spyre_directives(gm.graph)
    (producer,) = _producer(gm)
    assert node_directive(producer).work_div == (WorkDivEntry("input:1", 0, 2),)


def test_fold_rejects_a_view():
    def fn(a):
        return marker((a * 2).T, True, [], [], [])

    gm = _capture(fn, torch.randn(4, 8))
    with pytest.raises(Unsupported, match="is a view"):
        fold_spyre_directives(gm.graph)


def test_fold_rejects_an_operand_the_producer_does_not_read():
    def fn(a, b):
        c = b * 2
        y = a + 1
        return marker(y, None, [c], [0], [2]) + c

    gm = _capture(fn, torch.randn(4, 8), torch.randn(4, 8))
    with pytest.raises(Unsupported, match="not read by the producing op"):
        fold_spyre_directives(gm.graph)


def test_fold_merges_agreeing_directives_and_rejects_conflicting_ones():
    def agree(a):
        y = a + 1
        y = marker(y, True, [], [], [])
        return marker(y, None, [a], [0], [2])

    gm = _capture(agree, torch.randn(4, 8))
    fold_spyre_directives(gm.graph)
    (producer,) = _producer(gm)
    directive = node_directive(producer)
    assert directive.lx is True and len(directive.work_div) == 1

    def conflict(a):
        y = a + 1
        y = marker(y, True, [], [], [])
        return marker(y, False, [], [], [])

    gm = _capture(conflict, torch.randn(4, 8))
    with pytest.raises(Unsupported, match="conflicts with lx=True"):
        fold_spyre_directives(gm.graph)


@pytest.mark.parametrize("lx", [True, False])
def test_fold_keeps_lx_on_the_marker_of_a_graph_input(lx):
    def fn(a):
        return marker(a, lx, [], [], []) + 1

    gm = _capture(fn, torch.randn(4, 8))
    fold_spyre_directives(gm.graph)
    # The AOT trace carries no meta onto a placeholder: the marker holds it.
    (holder,) = _producer(gm)
    assert holder.target in (marker, marker.default)
    assert node_directive(holder).lx is lx


@expects_raise
def test_fold_rejects_work_div_on_a_graph_input():
    def fn(a):
        return marker(a, None, [a], [0], [2]) + 1

    gm = _capture(fn, torch.randn(4, 8))
    with pytest.raises(Unsupported, match="graph input.*work_div is not supported"):
        fold_spyre_directives(gm.graph)


def test_fold_honours_the_opt_outs():
    def fn(a):
        y = a + 1
        return marker(y, True, [a], [0], [2])

    with config.patch({"ignore_lx_directives": True}):
        gm = _capture(fn, torch.randn(4, 8))
        fold_spyre_directives(gm.graph)
    (producer,) = _producer(gm)
    assert node_directive(producer).lx is None

    with config.patch(
        {"ignore_lx_directives": True, "ignore_work_division_hints": True}
    ):
        gm = _capture(fn, torch.randn(4, 8))
        fold_spyre_directives(gm.graph)
    assert not _producer(gm)


# ---------------------------------------------------------------------------
# place_spyre_directives, on an ATen graph as AOT leaves it.
# ---------------------------------------------------------------------------


def test_place_keeps_the_directive_on_the_writer_through_views():
    # Tracing copies the producer's custom meta onto every ATen node it
    # becomes; here, a linear's addmm and the views around it.
    gm = make_fx(lambda x, w, b: torch.nn.functional.linear(x, w, b))(
        torch.randn(2, 3, 8), torch.randn(4, 8), torch.randn(4)
    )
    directive = Directive("d0", "f.py:1", lx=True)
    custom = {DIRECTIVE_KEY: directive}
    for node in gm.graph.nodes:
        if node.op == "call_function":
            node.meta["custom"] = custom
    place_spyre_directives(gm.graph)
    (writer,) = _producer(gm)
    assert writer.target is torch.ops.aten.addmm.default
    assert node_directive(writer).placed
    # A second run (Inductor calls the hook twice) changes nothing.
    place_spyre_directives(gm.graph)
    assert _producer(gm) == [writer]


def test_place_names_a_graph_input_operand():
    gm = make_fx(lambda x: x + 1)(torch.randn(4))
    (add,) = [n for n in gm.graph.nodes if n.op == "call_function"]
    add.meta["custom"] = {
        DIRECTIVE_KEY: Directive(
            "d0", "f.py:1", work_div=(WorkDivEntry("input:0", 0, 2),)
        )
    }
    place_spyre_directives(gm.graph)
    (placeholder,) = [n for n in gm.graph.nodes if n.op == "placeholder"]
    assert node_directive(add).work_div == (
        WorkDivEntry(f"input={placeholder.target}", 0, 2),
    )


def test_place_hands_a_graph_input_directive_to_its_placeholder():
    gm = make_fx(lambda x: marker(x, None, [], [], []) * 2)(torch.randn(4))
    (call,) = [n for n in gm.graph.nodes if n.target is marker.default]
    call.meta["custom"] = {DIRECTIVE_KEY: Directive("d0", "f.py:1", lx=True)}
    place_spyre_directives(gm.graph)
    assert not _markers(gm)
    (placeholder,) = [n for n in gm.graph.nodes if n.op == "placeholder"]
    directive = node_directive(placeholder)
    assert directive.lx is True and directive.placed


def test_place_erases_the_folded_markers():
    gm = make_fx(lambda x: marker(x + 1, None, [x], [0], [2]) * 2)(torch.randn(4))
    (add,) = [n for n in gm.graph.nodes if n.target is torch.ops.aten.add.Tensor]
    add.meta["custom"] = {
        DIRECTIVE_KEY: Directive(
            "d0", "f.py:1", work_div=(WorkDivEntry("input:0", 0, 2),)
        )
    }
    place_spyre_directives(gm.graph)
    assert not _markers(gm)
    (mul,) = [n for n in gm.graph.nodes if n.target is torch.ops.aten.mul.Tensor]
    assert mul.args[0] is add


# ---------------------------------------------------------------------------
# On the device: the final plan meets the directive, or the compile fails.
# ---------------------------------------------------------------------------


def _compile(fn, *args):
    torch._dynamo.reset()
    return torch.compile(fn, dynamic=False)(*args)


@pytest.mark.parametrize("output", [False, True], ids=["intermediate", "output"])
@config.patch({"lx_planning": False})
def test_lx_false_is_met_in_hbm(output):
    a = torch.randn(64, 128, dtype=torch.float16)
    b = torch.randn(64, 128, dtype=torch.float16)

    def fn(a, b):
        y = spyre_directive(a + b, lx=False)
        return y if output else y * 2

    actual = _compile(fn, a.to("spyre"), b.to("spyre")).cpu()
    torch.testing.assert_close(actual, fn(a, b), atol=1e-2, rtol=1e-2)


@expects_raise
@config.patch({"lx_planning": False})
def test_lx_true_without_lx_planning_raises():
    a = torch.randn(64, 128, dtype=torch.float16).to("spyre")

    def fn(a):
        return spyre_directive(a + 1, lx=True) * 2

    with pytest.raises(
        BackendCompilerFailed, match=r"test_spyre_directive\.py:\d+.*LX_PLANNING"
    ):
        _compile(fn, a)


@config.patch({"lx_planning": False, "ignore_lx_directives": True})
def test_lx_opt_out_compiles():
    a = torch.randn(64, 128, dtype=torch.float16)

    def fn(a):
        return spyre_directive(a + 1, lx=True) * 2

    actual = _compile(fn, a.to("spyre")).cpu()
    torch.testing.assert_close(actual, fn(a), atol=1e-2, rtol=1e-2)


@expects_raise
@config.patch({"lx_planning": False})
def test_directive_on_a_view_raises():
    a = torch.randn(64, 128, dtype=torch.float16).to("spyre")

    def fn(a):
        return spyre_directive((a + 1).T, lx=False) * 2

    with pytest.raises(BackendCompilerFailed, match="is a view"):
        _compile(fn, a)


@contextlib.contextmanager
def _directive_logs():
    logger = logging.getLogger("spyre.inductor.directives")
    level = logger.level
    handler = logging.handlers.MemoryHandler(capacity=1000)
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    messages: list[str] = []
    try:
        yield messages
    finally:
        handler.flush()
        messages.extend(record.getMessage() for record in handler.buffer)
        logger.removeHandler(handler)
        logger.setLevel(level)


@pytest.mark.parametrize("lx_planning", [False, True], ids=["hbm", "lx"])
@pytest.mark.parametrize(
    "case", ["pointwise_rows", "pointwise_columns", "matmul_rows", "input_key"]
)
def test_work_div_is_met(case, lx_planning):
    a = torch.randn(128, 256, dtype=torch.float16)
    # Scaled so a matmul result stays near 1: fp16 holds it to about 1e-3, and
    # fp16 accumulation over the 256-long reduction to a few 1e-2.
    b = torch.randn(256, 128, dtype=torch.float16) / 16

    def fn(a, b):
        c = a * 2
        if case == "pointwise_rows":
            y = spyre_directive(c + 1, work_div={c: (0, 4)})
        elif case == "pointwise_columns":
            y = spyre_directive(c + 1, work_div={c: (1, 2)})
        elif case == "matmul_rows":
            y = spyre_directive(c @ b, work_div={c: (0, 4)})
        else:
            y = spyre_directive(a @ b, work_div={a: (0, 4), b: (1, 2)})
        return y * 3

    patch = {"sencores": 8, "lx_planning": lx_planning}
    if lx_planning:
        patch["allow_all_ops_in_lx_planning"] = True
    with config.patch(patch), _directive_logs() as logs:
        actual = _compile(fn, a.to("spyre"), b.to("spyre")).cpu()
    expected = fn(a.float(), b.float())
    torch.testing.assert_close(actual.float(), expected, atol=0.1, rtol=1e-2)
    assert any("work_div on" in m and "is met" in m for m in logs), logs


@expects_raise
@config.patch({"sencores": 2})
def test_work_div_over_sencores_raises():
    a = torch.randn(128, 256, dtype=torch.float16).to("spyre")

    def fn(a):
        return spyre_directive(a + 1, work_div={a: (0, 4)}) * 2

    with pytest.raises(BackendCompilerFailed, match="more than SENCORES=2"):
        _compile(fn, a)


@expects_raise
@config.patch({"sencores": 8})
def test_work_div_must_agree_with_a_scope_hint():
    import torch_spyre._inductor.wsr.propagate_named_dims as pnd
    from torch_spyre._inductor import spyre_hint

    a = torch.randn(128, 256, dtype=torch.float16).to("spyre")
    pnd.reset()
    pnd.declare_tensor_dim("M", 128)
    pnd.declare_tensor_dim("N", 256)
    pnd.name_tensor_dims(a, ["M", "N"])

    def fn(a):
        with spyre_hint(work_div={"M": 2}):
            return spyre_directive(a + 1, work_div={a: (0, 4)}) * 2

    try:
        with pytest.raises(BackendCompilerFailed, match="spyre_hint scope splits it 2"):
            _compile(fn, a)
    finally:
        pnd.reset()


@pytest.mark.parametrize("lx", [True, False])
def test_lx_is_enforced_by_the_plan(lx):
    a = torch.randn(64, 128, dtype=torch.float16)
    b = torch.randn(64, 128, dtype=torch.float16)

    def fn(a, b):
        y = spyre_directive((a + b) * 2, lx=lx)
        return y + a

    patch = {"lx_planning": True, "allow_all_ops_in_lx_planning": True}
    with config.patch(patch), _directive_logs() as logs:
        actual = _compile(fn, a.to("spyre"), b.to("spyre")).cpu()
    torch.testing.assert_close(actual, fn(a, b), atol=1e-2, rtol=1e-2)
    assert any(f"lx={lx} on" in m and "is met" in m for m in logs), logs


@pytest.mark.parametrize("lx", [True, False])
def test_lx_on_a_graph_input(lx):
    a = torch.randn(64, 128, dtype=torch.float16)
    b = torch.randn(128, 64, dtype=torch.float16) / 16
    c = torch.randn(128, 64, dtype=torch.float16) / 16

    def fn(a, b, c):
        a = spyre_directive(a, lx=lx)
        return a @ b, a @ c

    patch = {"lx_planning": True, "allow_all_ops_in_lx_planning": True}
    with config.patch(patch), _directive_logs() as logs:
        actual = _compile(fn, *(t.to("spyre") for t in (a, b, c)))
    expected = fn(a.float(), b.float(), c.float())
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got.cpu().float(), want, atol=0.1, rtol=1e-2)
    assert any(f"lx={lx} on graph input" in m and "is met" in m for m in logs), logs


# ---------------------------------------------------------------------------
# Diagnostics.
# ---------------------------------------------------------------------------


def test_a_spill_reason_is_named_in_the_unmet_message():
    graph = SimpleNamespace(_spyre_spill_reasons={"buf0": "mutation target"})
    assert _why(graph, "buf0") == " (mutation target)"
    assert _why(graph, "buf1") == ""
    assert _why(SimpleNamespace(), "buf0") == ""


def test_the_cost_dump_lists_each_pinned_buffer_with_its_source():
    fx_graph = torch.fx.Graph()
    node = fx_graph.placeholder("x")
    node.meta["custom"] = {DIRECTIVE_KEY: Directive("d0", "f.py:3", lx=True)}
    op = SimpleNamespace(origin_node=node, get_name=lambda: "buf0")
    plain = SimpleNamespace(origin_node=None, get_name=lambda: "buf1")
    with V.set_graph_handler(SimpleNamespace(_spyre_directive_splits={})):
        text = _directive_lines([op, plain])
    assert text == (
        "[SPYRE_DUMP_COST] buf0: pinned by the spyre_directive at f.py:3: "
        "lx=True, work_div=None\n"
    )
