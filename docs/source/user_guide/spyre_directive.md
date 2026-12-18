# Directing the planner with `spyre_directive`

`spyre_directive(t, *, lx=None, work_div=None)` constrains the buffer that holds
the value `t`: where it lives (`lx`) and how the op that writes it is divided
across cores (`work_div`). It returns `t`, so it wraps a value in place. Outside
`torch.compile`, or on a CPU tensor, it only checks its arguments.

```python
from torch_spyre._inductor import spyre_directive


def fn(a, b):
    c = a * 2
    y = spyre_directive(c @ b, lx=True, work_div={c: (0, 4)})
    return y + 1
```

Every directive is mandatory. The compile meets it, or raises `Unsupported` with
the `file:line` of the `spyre_directive` call and the reason. Nothing is
silently dropped. A graph with no directive compiles as it would without the
API.

## Keys

`lx`
: `True` keeps the buffer in LX for its whole lifetime. `False` keeps it in HBM.
  `None` (the default) leaves it to the planner. `lx=True` needs LX planning
  (`LX_PLANNING=1`).

`work_div`
: A mapping from a tensor the op reads to `(axis, split)` pairs: split each
  listed axis of that tensor that many ways across cores. One pair may be given
  without the outer tuple (`{c: (0, 4)}`). The axes count in the key tensor's own
  dimensions, and the compiler resolves each onto the loop variable that indexes
  it in the op's read. The op is divided exactly as named: dimensions the
  directive does not name stay unsplit.

At least one key is required. Two directives on one buffer must agree on every
key both set.

## Where a directive goes

- On a value an op computes: the directive names the op that writes it. A
  directive on a view (`a.T`, a reshape) is rejected, because Inductor never
  realizes a view as its own buffer; wrap the value the view is taken of
  (`spyre_directive(a @ b, lx=True).T`).
- On a graph input: `lx=False` keeps the input in HBM, and `lx=True` takes a
  copy of it into LX, which the consumers read. `work_div` is not supported on a
  graph input.
- Not inside a `for_each_tile` body or another subgraph.

## When a directive cannot be met

The compile raises `Unsupported` when:

- `lx=True` names a buffer that cannot live in LX by the residency rules (for
  example a buffer an extern kernel reads, a partial read of it, or one that no
  consumer reads from LX). The message gives the rule.
- the LX capacity cannot hold the directed buffers together. The message names
  the buffers and the directives that required them in LX.
- a `work_div` split needs more cores than `SENCORES`, names an axis the op does
  not read as one loop variable, or disagrees with a `spyre_hint(work_div=...)`
  scope on the same op.
- the final plan puts a buffer somewhere the directive did not name; the message
  gives the planner's reason where it has one.

## Opting out

`SPYRE_INDUCTOR_IGNORE_LX_DIRECTIVES=1` drops the `lx` key of every directive.
`SPYRE_INDUCTOR_IGNORE_WORK_DIV_HINTS=1` drops the `work_div` key as well, with
the `spyre_hint` hints.

## Diagnostics

- `TORCH_LOGS="+inductor"` logs each directive where it is placed and whether
  the final plan met it (logger `spyre.inductor.directives`). The LX pinning
  log lists each buffer a directive requires in LX or keeps in HBM.
- `SPYRE_DUMP_COST=1` adds a line for each buffer a directive pins, with the
  residency it names and the splits its `work_div` resolved to.

See [Work division planning](../compiler/work_division_planning.md) and
[Scratchpad (LX) optimization](../compiler/scratchpad_planning.md) for how the
planners pin a directive.
