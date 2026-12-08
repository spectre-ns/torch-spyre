# Joint core-division + LX placement (the SA co-optimizer)

`SaCoOptimizingSolver` decides two things at once: how each buffer's work is divided across
cores, and where the resulting per-core buffers live in the LX scratchpad. The two are coupled —
a finer division shrinks a buffer's per-core footprint, which changes what fits in LX, which
changes whether the division was worth taking — so solving them separately leaves the
interaction on the table.

For the placement-only annealer (a *different* class, with its own schedule) see
[Simulated Annealing Layout Planner](simulated_annealing_layout.md). For the surrounding
allocator and the other solvers, see [Scratchpad Planning](scratchpad_planning.md).

## Where it sits

`config.layout_solver = "simulated_annealing"` with `co_optimizing_lx_planning` routes to
`CoOptimizingAllocator(layout_planning=SaCoOptimizingSolver)`. The allocator builds one
`CoreDivisionBuffer` per graph buffer — carrying the candidate division menu, the
`cd_parent_matches` compatibility relation, and, where it could derive them, the per-candidate
machinery that stands in for both (`division_space` and `residency_edges`) — and hands the list to
the solver, which mutates it in place with a `chosen_division` and an `address`.

It runs as a **pre-scheduling pass**: `V.graph` is live but
`V.graph.scheduler` is still `None`, so fusion has not happened yet. Anything the engine wants to
know about the kernels its decisions will land in has to be *estimated* from the ordered
operation list (see [Bundles](#bundles-are-estimates)).

The buffers, the capacity and the alignment are the engine's whole interface. Two search
parameters are config knobs, `sa_coopt_restarts` and `sa_coopt_steps_per_buffer` (see
[The search](#the-search)); the rest are module constants in `sa_cooptimizer.py`.

## The search

The state is the pair `(pi, W)`: the layout permutation `pi`, held in a composed
`NativePermutationLayoutSolver` packer, and the division vector `W`, one `DivisionConfig` per
buffer. A config is a division as a *value* — the `CoreDivision` itself, a canonical hashable key
identifying the choice it makes, and the menu position it came from, if any. The seed is every
buffer at its first candidate with `pi` from a FirstFit pass. One geometric cool runs
`min(sn, 50000)` steps at fixed proposal weights, where `n` counts the buffers that carry a division
decision and `s` is `config.sa_coopt_steps_per_buffer` (default 200, env
`SPYRE_SA_COOPT_STEPS_PER_BUFFER`).

A solve runs `config.sa_coopt_restarts` such cools (default 1, env `SPYRE_SA_COOPT_RESTARTS`), in
sequence. Restart `k` draws from seed `_SEED + k` and starts from its own copy of the same seed
state, which is built once. Each restart ends with a greedy descent from the best state it saw, and
the solve writes back the restart with the lowest `(score, seed)`, so a tie goes to the lowest seed.
The result is never worse than the seed state.

The restarts share only the per-buffer memo caches, and those return the same value whichever
restart fills them. So restart `k` is exactly the one-restart solve with `_SEED` set to `_SEED + k`,
and adding restarts never makes the result worse. Each restart costs the whole step budget, so the
solve takes about `sa_coopt_restarts` times as long. The solver records every restart's seed, score
and step count, and the winner, in `last_solve_stats`, and logs the best score and its spread over
the restarts at info level.

The descent (`_quench`) exists because the cool cannot resolve small differences.
Its temperature starts at the size of a typical move and ends a thousand times lower, which on a graph with a residency worth winning is still tens of nanoseconds.
A difference far below that, such as the allocator's idle-core tie-break of under a nanosecond per op, is accepted in either direction with near equal odds, so the best state seen holds it at an arbitrary value.
The descent tries each op's one-step flips, takes any that lowers the score, and stops when none does or after as many tries as the cool had steps.
It settles what one op's own division can improve, and leaves a gain that needs two ops to move together to the cool.
On four hf-adapters models it takes 0.8% to 2.0% of the anneal's time.

### Where the candidates come from

Each buffer gets a `_DivisionSource`, and the engine asks nothing else: the seed, the divisions one
step away (`neighbours`, what a flip proposes), and a splitting division to flood from
(`anchor`, what a recolor proposes). A buffer whose producing op has an `OpSplitSpace` *generates*
those (`_GeneratedDivisions`); the rest read the enumerated menu (`_MenuDivisions`). Each
producer→consumer edge likewise gets an `_EdgeRelation`, which the residency gate and the recolor
flood ask: computed per candidate off the buffer's geometry where both ends generate
(`_ViewRelation`, which inverts the per-core view to construct the other end's division), and the
`cd_parent_matches` table projected onto choices otherwise (`_TableRelation`). Two things are still
keyed by menu position: the `chosen_division` written back, and any objective term that is a table
over a buffer's divisions (`sym_division`). A generated division finds its position by its key; one
the menu does not carry is unpriced in such a term, and is appended to the menu at write-back,
which is the path a tiled division always takes, since the enumeration carries no tilings.

### The coarse tiling rides on the same candidate

`CoreDivision.tiling` is a `TileSpec`, and `OpSplitSpace` chooses it jointly with the splits. It has
to be joint: tiling rewrites index expressions and `splits_by_index_coeff` keys the output splits by
each symbol's coefficient in the write index, so a `CoreDivision` carried across tilings is
uninterpretable rather than merely illegal. The tiling half of the space is `TilingSpace`
(`wsr/enumerate_tilings.py`), whose predicates `enumerate_tile_options` is the cross product over.

The space is **ragged**. Each tiling is judged in its own per-tile frame, the context
`work_division_context_for_op(op, max_cores, tiling)` builds, as the CP-SAT menu is. A tile level
cuts its axis's extent, so a core split of that axis must divide the smaller extent; it cuts the
per-core span too, so `MAX_SPAN_BYTES` can admit a split map the untiled op cannot take. Each frame
also computes its own span floors (`span_floors`), so a tiling that shrinks a span lowers them. The
per-axis domains are therefore not nested: a divisor of the per-tile extent divides the whole one,
but a per-tile domain can hold a factor below the untiled floor. Every move draws an axis's factors
from the domain of the tiling at hand (`OpSplitSpace.factor_domains_at`): the flip, the recolor
anchor and the view inverse alike. The joint verdict is not nested either, so whatever falls back
from a tiled config to its untiled twin checks the twin, as the recolor anchor does.

So a tiling can pair with smaller splits than the untiled op can take. An op that fits at no split
untiled is still tiled, if at all, by the opt-in span-overflow pass before the search, and an op
already tiled is offered no tiling. This search still only finds tilings that pay through LX
residency.

That payoff is not a derate. Every tiling-sensitive derate in the cost model is bounded by 1.0, and
the objective's `_COST_PARAMS` pins them at 1.0 besides, so none can rank a tiling above not
tiling. What a tiling does is divide `_per_core_size` by `output_tile_count` as well as
`output_partition`, which can bring a buffer under `_eligible`'s capacity gate and be repaid in the
HBM traffic residency then frees.

The tiling half is attached only where `CoOptimizingAllocator._solver_chooses_tilings` holds: a
solver that both `generates_divisions()` and `chooses_tilings()` (this engine), and
`config.auto_coarse_tiling` (off by default; see its comment).

Three move types:

* **reorder** (weight 0.5) — a best-first reinsertion sweep. Lift one buffer out, probe every
  legal reinsertion position, and try them in descending packer-`quality()` order, accepting the
  first that clears the Metropolis test. Ranking by the `quality()` proxy rather than the true
  objective is deliberate: it costs O(1) per position, and it breaks ties among the many
  score-identical positions that a permutation move usually offers. Its weight drops to 0 while
  every eligible buffer is resident — `pi` only decides which eligible buffers win LX, so with all
  of them already in, only a structural move can still pay.
* **flip** (weight 0.3) — one step from the drawn buffer's division: a single axis's split factor,
  *or* one coarse tile level, never both. A division step is the drawn buffer's alone. A tiling step
  moves a **boundary**: `_retile_boundary` re-specs the drawn op's run from it to one end, truncated
  at the first op that refuses the spec. Runs are the groups `derive_tiling_groups` forms, measured
  over `CoreDivisionBuffer.op_position`. Tile levels are concatenated onto the neighbour list, not
  weighted against it (`OpSplitSpace.neighbours`).

* **recolor** (weight 0.2) — draw a splitting anchor division, flood the residency relation
  bidirectionally from it, and recolor everything it reaches.

  This is the search's **long-range** move: an op's legal divisions are not connected by
  one-axis moves (the core budget blocks a factor going up, a span floor blocks it coming down), so
  its anchor is drawn from the whole space. A generated anchor draws its tiling first, and the flood
  carries that tiling to each op that can take it: a coarse tiling group is a run of consecutive ops
  on one loop nest, each reading the others tile by tile (`coarse_tiling.TileReads`), so the flood
  is what forms one.

  The flood reaches producers and consumers, not a contiguous run, so
  `_trim_tilings_to_anchor_run` strips the `TileSpec` from every op outside the anchor's run and
  leaves its splits alone. Flip moves a boundary; recolor repaints a region.

Both structural moves carry a short cold layout burst, so `pi` has adapted to the new footprints
before the compound move is judged as a unit by one Metropolis test. The burst stops early for the
same reason reorder does — as soon as every eligible buffer is resident.

Once no move applies at all (every eligible buffer resident and neither structural move
available), nothing can change the state again, so the cool ends there rather than spending its
remaining budget.

A solve is **bit-for-bit reproducible**. Each restart's RNG is seeded, every domain it draws from
is index-ordered, and the score is an integer fixed-point quantity, so there is no float
accumulation to reorder. The seed set is fixed by `_SEED` and `sa_coopt_restarts`, and the winner
is chosen by `(score, seed)`, so the best of them is reproducible too.

:::{warning}
Reproducible is not stable: the trajectory is chaotic, so compare two revisions over several base
seeds (`_SEED`), never one. A multi-restart solve is itself a best-of over seeds, but it compares
two revisions only once each.
:::

### What the tiling costs, as an objective symbol

`CoreDivisionBuffer.sym_tile_counts` declares one symbol per tileable axis, keyed
`(host_dim, is_reduction)`. This engine's menu lists no tiling, so its keys are every output dim the
buffer's division space may tile, and the annealer binds each through the chosen config's
`TileSpec.count_for`, 1 for an axis it leaves untiled. `CoOptimizingAllocator._extract_op_features`
resolves each axis to the op's loop variable and hands the symbols to the extractor as a candidate
tiling (`dump_cost_model._candidate_tiling`). `tiles_output_dim` is then a condition over them, and
every branch on it a `Piecewise` (`cost_model._select`). With the derates pinned and the loop
re-read not double-counted (`_COST_PARAMS`), depth reaches the price mainly through the
`loop_factor` of each operand the loop re-reads.

### Residency across a tiling boundary

A coarse-tiled op reading a buffer produced outside its run reads it at an address that advances
per tile, which an LX address cannot: `_read_across_a_tiling_boundary` refuses that buffer LX.
Nothing gives that residency back yet; a tile-local staging copy, placed by the anneal, could.

### LX relayouts

This engine does not decide LX relayouts. Only the CP-SAT joint solver (`CpSatLayoutSolver`) does,
so a graph planned by the anneal reads every edge directly or spills: a buffer is LX-resident only
while every consumer's division is compatible with its own, and otherwise it goes to HBM.

The eligibility that residency rests on is kept incrementally: each move updates only the buffers
it can change. So before committing anything, the write-back recounts eligibility from scratch and
raises if the tracked state disagrees (`_check_tracked_eligibility`). It is an explicit raise, not
an assert, because a failure would commit a wrong layout and `python -O` strips an assert.

## The apply round

`CoOptimizingAllocator._post_solve` runs `apply_chosen_tilings` on the chosen `TileSpec`s
before the divisions are committed, so the ownership is built against the already-tiled op, the
same apply the CP-SAT solve uses. `check_priced_footprints` then checks that each tiled buffer's
applied per-core footprint is the one it was placed at, and `commit_divisions` restates each
tiled op's splits on the symbols its tile iterates (`planned_splits`), refusing with `Unsupported`
only a split above 1 on an axis the tiling squeezed away; a copy-out takes the division of the op
it drains. The anneal's placement stands, and the companion buffers the apply mints stay in HBM.
A refusal from the apply raises: it is a defect in `OpSplitSpace.admits`, not a graph to route
around.

## The objective

**`cost_expr`** is `CoOptimizingAllocator._solve`'s symbolic prediction for the whole graph —
`sympy.sympify(predict_by_bundle(graph.operations, op_features, params=_COST_PARAMS))`, built from
every buffer's own `sym_is_lx`/`sym_core_divs` (the same symbols the CP-SAT engine's cost
expression is built from). `plan_layout_and_core_divisions(cost_expr)` compiles it once, per
solve, into a fast `(chosen, resident) -> fixed-point ns` callable (`_build_score_fn`): every free
symbol in the expression maps back to a getter built off THESE buffers — an argument's residency
from whether its owning buffer's name is in `resident`, a split symbol's value from the config
`chosen[idx]` itself. The compiled formula is evaluated fresh every step; unlike the
`BundleCostObjective` it replaced, there is no incremental per-bundle memoization or dirty
tracking, and so nothing to invalidate on a rejected move.

**Memory-only** is the fallback, taken when `cost_expr` is `None` (the normal case for anything
driving serialized captures, including the tests) or when it can't be compiled here — an
unrecognized free symbol (e.g. a dynamic-shape symbol the allocator's build left in), or a
construction error `_build_score_fn` catches. It counts the HBM traffic a spill adds over
residency, converted once to fixed-point microseconds. Being *differential*, a resident buffer
contributes exactly zero and only spilled buffers are summed. Its weakness is why the cost model
replaced it: a core division only matters through what it lets fit, so on a graph where
everything fits, every division scores the same and the search has nothing to optimize. The
engine logs which objective it took.

:::{warning}
Building `cost_expr` symbolically shares a real limitation with the CP-SAT path: a few cost-model
code paths (`_is_broadcast_op`, `_transport_kind`, and the standalone-reduction/loop-reread rows)
decide their branch by reading `ArgTraffic.mem`, which raises on a symbolic `is_lx` — so any op
whose special bandwidth rate depends on residency (a broadcast, `cat0`/`cat1`, `transpose_outer`,
or a `sumcol`-style reduction) either drops that rate silently or, if the read raises, sinks the
whole expression back to the memory-only fallback. There is no per-bundle escape hatch for this
the way `BundleCostObjective`'s concrete `predict_ops` calls had.
:::

**Companion traffic** is added to whichever of the two runs, at the HBM rate: the HBM reads and
writes of the full-extent buffer the apply mints for a tiled op whose output escapes its group. It
rides outside `cost_expr` because `op_features` is extracted from the untiled graph: the tile-count
symbols price the loop over each op, but that buffer exists only once the apply has run; see
`_companion_bytes`.

:::{warning}
The cost objective's plans are cheaper **by the cost model's own reckoning**. No device time has
been measured.
:::

## Bundles are estimates

The cost model scores one fused kernel at a time, and bundle membership changes the answer —
external inputs are deduplicated across a bundle, the pointwise arity derate counts its ops, the
underfill derate takes its worst tile. The co-optimizer cannot ask for the real grouping, because
fusion is decided two stages later. `fusion.estimate_bundles` reproduces the rule from the
operation list instead, sharing `group_contiguous_fusable` with the real pass so the two can only
diverge on the predicate.

:::{warning}
The estimate's accuracy has been checked against real fusion on **one** softmax graph, where the
bundle count, run structure and boundary placement were right and membership under-counted by a
node scheduling introduces later. If the real grouping splits differently, the search is
optimizing a cost that is not the cost that gets compiled. Validating the estimate across a
corpus would be valuable.
:::

## Test fixtures

`tests/inductor/cooptimization_captures.json` holds captured solver inputs (candidate menus,
`cd_parent_matches`, placement and cost fields) plus the reference solution, for the
shape-invariant guarantees — output contract, geometric validity, `>=` baseline, determinism.
`cooptimization_captures_large.json` holds 25–100 buffer graphs for the same guarantees at scale,
opt-in via `SA_COOPT_LARGE_CAPTURES=1` because they are slow.

`cost_expr` needs features as well, so building or checking one against the captured corpus needs
`cooptimization_op_features.json` alongside the buffer captures above. The two must come from the
same compile: every Inductor graph names its buffers `buf0..`, so names collide across unrelated
graphs without lining up. Regenerating it requires a Spyre machine, since the feature extractor
reads live Inductor IR.

One contract is worth stating because it was wrong for a while. The allocator sets
`parents = info["op_inputs"]` without intersecting the solver's buffer set, so an op's graph
inputs, constants and extern outputs appear there. The solver **skips** parents it does not own
rather than asserting on them — a buffer the solver does not own is never LX-resident, so the
edge has nothing to gate. Clone-eligible graph inputs are unaffected: those *are* solver buffers
and resolve normally.

## Open work

1. **Validate against device time.** Every score is the cost model's own prediction.
2. **Validate `estimate_bundles` across a corpus**, not one graph.

## Related documents

* [Scratchpad Planning](scratchpad_planning.md) — the allocator, the other solvers, and the
  co-optimization concept
* [Simulated Annealing Layout Planner](simulated_annealing_layout.md) — the placement-only
  annealer and its schedule
* [Work Division Planning](work_division_planning.md) — where the candidate core divisions come
  from
