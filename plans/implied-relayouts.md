# Relayouts implied by the plan, not enumerated as candidates

Builds on `plans/cpsat-graph-buffer-refactor.md`: design rule 1 (relations, not
tables), rule 5 (enumeration per axis), Phase 2d (relayouts as constraints) and the
`movement_supported` closed form from the 2.0 probe. It revises 2d's end state.
Line references are to torch-spyre `main` 8f5c2503.

## Context

Today CP-SAT gets relayouts as a menu of **candidate copies**:

1. `_cd_parent_relayouts` (`allocator.py:5583`) walks every divided read edge and
   compares every (producer division `i`, consumer division `j`) pair whose per-core
   views differ. A pair that passes the gates (untiled ends, core domain, grouped
   gather, projection on both frames, the transition gate, both spans,
   `movement_supported`) is priced with `solver_relayout_pair_cost`
   (`lx_relayout.py:1542`) and becomes a `RelayoutCandidate`.
2. The candidates are grouped by destination view per producer (`view_groups`).
   `_cap_relayout_groups` (`:5442`) keeps `lx_solver_relayout_groups_per_edge`
   (default 4) groups per edge, ranked by copy cost plus the consumer's execution
   cost from `_relayout_consumer_costs` (`:5540`; `predict_ops` per consumer
   division).
3. `_relayout_copy_buffers` (`:5153`) makes one `RelayoutCopyBuffer` per group: a
   second buffer in the solve with its own residency literal, offset, footprint,
   lifetime `[first consumer tick, last + 1)` and a `RelayoutCharge` cost term.
4. The solver adds one *served* literal per (edge, group), gated on the group's
   division pairs, and relaxes residency to "match or served"
   (`constrain_residency`, `ilp_solver_ortools.py:545`). `_constrain_relayout_copies`
   (`:1601`) makes a resident copy need a resident, priced source that serves
   someone.
5. After the solve, `FiredRelayoutGroup.from_chosen` turns the resident copies into
   `LXRelayoutPlan`s and `materialize_lx_relayouts` inserts the copy ops.

What this costs: relayout pricing is 34% of zoo planning in the default config (52 s
of 152 s, 2.0 probe), 73% of that in `movement_supported` over view pairs. The
decode-attention graph built 5789 copies before the cap existed, and presolve grew
super-linearly in free copy literals (the history behind
`lx_solver_relayout_presolve_max_copies`). The cap is a heuristic that can drop the
copy the whole-graph optimum needs (the reason `pinned_consumer_divisions` and the
full-replica slot exist).

**The observation this plan rests on.** A relayout is not a free decision. The
source view is a function of the producer's division, and the destination view is a
function of the consumer's division (it is the consumer's read view, `cv[j]`). So
once the solve has chosen both divisions and the producer's residency, whether an
edge needs a copy, what that copy is, and what it costs are all determined. The
candidate copy, its residency literal and the served literals restate what the two
divisions already say, and the cap exists only because the restatement is
expensive.

**Goal.** The solver decides node decisions only (work split, residency, offset).
Each read edge carries a *derived* relayout literal,

    relayout_e  ⇔  resident(src) ∧ ¬match_e

with legality, price and LX footprint as functions of the two ends' decisions.
Which copies exist, and which consumers share one, are read off the solved plan.
There are no candidate copies, groups, caps or served literals.

In the refactor's terms: `RelayoutLayout` stops being a candidate in
`strategy.layouts`. `DependencyEdge.chosen` is still filled by `solve()`, but from
the two ends at extraction, not from a chosen copy. `encode_layout` and
`encode_relayout` fold into `encode_read`. 2d said "relayout choice becomes an axis
with enumerations (`Pruned`, `Lazy`)". This plan says there is no relayout axis:
`relayout="implied"` is a relation on the edge, like the view relation, not an
enumeration.

## What stays a decision, and what becomes derived

| today | implied |
|---|---|
| copy residency `in_buffer_<copy>` (decision) | `relayout_e`, defined by the row above |
| served literal per (edge, group) (decision) | gone: an edge with `relayout_e` reads its copy |
| copy offset (decision) | still a decision: per-edge (R2) or per-owner (R3) optional rectangle |
| copy lifetime (data, per group) | `[t_c, t_c+1)` per edge (R2); owner's end ≥ each sharer's tick + 1 (R3) |
| group (data, interned view) | sharing: reified destination-view equality between siblings (R3) |
| cap (`_cap_relayout_groups`) | gone: nothing is generated to cap |
| price `RelayoutCharge(is_lx_copy, div_src, prices)` | `is_lx_src · P_e[div_src, div_dst]` with `P_e = 0` on matched pairs (R2); per-axis form (R5) |
| legality (gates per candidate pair) | `relayout_e ⇒ legal_e(div_src, div_dst)`: pair table (R2), closed form (R4) |
| "a resident copy serves someone" | holds by construction |

Today's other gates stay as they are and apply to the derived literal:
- division-independent edge gates (`solver_relayout_edge_context`, carry writers,
  activation source, `residency_reason`): computed once per edge; where they fail,
  `relayout_e` is forbidden, so `resident(src) ⇒ match_e`;
- `via_full` (a consumer outside a tiled nest reads the copied-out buffer): still a
  third way out of the residency gate, `match_e ∨ relayout_e ∨ via_full_e`;
- tiled ends: `relayout_e ⇒ ¬tiled(src) ∧ ¬tiled(dst)`, per node, not per pair;
- the loop-trip scaling of the price (`executions_estimate(parent)`) is a constant
  per edge.

## Stages

Each stage is its own PR behind a config flag, `lx_solver_relayout_mode`:
`"candidates"` (today, the default until R6) or `"implied"`. Each must leave the
full suite green in both modes. Agreement tests compare the two modes; where they
should differ (sharing, the cap), the test reports the difference instead of hiding
it.

### R0. Probe: the go / no-go

Device-free replay on the `probes/cpsat-graph/deenum` captures (zoo, Granite,
decode attention), extended to record each edge's pre-cap candidate pairs with
prices, its view keys and the destination spans per consumer division.

Build the reduced model three ways and solve each at 1 and 16 workers, interleaved
in one process with a plan hash (the 2.0 protocol):
- `C`: today's candidate copies (post-cap);
- `C0`: today's candidate copies with the cap off (what the cap hides);
- `I`: implied relayouts, per-edge rectangle, no sharing (R2's model).

Report model size, presolve time, time to OPTIMAL, objective, and copies fired.

- **Pass:** `I` builds and solves no slower than `C` on the median and the slowest
  graphs, and its optimum is within the sharing gap of `C0`'s (`I` can only lose
  where a shared copy was cheaper).
- **Fail:** keep candidates, and take the cheap wins only: R1 (realization from the
  plan) and the R4 closed form as a faster candidate filter.

Also measure, from the same captures, how often today's optimum shares one copy
between consumers. If sharing is rare, R3 is optional.

### R1. Realize relayouts from the plan

Independent of the encoding, and useful on its own.

Today realization trusts the solver's copy choice (`FiredRelayoutGroup.from_chosen`,
`_finalize_lx_relayout_allocation`). Instead, derive the copies from the solved
divisions and residency: per read edge of a resident producer whose views differ,
one copy into the consumer's read view; consumers that read the same view share a
copy when their reserved space covers it. This is the committed path's job already:
`collect_lx_relayout_plans` (`lx_relayout.py:1599`) with `ownership_overrides` set
to the chosen divisions. The CP-SAT path calls it instead of building plans from
copy buffers, and the solver passes only the offsets it reserved.

- Agreement: on every solve in the suites and the corpus, the derived plans equal
  today's fired groups (same source, destination view, consumers, address).
- A mismatch is a bug in one path or the other, and each is fixed before R2: either
  the solver fires a copy the collector would not build, or the collector certifies
  an edge the candidate gates declined.
- Afterwards, realization reads no `RelayoutCopyBuffer`, so the encoding can drop
  them.

### R2. Implied relayouts, per edge, no sharing

Behind `lx_solver_relayout_mode="implied"`, on today's `ilp_solver_ortools.py` (or
as the refactor's `encode_read`, if Phase 1 Stage 6 has landed; see Sequencing).

Per read edge `e = (src → dst)` of a divided producer:
- `match_e`: today's match literal over `cd_parent_matches`.
- `relayout_e ⇔ in_buffer_src ∧ ¬match_e ∧ ¬via_full_e`, posted as a defined
  literal (two implications and a clause), not a free one.
- Legality: `relayout_e ⇒ (div_src, div_dst) ∈ L_e`, one allowed-pairs table per
  edge, from the same gates as today minus the cap. Still pair-enumerated; R4
  removes that.
- Footprint: an optional rectangle present iff `relayout_e`, height
  `span_e[div_dst]` (an element over the consumer's division; the destination span
  depends on the destination view only), lifetime `[t_c, t_c + 1)`, in the 2-D
  no-overlap.
- Price: a new cost node `EdgeRelayoutCharge(is_lx_src, div_src, div_dst, P_e)`,
  `P_e` 0 on matched pairs and on `L_e`'s complement (unreachable while
  `relayout_e`). Lowered by `cpsat_expr_printer` as a 2-D element, by
  `cpsat_table_lowering` as a table over the two division indices (the "ranks and
  pairs" machinery of its Stage 8), and by `lambdify` through `_imp_`.
- The consumer's read cost: when it reads through a copy it reads LX, so its
  `is_lx` for that input is `is_lx_src` (today it is the copy's literal; check
  `extract_op_features` and the cost builder use the same rule).
- Gone in this mode: `RelayoutCopyBuffer`s, `_relayout_copy_buffers`, served
  literals, `_constrain_relayout_copies`, `_cap_relayout_groups`,
  `_relayout_consumer_costs`, `view_groups`.

Agreement: on graphs where the cap did not bind and no copy is shared, the same
optimum as `"candidates"`. Elsewhere, report the objective and fired-copy diff per
graph. R1's realization runs unchanged.

### R3. Sharing as a side effect

Two consumers of one producer that read the same view can share one copy: one
shuffle and one rectangle instead of two. Today this is the group; here it is
derived:
- per producer, order its read edges by consumer tick;
- `same_view_{e,f}` for siblings `e < f`: reified destination-view equality, a
  table over (`div_dst(e)`, `div_dst(f)`) whose read views are `same_partition`
  (per pair of siblings of one producer, not per producer-consumer pair);
- `reuses_f ⇔ relayout_f ∧ ∨_{e<f} (relayout_e ∧ same_view_{e,f})`; an edge that
  reuses posts no rectangle and no price;
- the owner's rectangle end is a variable, `≥ t_f + 1` for every `f` that reuses
  it (2d's "owner's end is a variable ≥ every user's tick + 1").

R1's realization groups exactly as the solve did: it shares a copy only where the
solve reserved the owner's extended rectangle.

Agreement: the same optimum as `"candidates"` with the cap off (`C0`) wherever both
prove one; differences listed where the cap bound.

### R4. Legality without pair enumeration

Replace `L_e` with constraints over the two ends' per-view properties:
- `movement_supported`: the verified closed form (refactor plan 2d; `ms_check.py`
  and `ms_synth.py`): domain divisibility, source bijection and destination coverage
  (per-view tables), per-dim factor divisibility with fan-in ≤ 8 (per-dim tables over
  `(f_src, f_dst)` and a product bound), the one-to-one rule for a larger domain.
- the rest of the per-pair gates, each probed against recorded decisions the way
  `ms_check.py` was: `core_domain_rejection` and `grouped_gather_rejection` (per
  end, or a table over the two core counts), projection on both frames
  (`work_division_from_view`, per view and frame), the transition gate
  (`_unsupported_relayout_transition_reason`, which compares the two projected
  divisions), both spans within LX (per view), the padded contraction axis and the
  local-subrange certificate (per destination view).
- Under `Table` menus these are per-node element tables over the division index, so
  `|D_src| × |D_dst|` comparisons per edge disappear even before menus go away; with
  `Lazy` division (refactor 2f) they are constraints over the per-axis vars.
- A gate with no closed form stays a small table over (destination view id, source
  view id) per edge, listed and counted, never a candidate copy.

Agreement: the feasible `(div_src, div_dst)` set equals R2's `L_e` on every corpus
edge.

### R5. Price without pair enumeration

`relayout_ns` reads `relayout_run_elems` and `relayout_split` from the finer of the
two views. Write both as functions of the per-dim factors (per split-dim tables,
× 1 / cores, the governing dim chosen piecewise), so `P_e` becomes an expression
over the two ends' split vars that `cpsat_table_lowering` lowers (Min / Max by rung,
its Stage 9). Probe first: the expression against `solver_relayout_pair_cost` on
every recorded pair, exact or within a stated bound. If it is only a bound, say
which way and on which pairs.

### R6. Flip the default, then delete the candidate path

After nightly agreement in `"implied"` mode across the model-ops suite and the zoo:
- flip the default;
- move SA onto the implied relation. Today `SaCoOptimizingSolver` switches
  `RelayoutCopyBuffer`s on and off (`sa_cooptimizer.py:768`); with implied
  relayouts its moves are division and residency only, and it evaluates the copy
  from the two ends with its existing `_ViewRelation`, as it does for matches;
- delete `RelayoutCandidate`'s pair loop, `_cap_relayout_groups`,
  `_relayout_consumer_costs`, `_relayout_copy_buffers`, `RelayoutCopyBuffer`,
  `RelayoutCharge`, `lx_solver_relayout_groups_per_edge` and
  `lx_solver_relayout_presolve_max_copies`, with their tests moved to the
  implied equivalents.

## Sequencing against the graph refactor

Phase 1 of the refactor has not started on `main` (no `SpyreOptimizationGraph`
yet). R2 and R3 change the functions Phase 1 Stages 5–6 rewrite
(`constrain_residency`, `_constrain_relayout_copies`, the copy wrappers).

Recommended order:
1. **R0 and R1 now.** Neither touches the encoding Phase 1 freezes: R0 is a probe,
   R1 is post-solve.
2. **R4's and R5's closed-form probes now**, alongside, device-free on captures.
3. **R2 and R3 as the refactor's `relayout="implied"` strategy**, after Phase 1
   Stage 6, so they are written once into `encode_read` instead of into code Stage 6
   deletes. If Phase 1 is further away than R0 justifies waiting, write R2 on
   today's solver with the encoding in one function shaped like `encode_read(edge)`,
   so Stage 6 moves it rather than rewrites it.
4. R4 and R5 after R2, in either order.

Changes to the refactor plan if this is adopted:
- 2d: relayout is a derived relation, not an axis; `EnumerationFactory.relayout`
  becomes `Literal["candidates", "implied"]` (today's "data" is "candidates");
  `Pruned` relayouts are dropped.
- The model: `RelayoutLayout` leaves `EncodingStrategy.layouts` in implied mode;
  `ResidentLayout` and `DependencyEdge.chosen` stay as `solve()`'s output, derived
  at extraction.
- 3e: SA's relayout move goes (R6).

## Verification

- Every stage: the full suite in both modes, `make check-all-configs`, and the
  stage's agreement test on the corpus (zoo, Granite, decode attention; captures
  plus device runs on the pod).
- Numerics: each implied-mode plan that fires copies runs on the card and compares
  against CPU (`tests/inductor/test_solver_relayout_e2e.py` and the model-ops
  suite), since realization changes in R1 and R3.
- Planning time: the 2.0 phase timers per stage, compared to the R0 baseline.

## Risks and open questions

- **Losing shared copies before R3.** R2 charges a shuffle per edge. On a graph
  where one copy fed several consumers, R2's optimum may spill instead. R0 measures
  how often this happens; if it is common, R2 and R3 land together.
- **Variable rectangle ends (R3)** add `max`-style constraints into the no-overlap.
  CP-SAT propagates these worse than fixed lifetimes; R0's `I` arm does not cover
  them, so R3 gets its own timing against `C0`.
- **The pair table in R2 can be larger than today's capped candidates**, since the
  cap no longer prunes it. It is a table on an edge, not copies with intervals, so
  it should be cheaper; R0 checks.
- **Inexact closed forms (R4, R5).** Any gate or price that has only a bound keeps a
  small per-edge view table, and the agreement test lists those edges.
- **Consumer read cost through a copy** (R2): confirm the cost builder already
  treats a served read as an LX read of the copy, so that rewriting it as
  `is_lx_src` changes no objective.
